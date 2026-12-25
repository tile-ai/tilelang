/*!
 * \file tl/op/reduce.cc
 * \brief Implementation of reduction operators
 */

#include "reduce.h"
#include "support/check.h"
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/cast.h>

#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/op_attr_types.h>
#include <tvm/tirx/stmt_functor.h>

#include "../layout/layout.h"
#include "../layout/utils.h"
#include "../op/parallel.h"
#include "../transform/loop_partition.h"
#include "../transform/loop_vectorize.h"
#include "builtin.h"
#include "tir/transforms/ir_utils.h"
#include "tvm/ir/expr.h"
#include "utils.h"
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>

#include <sstream>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// Use the same backend predicate for inference and lowering.
auto &ReduceFragmentCheckRegistry() {
  static std::unordered_map<ReduceTargetPredicate, ReduceFragmentCheck> checks;
  return checks;
}

std::vector<ReduceImpl> &ReduceImplRegistry() {
  static std::vector<ReduceImpl> registry;
  return registry;
}

const ReduceImpl *FindReduceImpl(Target target) {
  const ReduceImpl *matched_impl = nullptr;
  for (const ReduceImpl &impl : ReduceImplRegistry()) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.reduce found multiple target-specific implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
  return matched_impl;
}

const ReduceImpl &ResolveReduceImpl(Target target) {
  const ReduceImpl *matched_impl = FindReduceImpl(target);
  ICHECK(matched_impl != nullptr)
      << "tl.reduce requires a target-specific implementation, but no reduce "
         "implementation is registered for "
      << target->str();
  return *matched_impl;
}

} // namespace

void RegisterReduceImpl(ReduceImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.lower != nullptr);
  ReduceImplRegistry().push_back(impl);
}

bool RegisterReduceFragmentCheck(ReduceTargetPredicate match_target,
                                 ReduceFragmentCheck check) {
  ICHECK(match_target != nullptr && check != nullptr);
  const bool inserted =
      ReduceFragmentCheckRegistry().emplace(match_target, check).second;
  ICHECK(inserted) << "duplicate tl.reduce fragment check for target predicate";
  return true;
}

void CheckReductionDType(DataType dtype, const char *op) {
  CHECK(dtype.bits() >= 8 || dtype.is_bool(), ValueError)
      << op << " does not support sub-byte accumulator dtype " << dtype
      << ". Use float16/float32 or an integer dtype of at least 8 bits for "
         "the output/reducer buffer.";
}

ReduceOp::ReduceOp(Array<PrimExpr> args, Map<String, ObjectRef> annotations) {
  ObjectPtr<ReduceOpNode> node = make_object<ReduceOpNode>();
  node->annotations = annotations;
  // Accept BufferRegion/BufferLoad for src/dst
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessReadWrite);
  node->srcRegion_ = src_access.region;
  node->dstRegion_ = dst_access.region;
  node->SetAccessRegions({src_access, dst_access});
  node->src = node->srcRegion_->buffer;
  node->dst = node->dstRegion_->buffer;
  CheckReductionDType(node->dst->dtype, "reduce");
  std::string reduce_type = args[2].as<StringImm>().value()->value;
  node->dim = args[3].as<IntImm>().value()->value;
  node->type = ReduceType(reduce_type);
  node->clear = args[4].as<Bool>().value();
  // Optional "batch" annotation: number of output elements per batched
  // AllReduce call (default 1 = scalar).
  if (auto opt = annotations.Get("batch")) {
    if (auto i = opt.value().as<IntImm>()) {
      node->batch = static_cast<int>(i.value()->value);
      ICHECK_GE(node->batch, 1) << "ReduceOp: batch must be >= 1";
    }
  }
  // Optional annotation: "nan_propagate" — for fp16/bf16 max/min/absmax,
  // when true, lower to CUDA __hmax_nan/__hmin_nan so NaNs propagate.
  if (auto opt = annotations.Get("nan_propagate")) {
    if (auto b = opt.value().as<Bool>()) {
      node->nan_propagate = b.value();
    } else if (auto i = opt.value().as<IntImm>()) {
      node->nan_propagate = i.value()->value != 0;
    }
  }
  const bool is_minmax =
      node->type->IsMax() || node->type->IsMin() || node->type->IsAbsMax();

  if (node->nan_propagate && is_minmax) {
    CHECK(node->dst->dtype.is_float16() || node->dst->dtype.is_bfloat16(),
          ValueError)
        << "reduce_" << reduce_type
        << " with nan_propagate=True requires float16 or bfloat16 output, got "
        << node->dst->dtype;
  }
  data_ = std::move(node);
}

AccessRegions ReduceOpNode::GetAccessRegions() const {
  AccessRegions result;
  result.reads.push_back(srcRegion_);
  if (!clear) {
    result.reads.push_back(dstRegion_);
  }
  result.writes.push_back(dstRegion_);
  return result;
}

TileOperator ReduceOpNode::Clone() const {
  auto op = make_object<ReduceOpNode>(*this);
  return ReduceOp(op);
}

/**
 * @brief Lower the Reduce operator to a TIR statement.
 *
 * Lowers a ReduceOpNode operating on fragment-scoped buffers into a sequence of
 * TIR statements implementing: optional initialization, thread-local reduction
 * (unrolled inner loops), inter-thread reduction via a backend-provided
 * runtime AllReduce call, and an optional accumulation or copy back to the
 * destination buffer when a temporary clear buffer is used.
 *
 * Behavior notes:
 * - Only supports src and dst in "local.fragment" scope; otherwise it checks
 *   and aborts with "Reduce for shared memory not implemented.".
 * - Supports both 1D reductions (scalar output) and reductions along a single
 *   extra dimension; validates layout dimensionality consistency.
 * - If `clear` is set (or for sum/abssum reductions), an initial value is
 *   written to the clear buffer; for non-clearing sum/abssum a duplicate
 *   temporary buffer is allocated and accumulated back into dst after
 * reduction.
 * - Performs iterator compression for local reduction loops using `analyzer`.
 * - Detects parallel thread splitting from the normalized iterator sum and
 *   emits a call to a templated `tl::AllReduce<...>::run`
 *   via `builtin::call_extern`. For sufficiently large reducing thread counts
 *   (> 32) a workspace is allocated via T.add_workspace and passed to the
 *   AllReduce call.
 * - The final body is wrapped in parallel loops over the destination spatial
 *   dimensions and partitioned by the lowering thread variable. If a temporary
 *   clear buffer is used, it is allocated for the body.
 *
 * @param lower_args Lowering context providing buffer and layout maps, thread
 * bounds, target information, thread variable, and workspace allocation helper.
 * @param analyzer Analyzer used for iterator compression and arithmetic
 * normalization.
 * @return Stmt Lowered TIR statement implementing the reduction.
 */
Stmt ReduceOpNode::Lower(const LowerArgs &lower_args,
                         arith::Analyzer *analyzer) const {
  return ResolveReduceImpl(lower_args.target)
      .lower(*this, lower_args, analyzer);
}

LayoutMap ReduceOpNode::InferLayout(const LayoutInferArgs &layout_args,
                                    InferLevel level) const {
  if (level >= InferLevel::kStrict)
    return {};

  auto can_lower = [&](const Fragment &src_layout, const Fragment &red_layout) {
    const ReduceImpl *impl = FindReduceImpl(layout_args.target);
    const auto &checks = ReduceFragmentCheckRegistry();
    auto check = impl ? checks.find(impl->match_target) : checks.end();
    return check != checks.end() &&
           check->second(*this, src_layout, red_layout,
                         layout_args.thread_bounds, layout_args.target);
  };

  if (IsFragmentBuffer(src) && IsFragmentBuffer(dst) &&
      layout_args.layout_map.count(src)) {
    auto src_layout = layout_args.layout_map[src].as<Fragment>().value();
    auto reducer_layout = ComputeReducerLayout(src_layout, this->dim);
    // Another reduction may have inferred this input in the same attempt.
    if (layout_args.is_fallback && !can_lower(src_layout, reducer_layout)) {
      throw LayoutConflictException("Unsafe fallback layout for tl.reduce");
    }

    // Match the frontend's reduction shape contract before Reshape, which
    // only checks the total element count.
    Array<PrimExpr> expected_shape = reducer_layout->InputShape();
    if (dst->shape.size() == src_layout->InputShape().size()) {
      // Keeping the reduced axis requires its extent to be one.
      expected_shape = src_layout->InputShape();
      expected_shape.Set(dim, make_const(expected_shape[dim].dtype(), 1));
    }
    bool valid_shape = dst->shape.size() == expected_shape.size();
    for (size_t i = 0; valid_shape && i < expected_shape.size(); ++i) {
      valid_shape =
          layout_args.analyzer->CanProveEqual(dst->shape[i], expected_shape[i]);
    }
    ICHECK(valid_shape) << "ReduceOp: invalid destination shape " << dst->shape
                        << " for " << dst << ", expected " << expected_shape
                        << " when reducing axis " << dim << " of "
                        << src->shape;
    reducer_layout = Downcast<Fragment>(
        reducer_layout->Reshape(dst->shape, layout_args.analyzer));

    if (!layout_args.layout_map.count(dst)) {
      return {{dst, reducer_layout}};
    }

    auto orig_dst_layout =
        layout_args.layout_map.Get(dst).value().as<Fragment>().value();
    ICHECK(reducer_layout->InputDim() == orig_dst_layout->InputDim());

    // Keep placeholder bindings local to this containment check.
    arith::Analyzer analyzer;
    Array<Var> idx_vars = MakeLayoutVars(reducer_layout->InputDim());
    Array<PrimExpr> indices;
    indices.reserve(idx_vars.size());
    for (size_t i = 0; i < idx_vars.size(); i++) {
      analyzer.Bind(idx_vars[i], Range(0, reducer_layout->InputShape()[i]));
      indices.push_back(idx_vars[i]);
    }
    if (!ProveFragmentContains(orig_dst_layout, reducer_layout, indices,
                               indices, analyzer)) {
      std::ostringstream oss;
      oss << "Layout may conflict with ReduceOp for buffer " << dst << " vs. "
          << src << "\n"
          << "src_layout = " << src_layout << "\n"
          << "reducer_layout = " << reducer_layout << "\n"
          << "orig_dst_layout = " << orig_dst_layout << "\n"
          << "You may need to use a shared memory to transform the "
             "layout";
      throw LayoutConflictException(oss.str());
    }
  } else if (level == InferLevel::kFree && layout_args.is_fallback &&
             IsFragmentBuffer(src) && IsFragmentBuffer(dst) &&
             !layout_args.layout_map.count(src) &&
             layout_args.layout_map.count(dst)) {
    if (this->dim < 0 || static_cast<size_t>(this->dim) >= src->shape.size()) {
      return {};
    }
    auto orig_dst_layout =
        layout_args.layout_map.Get(dst).value().as<Fragment>().value();
    int64_t max_vector_bits =
        MaxVectorLoadBits(layout_args.target, /*global_only_access=*/false);
    auto src_layout_opt = TryComputeReduceSrcLayout(
        orig_dst_layout, src->shape, this->dim, src->dtype, max_vector_bits);
    if (!src_layout_opt.has_value()) {
      return {};
    }
    Fragment src_layout = src_layout_opt.value();
    if (!src_layout->ThreadRange().defined()) {
      src_layout = src_layout->BindThreadRange(layout_args.thread_bounds);
    }

    // Warp-specialized regions can have equal sizes but different offsets.
    // The source range must start at the op's first thread and fit inside it.
    Range src_range = src_layout->ThreadRange();
    PrimExpr src_threads_expr = src_layout->ThreadExtent();
    const int64_t *src_threads = as_const_int(src_threads_expr);
    const int64_t *src_min = as_const_int(src_range->min);
    const int64_t *src_range_extent = as_const_int(src_range->extent);
    const int64_t *block_min = as_const_int(layout_args.thread_bounds->min);
    const int64_t *block_threads =
        as_const_int(layout_args.thread_bounds->extent);
    if (!src_threads || !src_min || !src_range_extent || !block_min ||
        !block_threads || *src_threads <= 0 || *src_range_extent <= 0 ||
        *block_threads <= 0 || *src_min != *block_min ||
        *src_threads > *src_range_extent ||
        *src_range_extent > *block_threads) {
      return {};
    }

    // Check that the backend can lower this layout and recover the destination.
    Fragment reducer_layout = ComputeReducerLayout(src_layout, this->dim);
    if (!can_lower(src_layout, reducer_layout)) {
      return {};
    }
    Array<PrimExpr> expected_shape = reducer_layout->InputShape();
    if (dst->shape.size() == src_layout->InputShape().size()) {
      expected_shape = src_layout->InputShape();
      expected_shape.Set(dim, make_const(expected_shape[dim].dtype(), 1));
    }
    if (dst->shape.size() != expected_shape.size()) {
      return {};
    }
    for (size_t i = 0; i < expected_shape.size(); ++i) {
      if (!layout_args.analyzer->CanProveEqual(dst->shape[i],
                                               expected_shape[i])) {
        return {};
      }
    }
    reducer_layout = Downcast<Fragment>(
        reducer_layout->Reshape(dst->shape, layout_args.analyzer));

    arith::Analyzer analyzer;
    if (analyzer.CanProve(orig_dst_layout->ReplicateExtent() >
                          reducer_layout->ReplicateExtent())) {
      return {};
    }
    Array<Var> idx_vars = MakeLayoutVars(reducer_layout->InputDim());
    Array<PrimExpr> indices;
    indices.reserve(idx_vars.size());
    for (size_t i = 0; i < idx_vars.size(); ++i) {
      analyzer.Bind(idx_vars[i], Range(0, reducer_layout->InputShape()[i]));
      indices.push_back(idx_vars[i]);
    }
    try {
      if (!ProveFragmentContains(orig_dst_layout, reducer_layout, indices,
                                 indices, analyzer)) {
        return {};
      }
    } catch (const std::exception &) {
      return {};
    }
    return {{src, src_layout}};
  }
  return {};
}

TIR_REGISTER_TL_TILE_OP(ReduceOp, reduce)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() {
  ReduceOpNode::RegisterReflection();
  ReduceTypeNode::RegisterReflection();
}

} // namespace tl
} // namespace tvm
