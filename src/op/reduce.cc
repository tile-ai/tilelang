/*!
 * \file tl/op/reduce.cc
 * \brief Implementation of reduction operators
 */

#include "reduce.h"

#include <sstream>
#include <string>
#include <vector>

#include <tvm/ffi/extra/structural_equal.h>

#include "../layout/layout.h"
#include "../layout/utils.h"
#include "../op/parallel.h"
#include "builtin.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

std::vector<ReduceImpl> &ReduceImplRegistry() {
  static std::vector<ReduceImpl> registry;
  return registry;
}

const ReduceImpl &ResolveReduceImpl(Target target) {
  const auto &registry = ReduceImplRegistry();
  const ReduceImpl *matched_impl = nullptr;
  for (const ReduceImpl &impl : registry) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.reduce found multiple target-specific implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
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

void CheckReductionDType(PrimType dtype, const char *op) {
  CHECK(dtype.bits() >= 8 || IsBoolType(dtype), ValueError)
      << op << " does not support sub-byte accumulator dtype " << dtype->dtype
      << ". Use float16/float32 or an integer dtype of at least 8 bits for "
         "the output/reducer buffer.";
}

ReduceOp::ReduceOp(Array<Expr> args, OpAnnotations annotations) {
  ObjectPtr<ReduceOpNode> node = make_object<ReduceOpNode>();
  node->annotations = annotations;
  // Accept TensorRegion/TensorLoad/tl.region for src/dst
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessReadWrite);
  node->srcRegion_ = src_access.region;
  node->dstRegion_ = dst_access.region;
  node->SetAccessRegions({src_access, dst_access});
  node->src = node->srcRegion_->source.as_or_throw<tirx::TensorVar>();
  node->dst = node->dstRegion_->source.as_or_throw<tirx::TensorVar>();
  CheckReductionDType(node->dst.dtype(), "reduce");
  std::string reduce_type =
      std::string(args[2].as_or_throw<StringImm>()->value);
  node->dim = static_cast<int>(IntImmVal(args[3].as_or_throw<IntImm>()));
  node->type = ReduceType(reduce_type);
  node->clear = IntImmVal(args[4].as_or_throw<IntImm>()) != 0;
  // Optional "batch" annotation: number of output elements per batched
  // AllReduce call (default 1 = scalar).
  if (auto batch_opt = TryGetIntAnnotation(annotations, "batch")) {
    node->batch = static_cast<int>(*batch_opt);
    ICHECK_GE(node->batch, 1) << "ReduceOp: batch must be >= 1";
  }
  // Optional annotation: "nan_propagate" — for fp16/bf16 max/min/absmax,
  // when true, lower to CUDA __hmax_nan/__hmin_nan so NaNs propagate.
  if (auto nan_opt = TryGetBoolAnnotation(annotations, "nan_propagate")) {
    node->nan_propagate = *nan_opt;
  }
  const bool is_minmax =
      node->type->IsMax() || node->type->IsMin() || node->type->IsAbsMax();

  if (node->nan_propagate && is_minmax) {
    PrimType dst_dt = node->dst.dtype();
    bool is_f16_or_bf16 =
        dst_dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
        dst_dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
    CHECK(is_f16_or_bf16, ValueError)
        << "reduce_" << reduce_type
        << " with nan_propagate=True requires float16 or bfloat16 output, got "
        << dst_dt;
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

Stmt ReduceOpNode::Lower(const LowerArgs &lower_args,
                         AnalyzerContext *analyzer) const {
  return ResolveReduceImpl(lower_args.target)
      .lower(*this, lower_args, analyzer);
}

LayoutMap ReduceOpNode::InferLayout(const LayoutInferArgs &layout_args,
                                    InferLevel level) const {
  if (level >= InferLevel::kStrict)
    return {};

  if (IsFragmentBuffer(src) && IsFragmentBuffer(dst) &&
      layout_args.layout_map.count(src)) {
    auto src_layout = layout_args.layout_map[src].as<Fragment>().value();
    auto reducer_layout = ComputeReducerLayout(src_layout, this->dim);

    // Match the frontend's reduction shape contract before Reshape, which
    // only checks the total element count.
    Array<PrimExpr> dst_shape = dst.shape();
    Array<PrimExpr> expected_shape = reducer_layout->InputShape();
    if (dst_shape.size() == src_layout->InputShape().size()) {
      // Keeping the reduced axis requires its extent to be one.
      expected_shape = src_layout->InputShape();
      expected_shape.Set(dim, MakeOne(expected_shape[dim].ty()));
    }
    bool valid_shape = dst_shape.size() == expected_shape.size();
    for (size_t i = 0; valid_shape && i < expected_shape.size(); ++i) {
      valid_shape =
          layout_args.analyzer->CanProveEqual(dst_shape[i], expected_shape[i]);
    }
    ICHECK(valid_shape) << "ReduceOp: invalid destination shape " << dst_shape
                        << " for " << dst << ", expected " << expected_shape
                        << " when reducing axis " << dim << " of "
                        << src.shape();
    reducer_layout = reducer_layout->Reshape(dst_shape, layout_args.analyzer)
                         .as_or_throw<Fragment>();

    if (!layout_args.layout_map.count(dst)) {
      return {{dst, reducer_layout}};
    }

    auto orig_dst_layout =
        layout_args.layout_map.Get(dst).value().as<Fragment>().value();
    ICHECK(reducer_layout->InputDim() == orig_dst_layout->InputDim());

    // Keep placeholder bindings local to this containment check.
    AnalyzerContext analyzer;
    Array<PrimVar> idx_vars = MakeLayoutVars(reducer_layout->InputDim());
    Array<PrimExpr> indices;
    indices.reserve(idx_vars.size());
    for (size_t i = 0; i < idx_vars.size(); i++) {
      analyzer.Bind(idx_vars[i],
                    Range::FromMinExtent(MakeZero(idx_vars[i].ty()),
                                         reducer_layout->InputShape()[i]));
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
  }
  return {};
}

TIR_REGISTER_TL_TILE_OP(ReduceOp, reduce)

TVM_FFI_STATIC_INIT_BLOCK() {
  ReduceOpNode::RegisterReflection();
  ReduceTypeNode::RegisterReflection();
  RegisterMetadataDocTranslate<ReduceOpNode>();
  RegisterMetadataDocTranslate<ReduceTypeNode>();
}

} // namespace tl
} // namespace tvm
