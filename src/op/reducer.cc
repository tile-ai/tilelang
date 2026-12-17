/*!
 * \file tl/op/reducer.cc
 * \brief Reducer v2 first-class op definitions. These ops are pure IR
 *        carriers: ReducerPlanAndMaterialize consumes them after
 *        LayoutInference; Lower() must never be reached.
 */

#include "reducer.h"

#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/analysis.h>

#include "backend/common/op/reduce.h"
#include "builtin_registry.h"
#include "reduce.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

bool ValueIsReplicaSafe(const PrimExpr &value) {
  if (SideEffect(value) > CallEffectKind::kReadState) {
    return false;
  }
  bool safe = true;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      value, [&](const TensorLoadObj *load) -> ffi::Expected<ffi::WalkResult> {
        if (auto tv = load->source.as<tirx::TensorVar>()) {
          const tirx::TensorVar &buffer = tv.value();
          if (!IsFragmentBuffer(buffer) && !IsSharedBuffer(buffer) &&
              !IsGlobalBuffer(buffer)) {
            safe = false;
            return ffi::WalkResult::Interrupt();
          }
        }
        return ffi::WalkResult::Advance();
      });
  return safe;
}

static Fragment ProjectReducerDimNoCondense(const Fragment &src_layout,
                                            int dim) {
  PrimExpr src_rep_extent = src_layout->ReplicateExtent();
  PrimExpr indice_rep_extent = src_layout->InputShape()[dim];
  PrimExpr reducer_rep_extent = indice_rep_extent * src_rep_extent;
  auto reducer_shape = src_layout->InputShape();
  reducer_shape.erase(reducer_shape.begin() + dim);
  Array<PrimVar> vars =
      MakeLayoutVars(reducer_shape.empty() ? 1 : reducer_shape.size());
  PrimVar rep = MakeReplicateVar();
  Array<PrimExpr> fwd;
  for (size_t i = 0; i + 1 < src_layout->InputDim(); ++i) {
    fwd.push_back(vars[i]);
  }
  fwd.insert(fwd.begin() + dim, prim::FloorMod(rep, indice_rep_extent));
  auto thd =
      src_layout->ForwardThread(fwd, prim::FloorDiv(rep, indice_rep_extent));
  if (reducer_shape.empty()) {
    reducer_shape.push_back(IntImm::Int32(1));
  }
  return Fragment(reducer_shape, vars, {}, thd, reducer_rep_extent, rep);
}

ReducerSiteAnalysis
AnalyzeReducerUpdateSite(const ReducerUpdateSiteHint &site,
                         const ffi::Array<PrimExpr> &reducer_shape,
                         int64_t thread_extent, int64_t thread_min,
                         AnalyzerContext *analyzer) {
  ReducerSiteAnalysis analysis;
  auto reject = [&](const std::string &why) -> ReducerSiteAnalysis {
    analysis.reason = why;
    return analysis;
  };
  if (!site.loop_layout.defined()) {
    return reject("update loop layout unavailable");
  }
  size_t ndim = site.loop_vars.size();
  if (site.loop_layout->InputDim() != ndim) {
    return reject("loop layout rank does not match the parallel nest");
  }
  if (site.indices.size() != reducer_shape.size()) {
    return reject("update index rank does not match the reducer shape");
  }

  std::vector<bool> is_output_dim(ndim, false);
  std::vector<int> acc_dim_to_loop_dim(site.indices.size(), -1);
  for (size_t d = 0; d < site.indices.size(); ++d) {
    const PrimExpr &index = site.indices[d];
    if (const auto *var = index.as<VarObj>()) {
      int pos = -1;
      for (size_t i = 0; i < ndim; ++i) {
        if (site.loop_vars[i].get() == var) {
          pos = static_cast<int>(i);
          break;
        }
      }
      if (pos < 0 || is_output_dim[pos]) {
        return reject("update index is not a distinct parallel loop var");
      }
      auto loop_extent = AsConstInt(site.loop_layout->InputShape()[pos]);
      auto dim_extent = AsConstInt(reducer_shape[d]);
      if (!loop_extent.has_value() || !dim_extent.has_value() ||
          *loop_extent != *dim_extent) {
        return reject("loop extent does not match the reducer dim extent");
      }
      is_output_dim[pos] = true;
      acc_dim_to_loop_dim[d] = pos;
    } else if (prim::IsZero(index)) {
      auto dim_extent = AsConstInt(reducer_shape[d]);
      if (!dim_extent.has_value() || *dim_extent != 1) {
        return reject("constant update index on a non-unit reducer dim");
      }
    } else {
      return reject("unsupported update index expression");
    }
  }

  auto layout_threads = AsConstInt(site.loop_layout->ThreadExtent());
  if (!layout_threads.has_value() || *layout_threads != thread_extent) {
    return reject("loop layout does not cover the full participant extent");
  }
  if (auto tr = site.loop_layout->ThreadRange()) {
    auto range_min = AsConstInt(tr.value()->begin);
    if (!range_min.has_value() || *range_min != thread_min) {
      return reject("loop layout thread range mismatch");
    }
  } else if (thread_min != 0) {
    return reject("loop layout thread range mismatch");
  }

  if (!ValueIsReplicaSafe(site.value)) {
    return reject("contribution value is not replica-safe");
  }

  Fragment induced = site.loop_layout;
  PrimExpr combine_raw = IntImm::Int32(1);
  for (int dim = static_cast<int>(ndim) - 1; dim >= 0; --dim) {
    if (!is_output_dim[dim]) {
      combine_raw = combine_raw * induced->InputShape()[dim];
      induced = ProjectReducerDimNoCondense(induced, dim);
    }
  }
  {
    auto [condensed, combine_expr] =
        CondenseReplicateVarKeepingBoundary(induced, combine_raw);
    induced = condensed->BindThreadRange(site.loop_layout->ThreadRange());
    auto combine_opt = AsConstInt(combine_expr);
    if (!combine_opt.has_value()) {
      return reject("non-constant combine width");
    }
    analysis.combine_size = *combine_opt;
  }
  {
    std::vector<int> nest_rank(ndim, -1);
    int rank = 0;
    for (size_t p = 0; p < ndim; ++p) {
      if (is_output_dim[p]) {
        nest_rank[p] = rank++;
      }
    }
    bool synthetic_unit = (rank == 0);
    size_t expected_rank = synthetic_unit ? 1 : static_cast<size_t>(rank);
    if (expected_rank != induced->InputShape().size()) {
      return reject("induced layout rank mismatch");
    }
    Array<PrimVar> new_vars = MakeLayoutVars(reducer_shape.size());
    PrimVar new_rep = MakeReplicateVar();
    std::vector<PrimExpr> slot_placeholders(expected_rank, IntImm::Int32(0));
    bool identity = (expected_rank == reducer_shape.size());
    if (synthetic_unit) {
      slot_placeholders[0] = new_vars[0];
    }
    for (size_t d = 0; d < acc_dim_to_loop_dim.size(); ++d) {
      int p = acc_dim_to_loop_dim[d];
      if (p < 0) {
        continue;
      }
      slot_placeholders[nest_rank[p]] = new_vars[d];
      if (nest_rank[p] != static_cast<int>(d)) {
        identity = false;
      }
    }
    if (!identity) {
      Array<PrimExpr> slot_args(slot_placeholders.begin(),
                                slot_placeholders.end());
      Array<PrimExpr> fwd_index = induced->Forward(slot_args);
      PrimExpr fwd_thread = induced->ForwardThread(slot_args, new_rep);
      induced = Fragment(reducer_shape, new_vars, fwd_index, fwd_thread,
                         induced->ReplicateExtent(), new_rep)
                    ->BindThreadRange(site.loop_layout->ThreadRange());
    }
  }
  if (induced->InputShape().size() != reducer_shape.size()) {
    return reject("induced layout rank mismatch");
  }
  for (size_t d = 0; d < reducer_shape.size(); ++d) {
    if (!analyzer->CanProveEqual(induced->InputShape()[d], reducer_shape[d])) {
      return reject("induced layout shape mismatch");
    }
  }
  analysis.induced = induced;
  analysis.is_output_dim = is_output_dim;

  Map<PrimVar, Range> var_ranges;
  for (size_t i = 0; i < ndim; ++i) {
    PrimVar iv = site.loop_layout->InputVar(i);
    var_ranges.Set(iv, Range::FromMinExtent(MakeZero(iv.ty()),
                                            site.loop_layout->InputShape()[i]));
  }
  PrimVar rep_var = site.loop_layout->ReplicateVar();
  var_ranges.Set(rep_var,
                 Range::FromMinExtent(MakeZero(rep_var.ty()),
                                      site.loop_layout->ReplicateExtent()));
  sym::IterSumExpr iter_sum =
      sym::NormalizeToIterSum(site.loop_layout->GetForwardThread(), var_ranges,
                              analyzer->RawAnalyzer());
  analysis.iter_sum = iter_sum;
  std::vector<backend::reduce::ThreadReduceStep> steps;
  for (size_t i = 0; i < ndim; ++i) {
    if (is_output_dim[i]) {
      continue;
    }
    auto var_steps = backend::reduce::CollectThreadReduceSteps(
        iter_sum, site.loop_layout->InputVar(i));
    steps.insert(steps.end(), var_steps.begin(), var_steps.end());
  }
  auto is_power_of_two = [](int64_t x) { return x > 0 && (x & (x - 1)) == 0; };
  for (const auto &step : steps) {
    if (!is_power_of_two(step.extent)) {
      return reject("collective width is not a power of two");
    }
    if (!is_power_of_two(step.scale)) {
      return reject("collective thread stride is not a power of two");
    }
    int reducing_threads = step.ReducingThreads();
    if (reducing_threads > thread_extent) {
      return reject("collective width exceeds the participant extent");
    }
    analysis.steps.emplace_back(reducing_threads, step.scale);
  }

  analysis.narrow_eligible = true;
  return analysis;
}

ReducerV2OpType ParseReducerV2OpType(const ffi::String &op_str) {
  if (op_str == "sum")
    return ReducerV2OpType::kSum;
  if (op_str == "max")
    return ReducerV2OpType::kMax;
  if (op_str == "min")
    return ReducerV2OpType::kMin;
  if (op_str == "bitand")
    return ReducerV2OpType::kBitAnd;
  if (op_str == "bitor")
    return ReducerV2OpType::kBitOr;
  if (op_str == "bitxor")
    return ReducerV2OpType::kBitXor;
  LOG(FATAL) << "reducer v2: unsupported combine op `" << op_str
             << "`; expected one of sum/max/min/bitand/bitor/bitxor";
  return ReducerV2OpType::kSum;
}

PrimExpr ReducerV2Identity(ReducerV2OpType op, PrimType dtype) {
  bool is_int = IsIntType(dtype);
  bool is_uint = IsUIntType(dtype);
  int bits = dtype.bits();
  auto signed_min = [&]() -> int64_t {
    return bits >= 64 ? std::numeric_limits<int64_t>::min()
                      : -(static_cast<int64_t>(1) << (bits - 1));
  };
  auto signed_max = [&]() -> int64_t {
    return bits >= 64 ? std::numeric_limits<int64_t>::max()
                      : (static_cast<int64_t>(1) << (bits - 1)) - 1;
  };
  auto unsigned_max = [&]() -> uint64_t {
    return bits >= 64 ? std::numeric_limits<uint64_t>::max()
                      : (static_cast<uint64_t>(1) << bits) - 1;
  };
  auto check_bitwise_dtype = [&]() {
    ICHECK(is_int || is_uint)
        << "bitwise reducer combine ops require an integer dtype, got "
        << dtype;
  };
  switch (op) {
  case ReducerV2OpType::kSum:
    return MakeZero(dtype);
  case ReducerV2OpType::kMax:
    if (is_int)
      return prim::MakeConst(dtype, signed_min());
    if (is_uint)
      return prim::MakeConst(dtype, static_cast<uint64_t>(0));
    return prim::MakeConst(dtype, -static_cast<double>(INFINITY));
  case ReducerV2OpType::kMin:
    if (is_int)
      return prim::MakeConst(dtype, signed_max());
    if (is_uint)
      return prim::MakeConst(dtype, unsigned_max());
    return prim::MakeConst(dtype, static_cast<double>(INFINITY));
  case ReducerV2OpType::kBitAnd:
    check_bitwise_dtype();
    if (is_uint)
      return prim::MakeConst(dtype, unsigned_max());
    return prim::MakeConst(dtype, static_cast<int64_t>(-1));
  case ReducerV2OpType::kBitOr:
  case ReducerV2OpType::kBitXor:
    check_bitwise_dtype();
    return MakeZero(dtype);
  }
  LOG(FATAL) << "unreachable";
  return MakeZero(dtype);
}

PrimExpr ReducerV2Combine(ReducerV2OpType op, const PrimExpr &lhs,
                          const PrimExpr &rhs) {
  switch (op) {
  case ReducerV2OpType::kSum:
    return lhs + rhs;
  case ReducerV2OpType::kMax:
    return prim::Max(lhs, rhs);
  case ReducerV2OpType::kMin:
    return prim::Min(lhs, rhs);
  case ReducerV2OpType::kBitAnd:
    return tvm::bitwise_and(lhs, rhs);
  case ReducerV2OpType::kBitOr:
    return tvm::bitwise_or(lhs, rhs);
  case ReducerV2OpType::kBitXor:
    return tvm::bitwise_xor(lhs, rhs);
  }
  LOG(FATAL) << "unreachable";
  return lhs;
}

// ---------------------------------------------------------------------------
// ReducerInitOp
// ---------------------------------------------------------------------------

ReducerInitOp::ReducerInitOp(ffi::Array<Expr> args, OpAnnotations) {
  ICHECK(args.size() == 1 || args.size() == 2)
      << "reducer_init expects (region) or (region, init value)";
  auto node = tvm::ffi::make_object<ReducerInitOpNode>();
  auto access = NormalizeToAccessRegion(args[0], kAccessWrite);
  tirx::TensorVar reducer =
      access.region->source.as_or_throw<tirx::TensorVar>();
  access.region = FullTensorRegion(reducer);
  access.access_mask = kAccessWrite;
  node->reducer = reducer;
  CheckReductionDType(node->reducer.dtype(), "reducer_init");
  if (args.size() == 2) {
    PrimExpr seed_expr = args[1].as_or_throw<PrimExpr>();
    ICHECK(seed_expr.ty() == node->reducer.dtype())
        << "reducer_init init value dtype " << seed_expr.ty()
        << " does not match reducer dtype " << node->reducer.dtype();
    node->seed = seed_expr;
  }
  node->SetAccessRegions({access});
  data_ = std::move(node);
}

Stmt ReducerInitOpNode::Lower(const LowerArgs &, AnalyzerContext *) const {
  LOG(FATAL) << "reducer_init on `" << reducer
             << "` reached LowerTileOp; it must be materialized by "
                "ReducerPlanAndMaterialize first.";
  return SeqStmt({});
}

LayoutMap ReducerInitOpNode::InferLayout(const LayoutInferArgs &,
                                         InferLevel) const {
  return {};
}

TileOperator ReducerInitOpNode::Clone() const {
  auto node = tvm::ffi::make_object<ReducerInitOpNode>(*this);
  return TileOperator(node);
}

TIR_REGISTER_TL_TILE_OP(ReducerInitOp, reducer_init)

// ---------------------------------------------------------------------------
// tl.reducer_update: per-iteration builtin intrinsic
// ---------------------------------------------------------------------------

ReducerUpdateArgs ParseReducerUpdate(const CallObj *call) {
  ICHECK(call->op.same_as(reducer_update()));
  ICHECK_EQ(call->args.size(), 2)
      << "reducer_update expects (acc[indices], contribution value)";
  const auto *load = call->args[0].as<TensorLoadObj>();
  ICHECK(load) << "reducer_update target must be written as `acc[indices]` "
                  "in the first argument position, got "
               << call->args[0];
  ReducerUpdateArgs result;
  result.reducer = load->source.as_or_throw<tirx::TensorVar>();
  result.indices = load->indices;
  result.value = call->args[1].as_or_throw<PrimExpr>();
  ICHECK(result.value.ty() == result.reducer.dtype())
      << "reducer_update contribution dtype " << result.value.ty()
      << " does not match reducer dtype " << result.reducer.dtype();
  return result;
}

TIR_DEFINE_TL_BUILTIN(reducer_update, CallEffectKind::kOpaque)

// ---------------------------------------------------------------------------
// FinalizeReducerV2Op
// ---------------------------------------------------------------------------

FinalizeReducerV2Op::FinalizeReducerV2Op(ffi::Array<Expr> args, OpAnnotations) {
  ICHECK_EQ(args.size(), 2)
      << "finalize_reducer (v2) expects (reducer region, dst region)";
  auto node = tvm::ffi::make_object<FinalizeReducerV2OpNode>();
  auto reducer_access = NormalizeToAccessRegion(args[0], kAccessReadWrite);
  tirx::TensorVar reducer =
      reducer_access.region->source.as_or_throw<tirx::TensorVar>();
  reducer_access.region = FullTensorRegion(reducer);
  reducer_access.access_mask = kAccessReadWrite;
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessWrite);
  tirx::TensorVar dst =
      dst_access.region->source.as_or_throw<tirx::TensorVar>();
  dst_access.region = FullTensorRegion(dst);
  dst_access.access_mask = kAccessWrite;
  node->reducer = reducer;
  node->dst = dst;
  ICHECK(node->reducer.dtype() == node->dst.dtype())
      << "finalize_reducer: reducer dtype " << node->reducer.dtype()
      << " does not match destination dtype " << node->dst.dtype();
  ICHECK_EQ(node->reducer.shape().size(), node->dst.shape().size())
      << "finalize_reducer: reducer and destination must have the same "
         "logical shape";
  node->SetAccessRegions({reducer_access, dst_access});
  data_ = std::move(node);
}

Stmt FinalizeReducerV2OpNode::Lower(const LowerArgs &,
                                    AnalyzerContext *) const {
  LOG(FATAL) << "finalize_reducer (v2) on `" << reducer
             << "` reached LowerTileOp; it must be materialized by "
                "ReducerPlanAndMaterialize first.";
  return SeqStmt({});
}

LayoutMap FinalizeReducerV2OpNode::InferLayout(const LayoutInferArgs &args,
                                               InferLevel level) const {
  if (level != InferLevel::kFree) {
    return {};
  }
  if (args.layout_map.count(dst)) {
    return {};
  }
  if (!CanSteerDst(reducer, dst, args.thread_bounds, args.analyzer)) {
    return {};
  }
  auto partial_entry = args.layout_map.Get(reducer);
  if (!partial_entry.has_value()) {
    return {};
  }
  auto partial = partial_entry.value().as<PartialFragment>();
  ICHECK(partial.has_value())
      << "reducer " << reducer << " carries a non-partial layout: "
      << partial_entry.value()->DebugOutput();
  Fragment dst_layout = partial.value().AsPostCollective();
  if (!dst_layout->ThreadRange().has_value()) {
    dst_layout = dst_layout->BindThreadRange(args.thread_bounds);
  }
  LayoutMap result;
  result.Set(dst, dst_layout);
  return result;
}

Fragment
FinalizeReducerV2OpNode::FallbackDstLayout(const tirx::TensorVar &dst,
                                           const Range &thread_bounds) {
  return Fragment::FullyReplicated(dst.shape(), thread_bounds->extent)
      ->BindThreadRange(thread_bounds);
}

bool FinalizeReducerV2OpNode::CanSteerDst(const tirx::TensorVar &reducer,
                                          const tirx::TensorVar &dst,
                                          const Range &thread_bounds,
                                          AnalyzerContext *analyzer) {
  if (!IsFragmentBuffer(dst)) {
    return false;
  }
  Array<PrimExpr> red_shape = reducer.shape();
  Array<PrimExpr> dst_shape = dst.shape();
  if (red_shape.size() != dst_shape.size()) {
    return false;
  }
  for (size_t d = 0; d < red_shape.size(); ++d) {
    if (!analyzer->CanProveEqual(red_shape[d], dst_shape[d])) {
      return false;
    }
  }
  auto extent_opt = AsConstInt(thread_bounds->extent);
  auto min_opt = AsConstInt(thread_bounds->begin);
  return extent_opt.has_value() && min_opt.has_value() && *extent_opt > 1;
}

TileOperator FinalizeReducerV2OpNode::Clone() const {
  auto node = tvm::ffi::make_object<FinalizeReducerV2OpNode>(*this);
  return TileOperator(node);
}

TIR_REGISTER_TL_TILE_OP(FinalizeReducerV2Op, finalize_reducer_v2)

// ---------------------------------------------------------------------------
// FinalizeReducerOp: the materialized collective
// ---------------------------------------------------------------------------

namespace {

std::vector<FinalizeReducerImpl> &FinalizeReducerImplRegistry() {
  static std::vector<FinalizeReducerImpl> registry;
  return registry;
}

const FinalizeReducerImpl &ResolveFinalizeReducerImpl(Target target) {
  const auto &registry = FinalizeReducerImplRegistry();
  const FinalizeReducerImpl *matched_impl = nullptr;
  for (const FinalizeReducerImpl &impl : registry) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.finalize_reducer found multiple target-specific "
             "implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
  ICHECK(matched_impl != nullptr)
      << "tl.finalize_reducer requires a target-specific implementation, but "
         "no finalize_reducer implementation is registered for "
      << target->str();
  return *matched_impl;
}

} // namespace

void RegisterFinalizeReducerImpl(FinalizeReducerImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.lower != nullptr);
  FinalizeReducerImplRegistry().push_back(impl);
}

FinalizeReducerOp::FinalizeReducerOp(ffi::Array<Expr> args,
                                     OpAnnotations annotations) {
  auto node = tvm::ffi::make_object<FinalizeReducerOpNode>();
  auto reducer_access = NormalizeToAccessRegion(args[0], kAccessReadWrite);
  tirx::TensorVar reducer =
      reducer_access.region->source.as_or_throw<tirx::TensorVar>();
  reducer_access.region = FullTensorRegion(reducer);
  reducer_access.access_mask = kAccessReadWrite;
  node->reducer = reducer;
  node->SetAccessRegions({reducer_access});
  CheckReductionDType(node->reducer.dtype(), "finalize_reducer");
  node->op = static_cast<ReducerV2OpType>(
      *AsConstInt(args[1].as_or_throw<PrimExpr>()));
  const bool has_seed =
      TryGetBoolAnnotation(annotations, "has_seed").value_or(false);
  size_t plan_end = args.size();
  if (has_seed) {
    ICHECK_GE(args.size(), 3U)
        << "finalize_reducer with has_seed=1 is missing trailing seed arg";
    plan_end -= 1;
    node->seed = args[plan_end].as_or_throw<PrimExpr>();
  }
  ICHECK(plan_end % 2 == 0) << "finalize_reducer: plan steps must come in "
                               "(reducing_threads, scale) pairs";
  for (size_t i = 2; i + 1 < plan_end; i += 2) {
    int64_t reducing_threads = *AsConstInt(args[i].as_or_throw<PrimExpr>());
    int64_t scale = *AsConstInt(args[i + 1].as_or_throw<PrimExpr>());
    ICHECK_GT(reducing_threads, 0)
        << "finalize_reducer: explicit reducing_threads must be positive";
    ICHECK_GT(scale, 0) << "finalize_reducer: explicit scale must be positive";
    node->plan_steps.push_back(reducing_threads);
    node->plan_steps.push_back(scale);
  }
  if (auto batch_opt = TryGetIntAnnotation(annotations, "batch")) {
    node->batch = static_cast<int>(*batch_opt);
    ICHECK_GE(node->batch, 1)
        << "finalize_reducer: batch must be >= 1, got " << node->batch;
  }
  if (annotations.count("plan")) {
    node->explicit_plan = true;
  }
  data_ = std::move(node);
}

Stmt FinalizeReducerOpNode::Lower(const LowerArgs &lower_args,
                                  AnalyzerContext *analyzer) const {
  return ResolveFinalizeReducerImpl(lower_args.target)
      .lower(*this, lower_args, analyzer);
}

LayoutMap FinalizeReducerOpNode::InferLayout(const LayoutInferArgs &layout_args,
                                             InferLevel level) const {
  LayoutMap layout_map;
  layout_map.Set(reducer, layout_args.layout_map.Get(reducer).value());
  return layout_map;
}

TileOperator FinalizeReducerOpNode::Clone() const {
  auto node = tvm::ffi::make_object<FinalizeReducerOpNode>(*this);
  return TileOperator(node);
}

TIR_REGISTER_TL_TILE_OP(FinalizeReducerOp, finalize_reducer)

TVM_FFI_STATIC_INIT_BLOCK() {
  ReducerInitOpNode::RegisterReflection();
  FinalizeReducerV2OpNode::RegisterReflection();
  FinalizeReducerOpNode::RegisterReflection();
  RegisterMetadataDocTranslate<ReducerInitOpNode>();
  RegisterMetadataDocTranslate<FinalizeReducerV2OpNode>();
  RegisterMetadataDocTranslate<FinalizeReducerOpNode>();
}

} // namespace tl
} // namespace tvm
