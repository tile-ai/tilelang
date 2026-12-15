/*!
 * \file tl/backend/common/op/reduce.h
 * \brief Shared tl.reduce AllReduce lowering for GPU backends.
 */

#ifndef TVM_TL_BACKEND_COMMON_OP_REDUCE_H_
#define TVM_TL_BACKEND_COMMON_OP_REDUCE_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>

#include "backend/common/target_utils.h"
#include "layout/layout.h"
#include "layout/utils.h"
#include "op/builtin.h"
#include "op/reduce.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

// Forward declarations for transform/ helpers (declared without default
// arguments to remain compatible with their definitions in
// src/transform/loop_partition.h).
For PartitionLoop(For op, PrimExpr thread_index, AnalyzerContext *analyzer,
                  const Fragment &loop_layout, bool require_padding_guard);
For PragmaUnrollLoop(For stmt);

namespace backend {

using namespace tirx;
using namespace ffi;

namespace reduce {

/*!
 * \brief Resolve the participating thread range of a scalar AllReduce.
 */
inline Range ResolveAllReduceThreadRange(const Fragment &red_layout,
                                         const Range &thread_bounds,
                                         const Target &target) {
  auto block_min = AsConstInt(thread_bounds->begin);
  auto block_extent = AsConstInt(thread_bounds->extent);
  auto replicate = AsConstInt(red_layout->ReplicateExtent());
  if (!block_min.has_value() || !block_extent.has_value() ||
      !replicate.has_value()) {
    LOG(FATAL) << "tl.reduce: cannot resolve the scalar AllReduce barrier: "
                  "the CTA thread bounds or reduce layout replicate extent "
                  "are not compile-time constants.";
  }
  ICHECK_GT(*block_extent, 0)
      << "tl.reduce: CTA thread extent must be positive";
  ICHECK_GT(*replicate, 0)
      << "tl.reduce: reduce layout replicate extent must be positive";

  AnalyzerContext analyzer;
  for (size_t i = 0; i < red_layout->InputDim(); ++i) {
    PrimVar placeholder = red_layout->InputVar(i);
    analyzer.Bind(placeholder,
                  Range::FromMinExtent(MakeZero(placeholder.ty()),
                                       red_layout->InputShape()[i]));
  }
  PrimVar replicate_var = red_layout->ReplicateVar();
  analyzer.Bind(replicate_var,
                Range::FromMinExtent(MakeZero(replicate_var.ty()),
                                     red_layout->ReplicateExtent()));

  PrimExpr thread_expr = red_layout->GetForwardThread();
  if (auto tr = red_layout->ThreadRange()) {
    thread_expr = analyzer.Simplify(thread_expr + tr.value()->begin);
  }
  const sym::ConstIntBound bound = analyzer.ConstIntBound(thread_expr);
  if (bound->min_value == sym::ConstIntBoundObj::kNegInf ||
      bound->max_value == sym::ConstIntBoundObj::kPosInf) {
    LOG(FATAL) << "tl.reduce: cannot determine the scalar AllReduce "
                  "participating thread range.";
  }

  const int64_t base = bound->min_value;
  const int64_t end = bound->max_value;
  const int64_t count = end - base + 1;
  ICHECK_GE(base, *block_min)
      << "tl.reduce: scalar AllReduce participating thread range starts "
         "before the CTA thread bounds";
  ICHECK_LT(end, *block_min + *block_extent)
      << "tl.reduce: scalar AllReduce participating thread range ends after "
         "the CTA thread bounds";

  int64_t warp_size = 32;
  if (auto warp_size_attr = target->GetAttr<int64_t>("thread_warp_size")) {
    warp_size = warp_size_attr.value();
  }
  ICHECK_EQ(base % warp_size, 0)
      << "tl.reduce: partial scalar AllReduce requires a warp-aligned "
         "participating thread range, got base "
      << base;
  ICHECK_EQ(count % warp_size, 0)
      << "tl.reduce: partial scalar AllReduce requires a warp-aligned thread "
         "range, got "
      << count << " threads";

  return Range::FromMinExtent(MakeConst(thread_expr.ty(), base),
                              MakeConst(thread_bounds->extent.ty(), count));
}

inline int64_t SignedMin(int bits) {
  if (bits >= 64) {
    return std::numeric_limits<int64_t>::min();
  }
  return -(static_cast<int64_t>(1) << (bits - 1));
}

inline int64_t SignedMax(int bits) {
  if (bits >= 64) {
    return std::numeric_limits<int64_t>::max();
  }
  return (static_cast<int64_t>(1) << (bits - 1)) - 1;
}

inline uint64_t UnsignedMax(int bits) {
  if (bits >= 64) {
    return std::numeric_limits<uint64_t>::max();
  }
  return (static_cast<uint64_t>(1) << bits) - 1;
}

inline int GetPreferredVectorizedSize(PrimType dt,
                                      bool supports_fp32x2 = false) {
  if (dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16) ||
      dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
      (supports_fp32x2 && dt.MatchesElementType(DLDataTypeCode::kDLFloat, 32)))
    return 2;
  return 1;
}

inline void CheckAllReduceWidth(int reducing_threads, int scale,
                                const char *op_name) {
  ICHECK_GT(reducing_threads, 0)
      << op_name << ": AllReduce threads must be positive, got "
      << reducing_threads;
  ICHECK_GT(scale, 0) << op_name << ": AllReduce scale must be positive, got "
                      << scale;
  ICHECK_EQ(reducing_threads % scale, 0)
      << op_name << ": AllReduce threads (" << reducing_threads
      << ") must be divisible by scale (" << scale << ")";
  int logical_width = reducing_threads / scale;
  int shift = 0;
  ICHECK(prim::IsPowerOfTwoInt(IntImm::Int32(logical_width), &shift))
      << op_name << ": XOR-butterfly AllReduce requires logical_width "
      << "(threads / scale) to be a positive power of two, got "
      << logical_width << " (threads=" << reducing_threads
      << ", scale=" << scale << ")";
  ICHECK(prim::IsPowerOfTwoInt(IntImm::Int32(scale), &shift))
      << op_name << ": XOR-butterfly AllReduce requires scale (the thread "
      << "stride between consecutive reduce participants) to be a power of "
      << "two, got " << scale << " (threads=" << reducing_threads
      << "). Pad the non-reduced fragment extent to a power of two.";
}

inline PrimExpr MakeInitValue(const ReduceOpNode &op, int vsize = 1) {
  PrimType dst_dtype = op.dst.dtype();
  bool is_int = IsIntType(dst_dtype);
  bool is_uint = IsUIntType(dst_dtype);
  int bits = dst_dtype.bits();

  PrimExpr scalar = MakeZero(dst_dtype);
  if (op.type->IsSum() || op.type->IsAbsSum()) {
    scalar = MakeZero(dst_dtype);
  } else if (op.type->IsMax()) {
    if (is_int) {
      scalar = prim::MakeConst(dst_dtype, SignedMin(bits));
    } else if (is_uint) {
      scalar = prim::MakeConst(dst_dtype, static_cast<uint64_t>(0));
    } else {
      scalar = prim::MakeConst(dst_dtype, -static_cast<double>(INFINITY));
    }
  } else if (op.type->IsMin()) {
    if (is_int) {
      scalar = prim::MakeConst(dst_dtype, SignedMax(bits));
    } else if (is_uint) {
      scalar = prim::MakeConst(dst_dtype, UnsignedMax(bits));
    } else {
      scalar = prim::MakeConst(dst_dtype, static_cast<double>(INFINITY));
    }
  } else if (op.type->IsAbsMax()) {
    scalar = MakeZero(dst_dtype);
  } else if (op.type->IsBitAnd()) {
    if (is_int) {
      scalar = prim::MakeConst(dst_dtype, static_cast<int64_t>(-1));
    } else if (is_uint) {
      scalar = prim::MakeConst(dst_dtype, UnsignedMax(bits));
    } else {
      scalar = prim::MakeConst(dst_dtype, -static_cast<double>(INFINITY));
    }
  } else if (op.type->IsBitOr() || op.type->IsBitXor()) {
    scalar = MakeZero(dst_dtype);
  } else {
    LOG(FATAL) << "Unsupported reduce type: " << op.type->type;
  }

  if (vsize <= 1)
    return scalar;
  return prim::Broadcast(scalar, IntImm::Int32(vsize));
}

inline PrimExpr MakeReduce(const ReduceOpNode &op, int vsize,
                           const PrimExpr &acc, const PrimExpr &b) {
  if (vsize != 1 && vsize != 2) {
    LOG(FATAL) << "Unsupported reduce vector size: " << vsize;
    return acc;
  }

  PrimExpr rhs = b;
  if (acc.ty() != rhs.ty()) {
    rhs = prim::cast(rhs, acc.ty());
  }

  PrimType acc_ty = acc.ty();
  const bool use_nan_op =
      op.nan_propagate &&
      (acc_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
       acc_ty.MatchesElementType(DLDataTypeCode::kDLBfloat, 16));

  if (vsize == 1) {
    if (op.type->IsSum()) {
      return acc + rhs;
    } else if (op.type->IsAbsSum()) {
      PrimExpr abs_rhs = IsUIntType(rhs.ty()) ? rhs : prim::Max(rhs, -rhs);
      return acc + abs_rhs;
    } else if (op.type->IsMax()) {
      return use_nan_op ? Call(acc_ty, tl::max_nan(), {acc, rhs})
                              .as_or_throw<PrimExpr>()
                        : PrimExpr(prim::Max(acc, rhs));
    } else if (op.type->IsMin()) {
      return use_nan_op ? Call(acc_ty, tl::min_nan(), {acc, rhs})
                              .as_or_throw<PrimExpr>()
                        : PrimExpr(prim::Min(acc, rhs));
    } else if (op.type->IsAbsMax()) {
      PrimExpr abs_rhs = IsUIntType(rhs.ty()) ? rhs : prim::Max(rhs, -rhs);
      return use_nan_op ? Call(acc_ty, tl::max_nan(), {acc, abs_rhs})
                              .as_or_throw<PrimExpr>()
                        : PrimExpr(prim::Max(acc, abs_rhs));
    } else if (op.type->IsBitAnd()) {
      return tvm::bitwise_and(acc, rhs);
    } else if (op.type->IsBitOr()) {
      return tvm::bitwise_or(acc, rhs);
    } else if (op.type->IsBitXor()) {
      return tvm::bitwise_xor(acc, rhs);
    }
    LOG(FATAL) << "Unsupported reduce type: " << op.type->type;
    return acc;
  }

  if (op.type->IsSum()) {
    return Call(acc_ty, tl::add2(), {acc, rhs}).as_or_throw<PrimExpr>();
  } else if (op.type->IsAbsSum()) {
    PrimExpr abs_rhs = Call(acc_ty, tl::abs2(), {rhs}).as_or_throw<PrimExpr>();
    return Call(acc_ty, tl::add2(), {acc, abs_rhs}).as_or_throw<PrimExpr>();
  } else if (op.type->IsMax()) {
    return Call(acc_ty, use_nan_op ? tl::max2_nan() : tl::max2(), {acc, rhs})
        .as_or_throw<PrimExpr>();
  } else if (op.type->IsMin()) {
    return Call(acc_ty, use_nan_op ? tl::min2_nan() : tl::min2(), {acc, rhs})
        .as_or_throw<PrimExpr>();
  } else if (op.type->IsAbsMax()) {
    PrimExpr abs_rhs = Call(acc_ty, tl::abs2(), {rhs}).as_or_throw<PrimExpr>();
    return Call(acc_ty, use_nan_op ? tl::max2_nan() : tl::max2(),
                {acc, abs_rhs})
        .as_or_throw<PrimExpr>();
  }
  LOG(FATAL) << "Unsupported packed reduce type: " << op.type->type;
  return acc;
}

inline std::optional<std::string> MakeCodegenReducer(const ReduceOpNode &op,
                                                     int vsize = 1) {
  PrimType dst_dt = op.dst.dtype();
  const bool use_nan_op =
      op.nan_propagate &&
      (dst_dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
       dst_dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16));

  auto base = [&]() -> std::string {
    if (op.type->IsSum() || op.type->IsAbsSum())
      return "tl::SumOp";
    if (op.type->IsMax())
      return use_nan_op ? "tl::MaxOpNan" : "tl::MaxOp";
    if (op.type->IsMin())
      return use_nan_op ? "tl::MinOpNan" : "tl::MinOp";
    if (op.type->IsAbsMax())
      return use_nan_op ? "tl::MaxOpNan" : "tl::MaxOp";
    if (op.type->IsBitAnd())
      return "tl::BitAndOp";
    if (op.type->IsBitOr())
      return "tl::BitOrOp";
    if (op.type->IsBitXor())
      return "tl::BitXorOp";
    LOG(FATAL) << "Unsupported reduce type: " << op.type->type;
    return "";
  }();

  if (vsize <= 1)
    return base;

  if (!(op.type->IsSum() || op.type->IsAbsSum() || op.type->IsMax() ||
        op.type->IsMin() || op.type->IsAbsMax())) {
    return std::nullopt;
  }

  if (vsize == 2) {
    if (dst_dt.MatchesElementType(DLDataTypeCode::kDLFloat, 32))
      return base + "_f32x2";
    if (dst_dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16))
      return base + "_bf16x2";
    if (dst_dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16))
      return base + "_fp16x2";
  }
  return std::nullopt;
}

inline bool CanUsePackedRamp(const PrimExpr &index, const PrimVar &var,
                             int vsize, AnalyzerContext *analyzer) {
  ICHECK_GT(vsize, 1);

  PrimExpr vector_size = MakeConst(var.ty(), vsize);
  PrimExpr packed_var = var * vector_size;
  Map<Var, PrimExpr> sub0;
  sub0.Set(var, packed_var);
  PrimExpr ramp_base = analyzer->Simplify(SubstituteMap(index, sub0));

  PrimExpr index_mod = prim::FloorMod(ramp_base, MakeConst(index.ty(), vsize));
  if (!analyzer->CanProveEqual(index_mod, MakeZero(index.ty()))) {
    return false;
  }

  for (int lane = 1; lane < vsize; ++lane) {
    PrimExpr lane_value = MakeConst(var.ty(), lane);
    Map<Var, PrimExpr> sub_lane;
    sub_lane.Set(var, packed_var + lane_value);
    PrimExpr lane_index = analyzer->Simplify(SubstituteMap(index, sub_lane));
    PrimExpr expected =
        analyzer->Simplify(ramp_base + MakeConst(index.ty(), lane));
    if (!analyzer->CanProveEqual(lane_index, expected)) {
      return false;
    }
  }

  return true;
}

struct ThreadReduceStep {
  int extent;
  int scale;
  // Position of this split inside the reduce var: the split covers
  // floormod(floordiv(rv, lower_factor), extent).
  int64_t lower_factor;

  int ReducingThreads() const {
    ICHECK_LE(extent, std::numeric_limits<int>::max() / scale)
        << "Reduce thread count overflow: extent=" << extent
        << ", scale=" << scale;
    return extent * scale;
  }
};

struct ReduceOwnershipPlan {
  Array<PrimExpr> local_src_indices;
  LoopVarRanges local_reduce_vars;
  std::vector<ThreadReduceStep> thread_steps;
};

inline std::vector<ThreadReduceStep>
CollectThreadReduceSteps(const sym::IterSumExpr &thread_iter_sum,
                         const PrimVar &reduce_var) {
  std::vector<ThreadReduceStep> steps;
  for (const auto &iter_split : thread_iter_sum->args) {
    auto mark = iter_split->source->source.as<PrimVar>();
    if (!mark.has_value() || !mark.value().same_as(reduce_var)) {
      continue;
    }

    auto scale = AsConstInt(iter_split->scale);
    auto extent = AsConstInt(iter_split->extent);
    auto lower_factor = AsConstInt(iter_split->lower_factor);
    ICHECK(scale.has_value() && extent.has_value() && lower_factor.has_value());
    if (*extent == 1) {
      continue;
    }
    ICHECK_LE(*scale, std::numeric_limits<int>::max());
    ICHECK_LE(*extent, std::numeric_limits<int>::max());
    steps.push_back(ThreadReduceStep{static_cast<int>(*extent),
                                     static_cast<int>(*scale), *lower_factor});
  }
  return steps;
}

inline int64_t
ThreadOwnedReduceFactor(const std::vector<ThreadReduceStep> &steps) {
  int64_t factor = 1;
  for (const auto &step : steps) {
    ICHECK_LE(factor, std::numeric_limits<int64_t>::max() / step.extent)
        << "Reduce thread-owned factor overflow: factor=" << factor
        << ", extent=" << step.extent;
    factor *= step.extent;
  }
  return factor;
}

inline std::vector<int64_t>
CandidateThreadOwnedFactors(int64_t thread_owned_factor,
                            const PrimExpr &local_extent,
                            AnalyzerContext *analyzer) {
  std::vector<int64_t> factors;
  for (int64_t factor = 2; factor <= thread_owned_factor / factor; ++factor) {
    if (thread_owned_factor % factor != 0) {
      continue;
    }
    factors.push_back(factor);
    if (factor != thread_owned_factor / factor) {
      factors.push_back(thread_owned_factor / factor);
    }
  }
  if (thread_owned_factor > 1) {
    factors.push_back(thread_owned_factor);
  }

  std::sort(factors.begin(), factors.end(),
            [](int64_t lhs, int64_t rhs) { return lhs > rhs; });
  factors.erase(std::unique(factors.begin(), factors.end()), factors.end());

  std::vector<int64_t> divisible_factors;
  for (int64_t factor : factors) {
    if (analyzer->CanProveEqual(
            prim::FloorMod(local_extent, MakeConst(local_extent.ty(), factor)),
            MakeZero(local_extent.ty()))) {
      divisible_factors.push_back(factor);
    }
  }
  return divisible_factors;
}

inline std::optional<std::pair<PrimExpr, LoopVarRange>>
TryRemoveThreadOwnedFactor(const PrimExpr &expr, const LoopVarRange &iter_var,
                           int64_t factor, AnalyzerContext *analyzer) {
  PrimVar old_var = iter_var.first;
  PrimExpr factor_expr = MakeConst(old_var.ty(), factor);
  PrimExpr old_extent = analyzer->Simplify(iter_var.second->extent);
  if (!analyzer->CanProveEqual(prim::FloorMod(old_extent, factor_expr),
                               MakeZero(old_extent.ty()))) {
    return std::nullopt;
  }

  analyzer->Bind(old_var,
                 Range::FromMinExtent(MakeZero(old_var.ty()), old_extent),
                 /*allow_override=*/true);
  PrimExpr masked = prim::FloorDiv(old_var, factor_expr) * factor_expr;
  PrimExpr simplified_expr = analyzer->Simplify(expr);
  Map<Var, PrimExpr> sub_mask;
  sub_mask.Set(old_var, masked);
  PrimExpr masked_expr =
      analyzer->Simplify(SubstituteMap(simplified_expr, sub_mask));
  if (!analyzer->CanProveEqual(masked_expr, simplified_expr)) {
    return std::nullopt;
  }

  PrimExpr new_extent =
      analyzer->Simplify(prim::FloorDiv(old_extent, factor_expr));
  PrimVar new_var(old_var->name, old_var.ty());
  Map<Var, PrimExpr> sub_new;
  sub_new.Set(old_var, new_var * factor_expr);
  PrimExpr new_expr =
      analyzer->Simplify(SubstituteMap(simplified_expr, sub_new));
  Range new_dom = Range::FromMinExtent(MakeZero(new_var.ty()), new_extent);
  analyzer->Bind(new_var, new_dom, /*allow_override=*/true);
  return std::make_pair(new_expr, LoopVarRange{new_var, new_dom});
}

inline void CheckThreadOwnedStepsProjectable(
    const PrimExpr &index_expr, const PrimVar &reduce_var,
    const std::vector<ThreadReduceStep> &steps, AnalyzerContext *analyzer) {
  if (steps.empty()) {
    return;
  }

  PrimExpr projected_reduce_var = reduce_var;
  for (const auto &step : steps) {
    PrimExpr lower = MakeConst(reduce_var.ty(), step.lower_factor);
    PrimExpr extent = MakeConst(reduce_var.ty(), step.extent);
    projected_reduce_var =
        projected_reduce_var -
        prim::FloorMod(prim::FloorDiv(reduce_var, lower), extent) * lower;
  }

  PrimExpr simplified_index = analyzer->Simplify(index_expr);
  Map<Var, PrimExpr> sub_proj;
  sub_proj.Set(reduce_var, analyzer->Simplify(projected_reduce_var));
  PrimExpr projected_index =
      analyzer->Simplify(SubstituteMap(simplified_index, sub_proj));

  ICHECK(analyzer->CanProveEqual(projected_index, simplified_index))
      << "ReduceOp cannot lower a layout where a source index depends on a "
         "thread-owned reduce segment: src_index="
      << simplified_index << ", projected_src_index=" << projected_index
      << ", reduce_var=" << reduce_var
      << ", projected_reduce_var=" << projected_reduce_var;
}

inline std::pair<PrimExpr, LoopVarRange>
BuildLocalReduceIterator(const PrimExpr &index_expr,
                         const LoopVarRanges &input_iters,
                         const PrimVar &reduce_var,
                         const std::vector<ThreadReduceStep> &thread_steps,
                         AnalyzerContext *analyzer) {
  auto [expr, comp_var, comp_dom] =
      CompressIterator(index_expr, ToVMap(input_iters), reduce_var, analyzer);
  AnalyzerContext proof_analyzer;
  for (const auto &[var, dom] : input_iters) {
    proof_analyzer.Bind(var, dom, /*allow_override=*/true);
  }
  CheckThreadOwnedStepsProjectable(index_expr, reduce_var, thread_steps,
                                   &proof_analyzer);

  int64_t remaining_thread_owned_factor = ThreadOwnedReduceFactor(thread_steps);
  PrimExpr cur_expr = expr;
  LoopVarRange cur_iter_var{comp_var, comp_dom};
  while (remaining_thread_owned_factor > 1) {
    PrimExpr cur_extent = proof_analyzer.Simplify(cur_iter_var.second->extent);
    auto candidates = CandidateThreadOwnedFactors(remaining_thread_owned_factor,
                                                  cur_extent, &proof_analyzer);
    bool removed = false;
    for (int64_t factor : candidates) {
      auto updated = TryRemoveThreadOwnedFactor(cur_expr, cur_iter_var, factor,
                                                &proof_analyzer);
      if (updated.has_value()) {
        std::tie(cur_expr, cur_iter_var) = updated.value();
        remaining_thread_owned_factor /= factor;
        removed = true;
        break;
      }
    }
    if (!removed) {
      break;
    }
  }
  return {analyzer->Simplify(cur_expr), cur_iter_var};
}

inline ReduceOwnershipPlan
MakeReduceOwnershipPlan(const Array<PrimExpr> &src_indices,
                        const PrimExpr &src_thread,
                        const LoopVarRanges &src_vars,
                        const PrimVar &reduce_var, AnalyzerContext *analyzer) {
  auto thread_iter_sum = sym::NormalizeToIterSum(src_thread, ToVMap(src_vars),
                                                 analyzer->RawAnalyzer());
  auto thread_steps = CollectThreadReduceSteps(thread_iter_sum, reduce_var);

  Array<PrimExpr> local_src_indices;
  LoopVarRanges local_reduce_vars;
  for (const auto &src_index : src_indices) {
    auto [expr, var_range] = BuildLocalReduceIterator(
        src_index, src_vars, reduce_var, thread_steps, analyzer);
    local_src_indices.push_back(expr);
    local_reduce_vars.push_back(var_range);
  }

  return ReduceOwnershipPlan{local_src_indices, local_reduce_vars,
                             thread_steps};
}

inline PrimExpr MakeUpdate(const ReduceOpNode &op, PrimExpr dst_val,
                           PrimExpr src_val) {
  PrimType dst_dt = dst_val.ty();
  const bool use_nan_op =
      op.nan_propagate &&
      (dst_dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
       dst_dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16));
  if (op.type->IsSum() || op.type->IsAbsSum()) {
    return dst_val + src_val;
  } else if (op.type->IsBitAnd()) {
    return op.clear ? src_val : tvm::bitwise_and(dst_val, src_val);
  } else if (op.type->IsBitOr()) {
    return tvm::bitwise_or(dst_val, src_val);
  } else if (op.type->IsBitXor()) {
    return tvm::bitwise_xor(dst_val, src_val);
  } else if (op.type->IsMax() || op.type->IsAbsMax()) {
    return use_nan_op ? Call(dst_dt, tl::max_nan(), {dst_val, src_val})
                            .as_or_throw<PrimExpr>()
                      : PrimExpr(prim::Max(dst_val, src_val));
  } else if (op.type->IsMin()) {
    return use_nan_op ? Call(dst_dt, tl::min_nan(), {dst_val, src_val})
                            .as_or_throw<PrimExpr>()
                      : PrimExpr(prim::Min(dst_val, src_val));
  }
  LOG(FATAL) << "Unsupported reduce type: " << op.type->type;
  return dst_val;
}

} // namespace reduce

template <typename Impl> struct ReduceLowerer {
  static void CheckAllReduceWidth(int reducing_threads, int scale,
                                  const char *op_name, Target) {
    reduce::CheckAllReduceWidth(reducing_threads, scale, op_name);
  }

  static Stmt LowerLocal(const ReduceOpNode &op,
                         const tirx::TensorVar &src_buffer,
                         const tirx::TensorVar &dst_buffer,
                         const LowerArgs &lower_args) {
    ICHECK_EQ(op.batch, 1)
        << "ReduceOp: local reduction does not support batch";
    ICHECK(op.src.dtype() == op.dst.dtype())
        << "ReduceOp: local packed reduction currently requires matching src "
           "and dst dtypes";

    Array<PrimExpr> src_shape = op.src.shape();
    Array<PrimExpr> dst_shape = op.dst.shape();
    int src_dim = static_cast<int>(src_shape.size());
    int dst_dim = static_cast<int>(dst_shape.size());
    ICHECK(op.dim >= 0 && op.dim < src_dim);
    ICHECK(dst_dim == src_dim - 1 || dst_dim == src_dim)
        << "ReduceOp: local reduction dimension mismatch";

    Array<PrimVar> dst_vars;
    Array<PrimExpr> dst_indices;
    for (int i = 0; i < dst_dim; ++i) {
      PrimVar var("i" + std::to_string(i), PrimType::Int(32));
      dst_vars.push_back(var);
      dst_indices.push_back(var);
    }

    auto make_src_indices = [&](PrimExpr reduce_index) {
      Array<PrimExpr> indices;
      for (int i = 0; i < src_dim; ++i) {
        if (i == op.dim) {
          indices.push_back(reduce_index);
        } else if (dst_dim == src_dim) {
          indices.push_back(dst_vars[i]);
        } else {
          indices.push_back(dst_vars[i < op.dim ? i : i - 1]);
        }
      }
      return indices;
    };

    int vsize = Impl::GetPreferredVectorizedSize(op, lower_args.target);
    auto reduce_extent = AsConstInt(src_shape[op.dim]);
    bool can_pack = op.clear && vsize == 2 && reduce_extent.has_value() &&
                    *reduce_extent >= vsize && *reduce_extent % vsize == 0 &&
                    reduce::MakeCodegenReducer(op, vsize).has_value();

    Array<Stmt> stmts;
    Optional<tirx::TensorVar> packed_buffer;
    if (can_pack) {
      tirx::TensorVar pb(std::string(dst_buffer->name) + "_pack",
                         TensorType(dst_buffer.shape(),
                                    dst_buffer.dtype().WithLanes(vsize),
                                    src_buffer.scope()));
      packed_buffer = pb;
      stmts.push_back(
          TensorStore(pb, dst_indices, reduce::MakeInitValue(op, vsize)));

      PrimVar rv("rv", PrimType::Int(32));
      PrimExpr base = rv * IntImm::Int32(vsize);
      PrimExpr src_value = MakeZero(src_buffer.dtype().WithLanes(vsize));
      if (op.dim == src_dim - 1) {
        Array<PrimExpr> src_indices = make_src_indices(
            prim::Ramp(base, IntImm::Int32(1), IntImm::Int32(vsize)));
        src_value = TensorLoad(src_buffer, src_indices);
      } else {
        PrimExpr value0 = TensorLoad(src_buffer, make_src_indices(base));
        PrimExpr value1 =
            TensorLoad(src_buffer, make_src_indices(base + IntImm::Int32(1)));
        src_value = prim::Shuffle({value0, value1},
                                  {IntImm::Int32(0), IntImm::Int32(1)});
      }
      Stmt reduce_body =
          TensorStore(pb, dst_indices,
                      reduce::MakeReduce(op, vsize, TensorLoad(pb, dst_indices),
                                         src_value));
      stmts.push_back(
          For(rv, IntImm::Int32(0), IntImm::Int32(*reduce_extent / vsize),
              IntImm::Int32(1), ForKind::kUnrolled, SeqStmt({reduce_body})));

      PrimExpr packed = TensorLoad(pb, dst_indices);
      PrimExpr result =
          reduce::MakeReduce(op, 1, prim::Shuffle::ExtractElement(packed, 0),
                             prim::Shuffle::ExtractElement(packed, 1));
      stmts.push_back(TensorStore(dst_buffer, dst_indices, result));
    } else {
      if (op.clear) {
        stmts.push_back(
            TensorStore(dst_buffer, dst_indices, reduce::MakeInitValue(op)));
      }
      PrimVar rv("rv", PrimType::Int(32));
      Stmt reduce_body = TensorStore(
          dst_buffer, dst_indices,
          reduce::MakeReduce(op, 1, TensorLoad(dst_buffer, dst_indices),
                             TensorLoad(src_buffer, make_src_indices(rv))));
      stmts.push_back(For(rv, IntImm::Int32(0), src_shape[op.dim],
                          IntImm::Int32(1), ForKind::kUnrolled,
                          SeqStmt({reduce_body})));
    }

    Stmt body = SeqStmt(stmts);
    for (int i = dst_dim - 1; i >= 0; --i) {
      SeqStmt body_seq = body.as<SeqStmt>().value_or(SeqStmt({body}));
      body = For(dst_vars[i], IntImm::Int32(0), dst_shape[i], IntImm::Int32(1),
                 ForKind::kUnrolled, body_seq);
    }
    if (packed_buffer.has_value()) {
      body = SeqStmt({MakeAllocTensorStmt(packed_buffer.value()), body});
    }
    return body;
  }

  static Stmt Lower(const ReduceOpNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    PrimType dst_dt = op.dst.dtype();
    if (op.nan_propagate &&
        (dst_dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
         dst_dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) &&
        !Impl::SupportsFp16Bf16NanReduce(lower_args.target)) {
      LOG(FATAL) << "ReduceOp: nan_propagate=True for fp16/bf16 "
                    "max/min/absmax is only supported on CUDA targets "
                    "(requires __hmax_nan/__hmin_nan intrinsics). Target was: "
                 << lower_args.target->str();
    }
    auto get_buffer = [&](const tirx::TensorVar &buffer) {
      auto it = lower_args.buffer_remap.find(buffer);
      return it == lower_args.buffer_remap.end() ? buffer : (*it).second;
    };

    if (IsLocalBuffer(op.src) && IsLocalBuffer(op.dst, /*allow_var*/ true)) {
      return LowerLocal(op, get_buffer(op.src), get_buffer(op.dst), lower_args);
    }

    if (IsFragmentBuffer(op.src) && IsFragmentBuffer(op.dst)) {
      auto src_buffer = get_buffer(op.src);
      auto dst_buffer = get_buffer(op.dst);
      auto src_layout = lower_args.layout_map[op.src].as<Fragment>().value();
      auto dst_layout = lower_args.layout_map[op.dst].as<Fragment>().value();
      auto red_layout = ComputeReducerLayout(src_layout, op.dim);
      dst_layout = dst_layout->Reshape(red_layout->InputShape(), analyzer)
                       .as_or_throw<Fragment>();
      auto src_dim = src_layout->InputDim();
      auto dst_dim = dst_layout->InputDim();

      auto is_1d_reduce = src_dim == dst_dim && dst_dim == 1;

      if (is_1d_reduce) {
        ICHECK(prim::IsOne(dst_layout->OutputShape().back()))
            << "Reduce for scalar not implemented.";
      } else {
        ICHECK_EQ(src_dim, dst_dim + 1) << "Reduce dimension mismatch.";
      }

      auto vars_to_exprs = [](const LoopVarRanges &ivs) {
        Array<PrimExpr> exprs;
        exprs.reserve(ivs.size());
        for (const auto &[var, _] : ivs) {
          exprs.push_back(var);
        }
        return exprs;
      };

      LoopVarRanges dst_vars;
      for (size_t i = 0; i < dst_dim; ++i) {
        PrimVar var(std::string{static_cast<char>('i' + i)}, PrimType::Int(32));
        dst_vars.emplace_back(
            var, Range::FromMinExtent(IntImm::Int32(0),
                                      dst_layout->InputShape()[i]));
      }

      LoopVarRanges src_vars;
      if (!is_1d_reduce) {
        src_vars = dst_vars;
      }
      Range reduce_dom = Range::FromMinExtent(IntImm::Int32(0),
                                              src_layout->InputShape()[op.dim]);
      PrimVar reduce_var("rv", PrimType::Int(32));
      src_vars.insert(src_vars.begin() + op.dim, {reduce_var, reduce_dom});

      Array<PrimExpr> src_var_exprs = vars_to_exprs(src_vars);
      Array<PrimExpr> dst_var_exprs = vars_to_exprs(dst_vars);
      auto src_indices = src_layout->Forward(src_var_exprs);
      auto dst_indices = dst_layout->Forward(dst_var_exprs);
      auto red_indices = red_layout->Forward(dst_var_exprs);
      auto src_thread = src_layout->ForwardThread(src_var_exprs, std::nullopt);

      auto reduce_plan = reduce::MakeReduceOwnershipPlan(
          src_indices, src_thread, src_vars, src_vars[op.dim].first, analyzer);

      Array<Stmt> stmts;

      bool require_init = op.clear;
      if (op.type->IsSum() || op.type->IsAbsSum() || op.type->IsBitAnd() ||
          op.type->IsBitOr() || op.type->IsBitXor()) {
        require_init = true;
      }

      tirx::TensorVar clear_buffer = dst_buffer;
      bool need_duplicate = false;
      bool need_update = false;
      if ((op.type->IsSum() || op.type->IsAbsSum()) && !op.clear) {
        need_duplicate = true;
        need_update = true;
      } else if (op.type->IsBitAnd() && !op.clear) {
        need_duplicate = true;
        need_update = true;
      } else if ((op.type->IsBitOr() || op.type->IsBitXor()) && !op.clear) {
        need_duplicate = true;
        need_update = true;
      } else if ((op.type->IsMax() || op.type->IsMin() ||
                  op.type->IsAbsMax()) &&
                 !op.clear) {
        need_duplicate = true;
        need_update = true;
      }

      if (!analyzer->CanProve(dst_layout->ReplicateExtent() ==
                              red_layout->ReplicateExtent())) {
        need_duplicate = true;
      }
      ICHECK(!analyzer->CanProve(dst_layout->ReplicateExtent() >
                                 red_layout->ReplicateExtent()))
          << "Inconsistent layouts between src and dst in ReduceOp: "
          << "dst_layout=" << dst_layout << "red_layout=" << red_layout;

      if (need_duplicate) {
        clear_buffer =
            tirx::TensorVar(std::string(dst_buffer->name) + "_clear",
                            TensorType(red_layout->OutputShape(),
                                       dst_buffer.dtype(), dst_buffer.scope()));
      }

      Array<PrimExpr> src_indice_compressed = reduce_plan.local_src_indices;
      LoopVarRanges src_var_compressed = reduce_plan.local_reduce_vars;

      bool can_pack = false;
      Optional<tirx::TensorVar> clear_buffer_packed;
      Optional<tirx::TensorVar> clear_batch_pack_buffer;
      {
        int vsize = Impl::GetPreferredVectorizedSize(op, lower_args.target);
        if (vsize > 1 && !src_var_compressed.empty()) {
          auto ext = AsConstInt(src_var_compressed.back().second->extent);
          if (ext.has_value() && *ext >= vsize && *ext % vsize == 0 &&
              reduce::MakeCodegenReducer(op, vsize).has_value() &&
              reduce::CanUsePackedRamp(src_indice_compressed.back(),
                                       src_var_compressed.back().first, vsize,
                                       analyzer)) {
            can_pack = true;
            PrimType vec_dtype = clear_buffer.dtype().WithLanes(vsize);
            tirx::TensorVar packed_buf(
                std::string(clear_buffer->name) + "_pack",
                TensorType(red_layout->OutputShape(), vec_dtype,
                           clear_buffer.scope()));
            clear_buffer_packed = packed_buf;

            Array<Stmt> local_body;

            if (require_init ||
                (need_duplicate && (op.type->IsMax() || op.type->IsMin() ||
                                    op.type->IsAbsMax()))) {
              local_body.push_back(TensorStore(
                  packed_buf, red_indices, reduce::MakeInitValue(op, vsize)));
            }

            int64_t inner_extent = *ext;
            PrimExpr halved_extent = IntImm::Int32(inner_extent / vsize);

            const LoopVarRange &inner_var = src_var_compressed.back();
            Map<Var, PrimExpr> sub_double;
            sub_double.Set(inner_var.first,
                           inner_var.first *
                               MakeConst(inner_var.first.ty(), 2));
            PrimExpr ramp_base =
                SubstituteMap(src_indice_compressed.back(), sub_double);
            src_indice_compressed.Set(
                src_indice_compressed.size() - 1,
                prim::Ramp(ramp_base, IntImm::Int32(1), IntImm::Int32(vsize)));

            PrimExpr src_load = TensorLoad(src_buffer, src_indice_compressed);

            Stmt reduce_local = TensorStore(
                packed_buf, red_indices,
                reduce::MakeReduce(
                    op, vsize, TensorLoad(packed_buf, red_indices), src_load));

            reduce_local = For(inner_var.first, MakeZero(inner_var.first.ty()),
                               halved_extent, MakeOne(inner_var.first.ty()),
                               ForKind::kUnrolled, SeqStmt({reduce_local}));

            for (int i = static_cast<int>(src_layout->OutputDim()) - 2; i >= 0;
                 --i) {
              const PrimVar &v = src_var_compressed[i].first;
              reduce_local = For(
                  v, MakeZero(v.ty()), src_var_compressed[i].second->extent,
                  MakeOne(v.ty()), ForKind::kUnrolled, SeqStmt({reduce_local}));
            }
            local_body.push_back(reduce_local);

            PrimExpr acc_vec = TensorLoad(packed_buf, red_indices);
            PrimExpr lane0 = prim::Shuffle::ExtractElement(acc_vec, 0);
            PrimExpr lane1 = prim::Shuffle::ExtractElement(acc_vec, 1);
            PrimExpr scalar_result = reduce::MakeReduce(op, 1, lane0, lane1);
            local_body.push_back(
                TensorStore(clear_buffer, red_indices, scalar_result));

            stmts.push_back(SeqStmt(local_body));
          }
        }
      }

      if (!can_pack) {
        if (require_init ||
            (need_duplicate &&
             (op.type->IsMax() || op.type->IsMin() || op.type->IsAbsMax()))) {
          stmts.push_back(TensorStore(clear_buffer, red_indices,
                                      reduce::MakeInitValue(op)));
        }

        Stmt reduce_local = TensorStore(
            clear_buffer, red_indices,
            reduce::MakeReduce(op, 1, TensorLoad(clear_buffer, red_indices),
                               TensorLoad(src_buffer, src_indice_compressed)));

        for (int i = static_cast<int>(src_layout->OutputDim()) - 1; i >= 0;
             --i) {
          const PrimVar &v = src_var_compressed[i].first;
          reduce_local =
              For(v, MakeZero(v.ty()), src_var_compressed[i].second->extent,
                  MakeOne(v.ty()), ForKind::kUnrolled, SeqStmt({reduce_local}));
        }
        stmts.push_back(reduce_local);
      }

      const int batch = op.batch;
      Array<PrimExpr> clear_shape = clear_buffer.shape();
      if (batch > 1) {
        int64_t N_total = 1;
        for (const auto &s : clear_shape) {
          auto p = AsConstInt(s);
          ICHECK(p.has_value()) << "ReduceOp: batch > 1 requires compile-time "
                                   "constant output shape";
          N_total *= *p;
        }
        ICHECK_LE(batch, N_total)
            << "ReduceOp: batch=" << batch
            << " exceeds per-thread output element count N=" << N_total;
        ICHECK_EQ(N_total % batch, 0) << "ReduceOp: batch=" << batch
                                      << " must evenly divide N=" << N_total;
      }

      bool use_batch = batch > 1;

      auto make_dst_loop = [&](Stmt body, const LoopVarRanges &vars) -> Stmt {
        for (int i = static_cast<int>(vars.size()) - 1; i >= 0; --i) {
          const PrimVar &v = vars[i].first;
          SeqStmt body_seq = body.as<SeqStmt>().value_or(SeqStmt({body}));
          body = For(v, MakeZero(v.ty()), vars[i].second->extent,
                     MakeOne(v.ty()), ForKind::kParallel, body_seq);
        }
        For partitioned = PartitionLoop(
            body.as_or_throw<For>(), lower_args.thread_index, analyzer,
            red_layout, /*require_padding_guard=*/false);
        return PragmaUnrollLoop(partitioned);
      };

      auto make_fresh_dst_vars = [&](const std::string &suffix)
          -> std::tuple<LoopVarRanges, Array<PrimExpr>, Array<PrimExpr>> {
        LoopVarRanges vars;
        for (size_t i = 0; i < dst_dim; ++i) {
          PrimVar v(std::string{static_cast<char>('i' + i)} + suffix,
                    PrimType::Int(32));
          vars.emplace_back(v,
                            Range::FromMinExtent(IntImm::Int32(0),
                                                 dst_layout->InputShape()[i]));
        }
        Array<PrimExpr> var_exprs = vars_to_exprs(vars);
        auto d_idx = dst_layout->Forward(var_exprs);
        auto r_idx = red_layout->Forward(var_exprs);
        return {vars, d_idx, r_idx};
      };

      if (use_batch) {
        Stmt pre_body = stmts.size() > 1 ? SeqStmt(stmts) : stmts[0];
        pre_body = make_dst_loop(pre_body, dst_vars);

        Array<Stmt> phases;
        phases.push_back(pre_body);

        for (const auto &thread_step : reduce_plan.thread_steps) {
          int reducing_threads = thread_step.ReducingThreads();
          Impl::CheckAllReduceWidth(reducing_threads, thread_step.scale,
                                    "tl.reduce", lower_args.target);
          int block_threads =
              static_cast<int>(*AsConstInt(lower_args.thread_bounds->extent));
          PrimExpr thread_offset = lower_args.thread_bounds->begin;
          PrimExpr all_threads = lower_args.thread_bounds->extent;
          if (reducing_threads > 32 &&
              TargetSupportsNamedBarrier(lower_args.target)) {
            Range thread_range = reduce::ResolveAllReduceThreadRange(
                red_layout, lower_args.thread_bounds, lower_args.target);
            thread_offset = thread_range->begin;
            all_threads = thread_range->extent;
          }

          auto guarded_allreduce = [&](const Array<Expr> &args) -> Stmt {
            Stmt call =
                Evaluate(Call(PrimType::Void(), tirx::call_extern_op(), args));
            PrimExpr tid = lower_args.thread_index;
            PrimExpr in_range =
                (tid >= thread_offset) && (tid < thread_offset + all_threads);
            in_range = analyzer->Simplify(in_range);
            if (analyzer->CanProve(in_range)) {
              return call;
            }
            return If(in_range, SeqStmt({call}));
          };

          int vsize = Impl::GetPreferredVectorizedSize(op, lower_args.target);
          bool can_batch_pack =
              vsize > 1 && batch >= vsize && batch % vsize == 0 &&
              reduce::MakeCodegenReducer(op, vsize).has_value();
          int eff_batch = can_batch_pack ? (batch / vsize) : batch;
          std::string reducer =
              reduce::MakeCodegenReducer(op, can_batch_pack ? vsize : 1)
                  .value();
          std::string allreduce = Impl::MakeBatchAllReduce(
              reducer, reducing_threads, thread_step.scale, thread_offset,
              all_threads, eff_batch, block_threads, lower_args.target);

          PrimType ws_dtype = can_batch_pack
                                  ? clear_buffer.dtype().WithLanes(vsize)
                                  : clear_buffer.dtype();
          Optional<Expr> workspace;
          bool need_workspace = Impl::AllReduceNeedsWorkspace(
              reducing_threads, thread_step.scale, lower_args.target);
          if (need_workspace) {
            int ws_size = block_threads * eff_batch;
            workspace = lower_args.add_workspace(ws_size, ws_dtype);
          }

          int64_t N_total = 1;
          for (const auto &s : clear_shape) {
            N_total *= *AsConstInt(s);
          }
          int num_chunks = static_cast<int>(N_total / batch);

          int buf_ndim = static_cast<int>(clear_shape.size());
          std::vector<int64_t> buf_shape_vals;
          for (const auto &s : clear_shape) {
            buf_shape_vals.push_back(*AsConstInt(s));
          }
          std::vector<int64_t> buf_strides(buf_ndim, 1);
          for (int d = buf_ndim - 2; d >= 0; d--) {
            buf_strides[d] = buf_strides[d + 1] * buf_shape_vals[d + 1];
          }

          if (can_batch_pack) {
            int packed_batch = batch / vsize;

            tirx::TensorVar pack_buf(
                std::string(clear_buffer->name) + "_pack",
                TensorType({IntImm::Int32(packed_batch)},
                           clear_buffer.dtype().WithLanes(vsize),
                           clear_buffer.scope()));

            clear_batch_pack_buffer = pack_buf;

            for (int chunk = 0; chunk < num_chunks; chunk++) {
              int64_t flat_offset = static_cast<int64_t>(chunk) * batch;

              PrimVar pack_j("pack_j", PrimType::Int(32));
              PrimExpr base = IntImm::Int32(flat_offset);
              PrimExpr scaled = pack_j * IntImm::Int32(vsize);

              Array<PrimExpr> idx_a;
              Array<PrimExpr> idx_b;
              PrimExpr fa = base + scaled;
              PrimExpr fb = base + scaled + IntImm::Int32(1);
              for (int d = 0; d < buf_ndim; d++) {
                idx_a.push_back(prim::FloorMod(
                    prim::FloorDiv(fa, IntImm::Int32(buf_strides[d])),
                    IntImm::Int32(buf_shape_vals[d])));
                idx_b.push_back(prim::FloorMod(
                    prim::FloorDiv(fb, IntImm::Int32(buf_strides[d])),
                    IntImm::Int32(buf_shape_vals[d])));
              }
              PrimExpr a_load = TensorLoad(clear_buffer, idx_a);
              PrimExpr b_load = TensorLoad(clear_buffer, idx_b);
              Stmt pack_body = TensorStore(
                  pack_buf, {pack_j},
                  prim::Shuffle({a_load, b_load},
                                {IntImm::Int32(0), IntImm::Int32(1)}));
              Stmt pack_loop = For(
                  pack_j, IntImm::Int32(0), IntImm::Int32(packed_batch),
                  IntImm::Int32(1), ForKind::kUnrolled, SeqStmt({pack_body}));
              phases.push_back(pack_loop);

              Expr packed_ptr =
                  Call(pack_buf.ty()->DataPtrType(), tirx::address_of_op(),
                       {TensorLoad(pack_buf, {IntImm::Int32(0)})});
              Array<Expr> args = {StringImm(allreduce), packed_ptr};
              if (need_workspace) {
                args.push_back(workspace.value());
              }
              phases.push_back(guarded_allreduce(args));

              PrimVar unpack_j("unpack_j", PrimType::Int(32));
              PrimExpr ubase = IntImm::Int32(flat_offset);
              PrimExpr uscaled = unpack_j * IntImm::Int32(vsize);
              Array<PrimExpr> uidx_a;
              Array<PrimExpr> uidx_b;
              PrimExpr ufa = ubase + uscaled;
              PrimExpr ufb = ubase + uscaled + IntImm::Int32(1);
              for (int d = 0; d < buf_ndim; d++) {
                uidx_a.push_back(prim::FloorMod(
                    prim::FloorDiv(ufa, IntImm::Int32(buf_strides[d])),
                    IntImm::Int32(buf_shape_vals[d])));
                uidx_b.push_back(prim::FloorMod(
                    prim::FloorDiv(ufb, IntImm::Int32(buf_strides[d])),
                    IntImm::Int32(buf_shape_vals[d])));
              }
              PrimExpr packed_val = TensorLoad(pack_buf, {unpack_j});
              SeqStmt unpack_body({
                  TensorStore(clear_buffer, uidx_a,
                              prim::Shuffle::ExtractElement(packed_val, 0)),
                  TensorStore(clear_buffer, uidx_b,
                              prim::Shuffle::ExtractElement(packed_val, 1)),
              });
              Stmt unpack_loop =
                  For(unpack_j, IntImm::Int32(0), IntImm::Int32(packed_batch),
                      IntImm::Int32(1), ForKind::kUnrolled, unpack_body);
              phases.push_back(unpack_loop);
            }
          } else {
            for (int chunk = 0; chunk < num_chunks; chunk++) {
              int64_t flat_offset = static_cast<int64_t>(chunk) * batch;
              Array<PrimExpr> chunk_indices;
              for (int d = 0; d < buf_ndim; d++) {
                int64_t idx =
                    (flat_offset / buf_strides[d]) % buf_shape_vals[d];
                chunk_indices.push_back(IntImm::Int32(idx));
              }
              Expr ptr =
                  Call(clear_buffer.ty()->DataPtrType(), tirx::address_of_op(),
                       {TensorLoad(clear_buffer, chunk_indices)});

              Array<Expr> args = {StringImm(allreduce), ptr};
              if (need_workspace) {
                args.push_back(workspace.value());
              }
              phases.push_back(guarded_allreduce(args));
            }
          }
        }

        if (need_duplicate) {
          auto [post_vars, post_dst_idx, post_red_idx] =
              make_fresh_dst_vars("_p");

          PrimExpr predicate = IntImm::Bool(true);
          {
            PrimExpr local_thread_index = lower_args.thread_index;
            if (auto tr = dst_layout->ThreadRange()) {
              local_thread_index = local_thread_index - tr.value()->begin;
            }
            auto dst_th = post_dst_idx;
            dst_th.push_back(local_thread_index);
            auto inv = dst_layout->Inverse()->Forward(dst_th);
            inv.pop_back();
            for (int i = 0; i < static_cast<int>(dst_layout->InputDim()); i++) {
              predicate = predicate && (inv[i] == post_vars[i].first);
            }
            predicate = analyzer->Simplify(predicate);
          }

          PrimExpr update =
              need_update
                  ? reduce::MakeUpdate(op, TensorLoad(dst_buffer, post_dst_idx),
                                       TensorLoad(clear_buffer, post_red_idx))
                  : TensorLoad(clear_buffer, post_red_idx);
          Stmt store = TensorStore(dst_buffer, post_dst_idx, update);
          Stmt post_body = analyzer->CanProve(predicate)
                               ? store
                               : If(predicate, SeqStmt({store}));
          phases.push_back(make_dst_loop(post_body, post_vars));
        }

        Stmt body = phases.size() > 1 ? SeqStmt(phases) : phases[0];
        if (need_duplicate) {
          body = SeqStmt({MakeAllocTensorStmt(clear_buffer), body});
        }
        if (clear_buffer_packed.has_value()) {
          body =
              SeqStmt({MakeAllocTensorStmt(clear_buffer_packed.value()), body});
        }
        if (clear_batch_pack_buffer.has_value()) {
          body = SeqStmt(
              {MakeAllocTensorStmt(clear_batch_pack_buffer.value()), body});
        }
        return body;
      }

      for (const auto &thread_step : reduce_plan.thread_steps) {
        int reducing_threads = thread_step.ReducingThreads();
        Impl::CheckAllReduceWidth(reducing_threads, thread_step.scale,
                                  "tl.reduce", lower_args.target);
        PrimExpr thread_offset = lower_args.thread_bounds->begin;
        PrimExpr all_threads = lower_args.thread_bounds->extent;
        if (reducing_threads > 32 &&
            TargetSupportsNamedBarrier(lower_args.target)) {
          Range thread_range = reduce::ResolveAllReduceThreadRange(
              red_layout, lower_args.thread_bounds, lower_args.target);
          thread_offset = thread_range->begin;
          all_threads = thread_range->extent;
        }
        std::string allreduce = Impl::MakeScalarAllReduce(
            reduce::MakeCodegenReducer(op).value(), reducing_threads,
            thread_step.scale, thread_offset, all_threads, lower_args.target);
        Array<Expr> thread_reduce_args = {
            StringImm(allreduce), TensorLoad(clear_buffer, red_indices)};
        if (Impl::AllReduceNeedsWorkspace(reducing_threads, thread_step.scale,
                                          lower_args.target)) {
          int workspace_size =
              static_cast<int>(*AsConstInt(lower_args.thread_bounds->extent));
          Expr workspace =
              lower_args.add_workspace(workspace_size, clear_buffer.dtype());
          thread_reduce_args.push_back(workspace);
        }
        PrimExpr call = Call(clear_buffer.dtype(), tirx::call_extern_op(),
                             thread_reduce_args)
                            .as_or_throw<PrimExpr>();
        stmts.push_back(TensorStore(clear_buffer, red_indices, call));
      }

      PrimExpr predicate = IntImm::Bool(true);
      {
        PrimExpr local_thread_index = lower_args.thread_index;
        if (auto tr = dst_layout->ThreadRange()) {
          local_thread_index = local_thread_index - tr.value()->begin;
        }
        auto dst_th_indices = dst_indices;
        dst_th_indices.push_back(local_thread_index);
        auto inv = dst_layout->Inverse()->Forward(dst_th_indices);
        inv.pop_back();
        for (int i = 0; i < static_cast<int>(dst_layout->InputDim()); i++) {
          predicate = predicate && (inv[i] == dst_vars[i].first);
        }
        predicate = analyzer->Simplify(predicate);
      }
      if (need_duplicate) {
        PrimExpr update =
            need_update
                ? reduce::MakeUpdate(op, TensorLoad(dst_buffer, dst_indices),
                                     TensorLoad(clear_buffer, red_indices))
                : TensorLoad(clear_buffer, red_indices);
        Stmt store = TensorStore(dst_buffer, dst_indices, update);
        if (analyzer->CanProve(predicate)) {
          stmts.push_back(store);
        } else {
          stmts.push_back(If(predicate, SeqStmt({store})));
        }
      }

      Stmt body = stmts.size() > 1 ? SeqStmt(stmts) : stmts[0];
      for (int i = static_cast<int>(dst_layout->InputDim()) - 1; i >= 0; --i) {
        const PrimVar &v = dst_vars[i].first;
        SeqStmt body_seq = body.as<SeqStmt>().value_or(SeqStmt({body}));
        body = For(v, MakeZero(v.ty()), dst_vars[i].second->extent,
                   MakeOne(v.ty()), ForKind::kParallel, body_seq);
      }

      if (dst_layout->InputDim() > 0) {
        For partitioned = PartitionLoop(
            body.as_or_throw<For>(), lower_args.thread_index, analyzer,
            red_layout, /*require_padding_guard=*/false);
        body = PragmaUnrollLoop(partitioned);
      } else {
        PrimExpr guard =
            (lower_args.thread_index == lower_args.thread_bounds->begin);
        SeqStmt body_seq = body.as<SeqStmt>().value_or(SeqStmt({body}));
        body = If(guard, body_seq);
      }

      if (need_duplicate) {
        body = SeqStmt({MakeAllocTensorStmt(clear_buffer), body});
      }
      if (clear_buffer_packed.has_value()) {
        body =
            SeqStmt({MakeAllocTensorStmt(clear_buffer_packed.value()), body});
      }
      return body;
    }

    LOG(FATAL) << "Reduce for buffers in scope (" << op.src.scope() << ", "
               << op.dst.scope() << ") is not implemented.";
    return SeqStmt({});
  }
};

} // namespace backend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_COMMON_OP_REDUCE_H_
