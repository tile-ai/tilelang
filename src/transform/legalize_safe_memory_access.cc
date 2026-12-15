/*!
 * \file legalize_safe_memory_access.cc
 * \brief legalize safe memory access
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <exception>
#include <optional>
#include <utility>

#include "../op/builtin.h"
#include "../op/parallel.h"
#include "../op/utils.h"
#include "common/access_ptr_utils.h"
#include "loop_partition.h"
#include "loop_vectorize.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

int GetConstAccessMask(const PrimExpr &expr) {
  auto val = AsConstInt(expr);
  ICHECK(val.has_value())
      << "access_ptr rw_mask must be an integer constant, got " << expr;
  return static_cast<int>(*val);
}

bool AccessMaskMayUse(const PrimExpr &expr, int required_mask) {
  return (GetConstAccessMask(expr) & required_mask) != 0;
}

PrimExpr ComputeFlatShapeSize(const Array<PrimExpr> &shape) {
  if (shape.empty()) {
    return IntImm::Int32(1);
  }
  PrimExpr total = shape[0];
  for (size_t i = 1; i < shape.size(); ++i) {
    PrimExpr dim = shape[i];
    if (dim.ty() != total.ty()) {
      dim = prim::cast(dim, total.ty());
    }
    total = total * dim;
  }
  return total;
}

Array<PrimExpr> DelinearizeOffset(PrimExpr offset,
                                  const Array<PrimExpr> &shape) {
  if (shape.size() <= 1U) {
    return {std::move(offset)};
  }
  Array<PrimExpr> indices(shape.size(), MakeZero(offset.ty()));
  PrimExpr rem = std::move(offset);
  for (size_t i = shape.size(); i > 0; --i) {
    PrimExpr dim = shape[i - 1];
    if (dim.ty() != rem.ty()) {
      dim = prim::cast(dim, rem.ty());
    }
    if (i == 1U) {
      indices.Set(0, rem);
    } else {
      indices.Set(i - 1, prim::FloorMod(rem, dim));
      rem = prim::FloorDiv(rem, dim);
    }
  }
  return indices;
}

// Extract a scalar lane from vector expressions used in bounds predicates.
// This intentionally expands Ramp/Broadcast/Shuffle by structure instead of
// using Shuffle::ExtractElement, because the arithmetic prover handles the
// resulting scalar integer expressions more reliably.
struct VectorLaneScalarizer : public ExprMutator {
  using ExprMutator::Mutate;
  using ExprMutator::Mutate_;

  explicit VectorLaneScalarizer(int lane) : lane_(lane) {}

private:
  int lane_;

  UnchangedOr<PrimExpr> Mutate_(const prim::RampObj *op,
                                InplaceMode mode) final {
    PrimExpr base = Mutate(op->base, mode).ValueOrUnchanged(op->base);
    PrimExpr stride = Mutate(op->stride, mode).ValueOrUnchanged(op->stride);
    return base + stride * IntImm(stride.ty(), lane_);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::BroadcastObj *op,
                                InplaceMode mode) final {
    return Mutate(op->value, mode).ValueOrUnchanged(op->value);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::ShuffleObj *op,
                                InplaceMode mode) final {
    ICHECK_LT(static_cast<size_t>(lane_), op->indices.size());
    auto idx = AsConstInt(op->indices[lane_]);
    ICHECK(idx.has_value())
        << "Vector condition scalarization requires constant Shuffle indices: "
        << GetRef<PrimExpr>(op);
    int64_t src_lane = *idx;
    for (const PrimExpr &vec : op->vectors) {
      ICHECK(!vec.ty().IsScalableVector());
      int lanes = vec.ty().lanes();
      if (src_lane < lanes) {
        if (vec.ty().IsScalar()) {
          ICHECK_EQ(src_lane, 0);
          return Mutate(vec, mode).ValueOrUnchanged(vec);
        }
        auto sub =
            make_object<VectorLaneScalarizer>(static_cast<int>(src_lane));
        return sub->Mutate(vec, InplaceMode::kDisallow).ValueOrUnchanged(vec);
      }
      src_lane -= lanes;
    }
    ICHECK(false) << "Shuffle index out of range: " << GetRef<PrimExpr>(op);
    return Unchanged();
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::CastObj *op,
                                InplaceMode mode) final {
    PrimExpr value = Mutate(op->value, mode).ValueOrUnchanged(op->value);
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    PrimType dtype = op_ty.IsFixedLengthVector() ? ElementOf(op_ty) : op_ty;
    if (value.ty() == dtype) {
      return value;
    }
    return prim::Cast(dtype, value, op->loc);
  }

  template <typename NodeObj, typename Node>
  UnchangedOr<PrimExpr> MutateBinaryScalarized_(const NodeObj *op,
                                                InplaceMode mode) {
    auto a_u = Mutate(op->a, mode);
    auto b_u = Mutate(op->b, mode);
    PrimExpr a = std::move(a_u).ValueOrUnchanged(op->a);
    PrimExpr b = std::move(b_u).ValueOrUnchanged(op->b);
    PrimType op_ty = op->ty.template as_or_throw<PrimType>();
    if (a.same_as(op->a) && b.same_as(op->b) && op_ty.IsScalar()) {
      return Unchanged();
    }
    return Node(std::move(a), std::move(b), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::AddObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::AddObj, prim::Add>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::SubObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::SubObj, prim::Sub>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::MulObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::MulObj, prim::Mul>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::DivObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::DivObj, prim::Div>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::ModObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::ModObj, prim::Mod>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::FloorDivObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::FloorDivObj, prim::FloorDiv>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::FloorModObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::FloorModObj, prim::FloorMod>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::MinObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::MinObj, prim::Min>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::MaxObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::MaxObj, prim::Max>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::LShiftObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::LShiftObj, prim::LShift>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::RShiftObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::RShiftObj, prim::RShift>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseAndObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::BitwiseAndObj, prim::BitwiseAnd>(op,
                                                                          mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseOrObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::BitwiseOrObj, prim::BitwiseOr>(op,
                                                                        mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseXorObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::BitwiseXorObj, prim::BitwiseXor>(op,
                                                                          mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::EQObj *op, InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::EQObj, prim::EQ>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::NEObj *op, InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::NEObj, prim::NE>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::LTObj *op, InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::LTObj, prim::LT>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::LEObj *op, InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::LEObj, prim::LE>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::GTObj *op, InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::GTObj, prim::GT>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::GEObj *op, InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::GEObj, prim::GE>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::AndObj *op,
                                InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::AndObj, prim::And>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::OrObj *op, InplaceMode mode) final {
    return MutateBinaryScalarized_<prim::OrObj, prim::Or>(op, mode);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::NotObj *op,
                                InplaceMode mode) final {
    PrimExpr a = Mutate(op->a, mode).ValueOrUnchanged(op->a);
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    if (a.same_as(op->a) && op_ty.IsScalar()) {
      return Unchanged();
    }
    return prim::Not(std::move(a), op->loc);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseNotObj *op,
                                InplaceMode mode) final {
    PrimExpr a = Mutate(op->a, mode).ValueOrUnchanged(op->a);
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    if (a.same_as(op->a) && op_ty.IsScalar()) {
      return Unchanged();
    }
    return prim::BitwiseNot(std::move(a), op->loc);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::SelectObj *op,
                                InplaceMode mode) final {
    PrimExpr cond = Mutate(op->condition, mode).ValueOrUnchanged(op->condition);
    PrimExpr t = Mutate(op->true_value, mode).ValueOrUnchanged(op->true_value);
    PrimExpr f =
        Mutate(op->false_value, mode).ValueOrUnchanged(op->false_value);
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    if (cond.same_as(op->condition) && t.same_as(op->true_value) &&
        f.same_as(op->false_value) && op_ty.IsScalar()) {
      return Unchanged();
    }
    return prim::Select(std::move(cond), std::move(t), std::move(f), op->loc);
  }
  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    auto res = ExprMutator::Mutate_(op, mode);
    Expr mutated = res.IsUnchanged() ? Expr(ffi::GetRef<Expr>(op))
                                     : std::move(res).ValueUnchecked();
    const CallObj *call = mutated.as<CallObj>();
    if (call != nullptr) {
      if (auto op_ty = call->ty.as<PrimType>();
          op_ty.has_value() && op_ty->IsFixedLengthVector()) {
        bool all_scalar = true;
        for (const Expr &arg : call->args) {
          if (auto pt = arg->ty.as<PrimType>();
              pt.has_value() && !pt->IsScalar()) {
            all_scalar = false;
            break;
          }
        }
        if (all_scalar) {
          auto copy = ffi::make_object<CallObj>(*call);
          copy->ty = ElementOf(*op_ty);
          return Expr(std::move(copy));
        }
      }
    }
    return mutated.same_as(ffi::GetRef<Expr>(op))
               ? UnchangedOr<Expr>(Unchanged())
               : UnchangedOr<Expr>(std::move(mutated));
  }
  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    auto res = ExprMutator::Mutate_(op, mode);
    PrimExpr mutated = res.IsUnchanged() ? ffi::GetRef<PrimExpr>(op)
                                         : std::move(res).ValueUnchecked();
    const TensorLoadObj *load = mutated.as<TensorLoadObj>();
    if (load != nullptr) {
      if (auto op_ty = load->ty.as<PrimType>();
          op_ty.has_value() && op_ty->IsFixedLengthVector()) {
        bool all_scalar_idx = std::all_of(
            load->indices.begin(), load->indices.end(),
            [](const PrimExpr &idx) { return idx.ty().IsScalar(); });
        if (all_scalar_idx) {
          auto copy = ffi::make_object<TensorLoadObj>(*load);
          copy->ty = ElementOf(*op_ty);
          return PrimExpr(std::move(copy));
        }
      }
    }
    return mutated.same_as(ffi::GetRef<PrimExpr>(op))
               ? UnchangedOr<PrimExpr>(Unchanged())
               : UnchangedOr<PrimExpr>(std::move(mutated));
  }
};

// SafeMemChecker for a TensorLoad/TensorStore node:
// 1. Identify TensorLoad and TensorStore nodes.
// 2. For each index, compare against the tensor's shape.
//    If the index might exceed the shape (upper bound too large),
//    log a warning (local/shared) or collect runtime guard (global).
struct SafeMemChecker : public StmtExprVisitor {
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  bool disable_oob_warning = false;

  SafeMemChecker(sym::AnalyzerObj *analyzer, bool recursively_collect_conds)
      : analyzer_(analyzer),
        recursively_collect_conds_(recursively_collect_conds) {
    disable_oob_warning = tvm::transform::PassContext::Current()
                              ->GetConfig<bool>(kDisableOutOfBoundWarning)
                              .value_or(true);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      CheckBufferIndices(tv.value(), op->indices, /*is_load=*/true,
                         !disable_oob_warning && !IsGlobalBuffer(tv.value()));
    }
    if (recursively_collect_conds_) {
      return StmtExprVisitor::Visit_(op);
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (!op->op.same_as(tl::access_ptr())) {
      return StmtExprVisitor::Visit_(op);
    }

    ICHECK_EQ(op->args.size(), 3U)
        << "tl.access_ptr expects 3 arguments, but got " << op->args;
    int rw_mask = GetConstAccessMask(op->args[2].as_or_throw<PrimExpr>());
    bool is_load = (rw_mask & kAccessRead) != 0;

    if (const auto *base_load = op->args[0].as<TensorLoadObj>()) {
      TensorVar tv = base_load->source.as_or_throw<TensorVar>();
      CheckBufferIndices(tv, base_load->indices, is_load,
                         !disable_oob_warning && !IsGlobalBuffer(tv));

      if (recursively_collect_conds_) {
        for (const PrimExpr &index : base_load->indices) {
          if (auto intr = Visit(index))
            return intr;
        }
        if (auto intr = Visit(op->args[1]))
          return intr;
        if (auto intr = Visit(op->args[2]))
          return intr;
      }
      return std::nullopt;
    }

    // Form 2: native pointer expr (tensor_data_ptr, ptr_byte_offset, etc.)
    UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
    if (unpacked.var.has_value()) {
      if (auto tv_opt = unpacked.var.value().as<TensorVar>()) {
        TensorVar tv = tv_opt.value();
        PrimExpr offset = unpacked.has_byte_offset
                              ? analyzer_->Simplify(ByteOffsetToElemOffset(
                                    unpacked.byte_offset, tv.dtype()))
                              : MakeZero(tv.ty()->DefaultIndexType());
        PrimExpr flat_size = ComputeFlatShapeSize(tv.shape());
        CheckTensorIndices(tv, Array<PrimExpr>{flat_size},
                           Array<PrimExpr>{offset}, is_load,
                           !disable_oob_warning && !IsGlobalBuffer(tv));
      }
    }
    if (recursively_collect_conds_) {
      if (auto intr = Visit(op->args[0]))
        return intr;
      if (auto intr = Visit(op->args[1]))
        return intr;
      if (auto intr = Visit(op->args[2]))
        return intr;
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      CheckBufferIndices(tv.value(), op->indices, /*is_load=*/false,
                         !disable_oob_warning && !IsGlobalBuffer(tv.value()));
    }
    if (recursively_collect_conds_) {
      return StmtExprVisitor::Visit_(op);
    }
    return std::nullopt;
  }

  // Helper function to store a bounds predicate as scalar Bool(1) conditions.
  void PushCondition(const PrimExpr &cond) {
    if (cond.ty().IsScalar()) {
      ICHECK(cond.ty() == PrimType::Bool())
          << "condition is not a boolean: " << cond;
      PushScalarCondition(cond);
      return;
    }
    PrimExpr simplified = analyzer_->Simplify(cond);
    ICHECK(simplified.ty().IsFixedLengthVector() && IsBoolType(simplified.ty()))
        << "condition is not a fixed-length boolean vector: " << simplified;
    int lanes = simplified.ty().lanes();
    for (int lane = 0; lane < lanes; lane++) {
      auto scalarizer = make_object<VectorLaneScalarizer>(lane);
      PrimExpr scalar = analyzer_->Simplify(
          scalarizer->Mutate(simplified, InplaceMode::kDisallow)
              .ValueOrUnchanged(simplified));
      ICHECK(scalar.ty() == PrimType::Bool())
          << "scalarized condition is not a boolean: " << scalar;
      PushScalarCondition(scalar);
    }
  }

  // Keep only predicates that still need a runtime guard.
  void PushScalarCondition(const PrimExpr &cond) {
    try {
      if (analyzer_->CanProve(cond, sym::ProofStrength::kSymbolicBound)) {
        return;
      }
    } catch (const std::exception &) {
      // Keep the runtime guard if proving fails.
    }
    conditions_.push_back(cond);
  }

  void CheckBufferIndices(const TensorVar &buffer,
                          const Array<PrimExpr> &indices, bool is_load,
                          bool throw_warning) {
    CheckTensorIndices(buffer, buffer.shape(), indices, is_load, throw_warning);
  }

  // Check each index against explicit shape dimensions (allows flat 1D checks
  // for Form 2 tl.access_ptr without fabricating a synthetic TensorVar).
  void CheckTensorIndices(const TensorVar &buffer, const Array<PrimExpr> &shape,
                          const Array<PrimExpr> &indices, bool is_load,
                          bool throw_warning) {
    (void)is_load;
    if (indices.size() != shape.size()) {
      LOG(WARNING) << "Buffer access dimension mismatch: indices size ("
                   << indices.size() << ") vs. shape size (" << shape.size()
                   << ")";
      return;
    }

    for (size_t i = 0; i < indices.size(); i++) {
      PrimExpr index = indices[i];
      PrimExpr shape_dim = shape[i];

      bool is_index_constant = true;
      ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
          index,
          [&](const VarObj *,
              TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
            if (kind == kTVMFFIDefRegionKindNone) {
              is_index_constant = false;
              return ffi::WalkResult::Interrupt();
            }
            return ffi::WalkResult::Advance();
          },
          [&](const TensorLoadObj *) -> ffi::Expected<ffi::WalkResult> {
            is_index_constant = false;
            return ffi::WalkResult::Interrupt();
          });
      if (is_index_constant) {
        continue;
      }

      // Shared/local warning checks are best-effort only. Some swizzled
      // indices generated by tile-op lowering contain floor-div/mod and
      // bitwise arithmetic that the interval analyzer cannot robustly handle.
      if (throw_warning && HasAnalyzerFragilePattern(index)) {
        continue;
      }

      PrimExpr upper_bound_cond = index < shape_dim;
      bool can_prove_upper = false;
      try {
        can_prove_upper = analyzer_->CanProve(
            upper_bound_cond, sym::ProofStrength::kSymbolicBound);
      } catch (const std::exception &) {
        can_prove_upper = false;
      }

      if (!can_prove_upper) {
        sym::ConstIntBound index_bound = analyzer_->const_int_bound(index);
        sym::ConstIntBound shape_bound = analyzer_->const_int_bound(shape_dim);
        if (index_bound.defined() && shape_bound.defined() &&
            index_bound->max_value < shape_bound->min_value) {
          can_prove_upper = true;
        }
      }

      if (!can_prove_upper) {
        if (throw_warning) {
          LOG(WARNING) << "Index access may exceed buffer bounds: " << index
                       << " >= " << shape_dim
                       << "; Buffer name: " << buffer->name;
        }
        if (IsGlobalBuffer(buffer)) {
          PushCondition(upper_bound_cond);
        }
      }

      PrimExpr lower_bound_cond = index >= 0;
      bool can_prove_lower = false;
      try {
        can_prove_lower = analyzer_->CanProve(
            lower_bound_cond, sym::ProofStrength::kSymbolicBound);
      } catch (const std::exception &) {
        can_prove_lower = false;
      }

      if (!can_prove_lower) {
        sym::ConstIntBound index_bound = analyzer_->const_int_bound(index);
        if (index_bound.defined() && index_bound->min_value >= 0) {
          can_prove_lower = true;
        }
      }

      if (!can_prove_lower) {
        if (throw_warning) {
          LOG(WARNING) << "Index access may be negative: " << index << " < 0"
                       << "; Buffer name: " << buffer->name;
        }
        if (IsGlobalBuffer(buffer)) {
          PushCondition(lower_bound_cond);
        }
      }
    }
  }

  static bool HasAnalyzerFragilePattern(const PrimExpr &expr) {
    bool fragile = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        expr,
        [&](const prim::FloorDivObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::FloorModObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::DivObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::ModObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::BitwiseAndObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::BitwiseOrObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::BitwiseXorObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::LShiftObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        },
        [&](const prim::RShiftObj *) -> ffi::Expected<ffi::WalkResult> {
          fragile = true;
          return ffi::WalkResult::Interrupt();
        });
    return fragile;
  }

  Array<PrimExpr> GetConditions() const { return conditions_; }

private:
  Array<PrimExpr> conditions_;
  sym::AnalyzerObj *analyzer_;
  bool recursively_collect_conds_;
};

class SafeMemorysRewriter : public StmtExprMutatorWithConstraintContext {
public:
  using StmtExprMutatorWithConstraintContext::Mutate;
  using StmtExprMutatorWithConstraintContext::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    auto substituter = make_object<SafeMemorysRewriter>();
    substituter->AddParamConstraints(f);
    for (const Var &param : f->params) {
      if (auto tv = param.as<TensorVar>()) {
        substituter->var_to_tensor_.Set(param, tv.value());
      }
    }
    if (f->attrs.defined()) {
      substituter->RegisterSafeValueMap(f->attrs->dict);
    }
    auto body_res = substituter->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  }

private:
  struct AccessPtrInfo {
    TensorVar buffer{UnsafeInit{}};
    TensorLoad base_load{UnsafeInit{}};
    Array<PrimExpr> check_shape;
    Array<PrimExpr> check_indices;
    PrimExpr rw_mask{UnsafeInit{}};
  };

  void RegisterSafeValueMap(const Map<String, Any> &attrs) {
    if (auto raw = attrs.Get(attr::kSafeValueMap)) {
      auto map = raw.value().as<Map<Var, PrimExpr>>();
      ICHECK(map.has_value())
          << "Expected " << attr::kSafeValueMap
          << " to be Map<Var, PrimExpr>, got " << raw.value().GetTypeKey();
      for (const auto &[var, safe_value] : map.value()) {
        annotated_safe_value_by_var_.Set(var, safe_value);
        if (auto tv = var.as<TensorVar>()) {
          var_to_tensor_.Set(var, tv.value());
        }
      }
    }
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode mode) final {
    if (auto tv = op->var.as<TensorVar>()) {
      var_to_tensor_.Set(op->var, tv.value());
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    if (op->attrs.defined()) {
      RegisterSafeValueMap(op->attrs->dict);
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(op, mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    if (op->op.same_as(tl::access_ptr())) {
      return VisitAccessPtrCall(op);
    }

    Expr orig = GetRef<Expr>(op);
    Expr expr = StmtExprMutatorWithConstraintContext::Mutate_(op, mode)
                    .ValueOrUnchanged(orig);
    auto unchanged_or_expr = [&]() -> UnchangedOr<Expr> {
      return expr.same_as(orig) ? UnchangedOr<Expr>(Unchanged())
                                : UnchangedOr<Expr>(std::move(expr));
    };
    const auto *call_node = expr.as<CallObj>();
    if (call_node == nullptr || !call_node->op.as<OpObj>()) {
      return unchanged_or_expr();
    }
    Call call = expr.as_or_throw<Call>();
    Op call_op = call->op.as_or_throw<Op>();
    auto call_dtype_opt = call->ty.as<PrimType>();
    if (!IsAtomicOp(call_op) || IsHandleType(call->ty) ||
        !call_dtype_opt.has_value()) {
      return unchanged_or_expr();
    }
    PrimType call_dtype = call_dtype_opt.value();

    Array<PrimExpr> conditions = CollectCallAccessPtrConditions(call);
    if (conditions.empty()) {
      return unchanged_or_expr();
    }

    std::optional<AccessPtrInfo> fallback_ptr =
        TryGetAccessPtrInfo(call->args[0]);
    if (!fallback_ptr.has_value()) {
      return unchanged_or_expr();
    }

    PrimExpr safe_value = GetSafeValue(fallback_ptr->buffer);
    // Cast preserves the lane count, so vector-returning atomics need their
    // scalar buffer fallback broadcast before any element-type conversion.
    if (safe_value.ty().lanes() != call_dtype.lanes()) {
      ICHECK(safe_value.ty().IsScalar() && call_dtype.IsFixedLengthVector())
          << "Cannot adapt safe value " << safe_value << " with dtype "
          << safe_value.ty() << " to atomic return dtype " << call_dtype;
      safe_value = prim::Broadcast(safe_value, call_dtype.lanes());
    }
    if (safe_value.ty() != call_dtype) {
      safe_value = prim::Cast(call_dtype, safe_value);
    }
    safe_value = GetSyncedAnalyzer()->Simplify(safe_value);
    return Expr(if_then_else(CombineConditions(conditions),
                             call.as_or_throw<PrimExpr>(), safe_value));
  }

  Expr VisitAccessPtrCall(const CallObj *op) {
    ICHECK_EQ(op->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (base, extent, rw_mask)";
    Expr new_base =
        op->args[0].as<TensorLoadObj>() != nullptr
            ? Expr(detail::VisitAccessPtrBase(
                  op->args[0],
                  [this](const PrimExpr &expr) -> PrimExpr {
                    return this->Mutate(expr, InplaceMode::kDisallow)
                        .ValueOrUnchanged(expr);
                  }))
            : Mutate(op->args[0], InplaceMode::kDisallow)
                  .ValueOrUnchanged(op->args[0]);
    Array<Expr> args{
        std::move(new_base),
        Mutate(op->args[1], InplaceMode::kDisallow)
            .ValueOrUnchanged(op->args[1]),
        Mutate(op->args[2], InplaceMode::kDisallow)
            .ValueOrUnchanged(op->args[2]),
    };
    return Call(op->ty, op->op, std::move(args), op->attrs, op->ty_args,
                op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    PrimExpr orig = GetRef<PrimExpr>(op);
    TensorLoad load = StmtExprMutatorWithConstraintContext::Mutate_(op, mode)
                          .ValueOrUnchanged(orig)
                          .as_or_throw<TensorLoad>();

    // For Load/Store, we only check the current node, not its children,
    // since the rewriter recursively visits children.
    auto checker =
        make_object<SafeMemChecker>(GetSyncedAnalyzer(),
                                    /*recursively_collect_conds=*/false);
    checker->Visit(load);
    Array<PrimExpr> conditions = checker->GetConditions();

    if (conditions.empty()) {
      return load.same_as(orig) ? UnchangedOr<PrimExpr>(Unchanged())
                                : UnchangedOr<PrimExpr>(std::move(load));
    }

    TensorVar tv = load->source.as_or_throw<TensorVar>();
    PrimExpr safe_value = GetSafeValue(tv);
    PrimType load_ty = load.ty();
    if (safe_value.ty().lanes() != load_ty.lanes()) {
      if (safe_value.ty().IsScalar() && load_ty.IsFixedLengthVector()) {
        safe_value = prim::Broadcast(safe_value, load_ty.lanes());
      }
    }
    if (safe_value.ty() != load_ty) {
      safe_value = prim::Cast(load_ty, safe_value);
    }

    // For loading, we can always use safe value if the access is out of
    // bounds. Flattening reverses the evaluation order of the legacy nested
    // guards, so only do it when every condition is pure and total.
    if (CanFlattenConditions(conditions)) {
      return if_then_else(CombineConditions(conditions), load, safe_value,
                          load->loc);
    }
    PrimExpr guarded = load;
    for (const PrimExpr &condition : conditions) {
      guarded = if_then_else(condition, guarded, safe_value, load->loc);
    }
    return guarded;
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op, InplaceMode mode) final {
    Stmt orig = GetRef<Stmt>(op);
    TensorStore store = StmtExprMutatorWithConstraintContext::Mutate_(op, mode)
                            .ValueOrUnchanged(orig)
                            .as_or_throw<TensorStore>();

    auto checker =
        make_object<SafeMemChecker>(GetSyncedAnalyzer(),
                                    /*recursively_collect_conds=*/false);
    checker->Visit(store);
    Array<PrimExpr> conditions = checker->GetConditions();

    if (conditions.empty()) {
      return store.same_as(orig) ? UnchangedOr<Stmt>(Unchanged())
                                 : UnchangedOr<Stmt>(std::move(store));
    }

    // If a store is out of bounds, skip the corresponding stmt directly.
    if (CanFlattenConditions(conditions)) {
      return If(CombineConditions(conditions), SeqStmt(store), std::nullopt,
                store->loc);
    }
    Stmt guarded = store;
    for (const PrimExpr &condition : conditions) {
      guarded =
          If(condition, SeqStmt(std::move(guarded)), std::nullopt, store->loc);
    }
    return guarded;
  }

  bool IsAtomicOp(const Op &op) const {
    return op.same_as(atomic_add_elem_op()) ||
           op.same_as(atomic_add_ret_elem_op()) ||
           op.same_as(atomic_addx2_elem_op()) ||
           op.same_as(atomic_addx2_ret_elem_op()) ||
           op.same_as(atomic_addx4_elem_op()) ||
           op.same_as(atomic_addx4_ret_elem_op()) ||
           op.same_as(atomic_load_elem_op()) ||
           op.same_as(atomic_store_elem_op()) ||
           op.same_as(atomic_max_elem_op()) ||
           op.same_as(atomic_max_ret_elem_op()) ||
           op.same_as(atomic_min_elem_op()) ||
           op.same_as(atomic_min_ret_elem_op());
  }

  bool IsCPAsyncOp(const Op &op) const {
    return op.same_as(tl::ptx_cp_async());
  }

  static constexpr int kCPAsyncDstPtrArg = 0;
  static constexpr int kCPAsyncSrcPtrArg = 1;

  std::optional<AccessPtrInfo> TryGetAccessPtrInfo(const Expr &expr) {
    const auto *ptr_call = expr.as<CallObj>();
    if (ptr_call == nullptr) {
      return std::nullopt;
    }

    if (ptr_call->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(ptr_call->args.size(), 3U)
          << "tl.access_ptr expects 3 arguments, but got " << ptr_call->args;
      if (const auto *base_load_node = ptr_call->args[0].as<TensorLoadObj>()) {
        TensorLoad base_load = GetRef<TensorLoad>(base_load_node);
        TensorVar tv = base_load->source.as_or_throw<TensorVar>();
        return AccessPtrInfo{
            tv,
            base_load,
            tv.shape(),
            base_load->indices,
            ptr_call->args[2].as_or_throw<PrimExpr>(),
        };
      }

      // Form 2: native pointer expr (tensor_data_ptr, ptr_byte_offset, etc.)
      UnpackedPointerExpr unpacked = UnpackPointerExpr(ptr_call->args[0]);
      ICHECK(unpacked.var.has_value())
          << "tl.access_ptr base must resolve to a Var, but got "
          << ptr_call->args[0];
      Var buffer_var = unpacked.var.value();
      TensorVar tv{UnsafeInit{}};
      if (auto direct_tv = buffer_var.as<TensorVar>()) {
        tv = direct_tv.value();
      } else {
        auto registered = var_to_tensor_.Get(buffer_var);
        ICHECK(registered.has_value())
            << "Buffer data var " << buffer_var
            << " is not registered in var_to_tensor_.";
        tv = registered.value();
      }
      PrimExpr offset =
          unpacked.has_byte_offset
              ? GetSyncedAnalyzer()->Simplify(
                    ByteOffsetToElemOffset(unpacked.byte_offset, tv.dtype()))
              : MakeZero(tv.ty()->DefaultIndexType());
      PrimExpr flat_size = ComputeFlatShapeSize(tv.shape());
      Array<PrimExpr> store_indices = DelinearizeOffset(offset, tv.shape());
      return AccessPtrInfo{
          tv,
          TensorLoad(tv, std::move(store_indices), ptr_call->loc),
          Array<PrimExpr>{flat_size},
          Array<PrimExpr>{offset},
          ptr_call->args[2].as_or_throw<PrimExpr>(),
      };
    }

    return std::nullopt;
  }

  AccessPtrInfo GetRequiredAccessPtrInfo(const Expr &expr,
                                         const char *context) {
    std::optional<AccessPtrInfo> info = TryGetAccessPtrInfo(expr);
    ICHECK(info.has_value())
        << context << " expects tl.access_ptr, got " << expr;
    return info.value();
  }

  Array<PrimExpr> CollectAccessPtrConditions(const Expr &expr,
                                             int required_mask) {
    Array<PrimExpr> conditions;
    std::optional<AccessPtrInfo> info = TryGetAccessPtrInfo(expr);
    if (!info.has_value() || !AccessMaskMayUse(info->rw_mask, required_mask)) {
      return conditions;
    }

    auto checker =
        make_object<SafeMemChecker>(GetSyncedAnalyzer(),
                                    /*recursively_collect_conds=*/false);
    bool is_load = (GetConstAccessMask(info->rw_mask) & kAccessRead) != 0;
    checker->CheckTensorIndices(info->buffer, info->check_shape,
                                info->check_indices, is_load,
                                /*throw_warning=*/false);
    return checker->GetConditions();
  }

  Array<PrimExpr> CollectCallAccessPtrConditions(const Call &call) {
    Array<PrimExpr> conditions;
    for (const Expr &arg : call->args) {
      for (const PrimExpr &cond :
           CollectAccessPtrConditions(arg, kAccessReadWrite)) {
        conditions.push_back(cond);
      }
    }
    return conditions;
  }

  bool NeedsEvaluateBoundaryCheck(const Call &call) const {
    return call->op.same_as(tirx::call_extern_op()) ||
           (call->op.as<OpObj>() && IsAtomicOp(call->op.as_or_throw<Op>()));
  }

  Array<PrimExpr> CollectCPAsyncConditions(const Call &call) {
    ICHECK_GE(call->args.size(), 3U)
        << "cp.async expects at least 3 arguments, but got " << call->args;
    Array<PrimExpr> conditions;
    AccessPtrInfo src_info =
        GetRequiredAccessPtrInfo(call->args[kCPAsyncSrcPtrArg], "cp.async");
    if (!AccessMaskMayUse(src_info.rw_mask, kAccessRead)) {
      return conditions;
    }

    auto checker =
        make_object<SafeMemChecker>(GetSyncedAnalyzer(),
                                    /*recursively_collect_conds=*/false);
    checker->CheckTensorIndices(src_info.buffer, src_info.check_shape,
                                src_info.check_indices,
                                /*is_load=*/true, /*throw_warning=*/false);
    return checker->GetConditions();
  }

  TensorVar GetCPAsyncSourceBuffer(const Call &call) {
    ICHECK_GE(call->args.size(), 3U)
        << "cp.async expects at least 3 arguments, but got " << call->args;
    AccessPtrInfo src_info =
        GetRequiredAccessPtrInfo(call->args[kCPAsyncSrcPtrArg], "cp.async");
    return src_info.buffer;
  }

  bool CanFlattenConditions(const Array<PrimExpr> &conditions) const {
    for (const PrimExpr &condition : conditions) {
      ICHECK(condition.ty() == PrimType::Bool())
          << "Safe-memory condition must be a scalar boolean, but got "
          << condition.ty() << ": " << condition;

      if (SideEffect(condition) > CallEffectKind::kPure) {
        return false;
      }

      bool is_total = true;
      ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
          condition,
          [&](const CallObj *) -> ffi::Expected<ffi::WalkResult> {
            is_total = false;
            return ffi::WalkResult::Interrupt();
          },
          [&](const TensorLoadObj *) -> ffi::Expected<ffi::WalkResult> {
            is_total = false;
            return ffi::WalkResult::Interrupt();
          },
          [&](const prim::DivObj *) -> ffi::Expected<ffi::WalkResult> {
            is_total = false;
            return ffi::WalkResult::Interrupt();
          },
          [&](const prim::ModObj *) -> ffi::Expected<ffi::WalkResult> {
            is_total = false;
            return ffi::WalkResult::Interrupt();
          },
          [&](const prim::FloorDivObj *) -> ffi::Expected<ffi::WalkResult> {
            is_total = false;
            return ffi::WalkResult::Interrupt();
          },
          [&](const prim::FloorModObj *) -> ffi::Expected<ffi::WalkResult> {
            is_total = false;
            return ffi::WalkResult::Interrupt();
          });
      if (!is_total) {
        return false;
      }
    }
    return true;
  }

  Optional<PrimExpr> CombineConditionsFrom(const Array<PrimExpr> &conditions,
                                           size_t i, AnalyzerContext *ana) {
    if (i == conditions.size()) {
      return std::nullopt;
    }

    PrimExpr condition = conditions[i];
    bool implied = false;
    try {
      implied = ana->CanProve(condition, sym::ProofStrength::kSymbolicBound);
    } catch (const std::exception &) {
      // Keep the runtime guard if proving fails.
    }
    if (implied) {
      return CombineConditionsFrom(conditions, i + 1, ana);
    }

    auto guard = ana->WithConstraint(condition);
    Optional<PrimExpr> rest = CombineConditionsFrom(conditions, i + 1, ana);
    return rest.has_value() ? prim::And(condition, rest.value()) : condition;
  }

  PrimExpr CombineConditions(const Array<PrimExpr> &conditions) {
    ICHECK(!conditions.empty());
    for (const PrimExpr &condition : conditions) {
      ICHECK(condition.ty() == PrimType::Bool())
          << "Safe-memory condition must be a scalar boolean, but got "
          << condition.ty() << ": " << condition;
    }
    AnalyzerContext local_ana(constraints);
    Optional<PrimExpr> combined =
        CombineConditionsFrom(conditions, 0, &local_ana);
    ICHECK(combined.has_value());
    return local_ana.Simplify(combined.value());
  }

  Optional<PrimExpr> GetCPAsyncPredicate(const Call &call) const {
    if (call->args.size() >= 4U) {
      return call->args[3].as_or_throw<PrimExpr>();
    }
    return std::nullopt;
  }

  Stmt RewriteCPAsync(const Evaluate &evaluate, const Call &call,
                      const Array<PrimExpr> &conditions) {
    if (conditions.empty()) {
      return evaluate;
    }

    ICHECK_GE(call->args.size(), 3U)
        << "cp.async expects at least 3 arguments, but got " << call->args;
    AccessPtrInfo dst_info =
        GetRequiredAccessPtrInfo(call->args[kCPAsyncDstPtrArg], "cp.async");
    TensorVar src_buffer = GetCPAsyncSourceBuffer(call);

    PrimExpr combined = CombineConditions(conditions);
    Optional<PrimExpr> existing_predicate = GetCPAsyncPredicate(call);

    PrimExpr safe_value = GetSafeValue(src_buffer);
    PrimType dst_dtype = dst_info.buffer.dtype();
    if (safe_value.ty() != dst_dtype) {
      safe_value = prim::Cast(dst_dtype, safe_value);
    }
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    safe_value = ana->Simplify(safe_value);

    // Hardware zero-fill requires an all-zero bit pattern.
    if (IsZeroBitPattern(safe_value)) {
      PrimExpr predicate =
          existing_predicate.has_value()
              ? ana->Simplify(prim::And(existing_predicate.value(), combined))
              : combined;
      Array<Expr> new_args{call->args[0], call->args[1], call->args[2],
                           predicate};
      return Evaluate(Call(call->ty, call->op, std::move(new_args), call->attrs,
                           call->ty_args, call->loc),
                      evaluate->loc);
    }

    Stmt else_case =
        TensorStore(dst_info.base_load->source, dst_info.base_load->indices,
                    safe_value, evaluate->loc);
    return If(combined, SeqStmt(evaluate), SeqStmt(std::move(else_case)),
              evaluate->loc);
  }

  Stmt WrapEvaluateWithConditions(const Evaluate &evaluate,
                                  const Array<PrimExpr> &conditions) {
    if (conditions.empty()) {
      return evaluate;
    }
    Stmt evaluate_with_conditions = evaluate;
    for (const PrimExpr &cond : conditions) {
      evaluate_with_conditions =
          If(cond, SeqStmt(std::move(evaluate_with_conditions)), std::nullopt,
             evaluate->loc);
    }
    return evaluate_with_conditions;
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op, InplaceMode mode) final {
    (void)mode;
    Evaluate evaluate = GetRef<Evaluate>(op);

    if (const auto *call_node = op->value.as<CallObj>()) {
      Call call = GetRef<Call>(call_node);
      if (call->op.as<OpObj>() && IsCPAsyncOp(call->op.as_or_throw<Op>())) {
        Array<PrimExpr> conditions = CollectCPAsyncConditions(call);
        if (conditions.empty()) {
          // Fallback when we cannot recover the underlying buffer access
          // directly from the access_ptr arguments.
          auto checker =
              make_object<SafeMemChecker>(GetSyncedAnalyzer(),
                                          /*recursively_collect_conds=*/true);
          checker->Visit(call);
          conditions = checker->GetConditions();
        }
        return RewriteCPAsync(evaluate, call, conditions);
      }

      if (NeedsEvaluateBoundaryCheck(call)) {
        // For side-effect calls (extern/atomic), recursively collect
        // conditions from all children. We avoid rewriting TensorLoad in call
        // arguments directly to prevent nullptr issues in downstream lowering.
        auto checker =
            make_object<SafeMemChecker>(GetSyncedAnalyzer(),
                                        /*recursively_collect_conds=*/true);
        checker->Visit(call);
        Array<PrimExpr> conditions = checker->GetConditions();
        return WrapEvaluateWithConditions(evaluate, conditions);
      }
    }

    return Unchanged();
  }

  PrimExpr GetSafeValue(const TensorVar &buffer) const {
    if (auto val = annotated_safe_value_by_var_.Get(buffer)) {
      return val.value();
    }
    return MakeZero(buffer.dtype());
  }

  Map<Var, TensorVar> var_to_tensor_;
  Map<Var, PrimExpr> annotated_safe_value_by_var_;
};

} // namespace

tvm::transform::Pass LegalizeSafeMemoryAccess() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    bool disable_safe_memory_legalize =
        ctx->GetConfig<bool>(kDisableSafeMemoryLegalize).value_or(false);
    if (disable_safe_memory_legalize) {
      return f;
    }
    return SafeMemorysRewriter::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LegalizeSafeMemoryAccess");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LegalizeSafeMemoryAccess",
                        LegalizeSafeMemoryAccess);
}

} // namespace tl
} // namespace tvm
