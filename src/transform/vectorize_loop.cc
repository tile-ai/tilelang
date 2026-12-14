/*!
 * \file vectorize_loop.cc
 * \brief Loop vectorizer as in Halide pipeline, built on tl::Vectorizer and
 *        common/loop_vectorization_utils.h with TileLang atomic/access_ptr/
 *        cp.async vectorization extensions.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/utils.h"
#include "backend/common/target_utils.h"
#include "common/access_ptr_utils.h"
#include "common/loop_vectorization_utils.h"
#include "loop_vectorize.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

inline Op GetVectorizedAtomicOp(int vector_size) {
  switch (vector_size) {
    case 4:
      return atomic_addx4_elem_op();
    case 2:
      return atomic_addx2_elem_op();
    default:
      return atomic_add_elem_op();
  }
}

bool ContainsVScaleCall(const PrimExpr &expr) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (call->op.same_as(prim::vscale_op())) {
          found = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

bool TargetHasSVE(const Optional<Target> &target) {
  if (!target.has_value()) {
    return false;
  }
  return target.value()->GetAttr<bool>("has_sve").value_or(false);
}

// Check if a vectorized loop body contains TileLang-specific intrinsics that
// need custom vectorization rules beyond the shared tl::Vectorizer.
bool HasTileLangSpecialVectorizeOps(const Stmt &body) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (call->op.same_as(atomic_add_elem_op()) ||
            call->op.same_as(tirx::address_of_op()) ||
            call->op.same_as(tl::access_ptr()) ||
            call->op.same_as(tl::ptx_cp_async())) {
          found = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

/*!
 * \brief TileLang loop vectorizer extending the shared vectorization helpers
 *        in common/loop_vectorization_utils.h with atomic_add, address_of,
 *        access_ptr, and ptx_cp_async widening plus whole-body
 *        scalarization fallback.
 */
class TLVectorizer : public tirx::StmtExprMutator {
 public:
  using tirx::StmtExprMutator::Mutate;
  using tirx::StmtExprMutator::Mutate_;

  static Stmt Vectorize(const PrimVar &var, const PrimExpr &var_lanes,
                        const SeqStmt &body, const Optional<Target> &target) {
    // Fast path: when no TileLang-specific intrinsics appear in the body,
    // check if whole-body vectorization succeeds via TLVectorizer or shared
    // tl::Vectorizer.
    if (!HasTileLangSpecialVectorizeOps(body)) {
      tl::Vectorizer shared_vec(var, var_lanes);
      return shared_vec(body);
    }
    auto vec = ffi::make_object<TLVectorizer>(var, var_lanes, target);
    Stmt vec_stmt =
        vec->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
    if (vec->need_scalarize_) {
      return vec->Scalarize(body);
    }
    return vec_stmt;
  }

  TLVectorizer(PrimVar var, PrimExpr var_lanes, Optional<Target> target)
      : var_(std::move(var)),
        var_lanes_(std::move(var_lanes)),
        ramp_(prim::Ramp(MakeZero(var_.ty()), MakeOne(var_.ty()), var_lanes_)),
        target_(std::move(target)) {}

  UnchangedOr<Any> Mutate(AnyView value,
                          InplaceMode inplace_mode = InplaceMode::kDisallow) final {
    if (need_scalarize_) {
      return ffi::Unchanged();
    }
    return tirx::StmtExprMutator::Mutate(value, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::AddObj *op,
                                InplaceMode inplace_mode) final {
    return AddSubVec(
        op, [](PrimExpr a, PrimExpr b) { return std::move(a) + std::move(b); },
        inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::SubObj *op,
                                InplaceMode inplace_mode) final {
    return AddSubVec(
        op, [](PrimExpr a, PrimExpr b) { return std::move(a) - std::move(b); },
        inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::MulObj *op,
                                InplaceMode inplace_mode) final {
    PrimExpr a = Mutate(op->a, inplace_mode).ValueOrUnchanged(op->a);
    PrimExpr b = Mutate(op->b, inplace_mode).ValueOrUnchanged(op->b);
    if (a.same_as(op->a) && b.same_as(op->b)) {
      return ffi::Unchanged();
    }
    bool is_vec_a = IsVectorType(a.ty());
    bool is_vec_b = IsVectorType(b.ty());
    if (is_vec_a && is_vec_b) {
      ICHECK(a.ty().IsScalableVector() == b.ty().IsScalableVector())
          << "Fixed length and scalable vectors can't be mixed in "
             "multiplication.";
    }
    if (is_vec_a || is_vec_b) {
      const prim::RampObj *b_ramp = b.as<prim::RampObj>();
      const prim::RampObj *a_ramp = a.as<prim::RampObj>();
      if (a_ramp && b.ty().IsScalar() && analyzer_->CanProve(b > 0)) {
        return prim::Ramp(a_ramp->base * b, a_ramp->stride * b, a_ramp->lanes,
                          op->loc);
      }
      if (b_ramp && a.ty().IsScalar() && analyzer_->CanProve(a > 0)) {
        return prim::Ramp(b_ramp->base * a, b_ramp->stride * a, b_ramp->lanes,
                          op->loc);
      }
      int max_lanes = std::max(GetLanesOrVScaleFactor(a.ty()),
                               GetLanesOrVScaleFactor(b.ty()));
      bool is_scalable =
          a.ty().IsScalableVector() || b.ty().IsScalableVector();
      return prim::Mul(BroadcastTo(std::move(a), max_lanes, is_scalable),
                       BroadcastTo(std::move(b), max_lanes, is_scalable),
                       op->loc);
    }
    return prim::Mul(std::move(a), std::move(b), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::DivObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::Div>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::ModObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::Mod>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::FloorDivObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::FloorDiv>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::FloorModObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::FloorMod>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::MinObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::Min>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::MaxObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::Max>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::EQObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::EQ>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::NEObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::NE>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::LTObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::LT>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::LEObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::LE>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::GTObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::GT>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::GEObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::GE>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::AndObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::And>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::OrObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::Or>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::LShiftObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::LShift>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::RShiftObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::RShift>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseAndObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::BitwiseAnd>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseOrObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::BitwiseOr>(op, m);
  }
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseXorObj *op,
                                InplaceMode m) final {
    return BinaryVec<prim::BitwiseXor>(op, m);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseNotObj *op,
                                InplaceMode m) final {
    auto a = Mutate(op->a, m);
    if (a.UnchangedOrSameAs(op->a)) return ffi::Unchanged();
    return prim::BitwiseNot(std::move(a).ValueOrUnchanged(op->a), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::NotObj *op,
                                InplaceMode m) final {
    auto a = Mutate(op->a, m);
    if (a.UnchangedOrSameAs(op->a)) return ffi::Unchanged();
    return !std::move(a).ValueOrUnchanged(op->a);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::RampObj *op,
                                InplaceMode m) final {
    PrimExpr base = Mutate(op->base, m).ValueOrUnchanged(op->base);
    PrimExpr stride = Mutate(op->stride, m).ValueOrUnchanged(op->stride);
    if (base.same_as(op->base) && stride.same_as(op->stride)) {
      return ffi::Unchanged();
    }
    ICHECK(!base.ty().IsScalableVector())
        << "Creating scalable vectors from existing vectors is not supported.";
    ICHECK(!stride.ty().IsScalableVector())
        << "Ramp stride with scalable dtype is not supported";
    if (base.ty().IsFixedLengthVector() && stride.ty().IsScalar()) {
      auto op_lanes_opt = AsConstInt(op->lanes);
      ICHECK(op_lanes_opt.has_value())
          << "Vectorizing over existing scalable vectors is not supported.";
      if (const auto *base_ramp = base.as<prim::RampObj>()) {
        auto base_lanes_opt = AsConstInt(base_ramp->lanes);
        ICHECK(base_lanes_opt.has_value());
        if (analyzer_->CanProve(
                base_ramp->stride ==
                stride * MakeConst(stride.ty(), *base_lanes_opt))) {
          return prim::Ramp(base_ramp->base, stride,
                            IntImm::Int32(*op_lanes_opt * *base_lanes_opt),
                            op->loc);
        }
      }
    }
    int lanes = std::max(base.ty().lanes(), stride.ty().lanes());
    base = BroadcastTo(std::move(base), lanes, false);
    stride = BroadcastTo(std::move(stride), lanes, false);
    Array<PrimExpr> elems;
    for (int i = 0; i < lanes; ++i) {
      elems.push_back(prim::Ramp(prim::Shuffle::ExtractElement(base, i),
                                 prim::Shuffle::ExtractElement(stride, i),
                                 op->lanes));
    }
    return prim::Shuffle::Concat(std::move(elems), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::BroadcastObj *op,
                                InplaceMode m) final {
    PrimExpr value = Mutate(op->value, m).ValueOrUnchanged(op->value);
    if (IsVectorType(value.ty())) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }
    if (value.same_as(op->value)) {
      return ffi::Unchanged();
    }
    return prim::Broadcast(std::move(value), op->lanes, op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::SelectObj *op,
                                InplaceMode m) final {
    PrimExpr cond = Mutate(op->condition, m).ValueOrUnchanged(op->condition);
    PrimExpr t = Mutate(op->true_value, m).ValueOrUnchanged(op->true_value);
    PrimExpr f = Mutate(op->false_value, m).ValueOrUnchanged(op->false_value);
    if (cond.same_as(op->condition) && t.same_as(op->true_value) &&
        f.same_as(op->false_value)) {
      return ffi::Unchanged();
    }
    if (const auto *bc = cond.as<prim::BroadcastObj>();
        bc != nullptr && bc->value.ty().IsScalar()) {
      cond = bc->value;
    }
    if (cond.ty().IsScalar()) {
      int lanes = std::max(GetLanesOrVScaleFactor(t.ty()),
                           GetLanesOrVScaleFactor(f.ty()));
      bool is_scalable =
          t.ty().IsScalableVector() || f.ty().IsScalableVector();
      return prim::Select(std::move(cond),
                          BroadcastTo(std::move(t), lanes, is_scalable),
                          BroadcastTo(std::move(f), lanes, is_scalable),
                          op->loc);
    }
    int lanes = std::max({GetLanesOrVScaleFactor(cond.ty()),
                          GetLanesOrVScaleFactor(t.ty()),
                          GetLanesOrVScaleFactor(f.ty())});
    bool is_scalable = cond.ty().IsScalableVector() ||
                       t.ty().IsScalableVector() || f.ty().IsScalableVector();
    return prim::Select(BroadcastTo(std::move(cond), lanes, is_scalable),
                        BroadcastTo(std::move(t), lanes, is_scalable),
                        BroadcastTo(std::move(f), lanes, is_scalable), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::CastObj *op,
                                InplaceMode m) final {
    PrimExpr value = Mutate(op->value, m).ValueOrUnchanged(op->value);
    if (value.same_as(op->value)) {
      return ffi::Unchanged();
    }
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    PrimType new_ty = WithLanesOrVScaleFactor(
        op_ty, GetLanesOrVScaleFactor(value.ty()),
        value.ty().IsScalableVector());
    return prim::Cast(new_ty, std::move(value), op->loc);
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return ffi::Unchanged();
    }
    if (op == var_.get()) {
      return ramp_;
    }
    auto it = let_var_map_.find(op);
    if (it != let_var_map_.end()) {
      return it->second;
    }
    return ffi::Unchanged();
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode m) final {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3 &&
        op->ty.as<PrimTypeObj>() != nullptr) {
      return MutateIfThenElseExpr_(op, m);
    }
    if (op->op.same_as(tirx::reinterpret_op()) && op->args.size() == 1 &&
        op->ty.as<PrimTypeObj>() != nullptr) {
      return MutateReinterpretExpr_(op, m);
    }
    if (op->op.same_as(tl_cast_op()) && !op->args.empty() &&
        op->ty.as<PrimTypeObj>() != nullptr) {
      return MutateAnnotatedCastExpr_(op, m);
    }
    if (op->op.same_as(atomic_add_elem_op())) {
      return MutateAtomicAddExpr_(op, m);
    }
    if (op->op.same_as(tirx::address_of_op())) {
      return MutateAddressOfCall_(op);
    }
    if (op->op.same_as(tl::access_ptr())) {
      return MutateTLAccessPtrCall_(op);
    }
    if (op->op.same_as(tl::ptx_cp_async())) {
      return MutatePTXCPAsyncExpr_(op, m);
    }

    auto optional_op = op->op.as<Op>();
    auto opt_prim_ty = op->ty.as<PrimType>();
    bool vectorizable = optional_op.has_value() && opt_prim_ty.has_value() &&
                        op_vectorizable_.get(optional_op.value(), false) &&
                        !opt_prim_ty.value().IsScalableVector();
    if (!vectorizable) {
      Array<Expr> new_args;
      new_args.reserve(op->args.size());
      bool changed = false;
      for (const Expr &arg : op->args) {
        if (auto pe = arg.as<PrimExpr>()) {
          PrimExpr new_arg = Mutate(pe.value(), m).ValueOrUnchanged(pe.value());
          if (IsVectorType(new_arg.ty())) {
            need_scalarize_ = true;
            return ffi::Unchanged();
          }
          if (!new_arg.same_as(pe.value())) changed = true;
          new_args.push_back(std::move(new_arg));
        } else {
          Expr new_arg = Mutate(arg, m).ValueOrUnchanged(arg);
          if (!new_arg.same_as(arg)) changed = true;
          new_args.push_back(std::move(new_arg));
        }
      }
      if (!changed) return ffi::Unchanged();
      return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                  op->loc);
    }
    int lane = 0;
    Array<PrimExpr> prim_args;
    prim_args.reserve(op->args.size());
    for (const Expr &arg : op->args) {
      prim_args.push_back(arg.as_or_throw<PrimExpr>());
    }
    Array<PrimExpr> new_prim_args = MutateArray(prim_args, &lane);
    if (prim_args.same_as(new_prim_args)) {
      return ffi::Unchanged();
    }
    Array<Expr> new_args;
    new_args.reserve(new_prim_args.size());
    for (const PrimExpr &a : new_prim_args) {
      new_args.push_back(a);
    }
    return Call(opt_prim_ty.value().WithLanes(lane), op->op,
                std::move(new_args), op->attrs, op->ty_args, op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode m) final {
    Array<PrimExpr> indices;
    indices.reserve(op->indices.size());
    bool changed = false;
    for (const PrimExpr &idx : op->indices) {
      PrimExpr new_idx = Mutate(idx, m).ValueOrUnchanged(idx);
      if (!new_idx.same_as(idx)) changed = true;
      indices.push_back(std::move(new_idx));
    }
    if (!changed) return ffi::Unchanged();
    return TensorLoad(op->source, std::move(indices), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode m) final {
    Array<PrimExpr> indices;
    indices.reserve(op->indices.size());
    bool indices_changed = false;
    for (const PrimExpr &idx : op->indices) {
      PrimExpr new_idx = Mutate(idx, m).ValueOrUnchanged(idx);
      if (!new_idx.same_as(idx)) indices_changed = true;
      indices.push_back(std::move(new_idx));
    }
    PrimExpr value = Mutate(op->value, m).ValueOrUnchanged(op->value);
    if (need_scalarize_ || (!indices_changed && value.same_as(op->value))) {
      return ffi::Unchanged();
    }
    TensorVar dest = op->dest.as_or_throw<TensorVar>();
    ICHECK(!dest.dtype().IsScalableVector())
        << "Vectorizing over scalable buffer elements is not supported in "
           "vectorizer.";
    int other_index_lanes = dest.dtype().lanes();
    for (size_t i = 0; i + 1 < indices.size(); ++i) {
      other_index_lanes *= indices[i].ty().lanes();
      ICHECK(!indices[i].ty().IsScalableVector())
          << "Only the last index can be scalable.";
    }
    PrimType last_index_dtype = indices.back().ty();
    int lanes_in_last_index = GetLanesOrVScaleFactor(last_index_dtype);
    int index_lanes = other_index_lanes * lanes_in_last_index;
    int value_dtype_lanes = GetLanesOrVScaleFactor(value.ty());
    bool is_last_index_scalable = last_index_dtype.IsScalableVector();
    int total_lanes = std::max(index_lanes, value_dtype_lanes);
    ICHECK_EQ(total_lanes % other_index_lanes, 0)
        << "When storing to buffer " << dest->name << ", cannot produce "
        << total_lanes
        << " lanes of storage location by changing the last index.";
    int last_index_lanes = total_lanes / other_index_lanes;
    indices.Set(indices.size() - 1,
                BroadcastTo(indices.back(), last_index_lanes,
                            is_last_index_scalable));
    return TensorStore(op->dest, std::move(indices),
                       BroadcastTo(std::move(value), total_lanes,
                                   is_last_index_scalable),
                       op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *op,
                                InplaceMode m) final {
    PrimExpr value = Mutate(op->value, m).ValueOrUnchanged(op->value);
    auto it = let_var_map_.find(op->var.get());
    if (it != let_var_map_.end()) {
      ICHECK(deep_equal_(it->second, value))
          << "Let cannot bind the same var to two different values";
    }
    if (GetLanesOrVScaleFactor(value.ty()) !=
        GetLanesOrVScaleFactor(op->value.ty())) {
      Var new_var = op->var.CopyWithDType(value.ty());
      let_var_map_.insert_or_assign(op->var.get(),
                                    new_var.as_or_throw<PrimExpr>());
      let_value_binding_.insert_or_assign(new_var.get(), value);
      PrimExpr body = Mutate(op->body, m).ValueOrUnchanged(op->body);
      return prim::Let(std::move(new_var), std::move(value), std::move(body),
                       op->loc);
    }
    let_var_map_.insert_or_assign(op->var.get(),
                                  op->var.as_or_throw<PrimExpr>());
    PrimExpr body = Mutate(op->body, m).ValueOrUnchanged(op->body);
    if (value.same_as(op->value) && body.same_as(op->body)) {
      return ffi::Unchanged();
    }
    return prim::Let(op->var, std::move(value), std::move(body), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode m) final {
    if (op->kind == ForKind::kVectorized) {
      LOG(WARNING) << "Detect vectorize inside vectorized loop, ignoring...";
    }
    ICHECK(prim::IsZero(op->begin));
    ICHECK(!IsVectorType(op->end.ty()));
    PrimExpr end = Mutate(op->end, m).ValueOrUnchanged(op->end);
    if (need_scalarize_ || IsVectorType(end.ty())) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }
    SeqStmt body = Mutate(op->body, m).ValueOrUnchanged(op->body);
    if (end.same_as(op->end) && body.same_as(op->body)) {
      return ffi::Unchanged();
    }
    return For(op->var, op->begin, std::move(end), op->step, op->kind,
               std::move(body), op->annotations, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode m) final {
    ICHECK(!IsVectorType(op->condition.ty()));
    PrimExpr condition =
        Mutate(op->condition, m).ValueOrUnchanged(op->condition);
    if (need_scalarize_ || IsVectorType(condition.ty())) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }
    SeqStmt then_case =
        Mutate(op->then_case, m).ValueOrUnchanged(op->then_case);
    Optional<SeqStmt> else_case = std::nullopt;
    if (op->else_case.has_value()) {
      else_case =
          Mutate(op->else_case.value(), m).ValueOrUnchanged(op->else_case.value());
    }
    if (condition.same_as(op->condition) && then_case.same_as(op->then_case) &&
        else_case.same_as(op->else_case)) {
      return ffi::Unchanged();
    }
    return If(std::move(condition), std::move(then_case), std::move(else_case),
              op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *, InplaceMode) final {
    LOG(FATAL) << "A while loop inside a vectorized loop not supported.";
    return ffi::Unchanged();
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode m) final {
    if (auto tv = op->var.as<TensorVar>()) {
      for (const PrimExpr &ext : tv.value().shape()) {
        if (IsVectorType(ext.ty())) {
          need_scalarize_ = true;
          return ffi::Unchanged();
        }
      }
      return StmtExprMutator::Mutate_(op, m);
    }
    auto orig_prim = op->value.as<PrimExpr>();
    if (!orig_prim.has_value()) {
      return StmtExprMutator::Mutate_(op, m);
    }
    PrimExpr value =
        Mutate(orig_prim.value(), m).ValueOrUnchanged(orig_prim.value());
    if (need_scalarize_) {
      return ffi::Unchanged();
    }
    ICHECK(!let_var_map_.count(op->var.get()))
        << "SSA violation, a single var is bound twice";
    if (GetLanesOrVScaleFactor(value.ty()) !=
        GetLanesOrVScaleFactor(orig_prim.value().ty())) {
      Var new_var = op->var.CopyWithDType(value.ty());
      let_var_map_.insert_or_assign(op->var.get(),
                                    new_var.as_or_throw<PrimExpr>());
      let_value_binding_.insert_or_assign(op->var.get(), orig_prim.value());
      let_value_binding_.insert_or_assign(new_var.get(), value);
      return Bind(std::move(new_var), std::move(value), op->loc);
    }
    let_var_map_.insert_or_assign(op->var.get(),
                                  op->var.as_or_throw<PrimExpr>());
    let_value_binding_.insert_or_assign(op->var.get(), value);
    if (value.same_as(orig_prim.value())) {
      return ffi::Unchanged();
    }
    return Bind(op->var, std::move(value), op->loc);
  }

 private:
  UnchangedOr<Expr> MutateIfThenElseExpr_(const CallObj *op, InplaceMode m) {
    PrimExpr orig_cond = op->args[0].as_or_throw<PrimExpr>();
    PrimExpr cond = Mutate(orig_cond, m).ValueOrUnchanged(orig_cond);
    if (IsVectorType(cond.ty())) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }
    PrimExpr orig_t = op->args[1].as_or_throw<PrimExpr>();
    PrimExpr orig_f = op->args[2].as_or_throw<PrimExpr>();
    PrimExpr t = Mutate(orig_t, m).ValueOrUnchanged(orig_t);
    PrimExpr f = Mutate(orig_f, m).ValueOrUnchanged(orig_f);
    if (cond.same_as(orig_cond) && t.same_as(orig_t) && f.same_as(orig_f)) {
      return ffi::Unchanged();
    }
    int lanes = std::max(GetLanesOrVScaleFactor(t.ty()),
                         GetLanesOrVScaleFactor(f.ty()));
    bool is_scalable = t.ty().IsScalableVector() || f.ty().IsScalableVector();
    PrimType new_ty = WithLanesOrVScaleFactor(op->ty.as_or_throw<PrimType>(),
                                              lanes, is_scalable);
    return Call(new_ty, op->op,
                {std::move(cond), BroadcastTo(std::move(t), lanes, is_scalable),
                 BroadcastTo(std::move(f), lanes, is_scalable)},
                op->attrs, op->ty_args, op->loc);
  }

  UnchangedOr<Expr> MutateReinterpretExpr_(const CallObj *op, InplaceMode m) {
    PrimExpr orig_val = op->args[0].as_or_throw<PrimExpr>();
    PrimExpr value = Mutate(orig_val, m).ValueOrUnchanged(orig_val);
    if (value.same_as(orig_val)) {
      return ffi::Unchanged();
    }
    PrimType new_ty = WithLanesOrVScaleFactor(
        op->ty.as_or_throw<PrimType>(), GetLanesOrVScaleFactor(value.ty()),
        value.ty().IsScalableVector());
    return Call(new_ty, op->op, {std::move(value)}, op->attrs, op->ty_args,
                op->loc);
  }

  UnchangedOr<Expr> MutateAnnotatedCastExpr_(const CallObj *op, InplaceMode m) {
    PrimExpr orig_val = op->args[0].as_or_throw<PrimExpr>();
    PrimExpr value = Mutate(orig_val, m).ValueOrUnchanged(orig_val);
    bool rbits_changed = false;
    Optional<PrimExpr> new_rbits = std::nullopt;
    if (op->args.size() >= 2U) {
      if (auto orig_rbits = op->args[1].as<PrimExpr>()) {
        PrimExpr mutated_rbits =
            Mutate(orig_rbits.value(), m).ValueOrUnchanged(orig_rbits.value());
        if (!mutated_rbits.same_as(orig_rbits.value())) {
          rbits_changed = true;
          new_rbits = std::move(mutated_rbits);
        }
      }
    }
    Map<String, Any> old_annos = GetCallAnnotations(op);
    Map<String, Any> new_annos;
    bool annotations_changed = false;
    for (const auto &kv : old_annos) {
      if (auto opt = kv.second.as<PrimExpr>()) {
        PrimExpr new_v = Mutate(opt.value(), m).ValueOrUnchanged(opt.value());
        new_annos.Set(kv.first, new_v);
        if (!new_v.same_as(opt.value())) annotations_changed = true;
      } else {
        new_annos.Set(kv.first, kv.second);
      }
    }
    if (value.same_as(orig_val) && !rbits_changed && !annotations_changed) {
      return ffi::Unchanged();
    }
    PrimType new_ty = WithLanesOrVScaleFactor(
        op->ty.as_or_throw<PrimType>(), GetLanesOrVScaleFactor(value.ty()),
        value.ty().IsScalableVector());
    Array<Expr> new_args = op->args;
    new_args.Set(0, std::move(value));
    if (rbits_changed) {
      new_args.Set(1, std::move(new_rbits.value()));
    }
    return Call(new_ty, op->op, std::move(new_args),
                annotations_changed ? MakeCallAttrs(new_annos) : op->attrs,
                op->ty_args, op->loc);
  }

  // address_of(buf[base + vec]) -> address_of(buf[base])
  UnchangedOr<Expr> MutateAddressOfCall_(const CallObj *op) {
    ICHECK_EQ(op->args.size(), 1U);
    const auto *load = op->args[0].as<TensorLoadObj>();
    if (!load) {
      return ffi::Unchanged();
    }
    Array<PrimExpr> new_indices;
    bool changed = false;
    Map<Var, PrimExpr> zero_sub{{Var(var_), MakeZero(var_.ty())}};
    for (const PrimExpr &index : load->indices) {
      PrimExpr new_index = analyzer_->Simplify(SubstituteMap(index, zero_sub));
      if (!new_index.same_as(index)) changed = true;
      new_indices.push_back(std::move(new_index));
    }
    if (!changed) return ffi::Unchanged();
    TensorLoad new_load(load->source, std::move(new_indices), load->loc);
    return Call(op->ty, op->op, {std::move(new_load)}, op->attrs, op->ty_args,
                op->loc);
  }

  Expr SubZeroInPtrExpr_(const Expr &expr, const Map<Var, PrimExpr> &zero_sub) {
    const auto *call = expr.as<CallObj>();
    if (!call) {
      return expr;
    }
    if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op())) &&
        call->args.size() == 2U) {
      Expr new_base = SubZeroInPtrExpr_(call->args[0], zero_sub);
      PrimExpr off = call->args[1].as_or_throw<PrimExpr>();
      PrimExpr new_off = analyzer_->Simplify(SubstituteMap(off, zero_sub));
      if (new_base.same_as(call->args[0]) && new_off.same_as(off)) {
        return expr;
      }
      return MakePtrByteOffset(call->ty, std::move(new_base),
                               std::move(new_off), call->loc);
    }
    if (call->op.same_as(tirx::reinterpret_op()) && call->args.size() == 1U) {
      Expr new_inner = SubZeroInPtrExpr_(call->args[0], zero_sub);
      if (new_inner.same_as(call->args[0])) {
        return expr;
      }
      return Call(call->ty, call->op, {std::move(new_inner)}, call->attrs,
                  call->ty_args, call->loc);
    }
    return expr;
  }

  // tl.access_ptr(base, extent, rw_mask) - supports Form 1 (TensorLoad) and
  // Form 2 (native pointer expr with byte offset).
  UnchangedOr<Expr> MutateTLAccessPtrCall_(const CallObj *op) {
    ICHECK_GE(op->args.size(), 3U);
    Map<Var, PrimExpr> zero_sub{{Var(var_), MakeZero(var_.ty())}};
    if (const auto *load = op->args[0].as<TensorLoadObj>()) {
      Array<PrimExpr> new_indices;
      bool changed = false;
      for (const PrimExpr &index : load->indices) {
        PrimExpr new_index =
            analyzer_->Simplify(SubstituteMap(index, zero_sub));
        if (!new_index.same_as(index)) changed = true;
        new_indices.push_back(std::move(new_index));
      }
      if (!changed) return ffi::Unchanged();
      TensorLoad new_load(load->source, std::move(new_indices), load->loc);
      Array<Expr> new_args = op->args;
      new_args.Set(0, std::move(new_load));
      return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                  op->loc);
    }
    Expr new_base = SubZeroInPtrExpr_(op->args[0], zero_sub);
    if (new_base.same_as(op->args[0])) {
      return ffi::Unchanged();
    }
    Array<Expr> new_args = op->args;
    new_args.Set(0, std::move(new_base));
    return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                op->loc);
  }

  // Atomic add vectorization.
  UnchangedOr<Expr> MutateAtomicAddExpr_(const CallObj *op, InplaceMode m) {
    ICHECK_GE(op->args.size(), 2U)
        << "atomic_add_elem_op requires at least 2 args (dst and src)";
    auto lanes_opt = AsConstInt(var_lanes_);
    if (!lanes_opt.has_value() || *lanes_opt <= 1) {
      return ffi::Unchanged();
    }
    int vector_size = static_cast<int>(*lanes_opt);
    Expr dst = Mutate(op->args[0], m).ValueOrUnchanged(op->args[0]);
    PrimExpr orig_src = op->args[1].as_or_throw<PrimExpr>();
    PrimExpr src = Mutate(orig_src, m).ValueOrUnchanged(orig_src);
    if (src.same_as(orig_src)) {
      bool is_scalable = src.ty().IsScalableVector();
      src = BroadcastTo(std::move(src), vector_size, is_scalable);
    }

    int max_vec_size = 1;
    if (target_.has_value()) {
      if (auto load = ExtractBufferLoadForAtomic(dst); load.has_value()) {
        TensorVar tv = load.value()->source.as_or_throw<TensorVar>();
        max_vec_size = GetMaxAtomicVectorSize(tv.dtype(), tv.scope().name(),
                                              target_.value());
      } else if (auto ptr = dst.as<Call>();
                 ptr.has_value() && ptr.value()->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(ptr.value()->args.size(), 3U)
            << "tl.access_ptr expects (base, extent, rw_mask)";
        Optional<PrimType> elem_dtype = GetPtrElementPrimType(ptr.value()->ty);
        String scope = "global";
        if (const auto *ptr_ty = ptr.value()->ty.as<PtrTypeObj>()) {
          scope = ptr_ty->scope.name();
        }
        if (!elem_dtype.has_value() || elem_dtype.value().IsVoid()) {
          if (auto root = ExtractPointerRootVar(ptr.value()->args[0])) {
            if (auto tv = root.value().as<TensorVar>()) {
              elem_dtype = tv.value().dtype();
              if (ptr.value()->ty.as<PtrTypeObj>() == nullptr) {
                scope = tv.value().scope().name();
              }
            }
          }
        }
        ICHECK(elem_dtype.has_value() && !elem_dtype.value().IsVoid())
            << "Cannot determine element dtype for atomic destination: " << dst;
        max_vec_size = GetMaxAtomicVectorSize(elem_dtype.value(), scope,
                                              target_.value());
      } else {
        LOG(FATAL) << "Unsupported atomic destination: " << dst;
      }
    }
    if (vector_size > max_vec_size) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }

    Array<Expr> new_args{std::move(dst), std::move(src)};
    for (size_t i = 2; i < op->args.size(); ++i) {
      new_args.push_back(op->args[i]);
    }
    return Call(op->ty, GetVectorizedAtomicOp(vector_size), std::move(new_args),
                op->attrs, op->ty_args, op->loc);
  }

  static std::optional<int> GetAccessPtrElementBits(const Expr &expr) {
    const auto *ptr_call = expr.as<CallObj>();
    if (ptr_call == nullptr) {
      return std::nullopt;
    }
    if (ptr_call->op.same_as(tl::access_ptr())) {
      ICHECK_GE(ptr_call->args.size(), 3U);
      if (auto elem_ty = GetPtrElementPrimType(ptr_call->ty);
          elem_ty.has_value() && !elem_ty.value().IsVoid()) {
        return elem_ty.value().bits() * elem_ty.value().lanes();
      }
      if (const auto *load = ptr_call->args[0].as<TensorLoadObj>()) {
        PrimType dtype = load->source.as_or_throw<TensorVar>().dtype();
        return dtype.bits() * dtype.lanes();
      }
      if (auto root = ExtractPointerRootVar(ptr_call->args[0])) {
        if (auto tv = root.value().as<TensorVar>()) {
          PrimType dtype = tv.value().dtype();
          return dtype.bits() * dtype.lanes();
        }
      }
    }
    return std::nullopt;
  }

  static std::optional<int> GetCPAsyncBitsPerCall(const CallObj *op,
                                                  const PrimExpr &count) {
    auto scalar_count = AsConstInt(count);
    if (!scalar_count.has_value() || *scalar_count <= 0) {
      return std::nullopt;
    }
    auto dst_elem_bits = GetAccessPtrElementBits(op->args[0]);
    auto src_elem_bits = GetAccessPtrElementBits(op->args[1]);
    if (!dst_elem_bits.has_value() || !src_elem_bits.has_value()) {
      return std::nullopt;
    }
    int dst_total_bits = static_cast<int>(*scalar_count) * dst_elem_bits.value();
    int src_total_bits = static_cast<int>(*scalar_count) * src_elem_bits.value();
    ICHECK_EQ(dst_total_bits, src_total_bits)
        << "tl.ptx_cp_async requires src/dst transfer widths to match, but got "
        << dst_total_bits << " vs " << src_total_bits << " bits";
    return dst_total_bits;
  }

  UnchangedOr<Expr> MutatePTXCPAsyncExpr_(const CallObj *op, InplaceMode m) {
    if (op->args.size() != 3 && op->args.size() != 4) {
      return ffi::Unchanged();
    }
    Expr dst = Mutate(op->args[0], m).ValueOrUnchanged(op->args[0]);
    Expr src = Mutate(op->args[1], m).ValueOrUnchanged(op->args[1]);
    PrimExpr orig_count = op->args[2].as_or_throw<PrimExpr>();
    PrimExpr count = Mutate(orig_count, m).ValueOrUnchanged(orig_count);
    Optional<PrimExpr> predicate = std::nullopt;
    if (op->args.size() == 4) {
      PrimExpr orig_pred = op->args[3].as_or_throw<PrimExpr>();
      PrimExpr pred = Mutate(orig_pred, m).ValueOrUnchanged(orig_pred);
      if (IsVectorType(pred.ty())) {
        need_scalarize_ = true;
        return ffi::Unchanged();
      }
      predicate = pred;
    }

    auto lanes_opt = AsConstInt(var_lanes_);
    if (!lanes_opt.has_value() || *lanes_opt <= 1) {
      Array<Expr> new_args{dst, src, count};
      if (predicate.has_value()) new_args.push_back(predicate.value());
      return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                  op->loc);
    }

    auto bits_per_call = GetCPAsyncBitsPerCall(op, count);
    if (!bits_per_call.has_value()) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }
    int vector_size = static_cast<int>(*lanes_opt);
    int total_bits = bits_per_call.value() * vector_size;
    if (total_bits % 8 != 0 || !IsValidCPAsyncTransferBytes(total_bits / 8)) {
      need_scalarize_ = true;
      return ffi::Unchanged();
    }

    int64_t total_count = *AsConstInt(count) * vector_size;
    Array<Expr> new_args{dst, src, IntImm(count.ty(), total_count)};
    if (predicate.has_value()) {
      new_args.push_back(predicate.value());
    }
    return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                op->loc);
  }

  Stmt Scalarize(const SeqStmt &stmt_in) {
    PrimType ty = var_.ty();
    PrimVar idx(std::string(var_->name) + "_s", ty);
    Stmt stmt = SubstituteMap(stmt_in, {{Var(var_), PrimExpr(idx)}});
    PrimExpr end =
        var_lanes_.ty() == ty ? var_lanes_ : prim::cast(var_lanes_, ty);
    return For(std::move(idx), MakeZero(ty), std::move(end), MakeOne(ty),
               ForKind::kDefault, SeqStmt(std::move(stmt)));
  }

  Array<PrimExpr> MutateArray(Array<PrimExpr> arr, int *p_lanes) {
    if (arr.empty()) return arr;
    int &lanes = *p_lanes;
    bool changed = false;
    std::vector<PrimExpr> new_arr;
    new_arr.reserve(arr.size());
    for (const PrimExpr &old_elem : arr) {
      PrimExpr new_elem =
          Mutate(old_elem, InplaceMode::kDisallow).ValueOrUnchanged(old_elem);
      if (!new_elem.same_as(old_elem)) changed = true;
      lanes = std::max(lanes, new_elem.ty().lanes());
      new_arr.push_back(std::move(new_elem));
    }
    for (PrimExpr &elem : new_arr) {
      if (elem.ty().lanes() != lanes) {
        elem = BroadcastTo(std::move(elem), lanes, false);
        changed = true;
      }
    }
    if (!changed) return arr;
    return Array<PrimExpr>(new_arr);
  }

  template <typename TOp, typename T>
  UnchangedOr<PrimExpr> BinaryVec(const T *op, InplaceMode m) {
    static_assert(std::is_same_v<typename TOp::ContainerType, T>, "constraint");
    PrimExpr a = Mutate(op->a, m).ValueOrUnchanged(op->a);
    PrimExpr b = Mutate(op->b, m).ValueOrUnchanged(op->b);
    if (a.same_as(op->a) && b.same_as(op->b)) {
      return ffi::Unchanged();
    }
    int lanes = std::max(GetLanesOrVScaleFactor(a.ty()),
                         GetLanesOrVScaleFactor(b.ty()));
    bool is_scalable = a.ty().IsScalableVector() || b.ty().IsScalableVector();
    return TOp(BroadcastTo(std::move(a), lanes, is_scalable),
               BroadcastTo(std::move(b), lanes, is_scalable), op->loc);
  }

  template <typename T, typename FCompute>
  UnchangedOr<PrimExpr> AddSubVec(const T *op, FCompute fcompute,
                                  InplaceMode m) {
    PrimExpr a = Mutate(op->a, m).ValueOrUnchanged(op->a);
    PrimExpr b = Mutate(op->b, m).ValueOrUnchanged(op->b);
    if (a.same_as(op->a) && b.same_as(op->b)) {
      return ffi::Unchanged();
    }
    int lanes = std::max(GetLanesOrVScaleFactor(a.ty()),
                         GetLanesOrVScaleFactor(b.ty()));
    if (lanes != 1) {
      const prim::RampObj *b_ramp = b.as<prim::RampObj>();
      const prim::RampObj *a_ramp = a.as<prim::RampObj>();
      if (a.ty().IsScalar() && b_ramp) {
        return prim::Ramp(
            fcompute(a, b_ramp->base),
            fcompute(MakeZero(b_ramp->stride.ty()), b_ramp->stride),
            b_ramp->lanes, op->loc);
      }
      if (b.ty().IsScalar() && a_ramp) {
        return prim::Ramp(fcompute(a_ramp->base, b), a_ramp->stride,
                          a_ramp->lanes, op->loc);
      }
    }
    bool is_scalable = a.ty().IsScalableVector() || b.ty().IsScalableVector();
    return fcompute(BroadcastTo(std::move(a), lanes, is_scalable),
                    BroadcastTo(std::move(b), lanes, is_scalable));
  }

  sym::Analyzer analyzer_;
  prim::ExprDeepEqual deep_equal_;
  PrimVar var_;
  PrimExpr var_lanes_;
  PrimExpr ramp_;
  Optional<Target> target_;
  bool need_scalarize_{false};
  std::unordered_map<const VarObj *, PrimExpr> let_var_map_;
  std::unordered_map<const VarObj *, PrimExpr> let_value_binding_;
  OpAttrMap<bool> op_vectorizable_ =
      Op::GetAttrMap<bool>(tirx::op_attr::kVectorizable);
};

class LoopVectorizer : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit LoopVectorizer(Optional<Target> target)
      : target_(std::move(target)) {}

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>()) return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op,
                            InplaceMode inplace_mode) final {
    if (op->kind == ForKind::kVectorized) {
      PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
      auto extent_val = AsConstInt(extent);
      if (!extent_val.has_value() || *extent_val < 1) {
        bool is_scalable_expr = ContainsVScaleCall(extent);
        ICHECK(is_scalable_expr && TargetHasSVE(target_))
            << "Failed to vectorize loop with extent " << extent
            << " for target " << target_;
      }
      ICHECK(prim::IsZero(op->begin));
      ICHECK(prim::IsOne(op->step))
          << "VectorizeLoop does not support a vectorized loop with a non-unit "
             "step, got step="
          << op->step;
      return TLVectorizer::Vectorize(op->var, extent, op->body, target_);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

 private:
  Optional<Target> target_;
};

class VectorizeSkipper : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>()) return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op,
                            InplaceMode inplace_mode) final {
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    For loop = res.IsUnchanged()
                   ? GetRef<For>(op)
                   : std::move(res).ValueUnchecked().as_or_throw<For>();
    if (loop->kind == ForKind::kVectorized) {
      loop.CopyOnWrite()->kind = ForKind::kDefault;
      return loop;
    }
    return res.IsUnchanged() ? UnchangedOr<Stmt>(ffi::Unchanged())
                             : UnchangedOr<Stmt>(std::move(loop));
  }
};

}  // namespace

Stmt SkipVectorize(Stmt stmt) {
  auto skipper = ffi::make_object<VectorizeSkipper>();
  return skipper->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
}

tvm::transform::Pass VectorizeLoop(bool enable_vectorize = true) {
  using namespace tirx::transform;
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return f;
    }
    Optional<Target> target = f->GetAttr(tvm::attr::kTarget);
    Stmt new_body = [&]() -> Stmt {
      if (enable_vectorize) {
        auto vec = ffi::make_object<LoopVectorizer>(target);
        return vec->Mutate(f->body, InplaceMode::kDisallow)
            .ValueOrUnchanged(f->body);
      }
      return SkipVectorize(f->body);
    }();
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(new_body));
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.VectorizeLoop");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def(
      "tl.transform.VectorizeLoop",
      [](bool enable_vectorize) { return VectorizeLoop(enable_vectorize); });
}

}  // namespace tl
}  // namespace tvm
