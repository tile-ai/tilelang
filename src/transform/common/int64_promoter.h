/*!
 * \file int64_promoter.h
 * \brief Helper rewriter that promotes sub-64-bit integer expressions to int64.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_INT64_PROMOTER_H_
#define TVM_TL_TRANSFORM_COMMON_INT64_PROMOTER_H_

#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <utility>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

/*!
 * \brief Return true if signed integer index `index` can exceed its type's
 *        representable range according to `analyzer`, requiring int64
 *        promotion.
 */
inline bool NeedsInt64Promotion(const PrimExpr &index,
                                sym::AnalyzerObj *analyzer) {
  PrimType ty = index.ty();
  if (!IsIntType(ty) || ty.bits() >= 64) {
    return false;
  }
  sym::ConstIntBound int_bound = analyzer->const_int_bound(index);
  const int64_t half_range = int64_t{1} << (ty.bits() - 1);
  return int_bound->max_value >= half_range - 1 ||
         int_bound->min_value < -half_range;
}

/*!
 * \brief Base mutator that legalizes mixed integer bitwidths across compound
 *        expressions (`Select`, `Ramp`, `Broadcast`, `Shuffle`, `BitwiseNot`,
 *        `Let`, `Call` for `if_then_else`/`pow`/`clz`, and all binary ops).
 */
class DataTypeLegalizerBase : public tirx::StmtExprMutator {
public:
  using tirx::StmtExprMutator::Mutate;
  using tirx::StmtExprMutator::Mutate_;

protected:
  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseNotObj *op,
                                     ffi::InplaceMode inplace_mode) override {
    auto a = Mutate(op->a, inplace_mode);
    if (a.UnchangedOrSameAs(op->a)) {
      return ffi::Unchanged();
    }
    return prim::BitwiseNot(std::move(a).ValueOrUnchanged(op->a), op->loc);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::SelectObj *op,
                                     ffi::InplaceMode inplace_mode) override {
    auto cond_res = Mutate(op->condition, inplace_mode);
    bool cond_unchanged = cond_res.UnchangedOrSameAs(op->condition);
    PrimExpr cond = std::move(cond_res).ValueOrUnchanged(op->condition);

    auto t_res = Mutate(op->true_value, inplace_mode);
    bool t_unchanged = t_res.UnchangedOrSameAs(op->true_value);
    PrimExpr t = std::move(t_res).ValueOrUnchanged(op->true_value);

    auto f_res = Mutate(op->false_value, inplace_mode);
    bool f_unchanged = f_res.UnchangedOrSameAs(op->false_value);
    PrimExpr f = std::move(f_res).ValueOrUnchanged(op->false_value);

    if (cond_unchanged && t_unchanged && f_unchanged && t.ty() == f.ty()) {
      return ffi::Unchanged();
    }
    UnifyBranchTypes(&t, &f, op->loc);
    return prim::Select(std::move(cond), std::move(t), std::move(f), op->loc);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::RampObj *op,
                                     ffi::InplaceMode inplace_mode) override {
    auto base_res = Mutate(op->base, inplace_mode);
    bool base_unchanged = base_res.UnchangedOrSameAs(op->base);
    PrimExpr base = std::move(base_res).ValueOrUnchanged(op->base);

    auto stride_res = Mutate(op->stride, inplace_mode);
    bool stride_unchanged = stride_res.UnchangedOrSameAs(op->stride);
    PrimExpr stride = std::move(stride_res).ValueOrUnchanged(op->stride);

    if (base_unchanged && stride_unchanged && base.ty() == stride.ty()) {
      return ffi::Unchanged();
    }
    PrimType base_ty = base.ty();
    PrimType stride_ty = stride.ty();
    int bits = std::max(32, std::max(base_ty.bits(), stride_ty.bits()));
    PrimType target_ty = base_ty.WithBits(bits);
    if (base_ty != target_ty) {
      base = prim::cast(base, target_ty, op->loc);
    }
    if (stride_ty != target_ty) {
      stride = prim::cast(stride, target_ty, op->loc);
    }
    return prim::Ramp(std::move(base), std::move(stride), op->lanes, op->loc);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::BroadcastObj *op,
                                     ffi::InplaceMode inplace_mode) override {
    auto val_res = Mutate(op->value, inplace_mode);
    auto lanes_res = Mutate(op->lanes, inplace_mode);
    if (val_res.UnchangedOrSameAs(op->value) &&
        lanes_res.UnchangedOrSameAs(op->lanes)) {
      return ffi::Unchanged();
    }
    return prim::Broadcast(std::move(val_res).ValueOrUnchanged(op->value),
                           std::move(lanes_res).ValueOrUnchanged(op->lanes),
                           op->loc);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::ShuffleObj *op,
                                     ffi::InplaceMode inplace_mode) override {
    auto vectors = Mutate(op->vectors, inplace_mode)
                       .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    auto indices = Mutate(op->indices, inplace_mode)
                       .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    if (vectors.UnchangedOrSameAs(op->vectors) &&
        indices.UnchangedOrSameAs(op->indices)) {
      return ffi::Unchanged();
    }
    return prim::Shuffle(std::move(vectors).ValueOrUnchanged(op->vectors),
                         std::move(indices).ValueOrUnchanged(op->indices),
                         op->loc);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *op,
                                     ffi::InplaceMode inplace_mode) override {
    auto val_res = Mutate(op->value, inplace_mode);
    bool val_unchanged = val_res.UnchangedOrSameAs(op->value);
    PrimExpr value = std::move(val_res).ValueOrUnchanged(op->value);
    Var var = op->var;
    if (value.ty() != op->var->ty.as_or_throw<PrimType>()) {
      var = op->var.CopyWithDType(value.ty());
      VarRemapSet(op->var, var);
    }
    auto body_res = Mutate(op->body, inplace_mode);
    bool body_unchanged = body_res.UnchangedOrSameAs(op->body);
    PrimExpr body = std::move(body_res).ValueOrUnchanged(op->body);
    if (val_unchanged && body_unchanged && var.same_as(op->var)) {
      return ffi::Unchanged();
    }
    return prim::Let(std::move(var), std::move(value), std::move(body),
                     op->loc);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode inplace_mode) override {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3 &&
        op->ty.as<PrimTypeObj>() != nullptr) {
      PrimExpr cond = Mutate(op->args[0], inplace_mode)
                          .ValueOrUnchanged(op->args[0])
                          .as_or_throw<PrimExpr>();
      PrimExpr t = Mutate(op->args[1], inplace_mode)
                       .ValueOrUnchanged(op->args[1])
                       .as_or_throw<PrimExpr>();
      PrimExpr f = Mutate(op->args[2], inplace_mode)
                       .ValueOrUnchanged(op->args[2])
                       .as_or_throw<PrimExpr>();
      if (cond.same_as(op->args[0]) && t.same_as(op->args[1]) &&
          f.same_as(op->args[2]) && t.ty() == f.ty()) {
        return ffi::Unchanged();
      }
      UnifyBranchTypes(&t, &f, op->loc);
      return Call(t.ty(), op->op, {cond, t, f}, op->attrs, op->ty_args,
                  op->loc);
    }
    if (op->op.same_as(prim::pow_op()) && op->args.size() == 2 &&
        op->ty.as<PrimTypeObj>() != nullptr) {
      PrimExpr a = Mutate(op->args[0], inplace_mode)
                       .ValueOrUnchanged(op->args[0])
                       .as_or_throw<PrimExpr>();
      PrimExpr b = Mutate(op->args[1], inplace_mode)
                       .ValueOrUnchanged(op->args[1])
                       .as_or_throw<PrimExpr>();
      if (a.same_as(op->args[0]) && b.same_as(op->args[1]) &&
          a.ty() == b.ty()) {
        return ffi::Unchanged();
      }
      return prim::pow(std::move(a), std::move(b), op->loc);
    }
    if (op->op.same_as(prim::clz_op()) && op->args.size() == 1 &&
        op->ty.as<PrimTypeObj>() != nullptr) {
      PrimExpr orig_arg = op->args[0].as_or_throw<PrimExpr>();
      PrimExpr new_arg =
          Mutate(orig_arg, inplace_mode).ValueOrUnchanged(orig_arg);
      if (new_arg.same_as(orig_arg)) {
        return ffi::Unchanged();
      }
      PrimExpr res =
          Call(new_arg.ty(), op->op, {new_arg}, op->attrs, op->ty_args, op->loc)
              .as_or_throw<PrimExpr>();
      if (new_arg.ty().bits() != orig_arg.ty().bits()) {
        res = res - new_arg.ty().bits() + orig_arg.ty().bits();
      }
      return res;
    }
    return tirx::StmtExprMutator::Mutate_(op, inplace_mode);
  }

#define TL_DATA_TYPE_LEGALIZER_BINARY(NodeObj, RebuildFn)                      \
  ffi::UnchangedOr<PrimExpr> Mutate_(const NodeObj *op,                        \
                                     ffi::InplaceMode inplace_mode) override { \
    auto a_res = Mutate(op->a, inplace_mode);                                  \
    bool a_unchanged = a_res.UnchangedOrSameAs(op->a);                         \
    PrimExpr a = std::move(a_res).ValueOrUnchanged(op->a);                     \
    auto b_res = Mutate(op->b, inplace_mode);                                  \
    bool b_unchanged = b_res.UnchangedOrSameAs(op->b);                         \
    PrimExpr b = std::move(b_res).ValueOrUnchanged(op->b);                     \
    if (a_unchanged && b_unchanged && a.ty() == b.ty()) {                      \
      return ffi::Unchanged();                                                 \
    }                                                                          \
    return RebuildFn(std::move(a), std::move(b));                              \
  }

  TL_DATA_TYPE_LEGALIZER_BINARY(prim::AddObj, tvm::operator+)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::SubObj, tvm::operator-)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::MulObj, tvm::operator*)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::DivObj, tvm::div)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::ModObj, tvm::truncmod)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::FloorDivObj, tvm::floordiv)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::FloorModObj, tvm::floormod)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::MinObj, tvm::min)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::MaxObj, tvm::max)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::EQObj, tvm::operator==)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::NEObj, tvm::operator!=)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::LTObj, tvm::operator<)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::LEObj, tvm::operator<=)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::GTObj, tvm::operator>)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::GEObj, tvm::operator>=)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::BitwiseAndObj, tvm::bitwise_and)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::BitwiseOrObj, tvm::bitwise_or)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::BitwiseXorObj, tvm::bitwise_xor)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::LShiftObj, tvm::left_shift)
  TL_DATA_TYPE_LEGALIZER_BINARY(prim::RShiftObj, tvm::right_shift)

#undef TL_DATA_TYPE_LEGALIZER_BINARY

  static void UnifyBranchTypes(PrimExpr *t, PrimExpr *f, const Location &loc) {
    PrimType true_ty = t->ty();
    PrimType false_ty = f->ty();
    if (true_ty == false_ty) {
      return;
    }
    int bits = std::max(true_ty.bits(), false_ty.bits());
    PrimType target_ty = true_ty.WithBits(bits);
    if (true_ty != target_ty) {
      *t = prim::cast(*t, target_ty, loc);
    }
    if (false_ty != target_ty) {
      *f = prim::cast(*f, target_ty, loc);
    }
  }
};

/*!
 * \brief Promote signed integer variables, immediates, and casts to int64.
 *
 * Used by passes that need to widen index expressions to avoid overflow.
 * Stack-allocatable wrapper around a heap-allocated tirx::StmtExprMutator.
 */
class Int64Promoter {
public:
  Int64Promoter() : impl_(ffi::make_object<Impl>()) {}

  PrimExpr operator()(const PrimExpr &expr) {
    return impl_->Mutate(expr, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(expr);
  }

  Stmt operator()(const Stmt &stmt) {
    return impl_->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  class Impl : public DataTypeLegalizerBase {
  public:
    using DataTypeLegalizerBase::Mutate;
    using DataTypeLegalizerBase::Mutate_;

    ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      if (def_region_kind() != kTVMFFIDefRegionKindNone) {
        return DataTypeLegalizerBase::Mutate_(op, inplace_mode);
      }
      Expr expr = DataTypeLegalizerBase::Mutate_(op, inplace_mode)
                      .ValueOrUnchanged(ffi::GetRef<Expr>(op));
      if (auto pe = expr.as<PrimExpr>()) {
        PrimType ty = pe.value().ty();
        if (IsIntType(ty) && ty.bits() < 64) {
          return prim::cast(pe.value(), ty.WithBits(64), op->loc);
        }
      }
      if (expr.get() == op) {
        return ffi::Unchanged();
      }
      return expr;
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const IntImmObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      (void)inplace_mode;
      PrimType ty = op->ty.as_or_throw<PrimType>();
      if (IsIntType(ty) && ty.bits() < 64) {
        return IntImm(ty.WithBits(64), op->value, op->loc);
      }
      return ffi::Unchanged();
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::CastObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      (void)inplace_mode;
      PrimType ty = op->ty.as_or_throw<PrimType>();
      if (IsIntType(ty) && ty.bits() < 64) {
        // Widen the converted value without removing a narrowing cast or
        // changing the arithmetic enclosed by an explicit conversion.
        return prim::cast(ffi::GetRef<PrimExpr>(op), ty.WithBits(64), op->loc);
      }
      return ffi::Unchanged();
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      ffi::Array<PrimExpr> new_indices;
      new_indices.reserve(op->indices.size());
      bool changed = false;
      for (const PrimExpr &idx : op->indices) {
        PrimExpr new_idx = Mutate(idx, inplace_mode).ValueOrUnchanged(idx);
        if (!new_idx.same_as(idx)) {
          changed = true;
        }
        new_indices.push_back(std::move(new_idx));
      }
      if (!changed) {
        return ffi::Unchanged();
      }
      return TensorLoad(op->source, std::move(new_indices), op->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      ffi::Array<PrimExpr> new_indices;
      new_indices.reserve(op->indices.size());
      bool changed = false;
      for (const PrimExpr &idx : op->indices) {
        PrimExpr new_idx = Mutate(idx, inplace_mode).ValueOrUnchanged(idx);
        if (!new_idx.same_as(idx)) {
          changed = true;
        }
        new_indices.push_back(std::move(new_idx));
      }
      PrimExpr new_val =
          Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
      if (auto tv = op->dest.as<tirx::TensorVar>()) {
        if (new_val.ty() != tv.value().dtype() && new_val.ty().IsScalar()) {
          new_val = prim::cast(new_val, tv.value().dtype(), op->loc);
        }
      }
      if (!changed && new_val.same_as(op->value)) {
        return ffi::Unchanged();
      }
      return TensorStore(op->dest, std::move(new_indices), std::move(new_val),
                         op->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      PrimExpr begin =
          Mutate(op->begin, inplace_mode).ValueOrUnchanged(op->begin);
      PrimExpr end = Mutate(op->end, inplace_mode).ValueOrUnchanged(op->end);
      PrimExpr step = Mutate(op->step, inplace_mode).ValueOrUnchanged(op->step);
      SeqStmt body = Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
      PrimType var_ty = op->var.ty();
      if (begin.ty() != var_ty) {
        begin = prim::cast(begin, var_ty, op->loc);
      }
      if (end.ty() != var_ty) {
        end = prim::cast(end, var_ty, op->loc);
      }
      if (step.ty() != var_ty) {
        step = prim::cast(step, var_ty, op->loc);
      }
      if (begin.same_as(op->begin) && end.same_as(op->end) &&
          step.same_as(op->step) && body.same_as(op->body)) {
        return ffi::Unchanged();
      }
      return For(op->var, std::move(begin), std::move(end), std::move(step),
                 op->kind, std::move(body), op->annotations, op->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      if (!op->value.as<PrimExpr>()) {
        return DataTypeLegalizerBase::Mutate_(op, inplace_mode);
      }
      PrimExpr orig_val = op->value.as_or_throw<PrimExpr>();
      PrimExpr new_val =
          Mutate(orig_val, inplace_mode).ValueOrUnchanged(orig_val);
      Var var = op->var;
      if (new_val.ty() != op->var->ty.as_or_throw<PrimType>()) {
        var = op->var.CopyWithDType(new_val.ty());
        VarRemapSet(op->var, var);
      }
      if (new_val.same_as(orig_val) && var.same_as(op->var)) {
        return ffi::Unchanged();
      }
      return Bind(std::move(var), std::move(new_val), op->loc);
    }
  };

  ffi::ObjectPtr<Impl> impl_;
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_INT64_PROMOTER_H_
