/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file loop_vectorization_utils.h
 * \brief Loop vectorization utilities for TL transforms.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_LOOP_VECTORIZATION_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_LOOP_VECTORIZATION_UTILS_H_

#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "op/operator.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

inline int GetLanesOrVScaleFactor(const PrimType &ty) {
  return ty.IsScalableVector() ? ty.VScaleFactor() : ty.lanes();
}

inline bool IsVectorType(const PrimType &ty) {
  return ty.IsScalableVector() || ty.IsFixedLengthVector();
}

inline PrimType WithLanesOrVScaleFactor(const PrimType &ty, int lanes,
                                        bool is_scalable) {
  if (is_scalable) {
    return PrimType::ScalableVector(ty.code(), ty.bits(), lanes);
  }
  return ty.WithLanes(lanes);
}

// Vectorize helpers matching tirx.transform.vectorize_loop.
inline PrimExpr CreateNewLanes(bool is_scalable, int lanes_or_vscale_factor) {
  if (is_scalable) {
    return prim::Mul(
        Call(PrimType::Int(32), prim::vscale_op(), {}).as_or_throw<PrimExpr>(),
        lanes_or_vscale_factor);
  }
  return lanes_or_vscale_factor;
}

inline PrimExpr BroadcastTo(PrimExpr e, int lanes, bool is_scalable) {
  // Check if e is already in the expected form.
  if (GetLanesOrVScaleFactor(e.ty()) == lanes &&
      e.ty().IsScalableVector() == is_scalable) {
    return e;
  }

  if (const prim::BroadcastObj *op = e.as<prim::BroadcastObj>()) {
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    ICHECK(op_ty.IsScalableVector() == is_scalable)
        << "Can't broadcast between scalable and fixed length vectors.";
    int e_lanes = GetLanesOrVScaleFactor(op_ty);

    if (lanes % e_lanes == 0) {
      return prim::Broadcast(op->value, CreateNewLanes(is_scalable, lanes));
    }
  }

  ICHECK(e.ty().IsScalar())
      << "Cannot broadcast lanes=" << GetLanesOrVScaleFactor(e.ty())
      << " is_scalable=" << e.ty().IsScalableVector() << " to " << lanes;

  return prim::Broadcast(std::move(e), CreateNewLanes(is_scalable, lanes));
}

// Rewrite vectorized allocation access:
//   s[i] = s[i * lanes + var]
// Stack-allocatable wrapper over a heap-allocated tirx::StmtExprMutator.
class VecAllocAccess {
public:
  VecAllocAccess(const VarObj *buf, Var var, PrimExpr var_lanes)
      : impl_(ffi::make_object<Impl>(buf, std::move(var),
                                     std::move(var_lanes))) {}

  Stmt operator()(const Stmt &stmt) {
    return impl_->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  PrimExpr operator()(const PrimExpr &expr) {
    return impl_->Mutate(expr, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(expr);
  }

private:
  class Impl : public tirx::StmtExprMutator {
  public:
    using tirx::StmtExprMutator::Mutate;
    using tirx::StmtExprMutator::Mutate_;

    Impl(const VarObj *buf, Var var, PrimExpr var_lanes)
        : buf_(buf), var_(var.as_or_throw<PrimVar>()),
          var_lanes_(std::move(var_lanes)) {}

    ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      PrimExpr mutated = tirx::StmtExprMutator::Mutate_(op, inplace_mode)
                             .ValueOrUnchanged(ffi::GetRef<PrimExpr>(op));
      TensorLoad load = mutated.as_or_throw<TensorLoad>();
      auto tv = load->source.as<tirx::TensorVar>();
      if (!tv.has_value() || tv.value().get() != buf_) {
        if (load.get() == op) {
          return ffi::Unchanged();
        }
        return load;
      }
      tirx::TensorVar new_tv = GetOrCreateExpandedTensor(tv.value());
      ffi::Array<PrimExpr> indices = ExtendLastIndex(load->indices);
      return TensorLoad(std::move(new_tv), std::move(indices), load->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      Stmt mutated = tirx::StmtExprMutator::Mutate_(op, inplace_mode)
                         .ValueOrUnchanged(ffi::GetRef<Stmt>(op));
      TensorStore store = mutated.as_or_throw<TensorStore>();
      auto tv = store->dest.as<tirx::TensorVar>();
      if (!tv.has_value() || tv.value().get() != buf_) {
        if (store.get() == op) {
          return ffi::Unchanged();
        }
        return store;
      }
      tirx::TensorVar new_tv = GetOrCreateExpandedTensor(tv.value());
      ffi::Array<PrimExpr> indices = ExtendLastIndex(store->indices);
      return TensorStore(std::move(new_tv), std::move(indices), store->value,
                         store->loc);
    }

  private:
    tirx::TensorVar GetOrCreateExpandedTensor(const tirx::TensorVar &tv) {
      auto it = tensor_map_.find(tv.get());
      if (it != tensor_map_.end()) {
        return it->second;
      }
      TensorType old_ty = tv.ty();
      ffi::Array<PrimExpr> shape = old_ty->shape;
      if (!shape.empty()) {
        shape.Set(shape.size() - 1,
                  analyzer_->Simplify(shape[shape.size() - 1] * var_lanes_));
      }
      TensorType new_ty(std::move(shape), old_ty->dtype, old_ty->scope,
                        old_ty->data_alignment, std::nullopt, old_ty->loc);
      tirx::TensorVar new_tv(tv->name, std::move(new_ty), tv->loc);
      tensor_map_.emplace(tv.get(), new_tv);
      return new_tv;
    }

    ffi::Array<PrimExpr>
    ExtendLastIndex(const ffi::Array<PrimExpr> &orig_indices) {
      ffi::Array<PrimExpr> indices = orig_indices;
      if (!indices.empty()) {
        size_t last = indices.size() - 1;
        indices.Set(last,
                    analyzer_->Simplify(indices[last] * var_lanes_ + var_));
      }
      return indices;
    }

    const VarObj *buf_;
    std::unordered_map<const VarObj *, tirx::TensorVar> tensor_map_;
    PrimVar var_;
    PrimExpr var_lanes_;
    sym::Analyzer analyzer_;
  };

  ffi::ObjectPtr<Impl> impl_;
};

/*!
 * \brief Vectorize expressions and statements over a single loop variable.
 *
 * Stack-allocatable wrapper around a heap-allocated tirx::StmtExprMutator.
 */
class Vectorizer {
public:
  Vectorizer(const Var &var, const PrimExpr &var_lanes)
      : impl_(ffi::make_object<Impl>(var, var_lanes)) {}

  Stmt operator()(const Stmt &stmt) { return VisitStmt(stmt); }

  PrimExpr operator()(const PrimExpr &expr) { return VisitExpr(expr); }

  Stmt VisitStmt(const Stmt &stmt) {
    return impl_->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  PrimExpr VisitExpr(const PrimExpr &expr) {
    return impl_->VisitExprEntry(expr);
  }

private:
  class Impl : public tirx::StmtExprMutator {
  public:
    using tirx::StmtExprMutator::Mutate;
    using tirx::StmtExprMutator::Mutate_;

    Impl(const Var &var, const PrimExpr &var_lanes)
        : var_(var.as_or_throw<PrimVar>()), var_lanes_(var_lanes),
          ramp_(prim::Ramp(MakeZero(var_.ty()), MakeOne(var_.ty()),
                           var_lanes_)) {}

    PrimExpr VisitExprEntry(const PrimExpr &expr) {
      need_scalarize_ = false;
      return Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
    }

    ffi::UnchangedOr<ffi::Any>
    Mutate(ffi::AnyView value,
           ffi::InplaceMode inplace_mode = ffi::InplaceMode::kDisallow) final {
      if (auto stmt_opt = value.as<Stmt>()) {
        ICHECK(!need_scalarize_);
        auto res =
            tirx::StmtExprMutator::Mutate(value, ffi::InplaceMode::kDisallow);
        if (need_scalarize_) {
          need_scalarize_ = false;
          return ffi::Any(Scalarize(stmt_opt.value()));
        }
        return res;
      }
      return tirx::StmtExprMutator::Mutate(value, inplace_mode);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::AddObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return AddSubVec(
          op,
          [](PrimExpr a, PrimExpr b) { return std::move(a) + std::move(b); },
          inplace_mode);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::SubObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return AddSubVec(
          op,
          [](PrimExpr a, PrimExpr b) { return std::move(a) - std::move(b); },
          inplace_mode);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::MulObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      auto a_res = Mutate(op->a, inplace_mode);
      bool a_unchanged = a_res.UnchangedOrSameAs(op->a);
      PrimExpr a = std::move(a_res).ValueOrUnchanged(op->a);

      auto b_res = Mutate(op->b, inplace_mode);
      bool b_unchanged = b_res.UnchangedOrSameAs(op->b);
      PrimExpr b = std::move(b_res).ValueOrUnchanged(op->b);

      if (a_unchanged && b_unchanged) {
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
          return prim::Ramp(a_ramp->base * b, a_ramp->stride * b,
                            a_ramp->lanes);
        }
        if (b_ramp && a.ty().IsScalar() && analyzer_->CanProve(a > 0)) {
          return prim::Ramp(b_ramp->base * a, b_ramp->stride * a,
                            b_ramp->lanes);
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

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::DivObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::Div>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::ModObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::Mod>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::FloorDivObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::FloorDiv>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::FloorModObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::FloorMod>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::MinObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::Min>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::MaxObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::Max>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::EQObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::EQ>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::NEObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::NE>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::LTObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::LT>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::LEObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::LE>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::GTObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::GT>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::GEObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::GE>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::AndObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::And>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::OrObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::Or>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::LShiftObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::LShift>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::RShiftObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::RShift>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseAndObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::BitwiseAnd>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseOrObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::BitwiseOr>(op, inplace_mode);
    }
    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseXorObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      return BinaryVec<prim::BitwiseXor>(op, inplace_mode);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseNotObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      auto a_res = Mutate(op->a, inplace_mode);
      if (a_res.UnchangedOrSameAs(op->a)) {
        return ffi::Unchanged();
      }
      return prim::BitwiseNot(std::move(a_res).ValueOrUnchanged(op->a),
                              op->loc);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::NotObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      auto a_res = Mutate(op->a, inplace_mode);
      if (a_res.UnchangedOrSameAs(op->a)) {
        return ffi::Unchanged();
      }
      return !std::move(a_res).ValueOrUnchanged(op->a);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::RampObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      PrimExpr base = Mutate(op->base, inplace_mode).ValueOrUnchanged(op->base);
      PrimExpr stride =
          Mutate(op->stride, inplace_mode).ValueOrUnchanged(op->stride);
      if (base.same_as(op->base) && stride.same_as(op->stride)) {
        return ffi::Unchanged();
      }
      ICHECK(!base.ty().IsScalableVector())
          << "Creating scalable vectors from existing vectors is not "
             "supported.";
      ICHECK(!stride.ty().IsScalableVector())
          << "Ramp stride with scalable dtype is not supported";
      if (base.ty().IsFixedLengthVector() && stride.ty().IsScalar()) {
        const auto *op_lanes_imm = op->lanes.as<IntImmObj>();
        ICHECK(op_lanes_imm != nullptr)
            << "Vectorizing over existing scalable vectors is not supported.";
        if (const auto *base_ramp = base.as<prim::RampObj>()) {
          int op_lanes = static_cast<int>(IntImmVal(op_lanes_imm));
          int base_ramp_lanes = static_cast<int>(
              IntImmVal(base_ramp->lanes.as_or_throw<IntImm>()));
          if (analyzer_->CanProve(
                  base_ramp->stride ==
                  stride * MakeConst(stride.ty(), base_ramp_lanes))) {
            return prim::Ramp(base_ramp->base, stride,
                              op_lanes * base_ramp_lanes, op->loc);
          }
        }
      }
      int lanes = std::max(base.ty().lanes(), stride.ty().lanes());
      base = BroadcastTo(std::move(base), lanes, false);
      stride = BroadcastTo(std::move(stride), lanes, false);
      ffi::Array<PrimExpr> elems;
      elems.reserve(lanes);
      for (int i = 0; i < lanes; ++i) {
        elems.push_back(prim::Ramp(prim::Shuffle::ExtractElement(base, i),
                                   prim::Shuffle::ExtractElement(stride, i),
                                   op->lanes));
      }
      return prim::Shuffle::Concat(std::move(elems), op->loc);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::BroadcastObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      PrimExpr value =
          Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
      if (IsVectorType(value.ty())) {
        need_scalarize_ = true;
        return ffi::Unchanged();
      }
      if (value.same_as(op->value)) {
        return ffi::Unchanged();
      }
      return prim::Broadcast(std::move(value), op->lanes, op->loc);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::SelectObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      PrimExpr cond =
          Mutate(op->condition, inplace_mode).ValueOrUnchanged(op->condition);
      PrimExpr t =
          Mutate(op->true_value, inplace_mode).ValueOrUnchanged(op->true_value);
      PrimExpr f = Mutate(op->false_value, inplace_mode)
                       .ValueOrUnchanged(op->false_value);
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
        return prim::Select(
            std::move(cond), BroadcastTo(std::move(t), lanes, is_scalable),
            BroadcastTo(std::move(f), lanes, is_scalable), op->loc);
      }
      int lanes = std::max({GetLanesOrVScaleFactor(cond.ty()),
                            GetLanesOrVScaleFactor(t.ty()),
                            GetLanesOrVScaleFactor(f.ty())});
      bool is_scalable = cond.ty().IsScalableVector() ||
                         t.ty().IsScalableVector() || f.ty().IsScalableVector();
      return prim::Select(BroadcastTo(std::move(cond), lanes, is_scalable),
                          BroadcastTo(std::move(t), lanes, is_scalable),
                          BroadcastTo(std::move(f), lanes, is_scalable),
                          op->loc);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::CastObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      PrimExpr value =
          Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
      if (value.same_as(op->value)) {
        return ffi::Unchanged();
      }
      PrimType op_ty = op->ty.as_or_throw<PrimType>();
      PrimType new_dtype =
          WithLanesOrVScaleFactor(op_ty, GetLanesOrVScaleFactor(value.ty()),
                                  value.ty().IsScalableVector());
      return prim::Cast(new_dtype, std::move(value), op->loc);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const FloatImmObj *op,
                                       ffi::InplaceMode) final {
      (void)op;
      return ffi::Unchanged();
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const IntImmObj *op,
                                       ffi::InplaceMode) final {
      (void)op;
      return ffi::Unchanged();
    }

    ffi::UnchangedOr<Expr> Mutate_(const StringImmObj *op,
                                   ffi::InplaceMode) final {
      (void)op;
      return ffi::Unchanged();
    }

    ffi::UnchangedOr<Expr> Mutate_(const VarObj *op, ffi::InplaceMode) final {
      if (def_region_kind() != kTVMFFIDefRegionKindNone) {
        return ffi::Unchanged();
      }
      if (op == var_.get()) {
        return ramp_;
      }
      auto it = let_binding_.find(op);
      if (it != let_binding_.end()) {
        return it->second;
      }
      return ffi::Unchanged();
    }

    ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3 &&
          op->ty.as<PrimTypeObj>() != nullptr) {
        return MutateIfThenElseExpr_(op, inplace_mode);
      }
      if (op->op.same_as(tirx::reinterpret_op()) && op->args.size() == 1 &&
          op->ty.as<PrimTypeObj>() != nullptr) {
        return MutateReinterpretExpr_(op, inplace_mode);
      }
      if (op->op.same_as(tl_cast_op()) && !op->args.empty() &&
          op->ty.as<PrimTypeObj>() != nullptr) {
        return MutateAnnotatedCastExpr_(op, inplace_mode);
      }

      auto optional_op = op->op.as<Op>();
      auto opt_prim_ty = op->ty.as<PrimType>();
      bool vectorizable = optional_op.has_value() && opt_prim_ty.has_value() &&
                          op_vectorizable_.get(optional_op.value(), false) &&
                          !opt_prim_ty.value().IsScalableVector();

      if (!vectorizable) {
        ffi::Array<Expr> new_args;
        new_args.reserve(op->args.size());
        bool changed = false;
        for (const Expr &arg : op->args) {
          if (auto pe = arg.as<PrimExpr>()) {
            PrimExpr new_arg =
                Mutate(pe.value(), inplace_mode).ValueOrUnchanged(pe.value());
            if (IsVectorType(new_arg.ty())) {
              need_scalarize_ = true;
              return ffi::Unchanged();
            }
            if (!new_arg.same_as(pe.value())) {
              changed = true;
            }
            new_args.push_back(std::move(new_arg));
          } else {
            Expr new_arg = Mutate(arg, inplace_mode).ValueOrUnchanged(arg);
            if (!new_arg.same_as(arg)) {
              changed = true;
            }
            new_args.push_back(std::move(new_arg));
          }
        }
        if (!changed) {
          return ffi::Unchanged();
        }
        return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                    op->loc);
      }

      int lane = 0;
      ffi::Array<PrimExpr> prim_args;
      prim_args.reserve(op->args.size());
      for (const Expr &arg : op->args) {
        prim_args.push_back(arg.as_or_throw<PrimExpr>());
      }
      ffi::Array<PrimExpr> new_prim_args = MutateArray(prim_args, &lane);
      if (prim_args.same_as(new_prim_args)) {
        return ffi::Unchanged();
      }
      ffi::Array<Expr> new_args;
      new_args.reserve(new_prim_args.size());
      for (const PrimExpr &a : new_prim_args) {
        new_args.push_back(a);
      }
      return Call(opt_prim_ty.value().WithLanes(lane), op->op,
                  std::move(new_args), op->attrs, op->ty_args, op->loc);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      ffi::Array<PrimExpr> indices;
      indices.reserve(op->indices.size());
      bool changed = false;
      for (const PrimExpr &index : op->indices) {
        PrimExpr new_idx = Mutate(index, inplace_mode).ValueOrUnchanged(index);
        if (!new_idx.same_as(index)) {
          changed = true;
        }
        indices.push_back(std::move(new_idx));
      }
      if (!changed) {
        return ffi::Unchanged();
      }
      return TensorLoad(op->source, std::move(indices), op->loc);
    }

    ffi::UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *op,
                                       ffi::InplaceMode inplace_mode) final {
      PrimExpr value =
          Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
      auto it = let_binding_.find(op->var.get());
      if (it != let_binding_.end()) {
        ICHECK(deep_equal_(it->second, value))
            << "Let cannot bind the same var to two different values";
      }
      if (GetLanesOrVScaleFactor(value.ty()) !=
          GetLanesOrVScaleFactor(op->value.ty())) {
        Var new_var = op->var.CopyWithDType(value.ty());
        let_binding_.insert_or_assign(op->var.get(),
                                      new_var.as_or_throw<PrimExpr>());
        PrimExpr body =
            Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
        return prim::Let(std::move(new_var), std::move(value), std::move(body),
                         op->loc);
      }
      let_binding_.insert_or_assign(op->var.get(),
                                    op->var.as_or_throw<PrimExpr>());
      PrimExpr body = Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
      if (value.same_as(op->value) && body.same_as(op->body)) {
        return ffi::Unchanged();
      }
      return prim::Let(op->var, std::move(value), std::move(body), op->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      ffi::Array<PrimExpr> indices;
      indices.reserve(op->indices.size());
      bool indices_changed = false;
      for (const PrimExpr &index : op->indices) {
        PrimExpr new_idx = Mutate(index, inplace_mode).ValueOrUnchanged(index);
        if (!new_idx.same_as(index)) {
          indices_changed = true;
        }
        indices.push_back(std::move(new_idx));
      }

      PrimExpr value =
          Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
      if (need_scalarize_) {
        return ffi::Unchanged();
      }

      if (!indices_changed && value.same_as(op->value)) {
        return ffi::Unchanged();
      }

      tirx::TensorVar dest = op->dest.as_or_throw<tirx::TensorVar>();
      ICHECK(!dest.dtype().IsScalableVector())
          << "Vectorizing over scalable tensor elements is not supported in "
             "vectorizer.";
      int other_index_lanes = dest.dtype().lanes();
      for (size_t i = 0; i + 1 < indices.size(); ++i) {
        other_index_lanes *= indices[i].ty().lanes();
        ICHECK(!indices[i].ty().IsScalableVector())
            << "Only the last index can be scalable.";
      }

      PrimType last_index_dtype = indices[indices.size() - 1].ty();
      int lanes_in_last_index = GetLanesOrVScaleFactor(last_index_dtype);
      int index_lanes = other_index_lanes * lanes_in_last_index;

      int value_dtype_lanes = GetLanesOrVScaleFactor(value.ty());
      bool is_last_index_scalable = last_index_dtype.IsScalableVector();
      int total_lanes = std::max(index_lanes, value_dtype_lanes);

      ICHECK_EQ(total_lanes % other_index_lanes, 0)
          << "When storing to tensor " << dest->name << ", cannot produce "
          << total_lanes
          << " lanes of storage location by changing the last index.";
      int last_index_lanes = total_lanes / other_index_lanes;

      indices.Set(indices.size() - 1,
                  BroadcastTo(indices[indices.size() - 1], last_index_lanes,
                              is_last_index_scalable));
      PrimExpr new_value =
          BroadcastTo(std::move(value), total_lanes, is_last_index_scalable);
      return TensorStore(op->dest, std::move(indices), std::move(new_value),
                         op->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      if (op->kind == ForKind::kVectorized) {
        LOG(WARNING) << "Detect vectorize inside vectorized loop, ignoring...";
      }
      ICHECK(prim::IsZero(op->begin));
      ICHECK(!IsVectorType(op->end.ty()));
      PrimExpr end = Mutate(op->end, inplace_mode).ValueOrUnchanged(op->end);
      if (need_scalarize_ || IsVectorType(end.ty())) {
        need_scalarize_ = false;
        return Scalarize(ffi::GetRef<Stmt>(op));
      }
      SeqStmt body = Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
      if (end.same_as(op->end) && body.same_as(op->body)) {
        return ffi::Unchanged();
      }
      return For(op->var, op->begin, std::move(end), op->step, op->kind,
                 std::move(body), op->annotations, op->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      ICHECK(!IsVectorType(op->condition.ty()));
      PrimExpr condition =
          Mutate(op->condition, inplace_mode).ValueOrUnchanged(op->condition);
      if (need_scalarize_ || IsVectorType(condition.ty())) {
        need_scalarize_ = false;
        return Scalarize(ffi::GetRef<Stmt>(op));
      }
      SeqStmt then_case =
          Mutate(op->then_case, inplace_mode).ValueOrUnchanged(op->then_case);
      ffi::Optional<SeqStmt> else_case = std::nullopt;
      if (op->else_case.has_value()) {
        else_case = Mutate(op->else_case.value(), inplace_mode)
                        .ValueOrUnchanged(op->else_case.value());
      }
      if (condition.same_as(op->condition) &&
          then_case.same_as(op->then_case) &&
          else_case.same_as(op->else_case)) {
        return ffi::Unchanged();
      }
      return If(std::move(condition), std::move(then_case),
                std::move(else_case), op->loc);
    }

    ffi::UnchangedOr<Stmt> Mutate_(const WhileObj *op, ffi::InplaceMode) final {
      (void)op;
      LOG(FATAL) << "A while loop inside a vectorized loop not supported.";
      return ffi::Unchanged();
    }

    ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                   ffi::InplaceMode inplace_mode) final {
      // Tensor allocation/declaration: Bind(tensor_var, ...)
      if (auto tv = op->var.as<tirx::TensorVar>()) {
        for (const PrimExpr &extent : tv.value().shape()) {
          PrimExpr new_ext =
              Mutate(extent, inplace_mode).ValueOrUnchanged(extent);
          if (need_scalarize_ || IsVectorType(new_ext.ty())) {
            LOG(WARNING) << "Cannot handle vector extent in alloc of "
                         << tv.value()->name;
            need_scalarize_ = true;
            return ffi::Unchanged();
          }
        }
        return tirx::StmtExprMutator::Mutate_(op, inplace_mode);
      }

      // Scalar Bind: Bind(var, prim_expr)
      auto orig_prim = op->value.as<PrimExpr>();
      if (!orig_prim.has_value()) {
        return tirx::StmtExprMutator::Mutate_(op, inplace_mode);
      }
      PrimExpr value = Mutate(orig_prim.value(), inplace_mode)
                           .ValueOrUnchanged(orig_prim.value());
      if (need_scalarize_) {
        return ffi::Unchanged();
      }
      ICHECK(!let_binding_.count(op->var.get()))
          << "SSA violation, a single var is bound twice";

      if (GetLanesOrVScaleFactor(value.ty()) !=
          GetLanesOrVScaleFactor(orig_prim.value().ty())) {
        Var new_var = op->var.CopyWithDType(value.ty());
        let_binding_.insert_or_assign(op->var.get(),
                                      new_var.as_or_throw<PrimExpr>());
        return Bind(std::move(new_var), std::move(value), op->loc);
      }
      let_binding_.insert_or_assign(op->var.get(),
                                    op->var.as_or_throw<PrimExpr>());
      if (value.same_as(orig_prim.value())) {
        return ffi::Unchanged();
      }
      return Bind(op->var, std::move(value), op->loc);
    }

  private:
    ffi::UnchangedOr<Expr>
    MutateIfThenElseExpr_(const CallObj *op, ffi::InplaceMode inplace_mode) {
      PrimExpr orig_cond = op->args[0].as_or_throw<PrimExpr>();
      PrimExpr cond =
          Mutate(orig_cond, inplace_mode).ValueOrUnchanged(orig_cond);
      if (IsVectorType(cond.ty())) {
        need_scalarize_ = true;
        return ffi::Unchanged();
      }
      PrimExpr orig_t = op->args[1].as_or_throw<PrimExpr>();
      PrimExpr orig_f = op->args[2].as_or_throw<PrimExpr>();
      PrimExpr t = Mutate(orig_t, inplace_mode).ValueOrUnchanged(orig_t);
      PrimExpr f = Mutate(orig_f, inplace_mode).ValueOrUnchanged(orig_f);
      if (cond.same_as(orig_cond) && t.same_as(orig_t) && f.same_as(orig_f)) {
        return ffi::Unchanged();
      }
      int lanes = std::max(GetLanesOrVScaleFactor(t.ty()),
                           GetLanesOrVScaleFactor(f.ty()));
      bool is_scalable = t.ty().IsScalableVector() || f.ty().IsScalableVector();
      t = BroadcastTo(std::move(t), lanes, is_scalable);
      f = BroadcastTo(std::move(f), lanes, is_scalable);
      PrimType op_ty = op->ty.as_or_throw<PrimType>();
      PrimType new_ty = WithLanesOrVScaleFactor(op_ty, lanes, is_scalable);
      return Call(new_ty, op->op, {std::move(cond), std::move(t), std::move(f)},
                  op->attrs, op->ty_args, op->loc);
    }

    ffi::UnchangedOr<Expr>
    MutateReinterpretExpr_(const CallObj *op, ffi::InplaceMode inplace_mode) {
      ICHECK(op->op.same_as(tirx::reinterpret_op()));
      PrimExpr orig_val = op->args[0].as_or_throw<PrimExpr>();
      PrimExpr value =
          Mutate(orig_val, inplace_mode).ValueOrUnchanged(orig_val);
      if (value.same_as(orig_val)) {
        return ffi::Unchanged();
      }
      PrimType op_ty = op->ty.as_or_throw<PrimType>();
      PrimType new_ty =
          WithLanesOrVScaleFactor(op_ty, GetLanesOrVScaleFactor(value.ty()),
                                  value.ty().IsScalableVector());
      return Call(new_ty, op->op, {std::move(value)}, op->attrs, op->ty_args,
                  op->loc);
    }

    ffi::UnchangedOr<Expr>
    MutateAnnotatedCastExpr_(const CallObj *op, ffi::InplaceMode inplace_mode) {
      // Vectorize value, optional rbits arg (args[1]), and PrimExpr annotation
      // entries (e.g. "rbits" for stochastic-rounding casts).
      PrimExpr orig_val = op->args[0].as_or_throw<PrimExpr>();
      PrimExpr value =
          Mutate(orig_val, inplace_mode).ValueOrUnchanged(orig_val);

      bool rbits_changed = false;
      ffi::Optional<PrimExpr> new_rbits = std::nullopt;
      if (op->args.size() >= 2U) {
        if (auto orig_rbits = op->args[1].as<PrimExpr>()) {
          PrimExpr mutated_rbits = Mutate(orig_rbits.value(), inplace_mode)
                                       .ValueOrUnchanged(orig_rbits.value());
          if (!mutated_rbits.same_as(orig_rbits.value())) {
            rbits_changed = true;
            new_rbits = std::move(mutated_rbits);
          }
        }
      }

      ffi::Map<ffi::String, ffi::Any> old_annos = GetCallAnnotations(op);
      ffi::Map<ffi::String, ffi::Any> new_annos;
      bool annotations_changed = false;
      for (const auto &kv : old_annos) {
        if (auto opt = kv.second.as<PrimExpr>()) {
          PrimExpr new_v =
              Mutate(opt.value(), inplace_mode).ValueOrUnchanged(opt.value());
          new_annos.Set(kv.first, new_v);
          if (!new_v.same_as(opt.value())) {
            annotations_changed = true;
          }
        } else {
          new_annos.Set(kv.first, kv.second);
        }
      }
      if (value.same_as(orig_val) && !rbits_changed && !annotations_changed) {
        return ffi::Unchanged();
      }
      PrimType op_ty = op->ty.as_or_throw<PrimType>();
      PrimType new_ty =
          WithLanesOrVScaleFactor(op_ty, GetLanesOrVScaleFactor(value.ty()),
                                  value.ty().IsScalableVector());
      ffi::Array<Expr> new_args = op->args;
      new_args.Set(0, std::move(value));
      if (rbits_changed) {
        new_args.Set(1, std::move(new_rbits.value()));
      }
      return Call(new_ty, op->op, std::move(new_args),
                  annotations_changed ? MakeCallAttrs(new_annos) : op->attrs,
                  op->ty_args, op->loc);
    }

    Stmt Scalarize(Stmt stmt) {
      PrimType ty = var_.ty();
      PrimVar idx(var_->name + ".s", ty);
      stmt = SubstituteMap(stmt, {{Var(var_), PrimExpr(idx)}});
      PrimExpr end =
          var_lanes_.ty() == ty ? var_lanes_ : prim::cast(var_lanes_, ty);
      return For(std::move(idx), MakeZero(ty), std::move(end), MakeOne(ty),
                 ForKind::kDefault, SeqStmt(std::move(stmt)));
    }

    ffi::Array<PrimExpr> MutateArray(ffi::Array<PrimExpr> arr, int *p_lanes) {
      if (arr.empty()) {
        return arr;
      }
      int &lanes = *p_lanes;
      bool changed = false;
      std::vector<PrimExpr> new_arr;
      new_arr.reserve(arr.size());
      for (size_t i = 0; i < arr.size(); ++i) {
        PrimExpr old_elem = arr[i];
        PrimExpr new_elem = Mutate(old_elem, ffi::InplaceMode::kDisallow)
                                .ValueOrUnchanged(old_elem);
        if (!new_elem.same_as(old_elem)) {
          changed = true;
        }
        lanes = std::max(lanes, new_elem.ty().lanes());
        new_arr.push_back(std::move(new_elem));
      }

      for (size_t i = 0; i < arr.size(); ++i) {
        if (new_arr[i].ty().lanes() != lanes) {
          new_arr[i] = BroadcastTo(std::move(new_arr[i]), lanes, false);
          changed = true;
        }
      }
      if (!changed) {
        return arr;
      }
      return ffi::Array<PrimExpr>(new_arr);
    }

    template <typename TOp, typename T>
    ffi::UnchangedOr<PrimExpr> BinaryVec(const T *op,
                                         ffi::InplaceMode inplace_mode) {
      static_assert(std::is_same_v<typename TOp::ContainerType, T>,
                    "constraint");
      auto a_res = Mutate(op->a, inplace_mode);
      bool a_unchanged = a_res.UnchangedOrSameAs(op->a);
      PrimExpr a = std::move(a_res).ValueOrUnchanged(op->a);

      auto b_res = Mutate(op->b, inplace_mode);
      bool b_unchanged = b_res.UnchangedOrSameAs(op->b);
      PrimExpr b = std::move(b_res).ValueOrUnchanged(op->b);

      if (a_unchanged && b_unchanged) {
        return ffi::Unchanged();
      }
      int lanes = std::max(GetLanesOrVScaleFactor(a.ty()),
                           GetLanesOrVScaleFactor(b.ty()));
      bool is_scalable = a.ty().IsScalableVector() || b.ty().IsScalableVector();
      return TOp(BroadcastTo(std::move(a), lanes, is_scalable),
                 BroadcastTo(std::move(b), lanes, is_scalable), op->loc);
    }

    template <typename T, typename FCompute>
    ffi::UnchangedOr<PrimExpr> AddSubVec(const T *op, FCompute fcompute,
                                         ffi::InplaceMode inplace_mode) {
      auto a_res = Mutate(op->a, inplace_mode);
      bool a_unchanged = a_res.UnchangedOrSameAs(op->a);
      PrimExpr a = std::move(a_res).ValueOrUnchanged(op->a);

      auto b_res = Mutate(op->b, inplace_mode);
      bool b_unchanged = b_res.UnchangedOrSameAs(op->b);
      PrimExpr b = std::move(b_res).ValueOrUnchanged(op->b);

      if (a_unchanged && b_unchanged) {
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
    bool need_scalarize_{false};
    std::unordered_map<const VarObj *, PrimExpr> let_binding_;
    OpAttrMap<bool> op_vectorizable_ =
        Op::GetAttrMap<bool>(tirx::op_attr::kVectorizable);
  };

  ffi::ObjectPtr<Impl> impl_;
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_LOOP_VECTORIZATION_UTILS_H_
