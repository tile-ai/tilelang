/*!
 * \file for_attr_utils.h
 * \brief Ascend auto-schedule helpers for mutating and substituting inside
 *        ScheduledTIR ForObj::annotations and RegionStmtObj::attrs.
 *
 * These helpers only live during the Ascend auto-schedule sub-pipeline (between
 * NormalizeConflictHints and LowerScheduledTIR) where transient scheduling
 * annotations (conflict_hint, multi_buffer_eligible, multi_buffer_counter_map,
 * storage_epoch_guard_map, write_counter_update_guard_map) are attached to For
 * loops.
 */
#ifndef TVM_TL_ASCEND_TRANSFORM_AUTO_SCHEDULE_FOR_ATTR_UTILS_H_
#define TVM_TL_ASCEND_TRANSFORM_AUTO_SCHEDULE_FOR_ATTR_UTILS_H_

#include <tvm/tirx/stmt_functor.h>

#include <utility>

#include "op/utils.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;

/*!
 * \brief Helper for StmtExprMutator::Mutate_(const ForObj*) subclasses inside
 *        Ascend auto-schedule that mutate transient ForObj::annotations.
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::UnchangedOr<Stmt>
MutateForWithAnnotations(ffi::UnchangedOr<Stmt> base_result, const ForObj *op,
                         FMutateExpr &&mutate_expr, FLookupVar &&lookup_var) {
  const bool base_unchanged = base_result.IsUnchanged();
  For loop = std::move(base_result)
                 .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                 .template as_or_throw<For>();
  bool ann_changed = false;
  ffi::Map<ffi::String, ffi::Any> new_annos = tl::MutateAnnotationsMapWith(
      loop->annotations, std::forward<FMutateExpr>(mutate_expr),
      std::forward<FLookupVar>(lookup_var), &ann_changed);
  if (!ann_changed) {
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(std::move(loop));
  }
  return Stmt(For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
                  loop->body, std::move(new_annos), loop->loc));
}

namespace detail {

class ForAttrPrimSubstitutor : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ForAttrPrimSubstitutor(const ffi::Map<Var, PrimExpr> &vmap)
      : vmap_(vmap) {}

  static Stmt Apply(const Stmt &stmt, const ffi::Map<Var, PrimExpr> &vmap) {
    if (vmap.empty()) {
      return stmt;
    }
    Stmt sub = tl::SubstituteMap(stmt, vmap);
    auto mut = ffi::make_object<ForAttrPrimSubstitutor>(vmap);
    return mut->Mutate(sub, ffi::InplaceMode::kDisallow).ValueOrUnchanged(sub);
  }

private:
  Expr MutateAttrExpr(const Expr &e) const {
    if (auto pe = e.as<PrimExpr>()) {
      return tl::SubstituteMap(pe.value(), vmap_);
    }
    if (auto reg = e.as<TensorRegion>()) {
      return tl::SubstituteTensorRegion(reg.value(), vmap_);
    }
    return e;
  }

  ffi::Optional<Var> LookupAttrVar(const Var &v) const {
    if (auto rep = vmap_.Get(v)) {
      if (auto var_rep = rep.value().as<Var>()) {
        return var_rep;
      }
    }
    return std::nullopt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    return MutateForWithAnnotations(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    return tl::MutateRegionStmtWithAttrs(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  const ffi::Map<Var, PrimExpr> &vmap_;
};

class ForAttrExprMapSubstitutor : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ForAttrExprMapSubstitutor(const ffi::Map<Var, Expr> &vmap)
      : vmap_(vmap) {}

private:
  ffi::Optional<Var> LookupAttrVar(const Var &v) const {
    if (auto rep = vmap_.Get(v)) {
      if (auto var_rep = rep.value().as<Var>()) {
        return var_rep;
      }
    }
    return std::nullopt;
  }

  Expr MutateAttrExpr(const Expr &e) {
    return Mutate(e, ffi::InplaceMode::kDisallow).ValueOrUnchanged(e);
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode mode) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    if (auto rep = vmap_.Get(ffi::GetRef<Var>(op))) {
      return rep.value();
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    return MutateForWithAnnotations(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    return tl::MutateRegionStmtWithAttrs(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  const ffi::Map<Var, Expr> &vmap_;
};

} // namespace detail

inline Stmt SubstituteStmtWithForAttrs(const Stmt &stmt,
                                       const ffi::Map<Var, PrimExpr> &vmap) {
  return detail::ForAttrPrimSubstitutor::Apply(stmt, vmap);
}

inline Stmt SubstituteStmtExprMapWithForAttrs(const Stmt &stmt,
                                              const ffi::Map<Var, Expr> &vmap) {
  if (!stmt.defined() || vmap.empty()) {
    return stmt;
  }
  auto sub = ffi::make_object<detail::ForAttrExprMapSubstitutor>(vmap);
  return sub->Mutate(stmt, ffi::InplaceMode::kDisallow).ValueOrUnchanged(stmt);
}

inline Expr SubstituteExprMapWithForAttrs(const Expr &expr,
                                          const ffi::Map<Var, Expr> &vmap) {
  if (!expr.defined() || vmap.empty()) {
    return expr;
  }
  auto sub = ffi::make_object<detail::ForAttrExprMapSubstitutor>(vmap);
  return sub->Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
}

inline PrimExpr
SubstitutePrimExprMapWithForAttrs(const PrimExpr &expr,
                                  const ffi::Map<Var, Expr> &vmap) {
  if (!expr.defined() || vmap.empty()) {
    return expr;
  }
  auto sub = ffi::make_object<detail::ForAttrExprMapSubstitutor>(vmap);
  return sub->Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
}

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_AUTO_SCHEDULE_FOR_ATTR_UTILS_H_
