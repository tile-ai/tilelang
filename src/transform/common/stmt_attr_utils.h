/*!
 * \file stmt_attr_utils.h
 * \brief Shared utilities for visiting, mutating, renewing, and deduplicating
 *        Stmts including CallObj::attrs, ForObj::annotations, and
 *        RegionStmtObj::attrs.
 *
 * tvm-tirx's ExprMutator::Mutate_(CallObj*), StmtExprMutator::Mutate_(ForObj*),
 * tirx::RenewDef, and tirx::SubstituteWithDataTypeLegalization intentionally
 * skip CallObj::attrs and ForObj::annotations. Passes that duplicate, renew,
 * or substitute variables across statements carrying dynamic expressions in
 * attrs/annotations (e.g., "barrier", "tl.pipeline_mbar_phase_expr",
 * "gather4_rows", "gather4_col", "dst_block", "parallel_loop_predicate") must
 * use these helpers so no stale or dangling Var references survive.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_STMT_ATTR_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_STMT_ATTR_UTILS_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>

#include <utility>
#include <vector>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace tirx;

template <typename FVisitExpr, typename FVisitVar>
inline void
VisitAnnotationsMapWith(const ffi::Map<ffi::String, ffi::Any> &annos,
                        FVisitExpr &&visit_expr, FVisitVar &&visit_var);

/*!
 * \brief Visit Expr values and Var/TensorVar keys inside any annotation value.
 *
 * Uses tvm-ffi's type-erased Array<Any> / Map<Any, Any> checks to handle all
 * typed and nested containers in O(1) dispatch without enumerating value types.
 */
template <typename FVisitExpr, typename FVisitVar>
inline void VisitAnnotationAnyWith(const ffi::Any &v, FVisitExpr &&visit_expr,
                                   FVisitVar &&visit_var) {
  if (v.type_index() == ffi::TypeIndex::kTVMFFINone) {
    return;
  }
  if (auto expr = v.as<Expr>()) {
    visit_expr(expr.value());
  } else if (const auto *dict = v.as<DictAttrsObj>()) {
    VisitAnnotationsMapWith(dict->dict, std::forward<FVisitExpr>(visit_expr),
                            std::forward<FVisitVar>(visit_var));
  } else if (auto arr = v.as<ffi::Array<ffi::Any>>()) {
    for (const ffi::Any &elem : arr.value()) {
      VisitAnnotationAnyWith(elem, visit_expr, visit_var);
    }
  } else if (auto any_map = v.as<ffi::Map<ffi::Any, ffi::Any>>()) {
    for (const auto &kv : any_map.value()) {
      const ffi::Any &mk = kv.first;
      const ffi::Any &mv = kv.second;
      if (auto var = mk.as<Var>()) {
        visit_var(var.value());
      } else {
        VisitAnnotationAnyWith(mk, visit_expr, visit_var);
      }
      VisitAnnotationAnyWith(mv, visit_expr, visit_var);
    }
  }
}

/*!
 * \brief Visit Expr values and Var/TensorVar keys inside an annotations/attrs
 * map.
 */
template <typename FVisitExpr, typename FVisitVar>
inline void
VisitAnnotationsMapWith(const ffi::Map<ffi::String, ffi::Any> &annos,
                        FVisitExpr &&visit_expr, FVisitVar &&visit_var) {
  if (annos.empty()) {
    return;
  }
  for (const auto &[k, v] : annos) {
    (void)k;
    VisitAnnotationAnyWith(v, visit_expr, visit_var);
  }
}

/*!
 * \brief Visit an Optional<Attrs> (if it is a DictAttrs) via
 * VisitAnnotationsMapWith.
 */
template <typename FVisitExpr, typename FVisitVar>
inline void VisitCallAttrsWith(const ffi::Optional<Attrs> &attrs,
                               FVisitExpr &&visit_expr, FVisitVar &&visit_var) {
  if (!attrs.has_value()) {
    return;
  }
  if (const auto *dict = attrs.value().as<DictAttrsObj>()) {
    VisitAnnotationsMapWith(dict->dict, std::forward<FVisitExpr>(visit_expr),
                            std::forward<FVisitVar>(visit_var));
  }
}

template <typename FMutateExpr, typename FLookupVar>
inline ffi::Map<ffi::String, ffi::Any>
MutateAnnotationsMapWith(const ffi::Map<ffi::String, ffi::Any> &annos,
                         FMutateExpr &&mutate_expr, FLookupVar &&lookup_var,
                         bool *out_changed);

/*!
 * \brief Recursively mutate Expr values and Var/TensorVar keys inside any
 *        annotation value (Expr, DictAttrs, Array, Map).
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::Any
MutateAnnotationAnyWith(const ffi::Any &v, FMutateExpr &&mutate_expr,
                        FLookupVar &&lookup_var, bool *out_changed) {
  if (v.type_index() == ffi::TypeIndex::kTVMFFINone) {
    *out_changed = false;
    return v;
  }
  if (auto expr = v.as<Expr>()) {
    Expr mutated = mutate_expr(expr.value());
    if (!mutated.same_as(expr.value())) {
      *out_changed = true;
      return ffi::Any(std::move(mutated));
    }
    *out_changed = false;
    return v;
  }
  if (const auto *dict = v.as<DictAttrsObj>()) {
    bool dict_changed = false;
    ffi::Map<ffi::String, ffi::Any> new_dict = MutateAnnotationsMapWith(
        dict->dict, mutate_expr, lookup_var, &dict_changed);
    *out_changed = dict_changed;
    return dict_changed ? ffi::Any(DictAttrs(std::move(new_dict))) : v;
  }
  if (auto arr = v.as<ffi::Array<ffi::Any>>()) {
    bool arr_changed = false;
    ffi::Array<ffi::Any> new_arr;
    new_arr.reserve(arr.value().size());
    for (const ffi::Any &elem : arr.value()) {
      bool elem_changed = false;
      ffi::Any me =
          MutateAnnotationAnyWith(elem, mutate_expr, lookup_var, &elem_changed);
      arr_changed = arr_changed || elem_changed;
      new_arr.push_back(std::move(me));
    }
    *out_changed = arr_changed;
    return arr_changed ? ffi::Any(std::move(new_arr)) : v;
  }
  if (auto any_map = v.as<ffi::Map<ffi::Any, ffi::Any>>()) {
    bool map_changed = false;
    ffi::Map<ffi::Any, ffi::Any> new_map;
    for (const auto &kv : any_map.value()) {
      const ffi::Any &mk = kv.first;
      const ffi::Any &mv = kv.second;
      ffi::Any new_mk = mk;
      if (auto var = mk.as<Var>()) {
        if (ffi::Optional<Var> repl = lookup_var(var.value())) {
          if (!repl.value().same_as(var.value())) {
            new_mk = ffi::Any(repl.value());
            map_changed = true;
          }
        }
      } else {
        bool key_changed = false;
        new_mk =
            MutateAnnotationAnyWith(mk, mutate_expr, lookup_var, &key_changed);
        map_changed = map_changed || key_changed;
      }
      bool val_changed = false;
      ffi::Any new_mv =
          MutateAnnotationAnyWith(mv, mutate_expr, lookup_var, &val_changed);
      map_changed = map_changed || val_changed;
      new_map.Set(std::move(new_mk), std::move(new_mv));
    }
    *out_changed = map_changed;
    return map_changed ? ffi::Any(std::move(new_map)) : v;
  }
  *out_changed = false;
  return v;
}

/*!
 * \brief Mutate values and Var/TensorVar keys inside an annotations/attrs map.
 *
 * \param annos Input attribute/annotation map.
 * \param mutate_expr Callable `(const Expr&) -> Expr` to mutate expression
 * nodes.
 * \param lookup_var Callable `(const Var&) -> ffi::Optional<Var>` to remap Var
 * keys.
 * \param out_changed Set to true iff any entry changed.
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::Map<ffi::String, ffi::Any>
MutateAnnotationsMapWith(const ffi::Map<ffi::String, ffi::Any> &annos,
                         FMutateExpr &&mutate_expr, FLookupVar &&lookup_var,
                         bool *out_changed) {
  if (annos.empty()) {
    *out_changed = false;
    return annos;
  }
  bool changed = false;
  ffi::Map<ffi::String, ffi::Any> result;
  for (const auto &[k, v] : annos) {
    bool elem_changed = false;
    ffi::Any mutated =
        MutateAnnotationAnyWith(v, mutate_expr, lookup_var, &elem_changed);
    changed = changed || elem_changed;
    result.Set(k, elem_changed ? std::move(mutated) : v);
  }
  *out_changed = changed;
  return changed ? result : annos;
}

/*!
 * \brief Mutate an Optional<Attrs> (if it is a DictAttrs) via
 * MutateAnnotationsMapWith.
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::Optional<Attrs>
MutateCallAttrsWith(const ffi::Optional<Attrs> &attrs,
                    FMutateExpr &&mutate_expr, FLookupVar &&lookup_var,
                    bool *out_changed) {
  if (!attrs.has_value()) {
    *out_changed = false;
    return attrs;
  }
  if (const auto *dict = attrs.value().as<DictAttrsObj>()) {
    bool ann_changed = false;
    ffi::Map<ffi::String, ffi::Any> new_dict = MutateAnnotationsMapWith(
        dict->dict, std::forward<FMutateExpr>(mutate_expr),
        std::forward<FLookupVar>(lookup_var), &ann_changed);
    if (ann_changed) {
      *out_changed = true;
      return DictAttrs(std::move(new_dict));
    }
  }
  *out_changed = false;
  return attrs;
}

/*!
 * \brief Helper for StmtExprMutator::Mutate_(const CallObj*) subclasses that
 *        need to mutate CallObj::attrs in addition to the base Call fields.
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::UnchangedOr<Expr>
MutateCallWithAttrs(ffi::UnchangedOr<Expr> base_result, const CallObj *op,
                    FMutateExpr &&mutate_expr, FLookupVar &&lookup_var) {
  const bool base_unchanged = base_result.IsUnchanged();
  Call call = std::move(base_result)
                  .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                  .template as_or_throw<Call>();
  bool ann_changed = false;
  ffi::Optional<Attrs> new_attrs =
      MutateCallAttrsWith(call->attrs, std::forward<FMutateExpr>(mutate_expr),
                          std::forward<FLookupVar>(lookup_var), &ann_changed);
  if (!ann_changed) {
    return base_unchanged ? ffi::UnchangedOr<Expr>(ffi::Unchanged())
                          : ffi::UnchangedOr<Expr>(std::move(call));
  }
  return Expr(Call(call->ty, call->op, call->args, std::move(new_attrs),
                   call->ty_args, call->loc));
}

/*!
 * \brief Helper for StmtExprMutator::Mutate_(const ForObj*) subclasses that
 *        need to mutate ForObj::annotations in addition to the base For fields.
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
  ffi::Map<ffi::String, ffi::Any> new_annos = MutateAnnotationsMapWith(
      loop->annotations, std::forward<FMutateExpr>(mutate_expr),
      std::forward<FLookupVar>(lookup_var), &ann_changed);
  if (!ann_changed) {
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(std::move(loop));
  }
  return Stmt(For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
                  loop->body, std::move(new_annos), loop->loc));
}

/*!
 * \brief Helper for StmtExprMutator::Mutate_(const RegionStmtObj*) subclasses
 *        that need to mutate RegionStmtObj::attrs (including Map Var keys) in
 *        addition to the base RegionStmt fields.
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::UnchangedOr<Stmt>
MutateRegionStmtWithAttrs(ffi::UnchangedOr<Stmt> base_result,
                          const RegionStmtObj *op, FMutateExpr &&mutate_expr,
                          FLookupVar &&lookup_var) {
  const bool base_unchanged = base_result.IsUnchanged();
  RegionStmt reg = std::move(base_result)
                       .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                       .template as_or_throw<RegionStmt>();
  if (!reg->attrs.defined()) {
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
  }
  bool ann_changed = false;
  ffi::Map<ffi::String, ffi::Any> new_dict = MutateAnnotationsMapWith(
      reg->attrs->dict, std::forward<FMutateExpr>(mutate_expr),
      std::forward<FLookupVar>(lookup_var), &ann_changed);
  if (!ann_changed) {
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
  }
  return Stmt(RegionStmt(reg->op, reg->args, reg->body_params,
                         DictAttrs(std::move(new_dict)), reg->body,
                         reg->result_vars, reg->loc));
}

/*!
 * \brief Clone every locally-defined Var (Bind, For, RegionStmt::body_params,
 *        RegionStmt::result_vars, prim::Let, LambdaExpr) inside \p stmt and
 *        remap all uses (including CallObj::attrs, ForObj::annotations,
 *        RegionStmtObj::attrs, and TensorType shapes/layouts) while keeping
 *        free variables untouched.
 *
 * When \p out_var_remaps is non-null, every (old_var, new_var) renewal pair is
 * appended in traversal order so enclosing scopes can propagate Var-keyed
 * annotations (such as tl.dtype_tags, tl.local_var_init, safe_value_map).
 */
TL_DLL Stmt
RenewStmtDefs(const Stmt &stmt,
              std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr);

/*!
 * \brief Shallow-copy any repeated StmtObj pointers in \p stmt so every
 *        statement node in the tree has a distinct object identity.
 */
TL_DLL Stmt MakeStmtUnique(Stmt stmt);

/*!
 * \brief Propagate entries in Var-keyed annotation maps (e.g., tl.dtype_tags,
 *        tl.local_var_init, safe_value_map, layout_map, barrier_init) across
 *        one-to-one or one-to-many Var renewals recorded in \p remaps.
 *
 * Existing keys are preserved so fan-out renewals (where one original Var is
 * cloned into multiple branches or streams) each inherit the original entry.
 * Returns true if \p annos was modified.
 */
TL_DLL bool
PropagateRenewedVarAnnotations(const std::vector<std::pair<Var, Var>> &remaps,
                               ffi::Map<ffi::String, ffi::Any> *annos);

/*!
 * \brief Substitute variables in each Range of \p reg using \p vmap.
 */
TL_DLL TensorRegion SubstituteTensorRegion(const TensorRegion &reg,
                                           const ffi::Map<Var, PrimExpr> &vmap);

/*!
 * \brief Substitute variables across \p stmt AND any expressions/maps inside
 *        CallObj::attrs, ForObj::annotations, and RegionStmtObj::attrs.
 */
TL_DLL Stmt SubstituteStmtWithCallAttrs(const Stmt &stmt,
                                        const ffi::Map<Var, PrimExpr> &vmap);

/*!
 * \brief Check whether \p stmt references \p target anywhere, including inside
 *        CallObj::attrs, ForObj::annotations, and RegionStmtObj::attrs.
 */
TL_DLL bool StmtUsesVar(const Stmt &stmt, const Var &target);

/*!
 * \brief Substitute arbitrary Var -> Expr mappings across a Stmt / Expr /
 *        PrimExpr, including CallObj::attrs, ForObj::annotations, and
 *        RegionStmtObj::attrs (remapping Var map keys when mapped to a Var).
 */
TL_DLL Stmt SubstituteStmtExprMapWithAttrs(const Stmt &stmt,
                                           const ffi::Map<Var, Expr> &vmap);
TL_DLL Expr SubstituteExprMapWithAttrs(const Expr &expr,
                                       const ffi::Map<Var, Expr> &vmap);
TL_DLL PrimExpr SubstitutePrimExprMapWithAttrs(const PrimExpr &expr,
                                               const ffi::Map<Var, Expr> &vmap);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_STMT_ATTR_UTILS_H_
