/*!
 * \file stmt_attr_utils.h
 * \brief Shared utilities for renewing/substituting/mutating Stmts including
 *        CallObj::attrs, ForObj::annotations, and RegionStmtObj::attrs.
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

#include "layout/layout.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace tirx;

/*!
 * \brief Visit Expr values and Var/TensorVar keys inside an annotations/attrs value.
 *
 * Recurses through nested generic ffi::Map<ffi::Any, ffi::Any>,
 * ffi::Array<ffi::Any>, and DictAttrsObj in addition to typed containers.
 */
template <typename FVisitExpr, typename FVisitVar>
inline void VisitAnnotationsMapWith(
    const ffi::Map<ffi::String, ffi::Any> &annos, FVisitExpr &&visit_expr,
    FVisitVar &&visit_var);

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
  } else if (auto arr = v.as<ffi::Array<PrimExpr>>()) {
    for (const PrimExpr &elem : arr.value()) {
      visit_expr(elem);
    }
  } else if (auto arr = v.as<ffi::Array<Expr>>()) {
    for (const Expr &elem : arr.value()) {
      visit_expr(elem);
    }
  } else if (auto arr = v.as<ffi::Array<ffi::Any>>()) {
    for (const ffi::Any &elem : arr.value()) {
      VisitAnnotationAnyWith(elem, visit_expr, visit_var);
    }
  } else if (auto var_arr_map =
                 v.as<ffi::Map<Var, ffi::Array<PrimExpr>>>()) {
    for (const auto &[mk, mv] : var_arr_map.value()) {
      visit_var(mk);
      for (const PrimExpr &elem : mv) {
        visit_expr(elem);
      }
    }
  } else if (auto tv_layout = v.as<ffi::Map<TensorVar, tl::Layout>>()) {
    for (const auto &[mk, mv] : tv_layout.value()) {
      (void)mv;
      visit_var(mk);
    }
  } else if (auto var_layout = v.as<ffi::Map<Var, tl::Layout>>()) {
    for (const auto &[mk, mv] : var_layout.value()) {
      (void)mv;
      visit_var(mk);
    }
  } else if (auto var_str = v.as<ffi::Map<Var, ffi::String>>()) {
    for (const auto &[mk, mv] : var_str.value()) {
      (void)mv;
      visit_var(mk);
    }
  } else if (auto var_expr = v.as<ffi::Map<Var, PrimExpr>>()) {
    for (const auto &[mk, mv] : var_expr.value()) {
      visit_var(mk);
      visit_expr(mv);
    }
  } else if (auto any_map = v.as<ffi::Map<ffi::Any, ffi::Any>>()) {
    for (const auto &[mk, mv] : any_map.value()) {
      VisitAnnotationAnyWith(mk, visit_expr, visit_var);
      VisitAnnotationAnyWith(mv, visit_expr, visit_var);
    }
  }
}

/*!
 * \brief Visit Expr values and Var/TensorVar keys inside an annotations/attrs map.
 *
 * Mirrors MutateAnnotationsMapWith for read-only visitors/collectors.
 */
template <typename FVisitExpr, typename FVisitVar>
inline void VisitAnnotationsMapWith(
    const ffi::Map<ffi::String, ffi::Any> &annos, FVisitExpr &&visit_expr,
    FVisitVar &&visit_var) {
  if (annos.empty()) {
    return;
  }
  for (const auto &[k, v] : annos) {
    (void)k;
    VisitAnnotationAnyWith(v, visit_expr, visit_var);
  }
}

/*!
 * \brief Visit an Optional<Attrs> (if it is a DictAttrs) via VisitAnnotationsMapWith.
 */
template <typename FVisitExpr, typename FVisitVar>
inline void VisitCallAttrsWith(const ffi::Optional<Attrs> &attrs,
                               FVisitExpr &&visit_expr,
                               FVisitVar &&visit_var) {
  if (!attrs.has_value()) {
    return;
  }
  if (const auto *dict = attrs.value().as<DictAttrsObj>()) {
    VisitAnnotationsMapWith(dict->dict, std::forward<FVisitExpr>(visit_expr),
                            std::forward<FVisitVar>(visit_var));
  }
}

/*!
 * \brief Mutate values and Var/TensorVar keys inside an annotations/attrs map.
 *
 * Handles Expr (PrimExpr, Var, TensorVar, TensorLoad, TensorRegion, Call, ...),
 * Array<PrimExpr>, Array<Expr>, Map<Var, Array<PrimExpr>>,
 * Map<TensorVar, tl::Layout>, Map<Var, tl::Layout>, Map<Var, String>, and
 * Map<Var, PrimExpr>.
 *
 * \param annos Input attribute/annotation map.
 * \param mutate_expr Callable `(const Expr&) -> Expr` to mutate expression nodes.
 * \param lookup_var Callable `(const Var&) -> ffi::Optional<Var>` to remap Var keys.
 * \param out_changed Set to true iff any entry changed.
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::Map<ffi::String, ffi::Any> MutateAnnotationsMapWith(
    const ffi::Map<ffi::String, ffi::Any> &annos, FMutateExpr &&mutate_expr,
    FLookupVar &&lookup_var, bool *out_changed) {
  if (annos.empty()) {
    *out_changed = false;
    return annos;
  }
  bool changed = false;
  ffi::Map<ffi::String, ffi::Any> result;
  for (const auto &[k, v] : annos) {
    if (auto expr = v.as<Expr>()) {
      Expr mutated = mutate_expr(expr.value());
      const bool elem_changed = !mutated.same_as(expr.value());
      changed = changed || elem_changed;
      result.Set(k, elem_changed ? ffi::Any(std::move(mutated)) : v);
    } else if (auto arr = v.as<ffi::Array<PrimExpr>>()) {
      bool arr_changed = false;
      ffi::Array<PrimExpr> new_arr;
      new_arr.reserve(arr.value().size());
      for (const PrimExpr &elem : arr.value()) {
        Expr me = mutate_expr(elem);
        arr_changed = arr_changed || !me.same_as(elem);
        new_arr.push_back(me.as_or_throw<PrimExpr>());
      }
      changed = changed || arr_changed;
      result.Set(k, arr_changed ? ffi::Any(std::move(new_arr)) : v);
    } else if (auto arr = v.as<ffi::Array<Expr>>()) {
      bool arr_changed = false;
      ffi::Array<Expr> new_arr;
      new_arr.reserve(arr.value().size());
      for (const Expr &elem : arr.value()) {
        Expr me = mutate_expr(elem);
        arr_changed = arr_changed || !me.same_as(elem);
        new_arr.push_back(std::move(me));
      }
      changed = changed || arr_changed;
      result.Set(k, arr_changed ? ffi::Any(std::move(new_arr)) : v);
    } else if (auto var_arr_map =
                   v.as<ffi::Map<Var, ffi::Array<PrimExpr>>>()) {
      bool map_changed = false;
      ffi::Map<Var, ffi::Array<PrimExpr>> new_map;
      for (const auto &[mk, mv] : var_arr_map.value()) {
        Var new_mk = mk;
        if (ffi::Optional<Var> repl = lookup_var(mk)) {
          if (!repl.value().same_as(mk)) {
            new_mk = repl.value();
            map_changed = true;
          }
        }
        ffi::Array<PrimExpr> new_mv;
        new_mv.reserve(mv.size());
        for (const PrimExpr &elem : mv) {
          Expr me = mutate_expr(elem);
          map_changed = map_changed || !me.same_as(elem);
          new_mv.push_back(me.as_or_throw<PrimExpr>());
        }
        new_map.Set(std::move(new_mk), std::move(new_mv));
      }
      changed = changed || map_changed;
      result.Set(k, map_changed ? ffi::Any(std::move(new_map)) : v);
    } else if (auto tv_layout = v.as<ffi::Map<TensorVar, tl::Layout>>()) {
      bool map_changed = false;
      ffi::Map<TensorVar, tl::Layout> new_map;
      for (const auto &[mk, mv] : tv_layout.value()) {
        TensorVar new_mk = mk;
        if (ffi::Optional<Var> repl = lookup_var(mk)) {
          if (!repl.value().same_as(mk)) {
            new_mk = repl.value().as_or_throw<TensorVar>();
            map_changed = true;
          }
        }
        new_map.Set(std::move(new_mk), mv);
      }
      changed = changed || map_changed;
      result.Set(k, map_changed ? ffi::Any(std::move(new_map)) : v);
    } else if (auto var_layout = v.as<ffi::Map<Var, tl::Layout>>()) {
      bool map_changed = false;
      ffi::Map<Var, tl::Layout> new_map;
      for (const auto &[mk, mv] : var_layout.value()) {
        Var new_mk = mk;
        if (ffi::Optional<Var> repl = lookup_var(mk)) {
          if (!repl.value().same_as(mk)) {
            new_mk = repl.value();
            map_changed = true;
          }
        }
        new_map.Set(std::move(new_mk), mv);
      }
      changed = changed || map_changed;
      result.Set(k, map_changed ? ffi::Any(std::move(new_map)) : v);
    } else if (auto var_str = v.as<ffi::Map<Var, ffi::String>>()) {
      bool map_changed = false;
      ffi::Map<Var, ffi::String> new_map;
      for (const auto &[mk, mv] : var_str.value()) {
        Var new_mk = mk;
        if (ffi::Optional<Var> repl = lookup_var(mk)) {
          if (!repl.value().same_as(mk)) {
            new_mk = repl.value();
            map_changed = true;
          }
        }
        new_map.Set(std::move(new_mk), mv);
      }
      changed = changed || map_changed;
      result.Set(k, map_changed ? ffi::Any(std::move(new_map)) : v);
    } else if (auto var_expr = v.as<ffi::Map<Var, PrimExpr>>()) {
      bool map_changed = false;
      ffi::Map<Var, PrimExpr> new_map;
      for (const auto &[mk, mv] : var_expr.value()) {
        Var new_mk = mk;
        if (ffi::Optional<Var> repl = lookup_var(mk)) {
          if (!repl.value().same_as(mk)) {
            new_mk = repl.value();
            map_changed = true;
          }
        }
        Expr nmv = mutate_expr(mv);
        map_changed = map_changed || !nmv.same_as(mv);
        new_map.Set(std::move(new_mk), nmv.as_or_throw<PrimExpr>());
      }
      changed = changed || map_changed;
      result.Set(k, map_changed ? ffi::Any(std::move(new_map)) : v);
    } else {
      result.Set(k, v);
    }
  }
  *out_changed = changed;
  return changed ? result : annos;
}

/*!
 * \brief Mutate an Optional<Attrs> (if it is a DictAttrs) via MutateAnnotationsMapWith.
 */
template <typename FMutateExpr, typename FLookupVar>
inline ffi::Optional<Attrs> MutateCallAttrsWith(
    const ffi::Optional<Attrs> &attrs, FMutateExpr &&mutate_expr,
    FLookupVar &&lookup_var, bool *out_changed) {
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
inline ffi::UnchangedOr<Expr> MutateCallWithAttrs(
    ffi::UnchangedOr<Expr> base_result, const CallObj *op,
    FMutateExpr &&mutate_expr, FLookupVar &&lookup_var) {
  const bool base_unchanged = base_result.IsUnchanged();
  Call call = std::move(base_result)
                  .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                  .template as_or_throw<Call>();
  bool ann_changed = false;
  ffi::Optional<Attrs> new_attrs = MutateCallAttrsWith(
      call->attrs, std::forward<FMutateExpr>(mutate_expr),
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
inline ffi::UnchangedOr<Stmt> MutateForWithAnnotations(
    ffi::UnchangedOr<Stmt> base_result, const ForObj *op,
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
TL_DLL Stmt RenewStmtDefs(
    const Stmt &stmt,
    std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr);

/*!
 * \brief Propagate entries in Var-keyed annotation maps (e.g., tl.dtype_tags,
 *        tl.local_var_init, safe_value_map, layout_map, barrier_init) across
 *        one-to-one or one-to-many Var renewals recorded in \p remaps.
 *
 * Existing keys are preserved so fan-out renewals (where one original Var is
 * cloned into multiple branches or streams) each inherit the original entry.
 * Returns true if \p annos was modified.
 */
TL_DLL bool PropagateRenewedVarAnnotations(
    const std::vector<std::pair<Var, Var>> &remaps,
    ffi::Map<ffi::String, ffi::Any> *annos);

/*!
 * \brief Substitute variables across \p stmt AND any expressions/maps inside
 *        CallObj::attrs, ForObj::annotations, and RegionStmtObj::attrs.
 */
TL_DLL Stmt SubstituteStmtWithCallAttrs(
    const Stmt &stmt, const ffi::Map<Var, PrimExpr> &vmap);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_STMT_ATTR_UTILS_H_
