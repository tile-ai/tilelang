/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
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
 * \file ascend/transform/storage_attr_remap.h
 * \brief Shared helpers for remapping Ascend storage-Var attributes on
 *        Functions, RegionStmts, and For loops without partially mutating
 *        Map<Var, ...> values inside RegionStmtObj::attrs.
 */

#pragma once

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>

#include <type_traits>
#include <unordered_set>
#include <utility>

#include "ascend/op/utils.h"
#include "ascend/transform/attr.h"
#include "ascend/transform/buffer_addresses.h"
#include "ascend/transform/buffer_alias.h"
#include "ascend/transform/buffer_version.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

namespace detail {

template <typename MapVal, typename OnConflict>
inline bool RemapVarKeyedAttr(ffi::Map<ffi::String, ffi::Any> *dict,
                              const char *key, const ffi::Map<Var, Var> &vmap,
                              OnConflict &&on_conflict) {
  auto value = dict->Get(key);
  if (!value.has_value()) {
    return false;
  }
  auto typed = value.value().try_cast<ffi::Map<Var, MapVal>>();
  if (!typed.has_value()) {
    return false;
  }
  ffi::Map<Var, MapVal> remapped;
  bool sub_changed = false;
  for (const auto &[k, v] : typed.value()) {
    Var nk = vmap.Get(k).value_or(k);
    if (!nk.same_as(k)) {
      sub_changed = true;
    }
    if (auto existing = remapped.Get(nk)) {
      on_conflict(nk, existing.value(), v);
    }
    remapped.Set(std::move(nk), v);
  }
  if (sub_changed) {
    dict->Set(key, std::move(remapped));
    return true;
  }
  return false;
}

} // namespace detail

/*!
 * \brief Mutate a RegionStmt's args, body_params, body, and result_vars while
 *        leaving `op->attrs` untouched.
 *
 * Storage-remapping mutators that override `Mutate_(VarObj*)` must use this
 * instead of `StmtExprMutator::Mutate_(RegionStmtObj*)`: structural mutation
 * of `DictAttrs` rewrites `Map<Var, ...>` values while leaving keys stale,
 * which breaks symmetric maps like `tl.buffer_alias_map`. Call
 * `RemapAscendStorageAttrs` on `op->attrs` after mutating the body.
 */
template <typename MutatorT>
inline ffi::UnchangedOr<Stmt>
MutateRegionStmtWithoutAttrs(MutatorT *mutator, const RegionStmtObj *op,
                             ffi::InplaceMode inplace_mode) {
  constexpr bool kHasConstraintContext =
      std::is_base_of_v<tirx::StmtExprMutatorWithConstraintContext, MutatorT>;
  // When op->attrs is absent or empty, there are no Map<Var, ...> attributes
  // to protect from structural mutation; delegate to the base mutator so
  // op-level constraint hooks (e.g. tirx.launch_thread AddThreadRange) run.
  if (!op->attrs.defined() || op->attrs->dict.empty()) {
    if constexpr (kHasConstraintContext) {
      return mutator->tirx::StmtExprMutatorWithConstraintContext::Mutate_(
          op, inplace_mode);
    } else {
      return mutator->tirx::StmtExprMutator::Mutate_(op, inplace_mode);
    }
  }

  auto args = mutator->Mutate(op->args, inplace_mode)
                  .template as_or_throw<ffi::UnchangedOr<ffi::Array<Expr>>>();
  ffi::Array<Var> old_body_params = op->body_params;
  auto body_params =
      mutator->WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return mutator->Mutate(op->body_params, inplace_mode)
            .template as_or_throw<ffi::UnchangedOr<ffi::Array<Var>>>();
      });
  ffi::UnchangedOr<Stmt> body = ffi::Unchanged();
  if constexpr (kHasConstraintContext) {
    auto body_expected = mutator->WithConstraintScope(
        [&]() -> ffi::Expected<ffi::UnchangedOr<ffi::Any>> {
          const auto &mapped_params =
              body_params.IsUnchanged()
                  ? op->body_params
                  : ffi::AnyView(body_params).cast<ffi::Array<Var>>();
          for (size_t i = 0; i < mapped_params.size(); ++i) {
            if (i < old_body_params.size() &&
                !mapped_params[i].same_as(old_body_params[i])) {
              auto remap = mutator->VarRemapSetExpected(old_body_params[i],
                                                        mapped_params[i]);
              if (remap.is_err()) {
                return ffi::Unexpected(std::move(remap).error());
              }
            }
          }
          return mutator->MutateExpected(op->body, inplace_mode);
        });
    if (body_expected.is_err()) {
      throw std::move(body_expected).error();
    }
    auto raw_body = std::move(body_expected).value();
    if (!raw_body.IsUnchanged()) {
      body = std::move(raw_body).ValueUnchecked().template cast<Stmt>();
    }
  } else {
    body = mutator->Mutate(op->body, inplace_mode);
  }
  ffi::Array<Var> old_result_vars = op->result_vars;
  auto result_vars =
      mutator->WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return mutator->Mutate(op->result_vars, inplace_mode)
            .template as_or_throw<ffi::UnchangedOr<ffi::Array<Var>>>();
      });
  if constexpr (kHasConstraintContext) {
    const auto &mapped_results =
        result_vars.IsUnchanged()
            ? op->result_vars
            : ffi::AnyView(result_vars).cast<ffi::Array<Var>>();
    for (size_t i = 0; i < mapped_results.size(); ++i) {
      if (i < old_result_vars.size() &&
          !mapped_results[i].same_as(old_result_vars[i])) {
        auto remap =
            mutator->VarRemapSetExpected(old_result_vars[i], mapped_results[i]);
        if (remap.is_err()) {
          throw std::move(remap).error();
        }
      }
    }
  }
  if (args.UnchangedOrSameAs(op->args) &&
      body_params.UnchangedOrSameAs(op->body_params) &&
      body.UnchangedOrSameAs(op->body) &&
      result_vars.UnchangedOrSameAs(op->result_vars)) {
    return ffi::Unchanged();
  }
  if (inplace_mode == ffi::InplaceMode::kAllow) {
    auto *writable = const_cast<RegionStmtObj *>(op);
    if (!args.IsUnchanged())
      writable->args = std::move(args).ValueUnchecked();
    if (!body_params.IsUnchanged())
      writable->body_params = std::move(body_params).ValueUnchecked();
    if (!body.IsUnchanged())
      writable->body = SeqStmt(std::move(body).ValueUnchecked());
    if (!result_vars.IsUnchanged())
      writable->result_vars = std::move(result_vars).ValueUnchecked();
    return ffi::Unchanged();
  }
  auto copy = ffi::make_object<RegionStmtObj>(*op);
  if (!args.IsUnchanged())
    copy->args = std::move(args).ValueUnchecked();
  if (!body_params.IsUnchanged())
    copy->body_params = std::move(body_params).ValueUnchecked();
  if (!body.IsUnchanged())
    copy->body = SeqStmt(std::move(body).ValueUnchecked());
  if (!result_vars.IsUnchanged())
    copy->result_vars = std::move(result_vars).ValueUnchecked();
  return Stmt(std::move(copy));
}

struct AscendStorageAttrRemapOptions {
  /*! If non-null, keep original param Var keys in `tl.dtype_tags` in addition
   *  to inserting the remapped Var key. */
  const std::unordered_set<const VarObj *> *preserve_param_dtype_tags{nullptr};
  /*! Skip `tl.ascend_buffer_addresses` (e.g. kernel root in LowerTileOp). */
  bool skip_buffer_addresses{false};
};

/*!
 * \brief Remap all Ascend storage-Var-keyed / Var-containing attributes in
 *        `dict` according to `vmap`. Returns true if any entry changed.
 */
inline bool
RemapAscendStorageAttrs(ffi::Map<ffi::String, ffi::Any> *dict,
                        const ffi::Map<Var, Var> &vmap,
                        const AscendStorageAttrRemapOptions &opts = {}) {
  if (vmap.empty() || dict->empty()) {
    return false;
  }
  bool changed = false;

  if (auto value = dict->Get(kDtypeTagsAttr)) {
    if (auto tags = value.value().try_cast<ffi::Map<Var, ffi::String>>()) {
      ffi::Map<Var, ffi::String> new_tags;
      bool sub_changed = false;
      for (const auto &[k, tag] : tags.value()) {
        if (opts.preserve_param_dtype_tags != nullptr &&
            opts.preserve_param_dtype_tags->count(k.get()) > 0) {
          new_tags.Set(k, tag);
          if (auto repl = vmap.Get(k)) {
            new_tags.Set(repl.value(), tag);
            if (!tags.value().Get(repl.value()).has_value()) {
              sub_changed = true;
            }
          }
        } else {
          Var nk = vmap.Get(k).value_or(k);
          if (!nk.same_as(k)) {
            sub_changed = true;
          }
          new_tags.Set(std::move(nk), tag);
        }
      }
      if (sub_changed) {
        dict->Set(kDtypeTagsAttr, std::move(new_tags));
        changed = true;
      }
    }
  }

  if (auto value = dict->Get(kL0SFBindings)) {
    if (auto bindings = value.value().try_cast<L0SFBindings>()) {
      L0SFBindings new_bindings;
      bool sub_changed = false;
      for (const auto &[sf, data] : bindings.value()) {
        Var new_sf = vmap.Get(sf).value_or(sf);
        Var new_data = vmap.Get(data).value_or(data);
        if (!new_sf.same_as(sf) || !new_data.same_as(data)) {
          sub_changed = true;
        }
        new_bindings.Set(std::move(new_sf), std::move(new_data));
      }
      if (sub_changed) {
        dict->Set(kL0SFBindings, std::move(new_bindings));
        changed = true;
      }
    }
  }

  auto no_conflict = [](const Var &, const auto &, const auto &) {};
  changed |= detail::RemapVarKeyedAttr<PrimExpr>(dict, attr::kSafeValueMap,
                                                 vmap, no_conflict);
  changed |= detail::RemapVarKeyedAttr<PrimExpr>(dict, attr::kLocalVarInit,
                                                 vmap, no_conflict);
  changed |= detail::RemapVarKeyedAttr<ffi::String>(
      dict, "tl.simd_pointer_dtypes", vmap, no_conflict);
  changed |= detail::RemapVarKeyedAttr<ffi::String>(dict, attr::kVmiAllocKind,
                                                    vmap, no_conflict);
  changed |= detail::RemapVarKeyedAttr<ffi::Array<PrimExpr>>(
      dict, "barrier_init", vmap, no_conflict);

  auto check_int_eq = [](const char *attr_name) {
    return [attr_name](const Var &nk, int prev, int cur) {
      ICHECK_EQ(prev, cur) << "Conflicting " << attr_name << " after remapping "
                           << nk;
    };
  };
  changed |= detail::RemapVarKeyedAttr<int>(dict, kBufferVersionsMap, vmap,
                                            check_int_eq(kBufferVersionsMap));
  changed |= detail::RemapVarKeyedAttr<int>(dict, kManualMultiBuffer, vmap,
                                            check_int_eq(kManualMultiBuffer));
  changed |= detail::RemapVarKeyedAttr<int>(dict, attr::kBufferVersion, vmap,
                                            check_int_eq(attr::kBufferVersion));
  changed |= detail::RemapVarKeyedAttr<ffi::String>(
      dict, "tl.buffer_version_mode", vmap,
      [](const Var &nk, const ffi::String &prev, const ffi::String &cur) {
        ICHECK(prev == cur)
            << "Conflicting tl.buffer_version_mode after remapping " << nk;
      });
  changed |= detail::RemapVarKeyedAttr<IntImm>(
      dict, kAivStorageMap, vmap,
      [](const Var &nk, const IntImm &prev, const IntImm &cur) {
        ICHECK_EQ(IntImmVal(prev), IntImmVal(cur))
            << "Conflicting " << kAivStorageMap << " after remapping " << nk;
      });

  if (!opts.skip_buffer_addresses) {
    if (auto value = dict->Get(kBufferAddresses)) {
      BufferAddresses addrs = ParseBufferAddresses(value.value());
      bool any_remapped = false;
      for (const auto &[k, _] : addrs) {
        (void)_;
        if (vmap.Get(k).has_value()) {
          any_remapped = true;
          break;
        }
      }
      if (any_remapped) {
        dict->Set(kBufferAddresses, RemapBufferAddresses(addrs, vmap));
        changed = true;
      }
    }
  }

  if (auto value = dict->Get(kBufferAliasMap)) {
    if (auto aliases = value.value().try_cast<BufferAliasMap>()) {
      bool any_remapped = false;
      for (const auto &[k, arr] : aliases.value()) {
        if (vmap.Get(k).has_value()) {
          any_remapped = true;
          break;
        }
        for (const Var &e : arr) {
          if (vmap.Get(e).has_value()) {
            any_remapped = true;
            break;
          }
        }
        if (any_remapped) {
          break;
        }
      }
      if (any_remapped) {
        dict->Set(kBufferAliasMap, RemapBufferAliasMap(aliases.value(), vmap));
        changed = true;
      }
    }
  }

  if (auto value = dict->Get(attr::kNonRestrictParams)) {
    if (auto params = value.value().try_cast<ffi::Array<Var>>()) {
      ffi::Array<Var> remapped;
      remapped.reserve(params.value().size());
      bool sub_changed = false;
      for (const Var &var : params.value()) {
        Var nv = vmap.Get(var).value_or(var);
        if (!nv.same_as(var)) {
          sub_changed = true;
        }
        remapped.push_back(std::move(nv));
      }
      if (sub_changed) {
        dict->Set(attr::kNonRestrictParams, std::move(remapped));
        changed = true;
      }
    }
  }

  return changed;
}

/*!
 * \brief Remap `multi_buffer_eligible` annotation on a `For` loop in-place
 *        (copy-on-write). Returns true if the annotation changed.
 */
inline bool RemapMultiBufferEligibleAttr(For *loop,
                                         const ffi::Map<Var, Var> &vmap) {
  if (vmap.empty()) {
    return false;
  }
  auto eligible = (*loop)->annotations.Get(kMultiBufferEligible);
  if (!eligible.has_value()) {
    return false;
  }
  ffi::Array<Var> rewritten;
  bool sub_changed = false;
  if (auto arr = eligible.value().try_cast<ffi::Array<Var>>()) {
    rewritten.reserve(arr.value().size());
    for (const Var &v : arr.value()) {
      Var nv = vmap.Get(v).value_or(v);
      if (!nv.same_as(v)) {
        sub_changed = true;
      }
      rewritten.push_back(std::move(nv));
    }
  } else if (auto arr = eligible.value().try_cast<ffi::Array<ffi::Any>>()) {
    rewritten.reserve(arr.value().size());
    for (const ffi::Any &elem : arr.value()) {
      Var v = elem.as_or_throw<Var>();
      Var nv = vmap.Get(v).value_or(v);
      if (!nv.same_as(v)) {
        sub_changed = true;
      }
      rewritten.push_back(std::move(nv));
    }
  }
  if (sub_changed) {
    loop->CopyOnWrite()->annotations.Set(kMultiBufferEligible,
                                         std::move(rewritten));
  }
  return sub_changed;
}

} // namespace tl
} // namespace tvm
