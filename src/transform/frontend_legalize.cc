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
 * \file frontend_legalize.cc
 * \brief Legalize the program from frontend.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

bool StmtHasWriteOrOpaqueEffect(const Stmt &stmt) {
  bool has_effect = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt,
      [&](const TensorStoreObj *) -> ffi::Expected<ffi::WalkResult> {
        has_effect = true;
        return ffi::WalkResult::Interrupt();
      },
      [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (SideEffect(ffi::GetRef<Call>(call)) > CallEffectKind::kReadState) {
          has_effect = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return has_effect;
}

bool StmtUsesVar(const Stmt &stmt, const VarObj *target) {
  bool used = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt,
      [&](const VarObj *v,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind == kTVMFFIDefRegionKindNone && v == target) {
          used = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return used;
}

// Check whether a kReadState Bind `var = val` at seq[start_idx - 1] can be
// safely inlined into seq[start_idx..]: no use of `var` may occur after a
// memory write / opaque call, or inside a loop that writes memory.
bool IsReadStateSafeToInline(const VarObj *var, const ffi::Array<Stmt> &seq,
                             size_t start_idx) {
  bool write_seen = false;
  for (size_t i = start_idx; i < seq.size(); ++i) {
    const Stmt &s = seq[i];
    if (write_seen) {
      if (StmtUsesVar(s, var)) {
        return false;
      }
      continue;
    }
    if (const auto *store = s.as<TensorStoreObj>()) {
      // RHS and indices are evaluated before the store executes, so uses in
      // this store are safe if no side effect occurs inside RHS/indices.
      if (SideEffect(store->value) > CallEffectKind::kReadState) {
        return false;
      }
      for (const PrimExpr &idx : store->indices) {
        if (SideEffect(idx) > CallEffectKind::kReadState) {
          return false;
        }
      }
      write_seen = true;
      continue;
    }
    if (StmtHasWriteOrOpaqueEffect(s)) {
      if (StmtUsesVar(s, var)) {
        return false;
      }
      write_seen = true;
    }
  }
  return true;
}

class LetInliner : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Function Substitute(Function f) {
    auto substituter = ffi::make_object<LetInliner>();
    auto body_res =
        substituter->Mutate(f->body, f.unique() ? ffi::InplaceMode::kAllow
                                                : ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  }

private:
  ffi::UnchangedOr<Expr> Mutate_(const VarObj *node,
                                 ffi::InplaceMode mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      auto it = let_bindings_.find(node);
      if (it != let_bindings_.end()) {
        // Bound value may be substituted at multiple sites; already mutated
        // when inserted.
        return it->second;
      }
    }
    return StmtExprMutator::Mutate_(node, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *node,
                                 ffi::InplaceMode mode) final {
    std::vector<std::pair<const VarObj *, std::optional<PrimExpr>>> saved;
    auto restore = [&]() {
      for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
        if (it->second.has_value()) {
          let_bindings_.insert_or_assign(it->first, std::move(*it->second));
        } else {
          let_bindings_.erase(it->first);
        }
      }
    };

    ffi::Array<Stmt> new_seq;
    new_seq.reserve(node->seq.size());
    bool changed = false;
    for (size_t i = 0; i < node->seq.size(); ++i) {
      const Stmt &stmt = node->seq[i];
      if (const auto *bind = stmt.as<BindObj>()) {
        if (bind->var->ty.as<PrimTypeObj>() != nullptr) {
          if (auto prim_val = bind->value.as<PrimExpr>()) {
            PrimExpr mutated_val =
                Mutate(prim_val.value(), ffi::InplaceMode::kDisallow)
                    .ValueOrUnchanged(prim_val.value());
            CallEffectKind eff = SideEffect(mutated_val);
            bool can_inline =
                eff <= CallEffectKind::kPure ||
                (eff == CallEffectKind::kReadState &&
                 IsReadStateSafeToInline(bind->var.get(), node->seq, i + 1));
            if (can_inline) {
              auto prev = let_bindings_.find(bind->var.get());
              saved.emplace_back(bind->var.get(),
                                 prev != let_bindings_.end()
                                     ? std::optional<PrimExpr>(prev->second)
                                     : std::nullopt);
              let_bindings_.insert_or_assign(bind->var.get(),
                                             std::move(mutated_val));
              changed = true;
              continue;
            }
            if (!mutated_val.same_as(prim_val.value())) {
              new_seq.push_back(
                  Bind(bind->var, std::move(mutated_val), bind->loc));
              changed = true;
            } else {
              new_seq.push_back(stmt);
            }
            continue;
          }
        }
      }
      auto res = Mutate(stmt, mode);
      if (!res.UnchangedOrSameAs(stmt)) {
        changed = true;
        new_seq.push_back(std::move(res).ValueUnchecked());
      } else {
        new_seq.push_back(stmt);
      }
    }

    restore();
    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(new_seq), node->loc);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *node,
                                     ffi::InplaceMode mode) final {
    PrimExpr mutated_val = Mutate(node->value, ffi::InplaceMode::kDisallow)
                               .ValueOrUnchanged(node->value);
    CallEffectKind eff = SideEffect(mutated_val);
    bool can_inline = eff <= CallEffectKind::kPure ||
                      (eff == CallEffectKind::kReadState &&
                       SideEffect(node->body) <= CallEffectKind::kReadState);
    if (can_inline) {
      auto prev = let_bindings_.find(node->var.get());
      std::optional<PrimExpr> saved_val =
          prev != let_bindings_.end() ? std::optional<PrimExpr>(prev->second)
                                      : std::nullopt;
      let_bindings_.insert_or_assign(node->var.get(), std::move(mutated_val));
      PrimExpr mutated_body =
          Mutate(node->body, mode).ValueOrUnchanged(node->body);
      if (saved_val.has_value()) {
        let_bindings_.insert_or_assign(node->var.get(), std::move(*saved_val));
      } else {
        let_bindings_.erase(node->var.get());
      }
      return mutated_body;
    }
    PrimExpr mutated_body =
        Mutate(node->body, mode).ValueOrUnchanged(node->body);
    if (mutated_val.same_as(node->value) && mutated_body.same_as(node->body)) {
      return ffi::Unchanged();
    }
    return prim::Let(node->var, std::move(mutated_val), std::move(mutated_body),
                     node->loc);
  }

  std::unordered_map<const VarObj *, PrimExpr> let_bindings_;
};

} // namespace

using namespace tirx::transform;

Pass LetInline() {
  auto pass_func = [](Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return LetInliner::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LetInline");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.LetInline", LetInline);
}

} // namespace tl
} // namespace tvm
