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

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>

#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

class LetInliner : public StmtExprMutatorWithConstraintContext {
public:
  using StmtExprMutatorWithConstraintContext::Mutate;
  using StmtExprMutatorWithConstraintContext::Mutate_;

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
  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *node,
                                 ffi::InplaceMode mode) final {
    if (node->kind == ForKind::kParallel) {
      parallel_for_scope_++;
    }
    auto res = StmtExprMutatorWithConstraintContext::Mutate_(node, mode);
    if (node->kind == ForKind::kParallel) {
      parallel_for_scope_--;
    }
    return res;
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *node,
                                 ffi::InplaceMode mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      auto it = let_bindings_.find(node);
      if (it != let_bindings_.end()) {
        // Bound value may be substituted at multiple sites; disallow in-place
        // writes.
        return Mutate(it->second, ffi::InplaceMode::kDisallow)
            .ValueOrUnchanged(it->second);
      }
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(node, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *node,
                                 ffi::InplaceMode mode) final {
    // Only inline scalar PrimExpr bindings; keep tensor
    // allocations/declarations and non-primitive pointer/object bindings
    // intact.
    if (node->var->ty.as<PrimTypeObj>() != nullptr) {
      if (auto prim_val = node->value.as<PrimExpr>()) {
        let_bindings_.insert_or_assign(node->var.get(), prim_val.value());
        return Evaluate(0);
      }
    }
    return StmtExprMutatorWithConstraintContext::Mutate_(node, mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *node,
                                     ffi::InplaceMode mode) final {
    let_bindings_.insert_or_assign(node->var.get(), node->value);
    return Mutate(node->body, mode).ValueOrUnchanged(node->body);
  }

  int parallel_for_scope_ = 0;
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
