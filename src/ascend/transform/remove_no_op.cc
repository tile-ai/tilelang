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
 * \file remove_no_op.cc
 * \brief Ascend-specific no-op removal.
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/int_set.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "buffer_addresses.h"
#include "op/builtin.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;

class AscendRemoveNoOpConfigObj : public AttrsObj {
public:
  bool use_dataflow_analysis{false};
  int64_t max_simplification_steps{0};

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<AscendRemoveNoOpConfigObj>()
        .def_ro("use_dataflow_analysis",
                &AscendRemoveNoOpConfigObj::use_dataflow_analysis,
                "If true, known buffer values are propagated and used to "
                "statically prove statements as no-ops.",
                refl::DefaultValue(false))
        .def_ro("max_simplification_steps",
                &AscendRemoveNoOpConfigObj::max_simplification_steps,
                "If non-zero, RewriteSimplifier throws an error after this "
                "many steps. Intended for debugging and testing.",
                refl::DefaultValue(0));
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.transform.AscendRemoveNoOpConfig",
                                    AscendRemoveNoOpConfigObj, AttrsObj);
};

class AscendRemoveNoOpConfig : public Attrs {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(AscendRemoveNoOpConfig, Attrs,
                                                AscendRemoveNoOpConfigObj);
};

using VarSet = std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;

// Track storage Vars that are allocated and actually used. Allocation and
// declaration metadata do not by themselves make the storage live.
class AllocationUsageCollector : public StmtExprVisitor {
public:
  static VarSet FindDeadAllocations(const Stmt &stmt) {
    auto collector = ffi::make_object<AllocationUsageCollector>();
    collector->Visit(stmt);

    // Propagate usage through decl_tensor dependencies only if the alias
    // tensor itself is used.
    std::queue<const VarObj *> worklist;
    std::unordered_set<const VarObj *> propagated;
    for (const Var &v : collector->used_) {
      if (collector->decl_deps_.count(v.get()) > 0 &&
          propagated.insert(v.get()).second) {
        worklist.push(v.get());
      }
    }
    while (!worklist.empty()) {
      const VarObj *cur = worklist.front();
      worklist.pop();
      auto it = collector->decl_deps_.find(cur);
      if (it == collector->decl_deps_.end())
        continue;
      size_t prev_size = collector->used_.size();
      for (const Expr &arg : it->second) {
        collector->Visit(arg);
      }
      if (collector->used_.size() > prev_size) {
        for (const Var &v : collector->used_) {
          if (collector->decl_deps_.count(v.get()) > 0 &&
              propagated.insert(v.get()).second) {
            worklist.push(v.get());
          }
        }
      }
    }

    VarSet dead;
    for (const Var &var : collector->allocated_) {
      if (!collector->used_.count(var)) {
        dead.insert(var);
      }
    }
    return dead;
  }

private:
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        allocated_.insert(op->var);
        for (const Expr &arg : call->args) {
          Visit(arg);
        }
        return std::nullopt;
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        allocated_.insert(op->var);
        decl_deps_[op->var.get()] = call->args;
        return std::nullopt;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
    used_.insert(ffi::GetRef<Var>(op));
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto var = op->source.as<Var>()) {
      used_.insert(var.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto var = op->dest.as<Var>()) {
      used_.insert(var.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    auto res = StmtExprVisitor::Visit_(op);
    if (op->attrs.has_value()) {
      tl::VisitCallAttrsWith(
          op->attrs, [this](const Expr &e) { this->Visit(e); },
          [this](const Var &v) { used_.insert(v); });
    }
    return res;
  }

  VarSet allocated_;
  VarSet used_;
  std::unordered_map<const VarObj *, ffi::Array<Expr>> decl_deps_;
};

class AscendNoOpRemover : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  static Stmt Apply(Stmt stmt, const sym::ConstraintContext &context,
                    int64_t max_simplification_steps,
                    const VarSet &dead_allocations) {
    auto visitor = ffi::make_object<AscendNoOpRemover>(context, dead_allocations);
    if (max_simplification_steps > 0) {
      visitor->GetSyncedAnalyzer()->rewrite_simplify.SetMaximumRewriteSteps(
          max_simplification_steps);
    }
    return visitor->Mutate(stmt, ffi::InplaceMode::kAllow)
        .ValueOrUnchanged(stmt);
  }

  AscendNoOpRemover(const sym::ConstraintContext &context,
                    const VarSet &dead_allocations)
      : Parent(context), dead_allocations_(dead_allocations) {}

private:
  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if ((call->op.same_as(tirx::alloc_tensor_op()) ||
           call->op.same_as(tirx::decl_tensor_op())) &&
          dead_allocations_.count(op->var) > 0) {
        return Stmt(Evaluate(0, op->loc));
      }
    }
    return Parent::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (op->attrs.defined() &&
        op->attrs->dict.Get("pragma_debug_skip_region").has_value()) {
      return Stmt(Evaluate(0, op->loc));
    }

    Stmt stmt = Parent::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(ffi::GetRef<Stmt>(op));
    const auto *mutated = stmt.as<RegionStmtObj>();
    if (!mutated) {
      return stmt;
    }

    if (mutated->attrs.defined()) {
      if (auto addr_any = mutated->attrs->dict.Get(kBufferAddresses)) {
        BufferAddresses addresses = ParseBufferAddresses(addr_any.value());
        bool addr_changed = false;
        // Only remove entries for allocations eliminated by this pass. Unknown
        // storages must still reach the allocator's placement validation.
        for (const Var &storage : dead_allocations_) {
          if (addresses.count(storage)) {
            addresses.erase(storage);
            addr_changed = true;
          }
        }
        if (addr_changed) {
          ffi::Map<ffi::String, ffi::Any> new_dict = mutated->attrs->dict;
          if (addresses.empty()) {
            new_dict.erase(kBufferAddresses);
          } else {
            new_dict.Set(kBufferAddresses, std::move(addresses));
          }
          if (new_dict.empty() &&
              mutated->op.same_as(region_op::code_block()) &&
              mutated->args.empty() && mutated->body_params.empty() &&
              mutated->result_vars.empty()) {
            return Stmt(mutated->body);
          }
          RegionStmt updated = ffi::GetRef<RegionStmt>(mutated);
          updated.CopyOnWrite()->attrs = DictAttrs(std::move(new_dict));
          return Stmt(std::move(updated));
        }
      }
    }
    if (tirx::IsNoOp(mutated->body) && mutated->args.empty() &&
        mutated->body_params.empty() && mutated->result_vars.empty() &&
        (!mutated->attrs.defined() || mutated->attrs->dict.empty())) {
      return Stmt(Evaluate(0, mutated->loc));
    }
    return stmt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    Stmt stmt = Parent::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(ffi::GetRef<Stmt>(op));
    op = stmt.as<IfObj>();
    if (!op) {
      return stmt;
    }

    PrimExpr condition = op->condition;
    if (auto call = condition.as<CallObj>();
        call && call->op.same_as(prim::likely_op())) {
      condition = call->args[0].as_or_throw<PrimExpr>();
    }
    condition = GetSyncedAnalyzer()->Simplify(condition);
    if (prim::IsOne(condition)) {
      return Stmt(op->then_case);
    }
    if (prim::IsZero(condition)) {
      return op->else_case.has_value() ? Stmt(op->else_case.value())
                                       : Stmt(Evaluate(0, op->loc));
    }

    if (op->else_case.has_value()) {
      bool no_op_else = tirx::IsNoOp(op->else_case.value());
      bool no_op_then = tirx::IsNoOp(op->then_case);
      if (no_op_else && no_op_then) {
        return MakeEvaluate(op->condition);
      }
      if (no_op_else) {
        return Stmt(If(op->condition, op->then_case, std::nullopt, op->loc));
      }
      if (no_op_then) {
        return Stmt(If(!op->condition, op->else_case.value(), std::nullopt,
                       op->loc));
      }
      return stmt;
    }

    return tirx::IsNoOp(op->then_case) ? MakeEvaluate(op->condition) : stmt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto extent_range = sym::EvalSet(
        Range::GetExtentFromBeginEnd(op->begin, op->end), var_range_map_);
    if (!prim::is_neg_inf(extent_range.max()) &&
        !prim::is_pos_inf(extent_range.max()) &&
        GetSyncedAnalyzer()->CanProve(extent_range.max() <= 0)) {
      return Stmt(Evaluate(0, op->loc));
    }

    var_range_map_.Set(op->var, sym::IntSet::FromRange(Range(op->begin, op->end)));
    Stmt stmt = Parent::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(ffi::GetRef<Stmt>(op));
    var_range_map_.erase(op->var);
    op = stmt.as<ForObj>();
    if (!op) {
      return stmt;
    }
    if (prim::IsZero(Range::GetExtentFromBeginEnd(op->begin, op->end))) {
      return Stmt(Evaluate(0, op->loc));
    }
    return tirx::IsNoOp(op->body)
               ? MakeEvaluate({op->begin, op->end, op->step})
               : stmt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    (void)inplace_mode;
    return HasSideEffect(op->value) ? ffi::Unchanged()
                                    : ffi::UnchangedOr<Stmt>(Evaluate(0, op->loc));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    TensorStore store = ffi::GetRef<TensorStore>(op);

    auto only_side_effects = [&]() {
      ffi::Array<Stmt> statements;
      statements.push_back(MakeEvaluate(store->value));
      for (const PrimExpr &index : store->indices) {
        statements.push_back(MakeEvaluate(index));
      }
      Stmt input = SeqStmt(std::move(statements), store->loc);
      return this->Mutate(input, inplace_mode).ValueOrUnchanged(input);
    };

    if (auto tv = store->dest.as<TensorVar>()) {
      if (store->value.ty().IsScalar() && !IsHandleType(store->value.ty()) &&
          !IsBoolType(store->value.ty())) {
        PrimExpr stores_existing_value =
            (store->value ==
             TensorLoad(tv.value(), store->indices, store->loc));
        stores_existing_value =
            GetSyncedAnalyzer()->Simplify(stores_existing_value);
        if (prim::IsOne(stores_existing_value)) {
          return only_side_effects();
        }
      }

      if (const auto *load = store->value.as<TensorLoadObj>()) {
        if (auto load_tv = load->source.as<TensorVar>()) {
          if (load_tv.value().same_as(tv.value()) &&
              ArrayValueEqual(load->indices, store->indices)) {
            return only_side_effects();
          }
        }
      }
    }

    return Stmt(std::move(store));
  }

  bool ArrayValueEqual(const ffi::Array<PrimExpr> &lhs,
                       const ffi::Array<PrimExpr> &rhs) {
    if (lhs.size() != rhs.size()) {
      return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (!GetSyncedAnalyzer()->CanProveEqual(lhs[i], rhs[i])) {
        return false;
      }
    }
    return true;
  }

  bool HasSideEffect(const Expr &value) const {
    if (auto prim = value.as<PrimExpr>()) {
      return tvm::SideEffect(prim.value()) > tvm::CallEffectKind::kReadState;
    }
    return value.as<CallObj>() != nullptr;
  }

  Stmt MakeEvaluate(Expr value) {
    return HasSideEffect(value) ? Evaluate(std::move(value)) : Evaluate(0);
  }

  Stmt MakeEvaluate(const ffi::Array<PrimExpr> &values) {
    ffi::Array<Stmt> statements;
    for (const PrimExpr &value : values) {
      if (HasSideEffect(value)) {
        statements.push_back(Evaluate(value));
      }
    }

    if (statements.empty()) {
      return Evaluate(0);
    }
    if (statements.size() == 1) {
      return statements[0];
    }
    return SeqStmt(std::move(statements));
  }

  ffi::Map<Var, sym::IntSet> var_range_map_;
  const VarSet &dead_allocations_;
};

tvm::transform::Pass AscendRemoveNoOp() {
  auto pass_func = [](tirx::Function func, const IRModule &mod,
                      const PassContext &ctx) {
    (void)mod;
    auto config =
        ctx->GetConfig<AscendRemoveNoOpConfig>("tl.AscendRemoveNoOp");
    int64_t max_simplification_steps =
        config.has_value() ? config.value()->max_simplification_steps : 0;

    VarSet all_dead_allocations;
    sym::Analyzer analyzer;
    Stmt cur_body = func->body;
    while (true) {
      VarSet dead_allocations =
          AllocationUsageCollector::FindDeadAllocations(cur_body);
      for (const Var &v : dead_allocations) {
        all_dead_allocations.insert(v);
      }
      Stmt next_body = AscendNoOpRemover::Apply(
          cur_body, analyzer->GetConstraintContext(),
          max_simplification_steps, dead_allocations);
      if (next_body.same_as(cur_body) && dead_allocations.empty()) {
        break;
      }
      cur_body = std::move(next_body);
    }
    if (!cur_body.same_as(func->body)) {
      func.CopyOnWrite()->body = SeqStmt(std::move(cur_body));
    }

    if (func->attrs.defined()) {
      if (auto addr_any = func->attrs->dict.Get(kBufferAddresses)) {
        BufferAddresses addresses = ParseBufferAddresses(addr_any.value());
        bool changed = false;
        for (const Var &storage : all_dead_allocations) {
          if (addresses.count(storage)) {
            addresses.erase(storage);
            changed = true;
          }
        }
        if (changed) {
          if (addresses.empty()) {
            func = WithoutAttr(std::move(func), kBufferAddresses);
          } else {
            func = WithAttr(std::move(func), kBufferAddresses,
                            std::move(addresses));
          }
        }
      }
    }
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.AscendRemoveNoOp");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  AscendRemoveNoOpConfigObj::RegisterReflection();
  tvm::transform::PassContext::RegisterConfigOption<AscendRemoveNoOpConfig>(
      "tl.AscendRemoveNoOp");
  refl::GlobalDef().def("tl.transform.AscendRemoveNoOp", AscendRemoveNoOp);
}

} // namespace tl
} // namespace tvm
