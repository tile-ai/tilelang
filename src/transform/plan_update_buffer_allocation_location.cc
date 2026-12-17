/*!
 * \brief Planning where tensor allocations should be placed and updating the
 * AST.
 * \file plan_update_buffer_allocation_location.cc
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "support/check.h"
#include "transform/common/tensor_access_lca.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using namespace tirx::transform;

namespace {

bool IsAllocTensorBind(const Stmt &stmt) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr) {
    return false;
  }
  if (bind->var->ty.as<TensorTypeObj>() == nullptr) {
    return false;
  }
  const auto *call = bind->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::alloc_tensor_op());
}

bool ShouldPreserveOriginalScope(const TensorVar &buffer) {
  const String scope = buffer.scope().name();
  return scope == "shared.barrier" || scope == "shared.cluster_barrier" ||
         scope == "metal.cooperative_tensor";
}

/*!
 * \brief Collect managed alloc_tensor Bind statements, their original owning
 *        scopes, scope parent links, and vars referenced in loop/if/while/
 *        region headers.
 */
class AllocationScopeInfoCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static ffi::ObjectPtr<AllocationScopeInfoCollector>
  Collect(const tirx::Function &func) {
    auto collector = ffi::make_object<AllocationScopeInfoCollector>();
    collector->scope_stack_.push_back(nullptr);
    collector->Visit(func->body);
    collector->scope_stack_.pop_back();
    return collector;
  }

  struct AllocInfo {
    Bind bind;
    const StmtObj *orig_scope;
  };

  std::vector<AllocInfo> allocs_;
  std::unordered_map<const StmtObj *, const StmtObj *> parent_scope_;
  std::unordered_map<const StmtObj *, std::unordered_set<const VarObj *>>
      header_vars_;

private:
  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (IsAllocTensorBind(GetRef<Stmt>(op))) {
      allocs_.push_back({GetRef<Bind>(op), scope_stack_.back()});
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    parent_scope_[op] = scope_stack_.back();
    const StmtObj *prev_header = current_header_;
    current_header_ = op;
    Visit(op->begin);
    Visit(op->end);
    Visit(op->step);
    for (const auto &kv : op->annotations) {
      if (auto expr = kv.second.try_cast<PrimExpr>()) {
        Visit(expr.value());
      }
    }
    current_header_ = prev_header;

    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const WhileObj *op) final {
    parent_scope_[op] = scope_stack_.back();
    const StmtObj *prev_header = current_header_;
    current_header_ = op;
    Visit(op->condition);
    current_header_ = prev_header;

    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    parent_scope_[op] = scope_stack_.back();
    const StmtObj *prev_header = current_header_;
    current_header_ = op;
    Visit(op->condition);
    current_header_ = prev_header;

    scope_stack_.push_back(op);
    Visit(op->then_case);
    if (op->else_case.has_value()) {
      Visit(op->else_case.value());
    }
    scope_stack_.pop_back();
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    parent_scope_[op] = scope_stack_.back();
    const StmtObj *prev_header = current_header_;
    current_header_ = op;
    for (const Expr &arg : op->args) {
      Visit(arg);
    }
    current_header_ = prev_header;

    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (current_header_ != nullptr) {
      if (const auto *v = op->source.as<VarObj>()) {
        header_vars_[current_header_].insert(v);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    if (current_header_ != nullptr &&
        def_region_kind() == kTVMFFIDefRegionKindNone) {
      header_vars_[current_header_].insert(op);
    }
    return StmtExprVisitor::Visit_(op);
  }

  std::vector<const StmtObj *> scope_stack_;
  const StmtObj *current_header_{nullptr};
};

class TensorAllocationLocator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit TensorAllocationLocator(const tirx::Function &func) {
    std::unordered_map<const VarObj *, const StmtObj *> var_lca =
        tl::DetectTensorVarAccessLCA(func);
    auto info = AllocationScopeInfoCollector::Collect(func);
    parent_scope_ = std::move(info->parent_scope_);
    header_vars_ = std::move(info->header_vars_);

    std::unordered_set<const VarObj *> param_vars;
    for (const Var &p : func->params) {
      param_vars.insert(p.get());
    }

    for (const auto &entry : info->allocs_) {
      TensorVar tv = entry.bind->var.as_or_throw<TensorVar>();
      if (param_vars.count(tv.get()) || ShouldPreserveOriginalScope(tv)) {
        continue;
      }
      auto it = var_lca.find(tv.get());
      if (it == var_lca.end()) {
        // Unused tensor allocation; leave in original scope.
        continue;
      }
      const StmtObj *target = ResolveAllocationSite(tv.get(), it->second);
      if (target == entry.orig_scope) {
        // Already at its LCA scope; preserve original statement order.
        continue;
      }
      // Only move allocations strictly deeper within their original scope so
      // any sibling bindings that the tensor's shape depends on remain in
      // scope.
      if (!IsStrictDescendantScope(target, entry.orig_scope)) {
        continue;
      }
      moved_binds_.insert(entry.bind.get());
      if (target != nullptr && target->IsInstance<IfObj>()) {
        insert_before_stmt_[target].push_back(entry.bind);
      } else {
        prepend_to_body_[target].push_back(entry.bind);
      }
    }
  }

  bool HasMoves() const { return !moved_binds_.empty(); }

  SeqStmt RewriteBody(const SeqStmt &body) {
    SeqStmt new_body =
        Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
    return PrependAllocations(nullptr, new_body);
  }

  UnchangedOr<ffi::Any> Mutate(ffi::AnyView input,
                               InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Array<Stmt> new_seq;
    bool changed = false;
    for (const Stmt &stmt : op->seq) {
      if (const auto *bind = stmt.as<BindObj>()) {
        if (moved_binds_.count(bind)) {
          changed = true;
          continue;
        }
      }
      auto before_it = insert_before_stmt_.find(stmt.get());
      if (before_it != insert_before_stmt_.end()) {
        changed = true;
        for (const Bind &b : before_it->second) {
          new_seq.push_back(b);
        }
      }
      auto res = Mutate(stmt, InplaceMode::kDisallow);
      if (!res.UnchangedOrSameAs(stmt)) {
        changed = true;
      }
      new_seq.push_back(std::move(res).ValueOrUnchanged(stmt));
    }
    if (!changed) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(new_seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    if (!prepend_to_body_.count(op)) {
      return res;
    }
    For node = res.IsUnchanged()
                   ? GetRef<For>(op)
                   : std::move(res).ValueUnchecked().as_or_throw<For>();
    node.CopyOnWrite()->body = PrependAllocations(op, node->body);
    return node;
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                            InplaceMode inplace_mode) final {
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    if (!prepend_to_body_.count(op)) {
      return res;
    }
    While node = res.IsUnchanged()
                     ? GetRef<While>(op)
                     : std::move(res).ValueUnchecked().as_or_throw<While>();
    node.CopyOnWrite()->body = PrependAllocations(op, node->body);
    return node;
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    if (!prepend_to_body_.count(op)) {
      return res;
    }
    RegionStmt node =
        res.IsUnchanged()
            ? GetRef<RegionStmt>(op)
            : std::move(res).ValueUnchecked().as_or_throw<RegionStmt>();
    node.CopyOnWrite()->body = PrependAllocations(op, node->body);
    return node;
  }

private:
  SeqStmt PrependAllocations(const StmtObj *scope, const SeqStmt &body) const {
    auto it = prepend_to_body_.find(scope);
    if (it == prepend_to_body_.end() || it->second.empty()) {
      return body;
    }
    Array<Stmt> seq;
    seq.reserve(it->second.size() + body->seq.size());
    for (const Bind &b : it->second) {
      seq.push_back(b);
    }
    for (const Stmt &s : body->seq) {
      seq.push_back(s);
    }
    return SeqStmt(std::move(seq), body->loc);
  }

  const StmtObj *ResolveAllocationSite(const VarObj *buffer_var,
                                       const StmtObj *stmt) const {
    while (stmt != nullptr) {
      auto header_it = header_vars_.find(stmt);
      if (header_it == header_vars_.end() ||
          !header_it->second.count(buffer_var)) {
        break;
      }
      auto parent_it = parent_scope_.find(stmt);
      if (parent_it == parent_scope_.end()) {
        return nullptr;
      }
      stmt = parent_it->second;
    }
    return stmt;
  }

  bool IsStrictDescendantScope(const StmtObj *candidate,
                               const StmtObj *ancestor) const {
    if (candidate == ancestor) {
      return false;
    }
    const StmtObj *cur = candidate;
    while (cur != nullptr) {
      auto it = parent_scope_.find(cur);
      if (it == parent_scope_.end()) {
        return ancestor == nullptr;
      }
      cur = it->second;
      if (cur == ancestor) {
        return true;
      }
    }
    return false;
  }

  std::unordered_map<const StmtObj *, const StmtObj *> parent_scope_;
  std::unordered_map<const StmtObj *, std::unordered_set<const VarObj *>>
      header_vars_;
  std::unordered_set<const BindObj *> moved_binds_;
  std::unordered_map<const StmtObj *, std::vector<Bind>> prepend_to_body_;
  std::unordered_map<const StmtObj *, std::vector<Bind>> insert_before_stmt_;
};

} // namespace

tirx::Function PlanAndUpdateBufferAllocationLocation(tirx::Function func) {
  auto locator = ffi::make_object<TensorAllocationLocator>(func);
  if (!locator->HasMoves()) {
    return func;
  }
  SeqStmt new_body = locator->RewriteBody(func->body);
  if (!new_body.same_as(func->body)) {
    func.CopyOnWrite()->body = std::move(new_body);
  }
  return func;
}

namespace transform {

Pass PlanAndUpdateBufferAllocationLocation() {
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return ::tvm::tl::PlanAndUpdateBufferAllocationLocation(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0,
                            "tl.PlanAndUpdateBufferAllocationLocation");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.PlanAndUpdateBufferAllocationLocation",
                        PlanAndUpdateBufferAllocationLocation);
}

} // namespace transform

} // namespace tl
} // namespace tvm
