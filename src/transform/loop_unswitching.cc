/*!
 * \file loop_unswitching.cc
 * \brief Loop Unswitching: Hoist loop-invariant if statements out of loops
 *
 * Transformation:
 *   for i in range(n):        if cond:
 *       if cond:         =>       for i in range(n): A(i)
 *           A(i)               else:
 *       else:                     for i in range(n): B(i)
 *           B(i)
 *
 * A condition is loop-invariant iff:
 *   1. It does not use the loop variable
 *   2. It does not read buffers written inside the loop
 */

#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/accessor.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/utils.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

const VarObj* ExtractBufferVarFromPtr(const Expr& expr) {
  if (const auto* v = expr.as<VarObj>()) {
    return v;
  }
  if (const auto* call = expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) && !call->args.empty()) {
      return call->args[0].as<VarObj>();
    }
  }
  return nullptr;
}

/*!
 * \brief Collect tensor vars that are written in a statement
 *
 * Handles:
 *   - TensorStore / tirx.masked_store
 *   - tl.tvm_access_ptr / tl.access_ptr with write flag (rw_mask & 2)
 *   - tirx.address_of(TensorLoad) as call argument (conservative)
 */
class WrittenVarCollector : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  std::unordered_set<const VarObj*> written;

 private:
  Optional<VisitInterrupt> Visit_(const TensorStoreObj* op) final {
    if (const auto* v = op->dest.as<VarObj>()) {
      written.insert(v);
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj* op) final {
    if (op->op.same_as(tl::tvm_access_ptr())) {
      // tl.tvm_access_ptr(dtype, data, offset, extent, rw_mask)
      ICHECK_EQ(op->args.size(), 5U);
      const VarObj* buf = ExtractBufferVarFromPtr(op->args[1]);
      ICHECK(buf != nullptr) << "tvm_access_ptr data argument must resolve to a Var, got "
                             << op->args[1];
      auto flag = AsConstInt(op->args[4].as_or_throw<PrimExpr>());
      // Conservative: assume write if flag is non-constant
      bool maybe_write = !flag.has_value() || (*flag & 2);
      if (maybe_write) {
        written.insert(buf);
      }
    } else if (op->op.same_as(tl::access_ptr())) {
      // tl.access_ptr(base_load, extent, rw_mask)
      ICHECK_EQ(op->args.size(), 3U);
      const auto* load = op->args[0].as<TensorLoadObj>();
      ICHECK(load != nullptr) << "tl.access_ptr base argument must be a TensorLoad";
      auto flag = AsConstInt(op->args[2].as_or_throw<PrimExpr>());
      bool maybe_write = !flag.has_value() || (*flag & 2);
      if (maybe_write) {
        if (const auto* v = load->source.as<VarObj>()) {
          written.insert(v);
        }
      }
    } else if (op->op.same_as(tirx::address_of_op())) {
      // address_of(TensorLoad | Var) - conservatively treat as write
      ICHECK_EQ(op->args.size(), 1U);
      if (const auto* load = op->args[0].as<TensorLoadObj>()) {
        if (const auto* v = load->source.as<VarObj>()) {
          written.insert(v);
        }
      } else if (const auto* v = op->args[0].as<VarObj>()) {
        written.insert(v);
      }
    } else if (op->op.same_as(tirx::masked_store_op()) && !op->args.empty()) {
      if (const auto* v = op->args[0].as<VarObj>()) {
        written.insert(v);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }
};

/*!
 * \brief Check if an expression reads any written buffer
 *
 * Also handles Bind-bound variables that are bound to TensorLoad expressions.
 */
class WrittenBufferReadChecker : public ExprVisitor {
 public:
  using ExprVisitor::Visit;
  using ExprVisitor::Visit_;

  bool reads_written = false;
  const std::unordered_set<const VarObj*>& written_vars;
  const std::unordered_map<const VarObj*, PrimExpr>* let_bindings;
  std::unordered_set<const VarObj*> visited_let_vars;

  explicit WrittenBufferReadChecker(
      const std::unordered_set<const VarObj*>& written,
      const std::unordered_map<const VarObj*, PrimExpr>* bindings = nullptr)
      : written_vars(written), let_bindings(bindings) {}

 private:
  Optional<VisitInterrupt> Visit_(const TensorLoadObj* op) final {
    if (const auto* v = op->source.as<VarObj>(); v != nullptr && written_vars.count(v)) {
      reads_written = true;
      return VisitInterrupt{};
    }
    return ExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const VarObj* op) final {
    // Check if this var is Bind-bound to an expression reading a written buffer
    if (let_bindings != nullptr && !visited_let_vars.count(op)) {
      auto it = let_bindings->find(op);
      if (it != let_bindings->end()) {
        visited_let_vars.insert(op);
        if (auto intr = Visit(it->second)) return intr;
      }
    }
    return ExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj* op) final {
    if (op->op.same_as(tl::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      const VarObj* buf = ExtractBufferVarFromPtr(op->args[1]);
      ICHECK(buf != nullptr) << "tvm_access_ptr data argument must resolve to a Var, got "
                             << op->args[1];
      auto flag = AsConstInt(op->args[4].as_or_throw<PrimExpr>());
      bool maybe_read = !flag.has_value() || (*flag & 1);
      if (maybe_read && written_vars.count(buf)) {
        reads_written = true;
        return VisitInterrupt{};
      }
    } else if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3U);
      const auto* load = op->args[0].as<TensorLoadObj>();
      ICHECK(load != nullptr) << "tl.access_ptr base argument must be a TensorLoad";
      auto flag = AsConstInt(op->args[2].as_or_throw<PrimExpr>());
      bool maybe_read = !flag.has_value() || (*flag & 1);
      if (maybe_read) {
        if (const auto* v = load->source.as<VarObj>(); v != nullptr && written_vars.count(v)) {
          reads_written = true;
          return VisitInterrupt{};
        }
      }
    } else if (op->op.same_as(tirx::address_of_op())) {
      ICHECK_EQ(op->args.size(), 1U);
      if (const auto* load = op->args[0].as<TensorLoadObj>()) {
        if (const auto* v = load->source.as<VarObj>(); v != nullptr && written_vars.count(v)) {
          reads_written = true;
          return VisitInterrupt{};
        }
      } else if (const auto* v = op->args[0].as<VarObj>(); v != nullptr && written_vars.count(v)) {
        reads_written = true;
        return VisitInterrupt{};
      }
    } else if (op->op.same_as(tirx::masked_load_op()) && !op->args.empty()) {
      if (const auto* v = op->args[0].as<VarObj>(); v != nullptr && written_vars.count(v)) {
        reads_written = true;
        return VisitInterrupt{};
      }
    }
    return ExprVisitor::Visit_(op);
  }
};

/*!
 * \brief Check if an expression contains any CallObj
 */
class CallNodeChecker : public ExprVisitor {
 public:
  using ExprVisitor::Visit;
  using ExprVisitor::Visit_;

  bool has_call = false;

 private:
  Optional<VisitInterrupt> Visit_(const CallObj* op) final {
    (void)op;
    has_call = true;
    return VisitInterrupt{};
  }
};

/*!
 * \brief Check if a statement contains any CallObj, excluding matching If
 * nodes and tensor allocation/declaration Binds.
 *
 * Loop unswitching is unsafe when there are function calls OUTSIDE the
 * hoisted if statement, because those calls (originally executed by all
 * threads together) would be split into different code paths after
 * unswitching, potentially breaking synchronization semantics.
 */
class CallCheckerExcludingIf : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  bool has_call = false;
  PrimExpr excluded_condition{UnsafeInit{}};

  explicit CallCheckerExcludingIf(PrimExpr excluded) : excluded_condition(std::move(excluded)) {}

 private:
  Optional<VisitInterrupt> Visit_(const IfObj* op) final {
    // Skip the interior of any if statement with matching condition
    if (excluded_condition.defined() && prim::ExprDeepEqual()(op->condition, excluded_condition)) {
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const BindObj* op) final {
    // Tensor allocations and declarations were statements (AllocBuffer /
    // DeclBuffer) rather than Calls in legacy TIR; do not treat the alloc/decl
    // op itself as a synchronization call, though still visit its operands.
    if (const auto* call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op()) || call->op.same_as(tirx::decl_tensor_op())) {
        for (const Expr& arg : call->args) {
          if (auto intr = Visit(arg)) return intr;
        }
        return std::nullopt;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj* op) final {
    (void)op;
    has_call = true;
    return VisitInterrupt{};
  }
};

/*!
 * \brief Check if an expression uses any variable in \p vars (directly or
 * through Bind bindings).
 */
bool UsesVarsThroughLetBindingsImpl(const PrimExpr& expr,
                                    const std::unordered_set<const VarObj*>& vars,
                                    const std::unordered_map<const VarObj*, PrimExpr>* let_bindings,
                                    std::unordered_set<const VarObj*>* visited_let_vars) {
  if (vars.empty()) {
    return false;
  }

  // Direct use in expr
  if (UsesVar(expr, [&](const VarObj* v) { return vars.count(v) > 0; })) {
    return true;
  }

  if (let_bindings == nullptr) {
    return false;
  }

  bool uses = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr, [&](const VarObj* var_node,
                TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (uses) {
          return ffi::WalkResult::Interrupt();
        }
        if (kind != kTVMFFIDefRegionKindNone) {
          return ffi::WalkResult::Advance();
        }
        auto it = let_bindings->find(var_node);
        if (it == let_bindings->end()) {
          return ffi::WalkResult::Skip();
        }
        if (visited_let_vars != nullptr && !visited_let_vars->insert(var_node).second) {
          return ffi::WalkResult::Skip();
        }
        if (UsesVarsThroughLetBindingsImpl(it->second, vars, let_bindings, visited_let_vars)) {
          uses = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Skip();
      });

  return uses;
}

bool UsesVarsThroughLetBindings(const PrimExpr& expr,
                                const std::unordered_set<const VarObj*>& vars,
                                const std::unordered_map<const VarObj*, PrimExpr>* let_bindings) {
  std::unordered_set<const VarObj*> visited_let_vars;
  return UsesVarsThroughLetBindingsImpl(expr, vars, let_bindings, &visited_let_vars);
}

bool UsesLoopVarThroughLetBindings(
    const PrimExpr& cond, const PrimVar& loop_var,
    const std::unordered_map<const VarObj*, PrimExpr>* let_bindings) {
  std::unordered_set<const VarObj*> loop_set = {loop_var.get()};
  return UsesVarsThroughLetBindings(cond, loop_set, let_bindings);
}

/*!
 * \brief Check if a statement is side-effect free (i.e. a no-op), allowing only
 * pure/read-only expression evaluation.
 */
bool IsSideEffectFreeStmt(const Stmt& stmt) {
  if (!stmt.defined()) {
    return true;
  }

  if (const auto* op = stmt.as<EvaluateObj>()) {
    // Treat pure or read-only evaluation as no-op.
    return SideEffect(op->value) <= CallEffectKind::kReadState;
  }

  if (const auto* op = stmt.as<SeqStmtObj>()) {
    for (const Stmt& s : op->seq) {
      if (!IsSideEffectFreeStmt(s)) {
        return false;
      }
    }
    return true;
  }

  if (const auto* op = stmt.as<BindObj>()) {
    if (const auto* call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op()) || call->op.same_as(tirx::decl_tensor_op())) {
        return false;
      }
    }
    return SideEffect(op->value) <= CallEffectKind::kReadState;
  }

  if (const auto* op = stmt.as<IfObj>()) {
    if (SideEffect(op->condition) > CallEffectKind::kReadState) {
      return false;
    }
    if (!IsSideEffectFreeStmt(op->then_case)) {
      return false;
    }
    if (op->else_case.has_value() && !IsSideEffectFreeStmt(op->else_case.value())) {
      return false;
    }
    return true;
  }

  if (const auto* op = stmt.as<ForObj>()) {
    if (SideEffect(op->begin) > CallEffectKind::kReadState ||
        SideEffect(op->end) > CallEffectKind::kReadState ||
        SideEffect(op->step) > CallEffectKind::kReadState) {
      return false;
    }
    return IsSideEffectFreeStmt(op->body);
  }

  // Conservatively treat all other statements as side-effecting.
  return false;
}

/*!
 * \brief Check if a condition is loop-invariant
 */
bool IsLoopInvariant(const PrimExpr& cond, const PrimVar& loop_var,
                     const std::unordered_set<const VarObj*>& written_vars,
                     const std::unordered_map<const VarObj*, PrimExpr>* let_bindings = nullptr,
                     const std::unordered_set<const VarObj*>* disallowed_vars = nullptr) {
  // Check 0: disallow conditions that depend on per-thread binding vars (e.g.
  // threadIdx.x).
  if (disallowed_vars != nullptr && !disallowed_vars->empty()) {
    if (UsesVarsThroughLetBindings(cond, *disallowed_vars, let_bindings)) {
      return false;
    }
  }

  // Check 1: must not use loop variable (directly or through Bind bindings)
  if (UsesLoopVarThroughLetBindings(cond, loop_var, let_bindings)) {
    return false;
  }

  // Check 2: must not read written buffers (including through Bind bindings)
  auto checker = make_object<WrittenBufferReadChecker>(written_vars, let_bindings);
  checker->Visit(cond);
  if (checker->reads_written) {
    return false;
  }

  // Check 3: conservatively reject if condition contains any call node
  auto call_checker = make_object<CallNodeChecker>();
  call_checker->Visit(cond);
  return !call_checker->has_call;
}

/*!
 * \brief Replace if nodes with matching condition with their then/else branch.
 * Also removes Bind statements for variables that have been hoisted.
 */
class IfBranchReplacer : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  PrimExpr hoisted_condition;
  bool take_then;
  std::unordered_set<const VarObj*> hoisted_vars;

  IfBranchReplacer(const PrimExpr& condition, bool take_then,
                   const std::vector<std::pair<Var, PrimExpr>>& hoisted_let_bindings)
      : hoisted_condition(condition), take_then(take_then) {
    for (const auto& binding : hoisted_let_bindings) {
      hoisted_vars.insert(binding.first.get());
    }
  }

 private:
  UnchangedOr<Stmt> Mutate_(const IfObj* op, InplaceMode mode) final {
    if (prim::ExprDeepEqual()(op->condition, hoisted_condition)) {
      if (take_then) {
        return Stmt(Mutate(op->then_case, mode).ValueOrUnchanged(op->then_case));
      } else {
        return op->else_case.has_value()
                   ? Stmt(Mutate(op->else_case.value(), mode)
                              .ValueOrUnchanged(op->else_case.value()))
                   : Stmt(Evaluate(0));
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj* op, InplaceMode mode) final {
    if (hoisted_vars.count(op->var.get())) {
      return Evaluate(0);
    }
    return StmtExprMutator::Mutate_(op, mode);
  }
};

/*!
 * \brief Collect Bind-bound variables used in an expression in dependency order.
 */
class LetVarCollector : public ExprVisitor {
 public:
  using ExprVisitor::Visit;
  using ExprVisitor::Visit_;

  std::vector<std::pair<Var, PrimExpr>> used_let_bindings;
  const std::unordered_map<const VarObj*, PrimExpr>& let_bindings;
  std::unordered_set<const VarObj*> visited;

  explicit LetVarCollector(const std::unordered_map<const VarObj*, PrimExpr>& bindings)
      : let_bindings(bindings) {}

 private:
  Optional<VisitInterrupt> Visit_(const VarObj* op) final {
    if (visited.count(op)) return std::nullopt;
    auto it = let_bindings.find(op);
    if (it != let_bindings.end()) {
      visited.insert(op);
      // First recursively collect Bind-bound vars used in this binding's value
      if (auto intr = Visit(it->second)) return intr;
      // Then add this binding (so dependencies come first)
      used_let_bindings.emplace_back(GetRef<Var>(op), it->second);
    }
    return std::nullopt;
  }
};

/*!
 * \brief Find first hoistable if (not descending into nested loops).
 */
class HoistableIfFinder : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  const IfObj* found = nullptr;
  const PrimVar& loop_var;
  const std::unordered_set<const VarObj*>& written_vars;
  const std::unordered_set<const VarObj*>* disallowed_vars;
  std::unordered_map<const VarObj*, PrimExpr> let_bindings_;
  std::vector<std::pair<Var, PrimExpr>> hoisted_let_bindings;

  HoistableIfFinder(const PrimVar& loop_var, const std::unordered_set<const VarObj*>& written_vars,
                    const std::unordered_set<const VarObj*>* disallowed_vars)
      : loop_var(loop_var), written_vars(written_vars), disallowed_vars(disallowed_vars) {}

  Optional<VisitInterrupt> Visit(AnyView value) final {
    if (value.as<ExprObj>()) return std::nullopt;
    return StmtExprVisitor::Visit(value);
  }

 private:

  Optional<VisitInterrupt> Visit_(const BindObj* op) final {
    // Track scalar PrimExpr Bind bindings to detect loop-variant dependencies
    // and hoist invariant bindings used by the condition.
    if (op->var->ty.as<PrimTypeObj>() != nullptr) {
      if (auto prim_val = op->value.as<PrimExpr>()) {
        let_bindings_.insert_or_assign(op->var.get(), prim_val.value());
      }
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const IfObj* op) final {
    if (found != nullptr) return VisitInterrupt{};
    if (IsLoopInvariant(op->condition, loop_var, written_vars, &let_bindings_, disallowed_vars)) {
      found = op;
      auto collector = make_object<LetVarCollector>(let_bindings_);
      collector->Visit(op->condition);
      hoisted_let_bindings = std::move(collector->used_let_bindings);
      return VisitInterrupt{};
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const ForObj*) final {
    // Don't descend into nested loops
    return std::nullopt;
  }
};

/*!
 * \brief Convert a statement subtree to strict SSA form by freshening any
 * repeated Var definitions (Bind, For, prim::Let, RegionStmt body/result vars).
 */
class StmtSSAConverter final : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  Stmt Convert(Stmt stmt) {
    scope_stack_.emplace_back();
    Stmt result = Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    scope_stack_.pop_back();
    return result;
  }

 private:
  static Var MakeNewVar(const Var& old_var) {
    return Var(old_var->name, old_var->ty, old_var->loc);
  }

  Optional<Var> GetVarRemap(const Var& var) const {
    for (auto it = scope_stack_.rbegin(); it != scope_stack_.rend(); ++it) {
      if (auto found = it->find(var.get()); found != it->end()) {
        return found->second;
      }
    }
    return std::nullopt;
  }

  void SetVarRemap(const Var& old_var, const Var& new_var) {
    scope_stack_.back().insert_or_assign(old_var.get(), new_var);
  }

  Var DefineVar(Var var) {
    Type type = WithDefRegionKind(kTVMFFIDefRegionKindNone, [&] {
      return Mutate(var->ty, InplaceMode::kDisallow)
          .as_or_throw<UnchangedOr<Type>>()
          .ValueOrUnchanged(var->ty);
    });
    Var result = defined_.count(var.get()) ? MakeNewVar(var) : var;
    defined_.insert(var.get());
    defined_.insert(result.get());
    if (!type.same_as(result->ty)) {
      result = result.CopyWithType(type);
    }
    SetVarRemap(var, result);
    return result;
  }

  template <typename F>
  auto WithScope(F&& fn) -> decltype(fn()) {
    scope_stack_.emplace_back();
    auto res = std::forward<F>(fn)();
    scope_stack_.pop_back();
    return res;
  }

  UnchangedOr<Expr> Mutate_(const VarObj* op, InplaceMode mode) final {
    (void)mode;
    Var var = GetRef<Var>(op);
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      if (def_region_kind() == kTVMFFIDefRegionKindPattern) {
        if (auto mapped = GetVarRemap(var)) return mapped.value();
      }
      return DefineVar(var);
    }
    if (auto mapped = GetVarRemap(var)) {
      if (!mapped.value().same_as(var)) return mapped.value();
    }
    return Unchanged();
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::LetObj* op, InplaceMode mode) final {
    Any previous_remap = VarRemapGet(op->var);
    PrimExpr result = WithScope([&] {
      return StmtExprMutator::Mutate_(op, mode).ValueOrUnchanged(GetRef<PrimExpr>(op));
    });
    VarRemapSet(op->var, previous_remap);
    return result;
  }

  UnchangedOr<Stmt> Mutate_(const BindObj* op, InplaceMode mode) final {
    Var var = op->var;
    Any previous_remap = VarRemapGet(var);
    Stmt stmt = StmtExprMutator::Mutate_(op, mode).ValueOrUnchanged(GetRef<Stmt>(op));
    Var bound_var = stmt.as<BindObj>()->var;
    if (!bound_var.same_as(GetVarRemap(var).value_or(var))) {
      SetVarRemap(var, bound_var);
    }
    VarRemapSet(var, previous_remap);
    return stmt;
  }

  UnchangedOr<Stmt> Mutate_(const IfObj* op, InplaceMode mode) final {
    auto cond_res = Mutate(op->condition, mode);
    bool cond_unchanged = cond_res.UnchangedOrSameAs(op->condition);
    PrimExpr condition = std::move(cond_res).ValueOrUnchanged(op->condition);
    SeqStmt then_case = WithScope([&]() -> SeqStmt {
      return Mutate(op->then_case, mode).ValueOrUnchanged(op->then_case);
    });
    Optional<SeqStmt> else_case;
    if (op->else_case.has_value()) {
      else_case = WithScope([&]() -> SeqStmt {
        return Mutate(op->else_case.value(), mode).ValueOrUnchanged(op->else_case.value());
      });
    }
    if (cond_unchanged && then_case.same_as(op->then_case) && else_case.same_as(op->else_case)) {
      return Unchanged();
    }
    return If(std::move(condition), std::move(then_case), std::move(else_case), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj* op, InplaceMode mode) final {
    const Var& v = op->var;
    if (defined_.count(v.get())) {
      return WithScope([&]() -> Stmt {
        Var new_var = MakeNewVar(v);
        defined_.insert(new_var.get());
        SetVarRemap(v, new_var);
        Stmt stmt = StmtExprMutator::Mutate_(op, mode).ValueOrUnchanged(GetRef<Stmt>(op));
        auto n = make_object<ForObj>(*stmt.as<ForObj>());
        n->var = new_var.as_or_throw<PrimVar>();
        return For(std::move(n));
      });
    }
    defined_.insert(v.get());
    return WithScope([&]() -> Stmt {
      SetVarRemap(v, v);
      return StmtExprMutator::Mutate_(op, mode).ValueOrUnchanged(GetRef<Stmt>(op));
    });
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj* op, InplaceMode mode) final {
    return WithScope([&]() -> Stmt {
      return StmtExprMutator::Mutate_(op, mode).ValueOrUnchanged(GetRef<Stmt>(op));
    });
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj* op, InplaceMode mode) final {
    (void)mode;
    auto attrs = Mutate(op->attrs, InplaceMode::kDisallow)
                     .as_or_throw<UnchangedOr<DictAttrs>>()
                     .ValueOrUnchanged(op->attrs);
    auto args = Mutate(op->args, InplaceMode::kDisallow)
                    .as_or_throw<UnchangedOr<Array<Expr>>>()
                    .ValueOrUnchanged(op->args);
    Array<Var> params;
    SeqStmt body = WithScope([&]() -> SeqStmt {
      for (const Var& var : op->body_params) {
        params.push_back(DefineVar(var));
      }
      return Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
    });
    Array<Var> results;
    for (const Var& var : op->result_vars) {
      results.push_back(DefineVar(var));
    }
    return RegionStmt(op->op, std::move(args), std::move(params), std::move(attrs),
                      std::move(body), std::move(results), op->loc);
  }

  std::vector<std::unordered_map<const VarObj*, Var>> scope_stack_;
  std::unordered_set<const VarObj*> defined_;
};

Stmt MakeStmtNodesUnique(Stmt stmt) {
  std::unordered_set<const StmtObj*> seen;
  auto visit = [&](const Stmt& node, StructuralMutatorObj* mutator) -> Any {
    bool repeated = !seen.insert(node.get()).second;
    auto result = mutator->DefaultMutateExpected(node, InplaceMode::kDisallow).value();
    if (!repeated || !result.UnchangedOrSameAs(node)) return result;
    static const ffi::reflection::TypeAttrColumn shallow_copy(ffi::type_attr::kShallowCopy);
    return shallow_copy[node->type_index()].cast<ffi::Function>()(node);
  };
  auto keep_expr = [](const Expr&, StructuralMutatorObj*) { return Unchanged(); };
  return StructuralMutate(std::move(stmt), visit, keep_expr).cast<Stmt>();
}

Stmt ConvertStmtSSAAndUnique(Stmt stmt) {
  auto converter = make_object<StmtSSAConverter>();
  return MakeStmtNodesUnique(converter->Convert(std::move(stmt)));
}

/*!
 * \brief Main pass: Loop Unswitching
 */
class LoopUnswitcher : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit LoopUnswitcher(bool allow_non_trivial_else)
      : allow_non_trivial_else_(allow_non_trivial_else) {}

 private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj* op, InplaceMode mode) final {
    const VarObj* pushed_var = nullptr;
    if ((op->op.same_as(tirx::launch_thread_op()) ||
         op->op.same_as(tl::region_op::grid_launch())) &&
        !op->args.empty() && !op->body_params.empty()) {
      if (const auto* tag = op->args[0].as<StringImmObj>()) {
        if (tag->value == "threadIdx.x" || tag->value == "threadIdx.y" ||
            tag->value == "threadIdx.z") {
          pushed_var = op->body_params[0].get();
          thread_idx_vars_in_scope_.insert(pushed_var);
        }
      }
    }
    auto res = StmtExprMutator::Mutate_(op, mode);
    if (pushed_var != nullptr) {
      thread_idx_vars_in_scope_.erase(pushed_var);
    }
    return res;
  }

  UnchangedOr<Stmt> Mutate_(const ForObj* op, InplaceMode mode) final {
    // Bottom-up: process nested structures first
    SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);

    // Collect written buffer vars
    auto collector = make_object<WrittenVarCollector>();
    collector->Visit(body);

    // Find hoistable if
    auto finder =
        make_object<HoistableIfFinder>(op->var, collector->written, &thread_idx_vars_in_scope_);
    finder->Visit(body);

    auto rebuild_unchanged_or_loop = [&]() -> UnchangedOr<Stmt> {
      if (body.same_as(op->body)) {
        return Unchanged();
      }
      return For(op->var, op->begin, op->end, op->step, op->kind, std::move(body),
                 op->annotations, op->loc);
    };

    if (finder->found == nullptr) {
      return rebuild_unchanged_or_loop();
    }

    // Check if there are any function calls OUTSIDE the hoisted if statement.
    // Calls outside the if are executed by all threads together; unswitching
    // would split them into different code paths, breaking synchronization.
    PrimExpr hoisted_condition = finder->found->condition;
    Location if_loc = finder->found->loc;
    auto call_checker = make_object<CallCheckerExcludingIf>(hoisted_condition);
    call_checker->Visit(body);
    if (call_checker->has_call) {
      return rebuild_unchanged_or_loop();
    }

    // Unswitch: create two loop versions
    auto then_replacer =
        make_object<IfBranchReplacer>(hoisted_condition, true, finder->hoisted_let_bindings);
    Stmt then_body = then_replacer->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
    auto else_replacer =
        make_object<IfBranchReplacer>(hoisted_condition, false, finder->hoisted_let_bindings);
    Stmt else_body = else_replacer->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);

    // Only unswitch when the else-version does not do any meaningful work,
    // unless non-trivial else unswitching is explicitly enabled.
    if (!allow_non_trivial_else_ && !IsSideEffectFreeStmt(else_body)) {
      return rebuild_unchanged_or_loop();
    }

    // Create new loop_var for else_loop to maintain SSA form
    PrimVar else_loop_var(op->var->name, op->var.ty(), op->var->loc);
    else_body = SubstituteMap(else_body, {{op->var, else_loop_var}});

    For then_loop(op->var, op->begin, op->end, op->step, op->kind,
                  SeqStmt(std::move(then_body)), op->annotations, op->loc);
    For else_loop(else_loop_var, op->begin, op->end, op->step, op->kind,
                  SeqStmt(std::move(else_body)), op->annotations, op->loc);

    Stmt result =
        If(hoisted_condition, SeqStmt(std::move(then_loop)), SeqStmt(std::move(else_loop)), if_loc);

    // Wrap with hoisted Bind statements (so first binding is outermost).
    if (!finder->hoisted_let_bindings.empty()) {
      Array<Stmt> seq;
      seq.reserve(finder->hoisted_let_bindings.size() + 1U);
      for (const auto& [var, val] : finder->hoisted_let_bindings) {
        seq.push_back(Bind(var, val, op->loc));
      }
      seq.push_back(std::move(result));
      result = SeqStmt(std::move(seq), op->loc);
    }

    return result;
  }

  std::unordered_set<const VarObj*> thread_idx_vars_in_scope_;
  bool allow_non_trivial_else_{false};
};

}  // namespace

// --- Public API ---

Stmt ApplyLoopUnswitching(Stmt stmt, bool allow_non_trivial_else) {
  auto unswitcher = make_object<LoopUnswitcher>(allow_non_trivial_else);
  Stmt ret = unswitcher->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  if (!ret.same_as(stmt)) {
    // Unswitching duplicates definitions into mutually exclusive branches.
    // Freshen Var definitions and statement identities before returning SSA IR.
    return ConvertStmtSSAAndUnique(std::move(ret));
  }
  return ret;
}

using namespace tirx::transform;

tvm::transform::Pass LoopUnswitching() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    bool disable_loop_unswitching =
        ctx->GetConfig<bool>(kDisableLoopUnswitching).value_or(false);
    if (disable_loop_unswitching) {
      return f;
    }
    bool allow_non_trivial_else =
        ctx->GetConfig<bool>(kLoopUnswitchingAllowNonTrivialElse).value_or(false);
    Stmt updated = ApplyLoopUnswitching(f->body, allow_non_trivial_else);
    if (!updated.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(updated));
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.LoopUnswitching");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LoopUnswitching", LoopUnswitching);
}

}  // namespace tl
}  // namespace tvm
