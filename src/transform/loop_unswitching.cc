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

#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/utils.h"
#include "common/access_ptr_utils.h"
#include "common/stmt_attr_utils.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

const VarObj *ExtractBufferVarFromPtr(const Expr &expr) {
  if (auto root = ExtractPointerRootVar(expr)) {
    return root.value().get();
  }
  return nullptr;
}

/*!
 * \brief Collect tensor vars that are written in a statement
 *
 * Handles:
 *   - TensorStore / tirx.masked_store
 *   - tl.access_ptr with write flag (rw_mask & 2)
 *   - tirx.address_of(TensorLoad) as call argument (conservative)
 */
class WrittenVarCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  std::unordered_set<const VarObj *> written;

private:
  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (const auto *v = op->dest.as<VarObj>()) {
      written.insert(v);
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::access_ptr())) {
      // tl.access_ptr(base, extent, rw_mask) - Form 1 or Form 2
      ICHECK_EQ(op->args.size(), 3U);
      auto flag = AsConstInt(op->args[2].as_or_throw<PrimExpr>());
      // Conservative: assume write if flag is non-constant
      bool maybe_write = !flag.has_value() || (*flag & 2);
      if (maybe_write) {
        if (const VarObj *buf = ExtractBufferVarFromPtr(op->args[0])) {
          written.insert(buf);
        }
      }
    } else if (op->op.same_as(tirx::address_of_op())) {
      // address_of(TensorLoad | Var) - conservatively treat as write
      ICHECK_EQ(op->args.size(), 1U);
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (const auto *v = load->source.as<VarObj>()) {
          written.insert(v);
        }
      } else if (const auto *v = op->args[0].as<VarObj>()) {
        written.insert(v);
      }
    } else if (op->op.same_as(tirx::masked_store_op()) && !op->args.empty()) {
      if (const auto *v = op->args[0].as<VarObj>()) {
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
  const std::unordered_set<const VarObj *> &written_vars;
  const std::unordered_map<const VarObj *, PrimExpr> *let_bindings;
  std::unordered_set<const VarObj *> visited_let_vars;

  explicit WrittenBufferReadChecker(
      const std::unordered_set<const VarObj *> &written,
      const std::unordered_map<const VarObj *, PrimExpr> *bindings = nullptr)
      : written_vars(written), let_bindings(bindings) {}

private:
  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (const auto *v = op->source.as<VarObj>();
        v != nullptr && written_vars.count(v)) {
      reads_written = true;
      return VisitInterrupt{};
    }
    return ExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    // Check if this var is Bind-bound to an expression reading a written buffer
    if (let_bindings != nullptr && !visited_let_vars.count(op)) {
      auto it = let_bindings->find(op);
      if (it != let_bindings->end()) {
        visited_let_vars.insert(op);
        if (auto intr = Visit(it->second))
          return intr;
      }
    }
    return ExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3U);
      auto flag = AsConstInt(op->args[2].as_or_throw<PrimExpr>());
      bool maybe_read = !flag.has_value() || (*flag & 1);
      if (maybe_read) {
        if (const VarObj *buf = ExtractBufferVarFromPtr(op->args[0]);
            buf != nullptr && written_vars.count(buf)) {
          reads_written = true;
          return VisitInterrupt{};
        }
      }
    } else if (op->op.same_as(tirx::address_of_op())) {
      ICHECK_EQ(op->args.size(), 1U);
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (const auto *v = load->source.as<VarObj>();
            v != nullptr && written_vars.count(v)) {
          reads_written = true;
          return VisitInterrupt{};
        }
      } else if (const auto *v = op->args[0].as<VarObj>();
                 v != nullptr && written_vars.count(v)) {
        reads_written = true;
        return VisitInterrupt{};
      }
    } else if (op->op.same_as(tirx::masked_load_op()) && !op->args.empty()) {
      if (const auto *v = op->args[0].as<VarObj>();
          v != nullptr && written_vars.count(v)) {
        reads_written = true;
        return VisitInterrupt{};
      }
    }
    return ExprVisitor::Visit_(op);
  }
};

/*!
 * \brief Check if an expression (including referenced Bind values) can be
 * speculated before a loop without introducing division/shift/cast UB.
 */
bool IsSafeToSpeculateImpl(
    const PrimExpr &expr,
    const std::unordered_map<const VarObj *, PrimExpr> *let_bindings,
    std::unordered_set<const VarObj *> *visited_lets, bool disallow_loads) {
  std::unordered_set<const ExprObj *> visited;
  auto advance = [&](const ExprObj *op) -> ffi::Expected<ffi::WalkResult> {
    return visited.insert(op).second ? ffi::WalkResult::Advance()
                                     : ffi::WalkResult::Skip();
  };
  auto check_divisor =
      [&](const ExprObj *op,
          const PrimExpr &divisor) -> ffi::Expected<ffi::WalkResult> {
    const auto *val = divisor.as<IntImmObj>();
    if (!val || tl::IntImmVal(val) <= 0) {
      return ffi::WalkResult::Interrupt();
    }
    return advance(op);
  };
  auto blocked = ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr,
      [&](const VarObj *op,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind != kTVMFFIDefRegionKindNone) {
          return ffi::WalkResult::Skip();
        }
        if (let_bindings != nullptr) {
          auto it = let_bindings->find(op);
          if (it != let_bindings->end() && visited_lets->insert(op).second) {
            if (!IsSafeToSpeculateImpl(it->second, let_bindings, visited_lets,
                                       disallow_loads)) {
              return ffi::WalkResult::Interrupt();
            }
          }
        }
        return ffi::WalkResult::Skip();
      },
      [](const TypeObj *) -> ffi::Expected<ffi::WalkResult> {
        return ffi::WalkResult::Skip();
      },
      [&](const TensorLoadObj *op) -> ffi::Expected<ffi::WalkResult> {
        if (disallow_loads) {
          return ffi::WalkResult::Interrupt();
        }
        return advance(op);
      },
      [&](const prim::DivObj *op) { return check_divisor(op, op->b); },
      [&](const prim::ModObj *op) { return check_divisor(op, op->b); },
      [&](const prim::FloorDivObj *op) { return check_divisor(op, op->b); },
      [&](const prim::FloorModObj *op) { return check_divisor(op, op->b); },
      [](const prim::LShiftObj *) -> ffi::Expected<ffi::WalkResult> {
        return ffi::WalkResult::Interrupt();
      },
      [](const prim::RShiftObj *) -> ffi::Expected<ffi::WalkResult> {
        return ffi::WalkResult::Interrupt();
      },
      [&](const prim::CastObj *op) -> ffi::Expected<ffi::WalkResult> {
        // Floating-to-integer conversion is undefined outside the integer
        // range.
        if (ffi::GetRef<PrimExpr>(op).ty().MatchesCode(kDLInt, kDLUInt) &&
            !op->value.ty().MatchesCode(kDLInt, kDLUInt)) {
          return ffi::WalkResult::Interrupt();
        }
        return advance(op);
      },
      [](const CallObj *) -> ffi::Expected<ffi::WalkResult> {
        return ffi::WalkResult::Interrupt();
      },
      advance);
  return !blocked.has_value();
}

bool IsSafeToSpeculate(
    const PrimExpr &expr,
    const std::unordered_map<const VarObj *, PrimExpr> *let_bindings,
    bool disallow_loads) {
  std::unordered_set<const VarObj *> visited_lets;
  return IsSafeToSpeculateImpl(expr, let_bindings, &visited_lets,
                               disallow_loads);
}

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

  explicit CallCheckerExcludingIf(PrimExpr excluded)
      : excluded_condition(std::move(excluded)) {}

private:
  Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    // Skip the interior of any if statement with matching condition
    if (excluded_condition.defined() &&
        prim::ExprDeepEqual()(op->condition, excluded_condition)) {
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    // Tensor allocations and declarations were statements (AllocBuffer /
    // DeclBuffer) rather than Calls in legacy TIR; do not treat the alloc/decl
    // op itself as a synchronization call, though still visit its operands.
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op()) ||
          call->op.same_as(tirx::decl_tensor_op())) {
        for (const Expr &arg : call->args) {
          if (auto intr = Visit(arg))
            return intr;
        }
        return std::nullopt;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    (void)op;
    has_call = true;
    return VisitInterrupt{};
  }
};

/*!
 * \brief Check if an expression uses any variable in \p vars (directly or
 * through Bind bindings).
 */
bool UsesVarsThroughLetBindingsImpl(
    const PrimExpr &expr, const std::unordered_set<const VarObj *> &vars,
    const std::unordered_map<const VarObj *, PrimExpr> *let_bindings,
    std::unordered_set<const VarObj *> *visited_let_vars) {
  if (vars.empty()) {
    return false;
  }

  // Direct use in expr
  if (UsesVar(expr, [&](const VarObj *v) { return vars.count(v) > 0; })) {
    return true;
  }

  if (let_bindings == nullptr) {
    return false;
  }

  bool uses = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr,
      [&](const VarObj *var_node,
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
        if (visited_let_vars != nullptr &&
            !visited_let_vars->insert(var_node).second) {
          return ffi::WalkResult::Skip();
        }
        if (UsesVarsThroughLetBindingsImpl(it->second, vars, let_bindings,
                                           visited_let_vars)) {
          uses = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Skip();
      });

  return uses;
}

bool UsesVarsThroughLetBindings(
    const PrimExpr &expr, const std::unordered_set<const VarObj *> &vars,
    const std::unordered_map<const VarObj *, PrimExpr> *let_bindings) {
  std::unordered_set<const VarObj *> visited_let_vars;
  return UsesVarsThroughLetBindingsImpl(expr, vars, let_bindings,
                                        &visited_let_vars);
}

bool UsesLoopVarThroughLetBindings(
    const PrimExpr &cond, const PrimVar &loop_var,
    const std::unordered_map<const VarObj *, PrimExpr> *let_bindings) {
  std::unordered_set<const VarObj *> loop_set = {loop_var.get()};
  return UsesVarsThroughLetBindings(cond, loop_set, let_bindings);
}

/*!
 * \brief Check if a statement is side-effect free (i.e. a no-op), allowing only
 * pure/read-only expression evaluation.
 */
bool IsSideEffectFreeStmt(const Stmt &stmt) {
  if (!stmt.defined()) {
    return true;
  }

  if (const auto *op = stmt.as<EvaluateObj>()) {
    // Treat pure or read-only evaluation as no-op.
    return SideEffect(op->value) <= CallEffectKind::kReadState;
  }

  if (const auto *op = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : op->seq) {
      if (!IsSideEffectFreeStmt(s)) {
        return false;
      }
    }
    return true;
  }

  if (const auto *op = stmt.as<BindObj>()) {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op()) ||
          call->op.same_as(tirx::decl_tensor_op())) {
        return false;
      }
    }
    return SideEffect(op->value) <= CallEffectKind::kReadState;
  }

  if (const auto *op = stmt.as<IfObj>()) {
    if (SideEffect(op->condition) > CallEffectKind::kReadState) {
      return false;
    }
    if (!IsSideEffectFreeStmt(op->then_case)) {
      return false;
    }
    if (op->else_case.has_value() &&
        !IsSideEffectFreeStmt(op->else_case.value())) {
      return false;
    }
    return true;
  }

  if (const auto *op = stmt.as<ForObj>()) {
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
bool IsLoopInvariant(
    const PrimExpr &cond, const PrimVar &loop_var,
    const std::unordered_set<const VarObj *> &written_vars,
    const std::unordered_map<const VarObj *, PrimExpr> *let_bindings = nullptr,
    const std::unordered_set<const VarObj *> *disallowed_vars = nullptr) {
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
  auto checker =
      make_object<WrittenBufferReadChecker>(written_vars, let_bindings);
  checker->Visit(cond);
  if (checker->reads_written) {
    return false;
  }

  // Check 3: condition (and any hoisted Bind values) must be free of calls and
  // potentially trapping div/mod/shift/float-to-int operations.
  return IsSafeToSpeculate(cond, let_bindings, /*disallow_loads=*/false);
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
  std::unordered_set<const VarObj *> hoisted_vars;

  IfBranchReplacer(
      const PrimExpr &condition, bool take_then,
      const std::vector<std::pair<Var, PrimExpr>> &hoisted_let_bindings)
      : hoisted_condition(condition), take_then(take_then) {
    for (const auto &binding : hoisted_let_bindings) {
      hoisted_vars.insert(binding.first.get());
    }
  }

private:
  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode mode) final {
    if (prim::ExprDeepEqual()(op->condition, hoisted_condition)) {
      if (take_then) {
        return Stmt(
            Mutate(op->then_case, mode).ValueOrUnchanged(op->then_case));
      } else {
        return op->else_case.has_value()
                   ? Stmt(Mutate(op->else_case.value(), mode)
                              .ValueOrUnchanged(op->else_case.value()))
                   : Stmt(Evaluate(0));
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode mode) final {
    if (hoisted_vars.count(op->var.get())) {
      return Evaluate(0);
    }
    return StmtExprMutator::Mutate_(op, mode);
  }
};

/*!
 * \brief Collect Bind-bound variables used in an expression in dependency
 * order.
 */
class LetVarCollector : public ExprVisitor {
public:
  using ExprVisitor::Visit;
  using ExprVisitor::Visit_;

  std::vector<std::pair<Var, PrimExpr>> used_let_bindings;
  const std::unordered_map<const VarObj *, PrimExpr> &let_bindings;
  std::unordered_set<const VarObj *> visited;

  explicit LetVarCollector(
      const std::unordered_map<const VarObj *, PrimExpr> &bindings)
      : let_bindings(bindings) {}

private:
  Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    if (visited.count(op))
      return std::nullopt;
    auto it = let_bindings.find(op);
    if (it != let_bindings.end()) {
      visited.insert(op);
      // First recursively collect Bind-bound vars used in this binding's value
      if (auto intr = Visit(it->second))
        return intr;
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

  const IfObj *found = nullptr;
  const PrimVar &loop_var;
  const std::unordered_set<const VarObj *> &written_vars;
  const std::unordered_set<const VarObj *> *disallowed_vars;
  std::unordered_map<const VarObj *, PrimExpr> let_bindings_;
  std::vector<std::pair<Var, PrimExpr>> hoisted_let_bindings;
  int if_depth_ = 0;

  HoistableIfFinder(const PrimVar &loop_var,
                    const std::unordered_set<const VarObj *> &written_vars,
                    const std::unordered_set<const VarObj *> *disallowed_vars)
      : loop_var(loop_var), written_vars(written_vars),
        disallowed_vars(disallowed_vars) {}

  Optional<VisitInterrupt> Visit(AnyView value) final {
    if (value.as<ExprObj>())
      return std::nullopt;
    return StmtExprVisitor::Visit(value);
  }

private:
  Optional<VisitInterrupt> Visit_(const SeqStmtObj *op) final {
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
    for (const Stmt &s : op->seq) {
      if (const auto *bind = s.as<BindObj>()) {
        if (bind->var->ty.as<PrimTypeObj>() != nullptr) {
          if (auto prim_val = bind->value.as<PrimExpr>()) {
            auto prev = let_bindings_.find(bind->var.get());
            saved.emplace_back(bind->var.get(),
                               prev != let_bindings_.end()
                                   ? std::optional<PrimExpr>(prev->second)
                                   : std::nullopt);
            let_bindings_.insert_or_assign(bind->var.get(), prim_val.value());
          }
        }
        continue;
      }
      if (auto intr = Visit(s)) {
        restore();
        return intr;
      }
    }
    restore();
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    if (found != nullptr)
      return VisitInterrupt{};
    bool safe_under_enclosing_if =
        if_depth_ == 0 || IsSafeToSpeculate(op->condition, &let_bindings_,
                                            /*disallow_loads=*/true);
    if (safe_under_enclosing_if &&
        IsLoopInvariant(op->condition, loop_var, written_vars, &let_bindings_,
                        disallowed_vars)) {
      found = op;
      auto collector = make_object<LetVarCollector>(let_bindings_);
      collector->Visit(op->condition);
      hoisted_let_bindings = std::move(collector->used_let_bindings);
      return VisitInterrupt{};
    }
    ++if_depth_;
    auto intr = StmtExprVisitor::Visit_(op);
    --if_depth_;
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const ForObj *) final {
    // Don't descend into nested loops
    return std::nullopt;
  }
};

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
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    const VarObj *pushed_var = nullptr;
    if ((op->op.same_as(tirx::launch_thread_op()) ||
         op->op.same_as(tl::region_op::grid_launch())) &&
        !op->args.empty() && !op->body_params.empty()) {
      if (const auto *tag = op->args[0].as<StringImmObj>()) {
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

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    // Bottom-up: process nested structures first
    SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);

    // Collect written buffer vars
    auto collector = make_object<WrittenVarCollector>();
    collector->Visit(body);

    // Find hoistable if
    auto finder = make_object<HoistableIfFinder>(op->var, collector->written,
                                                 &thread_idx_vars_in_scope_);
    finder->Visit(body);

    auto rebuild_unchanged_or_loop = [&]() -> UnchangedOr<Stmt> {
      if (body.same_as(op->body)) {
        return Unchanged();
      }
      return For(op->var, op->begin, op->end, op->step, op->kind,
                 std::move(body), op->annotations, op->loc);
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
    auto then_replacer = make_object<IfBranchReplacer>(
        hoisted_condition, true, finder->hoisted_let_bindings);
    Stmt then_body = then_replacer->Mutate(body, InplaceMode::kDisallow)
                         .ValueOrUnchanged(body);
    auto else_replacer = make_object<IfBranchReplacer>(
        hoisted_condition, false, finder->hoisted_let_bindings);
    Stmt else_body = else_replacer->Mutate(body, InplaceMode::kDisallow)
                         .ValueOrUnchanged(body);

    // Only unswitch when the else-version does not do any meaningful work,
    // unless non-trivial else unswitching is explicitly enabled.
    if (!allow_non_trivial_else_ && !IsSideEffectFreeStmt(else_body)) {
      return rebuild_unchanged_or_loop();
    }

    For then_loop(op->var, op->begin, op->end, op->step, op->kind,
                  SeqStmt(std::move(then_body)), op->annotations, op->loc);
    // Freshen all local Var definitions (including the loop var) in the cloned
    // else loop so both branches maintain strict SSA form.
    Stmt else_loop = RenewStmtDefs(For(op->var, op->begin, op->end, op->step,
                                       op->kind, SeqStmt(std::move(else_body)),
                                       op->annotations, op->loc));

    Stmt result = If(hoisted_condition, SeqStmt(std::move(then_loop)),
                     SeqStmt(std::move(else_loop)), if_loc);

    // Wrap with hoisted Bind statements (so first binding is outermost).
    if (!finder->hoisted_let_bindings.empty()) {
      Array<Stmt> seq;
      seq.reserve(finder->hoisted_let_bindings.size() + 1U);
      for (const auto &[var, val] : finder->hoisted_let_bindings) {
        seq.push_back(Bind(var, val, op->loc));
      }
      seq.push_back(std::move(result));
      result = SeqStmt(std::move(seq), op->loc);
    }

    return result;
  }

  std::unordered_set<const VarObj *> thread_idx_vars_in_scope_;
  bool allow_non_trivial_else_{false};
};

} // namespace

// --- Public API ---

Stmt ApplyLoopUnswitching(Stmt stmt, bool allow_non_trivial_else) {
  auto unswitcher = make_object<LoopUnswitcher>(allow_non_trivial_else);
  Stmt ret =
      unswitcher->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  if (!ret.same_as(stmt)) {
    // Ensure cloned statement nodes carry distinct object identities.
    return MakeStmtUnique(std::move(ret));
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
        ctx->GetConfig<bool>(kLoopUnswitchingAllowNonTrivialElse)
            .value_or(false);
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

} // namespace tl
} // namespace tvm
