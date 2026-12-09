/*!
 * \file support/analyzer_context.h
 * \brief Scoped wrapper combining tvm::sym::Analyzer with an explicit
 *        tvm::sym::ConstraintContext stack.
 *
 * Replaces legacy mutable arith::Analyzer::Bind / EnterConstraint usage while
 * respecting tvm-tirx's unique-Var binding contract inside ConstraintContext.
 */
#ifndef TILELANG_SUPPORT_ANALYZER_CONTEXT_H_
#define TILELANG_SUPPORT_ANALYZER_CONTEXT_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/constraint.h>
#include <tvm/sym/int_set.h>

#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

/*!
 * \brief Scoped symbolic analyzer adapter over tvm::sym::Analyzer.
 *
 * Maintains an ordered list of active premises so Bind(..., allow_override=true)
 * can cleanly supersede an earlier binding for the same Var without violating
 * ConstraintContext's single-binding-per-Var invariant.
 */
class AnalyzerContext {
 public:
  AnalyzerContext() : analyzer_(), dirty_(false) {}

  explicit AnalyzerContext(sym::Analyzer analyzer)
      : analyzer_(std::move(analyzer)), dirty_(false) {}

  explicit AnalyzerContext(const sym::ConstraintContext& initial_ctx) : analyzer_() {
    for (const sym::Constraint& c : initial_ctx->ToArray()) {
      AppendConstraintImpl(c, /*allow_override=*/true);
    }
  }

  // Copy constructs an independent Analyzer clone + constraint history.
  AnalyzerContext(const AnalyzerContext& other)
      : analyzer_(other.analyzer_->Clone()),
        constraints_(other.constraints_),
        dirty_(true) {}

  AnalyzerContext& operator=(const AnalyzerContext& other) {
    if (this != &other) {
      analyzer_ = other.analyzer_->Clone();
      constraints_ = other.constraints_;
      dirty_ = true;
    }
    return *this;
  }

  AnalyzerContext(AnalyzerContext&&) = default;
  AnalyzerContext& operator=(AnalyzerContext&&) = default;

  /*! \brief RAII scope guard that restores the constraint list on exit. */
  class ScopeGuard {
   public:
    ScopeGuard(AnalyzerContext* owner, std::vector<sym::Constraint> saved)
        : owner_(owner), saved_(std::move(saved)), active_(true) {}
    ScopeGuard(const ScopeGuard&) = delete;
    ScopeGuard& operator=(const ScopeGuard&) = delete;
    ScopeGuard(ScopeGuard&& other) noexcept
        : owner_(other.owner_), saved_(std::move(other.saved_)), active_(other.active_) {
      other.active_ = false;
    }
    ~ScopeGuard() {
      if (active_ && owner_ != nullptr) {
        owner_->constraints_ = std::move(saved_);
        owner_->dirty_ = true;
      }
    }

   private:
    AnalyzerContext* owner_;
    std::vector<sym::Constraint> saved_;
    bool active_;
  };

  /*! \brief Push a snapshot scope; any bindings/predicates added inside revert on exit. */
  ScopeGuard WithScope() { return ScopeGuard(this, constraints_); }

  /*! \brief Enter a temporary predicate constraint scope. */
  ScopeGuard WithConstraint(const PrimExpr& constraint, bool assume_always = false) {
    ScopeGuard guard(this, constraints_);
    EnterConstraint(constraint, assume_always);
    return guard;
  }

  /*! \brief Permanently append a predicate constraint to the current scope. */
  void EnterConstraint(const PrimExpr& constraint, bool assume_always = false) {
    constraints_.push_back(sym::PredicateConstraint(constraint, assume_always));
    dirty_ = true;
  }

  /*! \brief Bind a variable to a half-open Range [begin, end). */
  void Bind(const Var& var, const Range& range, bool allow_override = false) {
    AppendConstraintImpl(sym::RangeConstraint(var, range), allow_override);
  }

  /*! \brief Bind a variable to a PrimExpr value. */
  void Bind(const Var& var, const PrimExpr& expr, bool allow_override = false) {
    AppendConstraintImpl(sym::BindingConstraint(var, expr), allow_override);
  }

  /*! \brief Bind a map of variables to ranges. */
  void Bind(const ffi::Map<Var, Range>& variables, bool allow_override = false) {
    for (const auto& [var, range] : variables) {
      Bind(var, range, allow_override);
    }
  }

  /*! \brief Materialize and synchronize the active constraints into the underlying Analyzer. */
  sym::AnalyzerObj* Sync() {
    if (dirty_) {
      sym::ConstraintContext ctx;
      for (const sym::Constraint& c : constraints_) {
        ctx->Append(c);
      }
      analyzer_->SyncConstraintContext(ctx);
      dirty_ = false;
    }
    return analyzer_.get();
  }

  /*! \brief Return the underlying Analyzer handle after synchronization. */
  sym::Analyzer& RawAnalyzer() {
    Sync();
    return analyzer_;
  }

  /*! \brief Build an immutable ConstraintContext snapshot of the current premises. */
  sym::ConstraintContext SnapshotConstraintContext() const {
    sym::ConstraintContext ctx;
    for (const sym::Constraint& c : constraints_) {
      ctx->Append(c);
    }
    return ctx;
  }

  // Direct forwarding methods matching legacy arith::Analyzer ergonomics.
  PrimExpr Simplify(const PrimExpr& expr, int steps = 2) {
    return Sync()->Simplify(expr, steps);
  }

  PrimExpr RewriteSimplify(const PrimExpr& expr) { return Sync()->rewrite_simplify(expr); }

  PrimExpr CanonicalSimplify(const PrimExpr& expr) { return Sync()->canonical_simplify(expr); }

  bool CanProve(const PrimExpr& cond,
                sym::ProofStrength strength = sym::ProofStrength::kDefault) {
    return Sync()->CanProve(cond, strength);
  }

  bool CanProveEqual(const PrimExpr& lhs, const PrimExpr& rhs) {
    return Sync()->CanProveEqual(lhs, rhs);
  }

  bool CanProveGreaterEqual(const PrimExpr& expr, int64_t lower_bound) {
    return Sync()->CanProveGreaterEqual(expr, lower_bound);
  }

  bool CanProveLess(const PrimExpr& expr, int64_t upper_bound) {
    return Sync()->CanProveLess(expr, upper_bound);
  }

  bool CanProveLessEqualThanSymbolicShapeValue(const PrimExpr& lhs, const PrimExpr& shape) {
    return Sync()->CanProveLessEqualThanSymbolicShapeValue(lhs, shape);
  }

  sym::ConstIntBound ConstIntBound(const PrimExpr& expr) {
    return Sync()->const_int_bound(expr);
  }

  sym::ModularSet ModularSet(const PrimExpr& expr) { return Sync()->modular_set(expr); }

  sym::IntSet IntSet(const PrimExpr& expr) { return Sync()->int_set(expr); }

  sym::IntSet IntSet(const PrimExpr& expr, const ffi::Map<Var, sym::IntSet>& dom_map) {
    return Sync()->int_set(expr, dom_map);
  }

  sym::CompareResult TryCompare(const PrimExpr& lhs, const PrimExpr& rhs) {
    return Sync()->rewrite_simplify.TryCompare(lhs, rhs);
  }

  void SetZ3DefaultFallback(bool enabled) { analyzer_->SetZ3DefaultFallback(enabled); }

 private:
  static const VarObj* BoundVarOf(const sym::Constraint& c) {
    if (const auto* b = c.as<sym::BindingConstraintObj>()) return b->var.get();
    if (const auto* r = c.as<sym::RangeConstraintObj>()) return r->var.get();
    return nullptr;
  }

  void AppendConstraintImpl(const sym::Constraint& c, bool allow_override) {
    const VarObj* target_var = BoundVarOf(c);
    if (target_var != nullptr) {
      for (auto it = constraints_.begin(); it != constraints_.end(); ++it) {
        if (BoundVarOf(*it) == target_var) {
          if (!allow_override) {
            // Preserve first binding when allow_override is false (matches legacy Bind).
            return;
          }
          constraints_.erase(it);
          break;
        }
      }
    }
    constraints_.push_back(c);
    dirty_ = true;
  }

  sym::Analyzer analyzer_;
  std::vector<sym::Constraint> constraints_;
  bool dirty_{false};
};

}  // namespace tl
}  // namespace tvm

#endif  // TILELANG_SUPPORT_ANALYZER_CONTEXT_H_
