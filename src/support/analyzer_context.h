/*!
 * \file support/analyzer_context.h
 * \brief Scoped wrapper combining tvm::sym::Analyzer with an incremental
 *        tvm::sym::ConstraintContext chain.
 *
 * Respects tvm-tirx's unique-Var binding contract inside ConstraintContext
 * while preserving ancestor context identity so
 * AnalyzerObj::SyncConstraintContext stays incremental (O(delta)) across
 * appends and nested scopes.
 */
#ifndef TILELANG_SUPPORT_ANALYZER_CONTEXT_H_
#define TILELANG_SUPPORT_ANALYZER_CONTEXT_H_

#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/constraint.h>
#include <tvm/sym/int_set.h>

#include <utility>
#include <vector>

namespace tvm {
namespace tl {

/*!
 * \brief Scoped symbolic analyzer adapter over tvm::sym::Analyzer.
 *
 * Maintains a live sym::ConstraintContext chain alongside the active premise
 * vector so common appends (fresh Bind / EnterConstraint / WithScope) extend
 * the same context incrementally, rebuilding a root context only on the rare
 * allow_override=true redefinition path.
 */
class AnalyzerContext {
public:
  AnalyzerContext() : analyzer_(), ctx_(), dirty_(false) {}

  explicit AnalyzerContext(const sym::ConstraintContext &initial_ctx)
      : analyzer_() {
    bool had_override = false;
    initial_ctx->ForEach([&](const sym::Constraint &c) {
      const VarObj *target_var = BoundVarOf(c);
      if (target_var != nullptr) {
        for (auto it = constraints_.begin(); it != constraints_.end(); ++it) {
          if (BoundVarOf(*it) == target_var) {
            constraints_.erase(it);
            had_override = true;
            break;
          }
        }
      }
      constraints_.push_back(c);
    });
    if (had_override) {
      RebuildContext();
    } else {
      ctx_ = initial_ctx->Snapshot();
    }
    dirty_ = !constraints_.empty();
  }

  // Copy constructs an independent Analyzer + constraint history without
  // discarding already-synced backend state.
  AnalyzerContext(const AnalyzerContext &other)
      : analyzer_(other.dirty_ ? sym::Analyzer() : other.analyzer_->Clone()),
        ctx_(other.ctx_->Snapshot()), constraints_(other.constraints_),
        dirty_(other.dirty_) {}

  AnalyzerContext &operator=(const AnalyzerContext &other) {
    if (this != &other) {
      analyzer_ = other.dirty_ ? sym::Analyzer() : other.analyzer_->Clone();
      ctx_ = other.ctx_->Snapshot();
      constraints_ = other.constraints_;
      dirty_ = other.dirty_;
    }
    return *this;
  }

  AnalyzerContext(AnalyzerContext &&) = default;
  AnalyzerContext &operator=(AnalyzerContext &&) = default;

  /*! \brief RAII scope guard that restores the constraint prefix on exit. */
  class ScopeGuard {
  public:
    ScopeGuard(AnalyzerContext *owner, sym::ConstraintContext saved_ctx,
               std::vector<sym::Constraint> saved_constraints)
        : owner_(owner), saved_ctx_(std::move(saved_ctx)),
          saved_constraints_(std::move(saved_constraints)), active_(true) {}
    ScopeGuard(const ScopeGuard &) = delete;
    ScopeGuard &operator=(const ScopeGuard &) = delete;
    ScopeGuard(ScopeGuard &&other) noexcept
        : owner_(other.owner_), saved_ctx_(std::move(other.saved_ctx_)),
          saved_constraints_(std::move(other.saved_constraints_)),
          active_(other.active_) {
      other.active_ = false;
    }
    ~ScopeGuard() {
      if (active_ && owner_ != nullptr) {
        if (owner_->constraints_.size() != saved_constraints_.size() ||
            !owner_->ctx_.same_as(saved_ctx_)) {
          owner_->ctx_ = std::move(saved_ctx_);
          owner_->constraints_ = std::move(saved_constraints_);
          owner_->dirty_ = true;
        }
      }
    }

  private:
    AnalyzerContext *owner_;
    sym::ConstraintContext saved_ctx_;
    std::vector<sym::Constraint> saved_constraints_;
    bool active_;
  };

  /*! \brief Push a snapshot scope; any bindings/predicates added inside revert
   * on exit. */
  ScopeGuard WithScope() {
    return ScopeGuard(this, ctx_->Snapshot(), constraints_);
  }

  /*! \brief Enter a temporary predicate constraint scope. */
  ScopeGuard WithConstraint(const PrimExpr &constraint,
                            bool assume_always = false) {
    ScopeGuard guard = WithScope();
    EnterConstraint(constraint, assume_always);
    return guard;
  }

  /*! \brief Permanently append a predicate constraint to the current scope. */
  void EnterConstraint(const PrimExpr &constraint, bool assume_always = false) {
    sym::Constraint c = sym::PredicateConstraint(constraint, assume_always);
    constraints_.push_back(c);
    ctx_->Append(c);
    dirty_ = true;
  }

  /*! \brief Bind a variable to a half-open Range [begin, end). */
  void Bind(const Var &var, const Range &range, bool allow_override = false) {
    AppendConstraintImpl(sym::RangeConstraint(var, range), allow_override);
  }

  /*! \brief Bind a variable to a PrimExpr value. */
  void Bind(const Var &var, const PrimExpr &expr, bool allow_override = false) {
    AppendConstraintImpl(sym::BindingConstraint(var, expr), allow_override);
  }

  /*! \brief Synchronize the active constraints into the underlying Analyzer. */
  sym::AnalyzerObj *Sync() {
    if (dirty_) {
      analyzer_->SyncConstraintContext(ctx_);
      dirty_ = false;
    }
    return analyzer_.get();
  }

  /*! \brief Return the underlying Analyzer handle after synchronization. */
  sym::Analyzer &RawAnalyzer() {
    Sync();
    return analyzer_;
  }

  /*! \brief Return an immutable ConstraintContext snapshot of the current
   * premises. */
  sym::ConstraintContext SnapshotConstraintContext() const {
    return ctx_->Snapshot();
  }

  PrimExpr Simplify(const PrimExpr &expr, int steps = 2) {
    return Sync()->Simplify(expr, steps);
  }

  PrimExpr RewriteSimplify(const PrimExpr &expr) {
    return Sync()->rewrite_simplify(expr);
  }

  PrimExpr CanonicalSimplify(const PrimExpr &expr) {
    return Sync()->canonical_simplify(expr);
  }

  bool CanProve(const PrimExpr &cond,
                sym::ProofStrength strength = sym::ProofStrength::kDefault) {
    return Sync()->CanProve(cond, strength);
  }

  bool CanProveEqual(const PrimExpr &lhs, const PrimExpr &rhs) {
    return Sync()->CanProveEqual(lhs, rhs);
  }

  sym::ConstIntBound ConstIntBound(const PrimExpr &expr) {
    return Sync()->const_int_bound(expr);
  }

  sym::IntSet IntSet(const PrimExpr &expr) { return Sync()->int_set(expr); }

  sym::IntSet IntSet(const PrimExpr &expr,
                     const ffi::Map<Var, sym::IntSet> &dom_map) {
    return Sync()->int_set(expr, dom_map);
  }

private:
  static const VarObj *BoundVarOf(const sym::Constraint &c) {
    if (const auto *b = c.as<sym::BindingConstraintObj>())
      return b->var.get();
    if (const auto *r = c.as<sym::RangeConstraintObj>())
      return r->var.get();
    return nullptr;
  }

  void RebuildContext() {
    sym::ConstraintContext rebuilt;
    for (const sym::Constraint &item : constraints_) {
      rebuilt->Append(item);
    }
    ctx_ = std::move(rebuilt);
  }

  void AppendConstraintImpl(const sym::Constraint &c, bool allow_override) {
    const VarObj *target_var = BoundVarOf(c);
    bool erased = false;
    if (target_var != nullptr) {
      for (auto it = constraints_.begin(); it != constraints_.end(); ++it) {
        if (BoundVarOf(*it) == target_var) {
          if (!allow_override) {
            // Preserve first binding when allow_override is false.
            return;
          }
          constraints_.erase(it);
          erased = true;
          break;
        }
      }
    }
    constraints_.push_back(c);
    if (erased) {
      RebuildContext();
    } else {
      ctx_->Append(c);
    }
    dirty_ = true;
  }

  sym::Analyzer analyzer_;
  sym::ConstraintContext ctx_;
  std::vector<sym::Constraint> constraints_;
  bool dirty_{false};
};

} // namespace tl
} // namespace tvm

#endif // TILELANG_SUPPORT_ANALYZER_CONTEXT_H_
