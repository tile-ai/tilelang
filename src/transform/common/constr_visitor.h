#ifndef TVM_TL_TRANSFORM_COMMON_CONSTR_VISITOR_H_
#define TVM_TL_TRANSFORM_COMMON_CONSTR_VISITOR_H_

#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <cstdint>
#include <functional>
#include <ostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/assume.h"

namespace tvm::tl {

namespace detail {

inline PrimExpr SubstituteVarsInPrimExpr(const PrimExpr &expr,
                                         const ffi::Map<Var, PrimExpr> &subs) {
  if (subs.empty())
    return expr;
  auto f_sub =
      [&subs](const Var &var) -> ffi::Expected<ffi::UnchangedOr<ffi::Any>> {
    if (auto repl = subs.Get(var)) {
      return ffi::Any(*std::move(repl));
    }
    return ffi::Unchanged();
  };
  return ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(expr, f_sub)
      .as_or_throw<PrimExpr>();
}

} // namespace detail

/*!
 * \brief Replace mutable reads with unknown variables.
 *
 * `Analyzer::Bind` installs a rewrite `var -> value`, so a definition reading
 * mutable state would outlive a store this does not track, and would make two
 * instances agree where two threads read two different registers.
 *
 * By default, every occurrence gets an independent variable. Snapshot mode
 * reuses variables for structurally equal reads within this mutator instance.
 * Use it only when repeated expressions describe the same captured value, such
 * as the bounds of one access region, and use separate instances for distinct
 * access points. This models a snapshot; it does not capture values at runtime.
 */
class FreshenMutableReads {
public:
  /*! \brief Whether repeated reads denote separate evaluations or one snapshot.
   */
  enum class Mode {
    kPerOccurrence,
    kSnapshot,
  };

  explicit FreshenMutableReads(Mode mode = Mode::kPerOccurrence)
      : impl_(ffi::make_object<Impl>(mode)) {}

  PrimExpr operator()(const PrimExpr &expr) {
    return impl_->Mutate(expr, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(expr);
  }

private:
  class Impl : public tvm::ExprMutator {
  public:
    using tvm::ExprMutator::Mutate;
    using tvm::ExprMutator::Mutate_;

    explicit Impl(Mode mode) : mode_(mode) {}

    ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                       ffi::InplaceMode inplace_mode) override {
      (void)inplace_mode;
      return Fresh(ffi::GetRef<PrimExpr>(op));
    }

    ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                   ffi::InplaceMode inplace_mode) override {
      Expr e = ffi::GetRef<Expr>(op);
      // `SideEffect` covers the arguments as well, so a call reading state
      // anywhere below it becomes a single unknown; only a wholly pure one
      // recurses.
      if (SideEffect(e) > CallEffectKind::kPure) {
        if (auto pe = e.as<PrimExpr>()) {
          return Fresh(*pe);
        }
      }
      return tvm::ExprMutator::Mutate_(op, inplace_mode);
    }

  private:
    PrimExpr Fresh(const PrimExpr &e) {
      if (mode_ == Mode::kSnapshot) {
        auto it = memo_.find(e);
        if (it != memo_.end())
          return it->second;
      }
      PrimVar fresh("free" + std::to_string(count_++), e.ty());
      if (mode_ == Mode::kSnapshot) {
        memo_.emplace(e, fresh);
      }
      return fresh;
    }

    Mode mode_;
    int count_{0};
    std::unordered_map<PrimExpr, PrimExpr, ffi::StructuralHash,
                       prim::ExprDeepEqual>
        memo_;
  };

  ffi::ObjectPtr<Impl> impl_;
};

struct Constr {
  enum Kind {
    kConstr,
    kBindValue,
    kBindRange,
  } kind{kConstr};
  bool is_assume = false;
  ffi::Optional<Var> var;
  ffi::Optional<PrimExpr> value;
  ffi::Optional<Range> range;

  explicit Constr(PrimExpr constr, bool is_assume = false)
      : kind(kConstr), is_assume(is_assume), value(std::move(constr)) {}
  Constr(Var var, PrimExpr val)
      : kind(kBindValue), var(std::move(var)), value(std::move(val)) {}
  Constr(Var var, Range range)
      : kind(kBindRange), var(std::move(var)), range(std::move(range)) {}

  Constr() = default;
  Constr(const Constr &other) = default;
  Constr(Constr &&other) = default;
  Constr &operator=(const Constr &other) = default;
  Constr &operator=(Constr &&other) = default;

  void Format(std::ostream &os) const {
    os << "Constr(kind=";
    switch (kind) {
    case kConstr:
      os << "kConstr";
      os << ", is_assume=" << (is_assume ? "true" : "false");
      os << ", value=" << value.value();
      break;
    case kBindValue:
      os << "kBindValue";
      os << ", var=" << var.value()->name;
      os << ", value=" << value.value();
      break;
    case kBindRange:
      os << "kBindRange";
      os << ", var=" << var.value()->name;
      os << ", range=Range(begin=" << range.value()->begin;
      os << ", extent=" << range.value()->extent << ")";
      break;
    default:
      os << "Unknown";
    }
    os << ")";
  }

  PrimExpr ToGenericConstr() const {
    switch (kind) {
    case kConstr:
      return value.value();
    case kBindValue: {
      const Var &v = var.value();
      // A non-primitive or vector-typed bind cannot be stated as an equality.
      auto prim_ty = v->ty.as<PrimType>();
      if (!prim_ty.has_value() || !prim_ty.value().IsScalar()) {
        return IntImm::Bool(true);
      }
      return v.as_or_throw<PrimExpr>() == value.value();
    }
    case kBindRange: {
      PrimExpr v = var.value().as_or_throw<PrimExpr>();
      const Range &r = range.value();
      return prim::And(v >= r->begin, v < (r->begin + r->extent));
    }
    }
    LOG(FATAL) << "Unreachable";
    return IntImm::Bool(true);
  }

  /*!
   * \brief Rewrite through \p subs, keeping the kind whenever possible, so that
   *        renaming one side of a two-instance comparison keeps its binds.
   */
  Constr Substitute(const ffi::Map<Var, PrimExpr> &subs) const {
    switch (kind) {
    case kConstr:
      return Constr(detail::SubstituteVarsInPrimExpr(value.value(), subs),
                    is_assume);
    case kBindValue:
    case kBindRange: {
      const Var &v = var.value();
      auto it = subs.find(v);
      const VarObj *new_var =
          it == subs.end() ? v.get() : (*it).second.as<VarObj>();
      // A bind remapped onto a non-variable is only expressible as a predicate.
      if (new_var == nullptr) {
        return Constr(detail::SubstituteVarsInPrimExpr(ToGenericConstr(), subs),
                      is_assume);
      }
      if (kind == kBindValue) {
        return Constr(ffi::GetRef<Var>(new_var),
                      detail::SubstituteVarsInPrimExpr(value.value(), subs));
      }
      const Range &r = range.value();
      return Constr(ffi::GetRef<Var>(new_var),
                    Range::FromMinExtent(
                        detail::SubstituteVarsInPrimExpr(r->begin, subs),
                        detail::SubstituteVarsInPrimExpr(r->extent, subs)));
    }
    }
    LOG(FATAL) << "Unreachable";
    return Constr();
  }

  /*!
   * \brief A copy whose definition no longer reads mutable state.
   *
   * Only a bind needs it: `Bind` installs a rewrite, so `v == A[i]` would keep
   * being substituted after a store invalidated it. A predicate states a fact
   * that held on entry and stays usable as a premise inside the scope it
   * guards.
   *
   * Every consumer goes through here, so no path can miss the substitution.
   */
  Constr FreshenReads() const {
    FreshenMutableReads freshen;
    switch (kind) {
    case kConstr:
      return *this;
    case kBindValue:
      return Constr(var.value(), freshen(value.value()));
    case kBindRange: {
      const Range &r = range.value();
      return Constr(var.value(), Range::FromMinExtent(freshen(r->begin),
                                                      freshen(r->extent)));
    }
    }
    LOG(FATAL) << "Unreachable";
    return Constr();
  }

  void Populate(AnalyzerContext &analyzer) const {
    Constr c = FreshenReads();
    switch (c.kind) {
    case kConstr:
      // Simplify against the binds already installed, so a predicate held
      // in a bound boolean var (`cond` where `cond = (i < n)` is a bind)
      // expands into the condition it represents before the analyzer
      // digests it.
      analyzer.EnterConstraint(analyzer.Simplify(c.value.value()), c.is_assume);
      break;
    case kBindValue:
      analyzer.Bind(c.var.value(), c.value.value());
      break;
    case kBindRange:
      analyzer.Bind(c.var.value(), c.range.value());
      break;
    default:
      LOG(FATAL) << "Unreachable";
    }
  }
};

struct ConstrSet {
  ConstrSet Substitute(const ffi::Map<Var, PrimExpr> &subs) const {
    ConstrSet new_set;
    new_set.constrs_.reserve(constrs_.size());
    for (const auto &c : constrs_) {
      new_set.constrs_.push_back(c.Substitute(subs));
    }
    return new_set;
  }

  /*!
   * \brief Rename \p from and every bind defined at or after it by appending
   *        \p suffix; binds defined before \p from stay shared.
   */
  ConstrSet RenameFrom(const std::string &suffix, ffi::Map<Var, PrimExpr> &subs,
                       const ffi::Optional<Var> &from = std::nullopt,
                       bool rename_ranges = true) const {
    bool active = !from.has_value();
    for (const Constr &c : constrs_) {
      if (c.kind != Constr::kBindValue && c.kind != Constr::kBindRange)
        continue;
      const Var &v = c.var.value();
      if (from.has_value() && v.same_as(from.value()))
        active = true;
      if (!rename_ranges && c.kind == Constr::kBindRange)
        continue;
      if (active && !subs.count(v)) {
        if (auto prim_ty = v->ty.as<PrimType>()) {
          subs.Set(v, PrimVar(v->name + suffix, prim_ty.value()));
        }
      }
    }
    return Substitute(subs);
  }

  /*!
   * \brief Union with \p other, dropping duplicates.
   */
  ConstrSet Merge(const ConstrSet &other) const {
    ConstrSet out = *this;
    std::unordered_map<const VarObj *, Constr> bound;
    std::unordered_set<PrimExpr, ffi::StructuralHash, prim::ExprDeepEqual>
        preds;
    for (const Constr &c : out.constrs_) {
      if (c.kind == Constr::kConstr) {
        preds.insert(c.value.value());
      } else {
        bound.emplace(c.var.value().get(), c);
      }
    }
    for (const Constr &c : other.constrs_) {
      if (c.kind == Constr::kConstr) {
        if (preds.insert(c.value.value()).second) {
          out.constrs_.push_back(c);
        }
        continue;
      }
      const Var &v = c.var.value();
      auto it = bound.find(v.get());
      if (it == bound.end()) {
        bound.emplace(v.get(), c);
        out.constrs_.push_back(c);
      } else if (it->second.kind != c.kind ||
                 !prim::ExprDeepEqual()(it->second.ToGenericConstr(),
                                        c.ToGenericConstr())) {
        LOG(WARNING) << "ConstrSet::Merge: var '" << v->name
                     << "' bound to conflicting values across merged sets; "
                        "caller should rename per-side-varying vars. Dropping "
                        "the incoming bind. existing="
                     << it->second.ToGenericConstr()
                     << " incoming=" << c.ToGenericConstr();
      }
    }
    for (Constr &c : out.constrs_) {
      c.is_assume = false;
    }
    return out.Normalized();
  }

  /*!
   * \brief Restore the bind-before-use invariant after concatenation.
   */
  ConstrSet Normalized() const {
    std::unordered_map<const VarObj *, size_t> bind_at;
    for (size_t i = 0; i < constrs_.size(); ++i) {
      const Constr &c = constrs_[i];
      if ((c.kind == Constr::kBindValue || c.kind == Constr::kBindRange) &&
          !bind_at.count(c.var.value().get())) {
        bind_at.emplace(c.var.value().get(), i);
      }
    }
    enum : uint8_t { kNew = 0, kVisiting = 1, kEmitted = 2 };
    std::vector<uint8_t> state(constrs_.size(), kNew);
    ConstrSet out;
    out.constrs_.reserve(constrs_.size());
    std::function<void(size_t)> emit = [&](size_t index) {
      if (state[index] == kEmitted) {
        return;
      }
      if (state[index] == kVisiting) {
        LOG(WARNING) << "ConstrSet::Normalized: cyclic bind definitions; "
                        "keeping collection order";
        return;
      }
      state[index] = kVisiting;
      for (const Var &var : ReadVars(constrs_[index])) {
        auto it = bind_at.find(var.get());
        if (it != bind_at.end() && it->second != index) {
          emit(it->second);
        }
      }
      state[index] = kEmitted;
      out.constrs_.push_back(constrs_[index]);
    };
    for (size_t i = 0; i < constrs_.size(); ++i) {
      emit(i);
    }
    return out;
  }

  /*!
   * \brief Lower every bind to a predicate, leaving predicates as they are.
   */
  ConstrSet ToConstraints() const {
    ConstrSet out;
    out.constrs_.reserve(constrs_.size());
    for (const Constr &c : constrs_) {
      out.constrs_.push_back(
          Constr(c.FreshenReads().ToGenericConstr(), c.is_assume));
    }
    return out;
  }

  void Populate(AnalyzerContext &analyzer) const {
    for (const auto &c : constrs_) {
      c.Populate(analyzer);
    }
  }

  void Populate(sym::Analyzer &analyzer) const {
    AnalyzerContext ctx(analyzer->GetConstraintContext());
    Populate(ctx);
    analyzer->SyncConstraintContext(ctx.SnapshotConstraintContext());
  }

  /*! \brief Free vars an entry's definition or predicate reads. */
  static ffi::Array<Var> ReadVars(const Constr &c) {
    switch (c.kind) {
    case Constr::kConstr:
    case Constr::kBindValue:
      return tvm::UndefinedVars(c.value.value());
    case Constr::kBindRange: {
      const Range &r = c.range.value();
      ffi::Array<Var> vars = tvm::UndefinedVars(r->begin);
      for (const Var &var : tvm::UndefinedVars(r->extent)) {
        vars.push_back(var);
      }
      return vars;
    }
    }
    LOG(FATAL) << "Unreachable";
    return {};
  }

  bool CanProve(const PrimExpr &expr) const {
    AnalyzerContext analyzer;
    Populate(analyzer);
    return analyzer.CanProve(expr);
  }

  template <typename... Args> void AddConstr(Args &&...args) {
    constrs_.emplace_back(std::forward<Args>(args)...);
  }

  /*! \brief Convert the constraint set to a conjunction (AND) of all
   * constraints. */
  PrimExpr ToConjunction() const {
    if (constrs_.empty())
      return IntImm::Bool(true);
    PrimExpr result = constrs_[0].ToGenericConstr();
    for (size_t i = 1; i < constrs_.size(); ++i) {
      result = prim::And(result, constrs_[i].ToGenericConstr());
    }
    return result;
  }

  void Format(std::ostream &os) const {
    os << "ConstrSet(size=" << constrs_.size() << ") {\n";
    for (size_t i = 0; i < constrs_.size(); ++i) {
      os << "  [" << i << "] ";
      constrs_[i].Format(os);
      os << "\n";
    }
    os << "}";
  }

  std::vector<Constr> constrs_;
};

/*!
 * \brief Statement/expression visitor that maintains an explicit ConstrSet
 * stack.
 *
 * Allocate subclasses with `ffi::make_object<Derived>()`.
 */
struct ConstrVisitor : public tirx::StmtExprVisitor {
private:
  using Base = tirx::StmtExprVisitor;

  struct Guard {
    std::vector<Constr> &constrs;
    ~Guard() { constrs.pop_back(); }
  };

protected:
  template <typename... Args> Guard MakeGuard(Args &&...args) {
    constr_stack_.emplace_back(std::forward<Args>(args)...);
    return Guard{constr_stack_};
  }

public:
  using Base::Visit;
  using Base::Visit_;

  static PrimExpr MakeConditionConstr(const PrimExpr &cond, bool negated) {
    if (IsBoolType(cond.ty())) {
      return negated ? PrimExpr(prim::Not(cond)) : cond;
    }
    PrimExpr zero = MakeZero(cond.ty());
    return negated ? PrimExpr(prim::EQ(cond, zero))
                   : PrimExpr(prim::NE(cond, zero));
  }

  ffi::Optional<ffi::VisitInterrupt>
  VisitIfThenElseExpr(const PrimExpr &cond, const PrimExpr &true_value,
                      const PrimExpr &false_value) {
    // Visit the condition first without any guard, as it is always evaluated.
    if (auto intr = Base::Visit(cond))
      return intr;
    {
      auto guard = MakeGuard(MakeConditionConstr(cond, /*negated=*/false));
      if (auto intr = Base::Visit(true_value))
        return intr;
    }
    {
      auto guard = MakeGuard(MakeConditionConstr(cond, /*negated=*/true));
      if (auto intr = Base::Visit(false_value))
        return intr;
    }
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) override {
    return Base::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const SeqStmtObj *op) override {
    size_t old_size = constr_stack_.size();
    for (const Stmt &stmt : op->seq) {
      if (auto intr = Base::Visit(stmt)) {
        constr_stack_.resize(old_size);
        return intr;
      }
      if (const auto *bind = stmt.as<BindObj>()) {
        // A flat Bind defines its scalar variable for following statements in
        // this sequence, but not while its own value is being evaluated.
        if (bind->var->ty.as<PrimTypeObj>() != nullptr) {
          if (auto prim_val = bind->value.as<PrimExpr>()) {
            constr_stack_.emplace_back(bind->var, prim_val.value());
          }
        }
      } else if (const auto *assert_stmt = stmt.as<AssertStmtObj>()) {
        if (SideEffect(assert_stmt->condition) <= CallEffectKind::kPure) {
          constr_stack_.emplace_back(assert_stmt->condition);
        }
      } else if (auto assume_expr = GetAssumeAlwaysExpr(stmt)) {
        constr_stack_.emplace_back(assume_expr.value(), /*is_assume=*/true);
      } else if (auto eval_assume = GetAssumeExprInEvaluateForm(stmt)) {
        constr_stack_.emplace_back(eval_assume.value(), /*is_assume=*/true);
      }
    }
    constr_stack_.resize(old_size);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) override {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2 &&
        !op->body_params.empty()) {
      for (const Expr &arg : op->args) {
        if (auto intr = Base::Visit(arg))
          return intr;
      }
      PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
      Range dom = Range::FromMinExtent(MakeZero(extent.ty()), extent);
      auto guard = MakeGuard(op->body_params[0], dom);
      return Base::Visit(op->body);
    }
    return Base::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) override {
    if (auto intr = Base::Visit(op->condition))
      return intr;
    {
      auto guard =
          MakeGuard(MakeConditionConstr(op->condition, /*negated=*/false));
      if (auto intr = Base::Visit(op->then_case))
        return intr;
    }
    if (op->else_case.has_value()) {
      auto guard =
          MakeGuard(MakeConditionConstr(op->condition, /*negated=*/true));
      if (auto intr = Base::Visit(op->else_case.value()))
        return intr;
    }
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const prim::LetObj *op) override {
    if (auto intr = Base::Visit(op->value))
      return intr;
    auto guard = MakeGuard(Var(op->var), op->value);
    return Base::Visit(op->body);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) override {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3) {
      if (auto cond = op->args[0].as<PrimExpr>()) {
        if (auto t = op->args[1].as<PrimExpr>()) {
          if (auto f = op->args[2].as<PrimExpr>()) {
            return VisitIfThenElseExpr(cond.value(), t.value(), f.value());
          }
        }
      }
    }
    return Base::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) override {
    if (auto intr = Base::Visit(op->begin))
      return intr;
    if (auto intr = Base::Visit(op->end))
      return intr;
    if (auto intr = Base::Visit(op->step))
      return intr;
    if (const auto *step = op->step.as<IntImmObj>();
        step != nullptr && IntImmVal(step) > 0) {
      PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
      auto guard_1 =
          MakeGuard(Var(op->var), Range::FromMinExtent(op->begin, extent));
      auto guard_2 = MakeGuard(extent > MakeZero(extent.ty()));
      return Base::Visit(op->body);
    }
    return Base::Visit(op->body);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *op) override {
    if (auto intr = Base::Visit(op->condition))
      return intr;
    auto guard =
        MakeGuard(MakeConditionConstr(op->condition, /*negated=*/false));
    return Base::Visit(op->body);
  }

  ConstrSet GetConstrSet() const {
    return ConstrSet{.constrs_ = constr_stack_};
  }

  std::vector<Constr> constr_stack_;
};

} // namespace tvm::tl

#endif // TVM_TL_TRANSFORM_COMMON_CONSTR_VISITOR_H_
