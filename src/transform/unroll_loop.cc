/*!
 * \file unroll_loop.cc
 * \brief Loop unrolling as in Halide pipeline, with TileLang step and
 *        loop_break handling and strict SSA definition renewal.
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/scope_stack.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "../op/builtin.h"
#include "../op/utils.h"
#include "common/stmt_attr_utils.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

struct UnrollLoopConfigObj : public ffi::Object {
  int auto_max_step{0};
  int auto_max_depth{8};
  int auto_max_extent{0};
  int explicit_unroll{0};
  int unroll_local_access{0};

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<UnrollLoopConfigObj>()
        .def_ro("auto_max_step", &UnrollLoopConfigObj::auto_max_step,
                "Threshold of number of steps in the loop to be automatically "
                "unrolled",
                refl::DefaultValue(0))
        .def_ro("auto_max_depth", &UnrollLoopConfigObj::auto_max_depth,
                "The maximum nested level of loops that can be automatically "
                "unrolled.",
                refl::DefaultValue(8))
        .def_ro("auto_max_extent", &UnrollLoopConfigObj::auto_max_extent,
                "The maximum extent of loop that will be unrolled.",
                refl::DefaultValue(0))
        .def_ro(
            "explicit_unroll", &UnrollLoopConfigObj::explicit_unroll,
            "Whether to explicitly unroll the loop instead of setting a pragma",
            refl::DefaultValue(0))
        .def_ro(
            "unroll_local_access", &UnrollLoopConfigObj::unroll_local_access,
            "Whether to always unroll local access", refl::DefaultValue(0));
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.transform.UnrollLoopConfig",
                                    UnrollLoopConfigObj, ffi::Object);
};

class UnrollLoopConfig : public ffi::ObjectRef {
 public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(UnrollLoopConfig,
                                                ffi::ObjectRef,
                                                UnrollLoopConfigObj);
};

TVM_FFI_STATIC_INIT_BLOCK() {
  UnrollLoopConfigObj::RegisterReflection();
  ::tvm::transform::PassContext::RegisterConfigOption<UnrollLoopConfig>(
      "tl.UnrollLoop");
}

namespace {

class VarLocalAccessMarker : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit VarLocalAccessMarker(std::unordered_set<Var> *var_touched_local)
      : var_touched_local_(var_touched_local) {}

  Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    var_touched_local_->insert(GetRef<Var>(op));
    return std::nullopt;
  }

 private:
  std::unordered_set<Var> *var_touched_local_;
};

class TargetedLoopBreakDetector : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static bool Contains(const Stmt &body) {
    auto detector = ffi::make_object<TargetedLoopBreakDetector>();
    detector->Visit(body);
    return detector->found_;
  }

 private:
  Optional<VisitInterrupt> Visit_(const BreakObj *) final {
    found_ = true;
    return VisitInterrupt{};
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::loop_break())) {
      found_ = true;
      return VisitInterrupt{};
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const ForObj *) final {
    // A break inside a nested loop targets that loop, not the loop being
    // considered for full expansion.
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const WhileObj *) final {
    // As above, do not attribute a nested while-loop's break to its parent.
    return std::nullopt;
  }

  bool found_{false};
};

// Freshen every variable definition inside an unrolled loop body so every
// unrolled iteration has strictly unique SSA definitions (Vars, PrimVars,
// TensorVars) and distinct StmtObj identities.
class UnrolledBodyDefFreshener : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Apply(const Stmt &stmt) {
    auto freshener = ffi::make_object<UnrolledBodyDefFreshener>();
    return freshener->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      // Definition site: mutate the variable's type first, then allocate fresh.
      Type new_ty =
          Mutate(op->ty, InplaceMode::kDisallow).as_or_throw<UnchangedOr<Type>>()
              .ValueOrUnchanged(op->ty);
      Var fresh(op->name, std::move(new_ty), op->loc);
      scope_.Current().insert_or_assign(op, fresh);
      return fresh;
    }
    if (auto repl = Lookup(op)) {
      return repl.value();
    }
    return ffi::Unchanged();
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    PrimExpr cond =
        Mutate(op->condition, InplaceMode::kDisallow).ValueOrUnchanged(op->condition);
    SeqStmt then_case = scope_.WithNewScope([&]() {
      return Mutate(op->then_case, InplaceMode::kDisallow)
          .ValueOrUnchanged(op->then_case);
    });
    Optional<SeqStmt> else_case;
    if (op->else_case.has_value()) {
      else_case = scope_.WithNewScope([&]() {
        return Mutate(op->else_case.value(), InplaceMode::kDisallow)
            .ValueOrUnchanged(op->else_case.value());
      });
    }
    return If(std::move(cond), std::move(then_case), std::move(else_case),
              op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    PrimExpr begin =
        Mutate(op->begin, InplaceMode::kDisallow).ValueOrUnchanged(op->begin);
    PrimExpr end =
        Mutate(op->end, InplaceMode::kDisallow).ValueOrUnchanged(op->end);
    PrimExpr step =
        Mutate(op->step, InplaceMode::kDisallow).ValueOrUnchanged(op->step);
    return scope_.WithNewScope([&]() -> Stmt {
      Var new_var = WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return Mutate(Var(op->var), InplaceMode::kDisallow)
            .as_or_throw<UnchangedOr<Var>>()
            .ValueOrUnchanged(op->var);
      });
      SeqStmt body =
          Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
      bool ann_changed = false;
      Map<String, Any> new_annos = MutateAnnotationsMapWith(
          op->annotations,
          [this](const Expr &e) {
            return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
          },
          [this](const Var &v) -> Optional<Var> { return Lookup(v.get()); },
          &ann_changed);
      auto copy = ffi::make_object<ForObj>(*op);
      copy->var = new_var.as_or_throw<PrimVar>();
      copy->begin = std::move(begin);
      copy->end = std::move(end);
      copy->step = std::move(step);
      if (ann_changed) {
        copy->annotations = std::move(new_annos);
      }
      copy->body = std::move(body);
      return For(std::move(copy));
    });
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    return MutateCallWithAttrs(
        StmtExprMutator::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) -> Optional<Var> { return Lookup(v.get()); });
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    PrimExpr cond =
        Mutate(op->condition, InplaceMode::kDisallow).ValueOrUnchanged(op->condition);
    return scope_.WithNewScope([&]() -> Stmt {
      SeqStmt body =
          Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
      return While(std::move(cond), std::move(body), op->loc);
    });
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Array<Expr> args = Mutate(op->args, InplaceMode::kDisallow)
                           .as_or_throw<UnchangedOr<Array<Expr>>>()
                           .ValueOrUnchanged(op->args);
    Array<Var> params;
    DictAttrs attrs = op->attrs;
    SeqStmt body = scope_.WithNewScope([&]() -> SeqStmt {
      params = WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return Mutate(op->body_params, InplaceMode::kDisallow)
            .as_or_throw<UnchangedOr<Array<Var>>>()
            .ValueOrUnchanged(op->body_params);
      });
      SeqStmt new_body =
          Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
      bool ann_changed = false;
      Optional<Attrs> new_attrs = MutateCallAttrsWith(
          op->attrs,
          [this](const Expr &e) {
            return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
          },
          [this](const Var &v) -> Optional<Var> { return Lookup(v.get()); },
          &ann_changed);
      if (ann_changed) {
        attrs = new_attrs.value().as_or_throw<DictAttrs>();
      }
      return new_body;
    });
    Array<Var> results = WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
      return Mutate(op->result_vars, InplaceMode::kDisallow)
          .as_or_throw<UnchangedOr<Array<Var>>>()
          .ValueOrUnchanged(op->result_vars);
    });
    return RegionStmt(op->op, std::move(args), std::move(params),
                      std::move(attrs), std::move(body), std::move(results),
                      op->loc);
  }

 private:
  Optional<Var> Lookup(const VarObj *var) const {
    for (auto it = scope_.rbegin(); it != scope_.rend(); ++it) {
      if (auto found = it->find(var); found != it->end()) {
        return found->second;
      }
    }
    return std::nullopt;
  }

  ScopeStack<std::unordered_map<const VarObj *, Var>> scope_;
};

Stmt MakeStmtUniqueLocal(Stmt stmt) {
  std::unordered_set<const StmtObj *> seen;
  auto visit = [&](const Stmt &node,
                   ffi::StructuralMutatorObj *mutator) -> ffi::Any {
    bool repeated = !seen.insert(node.get()).second;
    auto result =
        mutator->DefaultMutateExpected(node, InplaceMode::kDisallow).value();
    if (!repeated || !result.UnchangedOrSameAs(node)) {
      return result;
    }
    static const ffi::reflection::TypeAttrColumn shallow_copy(
        ffi::type_attr::kShallowCopy);
    return shallow_copy[node->type_index()].cast<ffi::Function>()(node);
  };
  auto keep_expr = [](const Expr &, ffi::StructuralMutatorObj *) {
    return ffi::Unchanged();
  };
  return ffi::StructuralMutate(std::move(stmt), visit, keep_expr).cast<Stmt>();
}

bool IsLocalOrWarpScope(const runtime::MemoryScope &scope) {
  const std::string name = scope.name();
  return name == "local" || name.rfind("local.", 0) == 0 || name == "warp";
}

void FlattenSeqAppend(const Stmt &stmt, Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      FlattenSeqAppend(s, out);
    }
  } else {
    out->push_back(stmt);
  }
}

class LoopUnroller : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit LoopUnroller(int auto_max_step, int auto_max_depth,
                        int auto_max_extent, bool explicit_unroll,
                        bool unroll_local_access)
      : auto_max_depth_(auto_max_depth),
        auto_max_extent_(auto_max_extent),
        unroll_local_access_(unroll_local_access) {
    unroll_policy_.Current() = {auto_max_step, explicit_unroll};
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op,
                            InplaceMode inplace_mode) final {
    auto parent_policy = unroll_policy_.Current();
    return unroll_policy_.WithNewScope([&]() {
      auto &policy = unroll_policy_.Current();
      policy = parent_policy;
      if (auto val = TryGetIntAnnotation(
              op->annotations, tvm::tirx::attr::kAutoUnrollMaxStep.name)) {
        policy.auto_unroll_max_step = static_cast<int>(*val);
      } else if (auto val = TryGetIntAnnotation(op->annotations,
                                                "pragma_auto_unroll_max_step")) {
        policy.auto_unroll_max_step = static_cast<int>(*val);
      }
      if (auto val = TryGetBoolAnnotation(
              op->annotations, tvm::tirx::attr::kUnrollExplicit.name)) {
        policy.unroll_explicit = *val;
      } else if (auto val = TryGetBoolAnnotation(op->annotations,
                                                 "pragma_unroll_explicit")) {
        policy.unroll_explicit = *val;
      }
      return RewriteLoop(op, inplace_mode);
    });
  }

  UnchangedOr<Stmt> RewriteLoop(const ForObj *op, InplaceMode inplace_mode) {
    // Post-order so we can collect step count / local access information.
    auto result = StmtExprMutator::Mutate_(op, inplace_mode);
    if (!result.IsUnchanged()) {
      op = ffi::AnyView(result).as<ForObj>();
      if (!op->unique()) {
        inplace_mode = InplaceMode::kDisallow;
      }
    }

    int value = GetTripCount(op);
    const auto &policy = unroll_policy_.Current();
    bool explicit_unroll = policy.unroll_explicit;

    // Condition for auto unroll.
    bool auto_unroll =
        (op->kind == ForKind::kDefault && value >= 0 &&
         normal_loop_depth_ == 0 && unroll_depth_ <= auto_max_depth_);

    auto_unroll = auto_unroll &&
                  (value * step_count_ <= policy.auto_unroll_max_step ||
                   value <= auto_max_extent_);

    if (op->kind == ForKind::kUnrolled) {
      if (explicit_unroll) {
        ICHECK_GE(value, 0)
            << "Cannot unroll non-constant loop " << explicit_unroll;
      }
      auto_unroll = true;
    }

    // If a loop var is used as indices to a local memory, it must be unrolled
    // so the local memory access can be turned into register access.
    if (this->var_touched_local_.count(op->var) && value > 0 &&
        unroll_local_access_) {
      auto_unroll = true;
    }

    if (auto_unroll) {
      step_count_ *= value;
      unroll_depth_ += 1;
    } else {
      normal_loop_depth_ += 1;
    }

    if ((auto_unroll && explicit_unroll) ||
        // Unroll loops with extent = 1, no matter how many steps in body.
        (0 <= value && value <= auto_max_extent_ && auto_max_extent_ == 1)) {
      return Unroll(op);
    }
    if (auto_unroll && op->kind != ForKind::kUnrolled) {
      if (inplace_mode == InplaceMode::kAllow) {
        const_cast<ForObj *>(op)->kind = ForKind::kUnrolled;
        return result;
      }
      auto n = ffi::make_object<ForObj>(*op);
      n->kind = ForKind::kUnrolled;
      return For(std::move(n));
    }
    return result;
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    (void)inplace_mode;
    if (unroll_local_access_) {
      if (auto tv = op->source.as<TensorVar>()) {
        if (IsLocalOrWarpScope(tv.value().scope())) {
          auto marker =
              ffi::make_object<VarLocalAccessMarker>(&var_touched_local_);
          for (const PrimExpr &e : op->indices) {
            marker->Visit(e);
          }
        }
      }
    }
    return ffi::Unchanged();
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    ++step_count_;
    if (unroll_local_access_) {
      if (auto tv = op->dest.as<TensorVar>()) {
        if (IsLocalOrWarpScope(tv.value().scope())) {
          auto marker =
              ffi::make_object<VarLocalAccessMarker>(&var_touched_local_);
          for (const PrimExpr &e : op->indices) {
            marker->Visit(e);
          }
        }
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    ++step_count_;
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const AssertStmtObj *op,
                            InplaceMode inplace_mode) final {
    ++step_count_;
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Array<Stmt> seq;
    bool changed = false;
    for (const Stmt &child : op->seq) {
      int step_count = step_count_;
      int unroll_depth = unroll_depth_;
      int normal_loop_depth = normal_loop_depth_;
      step_count_ = 0;
      unroll_depth_ = 0;
      normal_loop_depth_ = 0;
      auto result = this->Mutate(child, InplaceMode::kDisallow);
      changed |= !result.UnchangedOrSameAs(child);
      Stmt mutated = std::move(result).ValueOrUnchanged(child);
      FlattenSeqAppend(mutated, &seq);
      step_count_ += step_count;
      normal_loop_depth_ = std::max(normal_loop_depth, normal_loop_depth_);
      unroll_depth_ = std::max(unroll_depth_, unroll_depth);
    }
    if (!changed && seq.size() == op->seq.size()) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(seq), op->loc);
  }

  Stmt Unroll(const ForObj *op) {
    CHECK(!TargetedLoopBreakDetector::Contains(op->body), ValueError)
        << "[TileLang Semantic Check] A loop containing T.loop_break() that "
           "targets that loop cannot be fully expanded. Use "
           "T.unroll(..., explicit=False) or T.serial(...) to preserve the "
           "loop.";
    int value = GetTripCount(op);
    ICHECK_GE(value, 0) << "loop doesn't have a constant integer extent";
    if (value <= 0) {
      return Evaluate(IntImm::Int32(0), op->loc);
    }
    int step = GetStep(op);
    Stmt body = op->body;
    Map<Var, PrimExpr> vmap;
    Array<Stmt> unrolled;
    for (int i = 0; i < value; ++i) {
      vmap.Set(op->var,
               op->begin + MakeConst(op->var.ty(), static_cast<int64_t>(i) * step));
      Stmt step_body = SubstituteStmtWithCallAttrs(body, vmap);
      step_body = UnrolledBodyDefFreshener::Apply(step_body);
      FlattenSeqAppend(step_body, &unrolled);
    }
    return SeqStmt(std::move(unrolled), op->loc);
  }

 private:
  // Returns the extent of the loop if it is a constant integer, else -1.
  int GetExtent(const ForObj *op) {
    PrimExpr extent =
        analyzer_->Simplify(Range::GetExtentFromBeginEnd(op->begin, op->end));
    if (auto val = AsConstInt(extent)) {
      if (*val >= 0 && *val <= std::numeric_limits<int>::max()) {
        return static_cast<int>(*val);
      }
    }
    return -1;
  }

  // Returns the positive constant step of the loop.
  int GetStep(const ForObj *op) {
    PrimExpr step_expr = analyzer_->Simplify(op->step);
    auto step = AsConstInt(step_expr);
    ICHECK(step.has_value()) << "A loop's step must be constant";
    ICHECK_GT(*step, 0) << "A loop's step must be positive";
    return static_cast<int>(*step);
  }

  // Returns the trip count of the loop if constant, else -1.
  int GetTripCount(const ForObj *op) {
    int extent = GetExtent(op);
    if (extent < 0) {
      return -1;
    }
    if (extent == 0) {
      return 0;
    }
    int step = GetStep(op);
    return 1 + (extent - 1) / step;
  }

  struct UnrollPolicy {
    int auto_unroll_max_step{0};
    bool unroll_explicit{false};
  };

  ScopeStack<UnrollPolicy> unroll_policy_;
  int auto_max_depth_;
  int auto_max_extent_;
  bool unroll_local_access_{false};
  int normal_loop_depth_{0};
  int unroll_depth_{0};
  int step_count_{0};
  std::unordered_set<Var> var_touched_local_;
  sym::Analyzer analyzer_;
};

}  // namespace

Stmt UnrollLoop(Stmt stmt, UnrollLoopConfig cfg) {
  auto unroller = ffi::make_object<LoopUnroller>(
      cfg->auto_max_step, cfg->auto_max_depth, cfg->auto_max_extent,
      static_cast<bool>(cfg->explicit_unroll),
      static_cast<bool>(cfg->unroll_local_access));
  auto result = unroller->Mutate(stmt, InplaceMode::kDisallow);
  if (!result.UnchangedOrSameAs(stmt)) {
    return MakeStmtUniqueLocal(std::move(result).ValueUnchecked());
  }
  return stmt;
}

namespace transform {

using namespace tirx::transform;

Pass UnrollLoop() {
  auto pass_func = [=](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return f;
    }
    auto cfg = ctx->GetConfigOrDefault<UnrollLoopConfig>("tl.UnrollLoop");
    Stmt new_body = tl::UnrollLoop(f->body, cfg);
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(new_body));
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.UnrollLoop");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.UnrollLoop", UnrollLoop);
}

}  // namespace transform

}  // namespace tl
}  // namespace tvm
