/*!
 * \file simplify.cc
 * \brief Statement simplifier based on sym::Analyzer and unused parameter
 *        pruning for TileLang tirx::Function.
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/access_ptr_utils.h"
#include "common/attr.h"
#include "common/stmt_attr_utils.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

class SimplifyConfigObj : public AttrsObj {
public:
  bool transitively_prove_inequalities{false};
  bool propagate_knowns_to_prove_conditional{false};
  bool propagate_knowns_to_simplify_expressions{false};
  bool convert_boolean_to_and_of_ors{false};
  bool apply_constraints_to_boolean_branches{false};
  bool enable_simplify_let_inline{true};

  static void RegisterReflection() {
    namespace refl = ffi::reflection;
    refl::ObjectDef<SimplifyConfigObj>()
        .def_ro("transitively_prove_inequalities",
                &SimplifyConfigObj::transitively_prove_inequalities,
                "If true, simplify conditionals with transitive combinations "
                "of scoped constraints",
                refl::DefaultValue(false))
        .def_ro("propagate_knowns_to_prove_conditional",
                &SimplifyConfigObj::propagate_knowns_to_prove_conditional,
                "If true, known tensor values are propagated and used to "
                "statically prove conditionals",
                refl::DefaultValue(false))
        .def_ro("propagate_knowns_to_simplify_expressions",
                &SimplifyConfigObj::propagate_knowns_to_simplify_expressions,
                "If true, known tensor values are propagated and used to "
                "replace TensorLoad wherever possible",
                refl::DefaultValue(false))
        .def_ro("convert_boolean_to_and_of_ors",
                &SimplifyConfigObj::convert_boolean_to_and_of_ors,
                "If true, simplify conditionals into an AND of ORs",
                refl::DefaultValue(false))
        .def_ro("apply_constraints_to_boolean_branches",
                &SimplifyConfigObj::apply_constraints_to_boolean_branches,
                "If true, simplify each branch of AND/OR under constraints "
                "provided by the other branch",
                refl::DefaultValue(false))
        .def_ro("enable_simplify_let_inline",
                &SimplifyConfigObj::enable_simplify_let_inline,
                "If true, inline bind statements when possible",
                refl::DefaultValue(true));
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.transform.SimplifyConfig",
                                    SimplifyConfigObj, AttrsObj);
};

class SimplifyConfig : public Attrs {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(SimplifyConfig, Attrs,
                                                SimplifyConfigObj);
};

namespace {

struct BindUseInfo {
  std::unordered_set<const VarObj *> used_vars;
  std::unordered_set<const VarObj *> volatile_vars;
  std::unordered_map<const VarObj *, const VarObj *> alias_parent;
};

const VarObj *ExtractDeclTensorSourceVar(const Expr &expr) {
  if (auto root = ExtractPointerRootVar(expr)) {
    return root.value().get();
  }
  return nullptr;
}

void WalkUsedVarsInExpr(const Expr &expr,
                        std::unordered_set<const VarObj *> *used_vars) {
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr,
      [&](const VarObj *var,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind != kTVMFFIDefRegionKindNone) {
          return ffi::WalkResult::Advance();
        }
        used_vars->insert(var);
        return ffi::WalkResult::Skip();
      },
      [&](const CallObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitCallAttrsWith(
            op->attrs, [&](const Expr &e) { WalkUsedVarsInExpr(e, used_vars); },
            [&](const Var &v) { used_vars->insert(v.get()); });
        return ffi::WalkResult::Advance();
      },
      [&](const ForObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitAnnotationsMapWith(
            op->annotations,
            [&](const Expr &e) { WalkUsedVarsInExpr(e, used_vars); },
            [&](const Var &v) { used_vars->insert(v.get()); });
        return ffi::WalkResult::Advance();
      });
}

bool TouchesVolatileVarInExpr(
    const Expr &expr, const std::unordered_set<const VarObj *> &volatile_vars) {
  bool touches = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      expr,
      [&](const VarObj *var,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind == kTVMFFIDefRegionKindNone && volatile_vars.count(var)) {
          touches = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      },
      [&](const CallObj *op) -> ffi::Expected<ffi::WalkResult> {
        if (op->attrs.has_value()) {
          VisitCallAttrsWith(
              op->attrs,
              [&](const Expr &e) {
                if (!touches && TouchesVolatileVarInExpr(e, volatile_vars)) {
                  touches = true;
                }
              },
              [&](const Var &v) {
                if (volatile_vars.count(v.get())) {
                  touches = true;
                }
              });
          if (touches) {
            return ffi::WalkResult::Interrupt();
          }
        }
        return ffi::WalkResult::Advance();
      },
      [&](const ForObj *op) -> ffi::Expected<ffi::WalkResult> {
        if (!op->annotations.empty()) {
          VisitAnnotationsMapWith(
              op->annotations,
              [&](const Expr &e) {
                if (!touches && TouchesVolatileVarInExpr(e, volatile_vars)) {
                  touches = true;
                }
              },
              [&](const Var &v) {
                if (volatile_vars.count(v.get())) {
                  touches = true;
                }
              });
          if (touches) {
            return ffi::WalkResult::Interrupt();
          }
        }
        return ffi::WalkResult::Advance();
      });
  return touches;
}

BindUseInfo CollectBindUseInfo(const tirx::Function &func) {
  BindUseInfo info;
  std::vector<std::pair<const VarObj *, const VarObj *>> decl_alias_edges;
  VisitCallAttrsWith(
      func->attrs,
      [&](const Expr &e) { WalkUsedVarsInExpr(e, &info.used_vars); },
      [&](const Var &v) { info.used_vars.insert(v.get()); });
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      func,
      [&](const VarObj *var,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind != kTVMFFIDefRegionKindNone) {
          // Definition site: do not count as a use, but walk its type (e.g.
          // TensorType shape/layout) so referenced shape vars remain live.
          return ffi::WalkResult::Advance();
        }
        info.used_vars.insert(var);
        return ffi::WalkResult::Skip();
      },
      [&](const BindObj *op) -> ffi::Expected<ffi::WalkResult> {
        if (const auto *call = op->value.as<CallObj>()) {
          if (call->op.same_as(tirx::alloc_tensor_op()) &&
              call->attrs.has_value()) {
            if (const auto *dict = call->attrs.value().as<DictAttrsObj>()) {
              if (dict->dict.count(tirx::attr::kVolatile.name)) {
                info.volatile_vars.insert(op->var.get());
              }
            }
            VisitCallAttrsWith(
                call->attrs,
                [&](const Expr &e) { WalkUsedVarsInExpr(e, &info.used_vars); },
                [&](const Var &v) { info.used_vars.insert(v.get()); });
          } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                     !call->args.empty()) {
            if (const VarObj *src = ExtractDeclTensorSourceVar(call->args[0])) {
              decl_alias_edges.emplace_back(op->var.get(), src);
              info.alias_parent[op->var.get()] = src;
            }
          }
        }
        return ffi::WalkResult::Advance();
      },
      [&](const CallObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitCallAttrsWith(
            op->attrs,
            [&](const Expr &e) { WalkUsedVarsInExpr(e, &info.used_vars); },
            [&](const Var &v) { info.used_vars.insert(v.get()); });
        return ffi::WalkResult::Advance();
      },
      [&](const ForObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitAnnotationsMapWith(
            op->annotations,
            [&](const Expr &e) { WalkUsedVarsInExpr(e, &info.used_vars); },
            [&](const Var &v) { info.used_vars.insert(v.get()); });
        return ffi::WalkResult::Advance();
      },
      [&](const RegionStmtObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitCallAttrsWith(
            op->attrs,
            [&](const Expr &e) { WalkUsedVarsInExpr(e, &info.used_vars); },
            [&](const Var &v) { info.used_vars.insert(v.get()); });
        return ffi::WalkResult::Advance();
      });
  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto &[alias_var, src_var] : decl_alias_edges) {
      if (info.volatile_vars.count(src_var) &&
          info.volatile_vars.insert(alias_var).second) {
        changed = true;
      }
    }
  }
  return info;
}

std::unordered_set<const VarObj *> CollectVarsUsedInBody(const SeqStmt &body) {
  std::unordered_set<const VarObj *> used;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body,
      [&](const VarObj *var,
          TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
        if (kind != kTVMFFIDefRegionKindNone) {
          return ffi::WalkResult::Advance();
        }
        used.insert(var);
        return ffi::WalkResult::Skip();
      },
      [&](const CallObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitCallAttrsWith(
            op->attrs, [&](const Expr &e) { WalkUsedVarsInExpr(e, &used); },
            [&](const Var &v) { used.insert(v.get()); });
        return ffi::WalkResult::Advance();
      },
      [&](const ForObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitAnnotationsMapWith(
            op->annotations,
            [&](const Expr &e) { WalkUsedVarsInExpr(e, &used); },
            [&](const Var &v) { used.insert(v.get()); });
        return ffi::WalkResult::Advance();
      },
      [&](const RegionStmtObj *op) -> ffi::Expected<ffi::WalkResult> {
        VisitCallAttrsWith(
            op->attrs, [&](const Expr &e) { WalkUsedVarsInExpr(e, &used); },
            [&](const Var &v) { used.insert(v.get()); });
        return ffi::WalkResult::Advance();
      });
  return used;
}

class UnusedBindRemover : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit UnusedBindRemover(BindUseInfo uses) : uses_(std::move(uses)) {}

  bool removed() const { return removed_; }

  static tirx::Function Apply(tirx::Function func) {
    bool removed = false;
    // Recompute after removing consumers to handle chains and shared nodes.
    do {
      BindUseInfo uses = CollectBindUseInfo(func);
      auto remover = ffi::make_object<UnusedBindRemover>(std::move(uses));
      auto body_res = remover->Mutate(func->body, ffi::InplaceMode::kDisallow);
      if (!body_res.UnchangedOrSameAs(func->body)) {
        func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
      }
      removed = remover->removed();
    } while (removed);
    return func;
  }

private:
  bool CanDiscard_(const PrimExpr &value) const {
    if (SideEffect(value) > CallEffectKind::kReadState) {
      return false;
    }
    if (uses_.volatile_vars.empty()) {
      return true;
    }
    return !TouchesVolatileVarInExpr(value, uses_.volatile_vars);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    // Only discard unused scalar/primitive bindings; preserve tensor
    // allocations, tensor declarations, and pointer/object bindings.
    auto prim_val = op->value.as<PrimExpr>();
    if (!prim_val.has_value()) {
      return ffi::Unchanged();
    }
    if (!uses_.used_vars.count(op->var.get()) &&
        CanDiscard_(prim_val.value())) {
      removed_ = true;
      return Evaluate(0);
    }
    return ffi::Unchanged();
  }

  BindUseInfo uses_;
  bool removed_{false};
};

// TileLang-local post-simplification: sym::Analyzer can prove singleton bounds
// for floor-div expressions, but does not always rewrite the expression to that
// singleton constant. Keep this scoped to tl.Simplify so internal lowering
// passes are not affected by a global arithmetic rewrite.
class ContextSingletonFloorDivFolder : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ContextSingletonFloorDivFolder(sym::AnalyzerObj *analyzer)
      : analyzer_(analyzer) {}

  PrimExpr Fold(const PrimExpr &expr) {
    return Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
  }

private:
  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::FloorDivObj *op,
                                     ffi::InplaceMode mode) final {
    PrimExpr orig = ffi::GetRef<PrimExpr>(op);
    PrimExpr expr = StmtExprMutator::Mutate_(op, mode).ValueOrUnchanged(orig);
    expr = analyzer_->Simplify(expr);
    if (const auto *div = expr.as<prim::FloorDivObj>()) {
      PrimType dtype = div->ty.as_or_throw<PrimType>();
      if (IsIntType(dtype) || IsUIntType(dtype)) {
        // Example: under thread_extent tx in [0, 256) and else(tx < 128),
        // const_int_bound(tx // 128) is [1, 1], so the div is constant.
        sym::ConstIntBound bound = analyzer_->const_int_bound(expr);
        if (bound.defined() && bound->min_value == bound->max_value &&
            bound->min_value != sym::ConstIntBound::kNegInf &&
            bound->min_value != sym::ConstIntBound::kPosInf) {
          return MakeConst(dtype, bound->min_value);
        }
      }
    }
    return expr.same_as(orig) ? ffi::UnchangedOr<PrimExpr>(ffi::Unchanged())
                              : ffi::UnchangedOr<PrimExpr>(expr);
  }

  sym::AnalyzerObj *analyzer_;
};

template <typename FMutate> class CallAttrExprMutator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit CallAttrExprMutator(FMutate mutate_expr)
      : mutate_expr_(std::move(mutate_expr)) {}

  PrimExpr Apply(const PrimExpr &expr) {
    return Mutate(expr, ffi::InplaceMode::kDisallow).ValueOrUnchanged(expr);
  }

private:
  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    return MutateCallWithAttrs(StmtExprMutator::Mutate_(op, inplace_mode), op,
                               mutate_expr_,
                               [](const Var &) { return std::nullopt; });
  }

  FMutate mutate_expr_;
};

class TransitiveInequalityProver {
public:
  TransitiveInequalityProver(const sym::ConstraintContext &context,
                             sym::AnalyzerObj *ana)
      : ana_(ana) {
    nodes_.push_back(PrimExpr(0)); // node 0 represents zero
    context->ForEach([&](const sym::Constraint &constraint) {
      if (nodes_.size() >= kMaxNodes)
        return;
      if (const auto *pred = constraint.as<sym::PredicateConstraintObj>()) {
        AddPredicate(pred->condition);
      } else if (const auto *range = constraint.as<sym::RangeConstraintObj>()) {
        if (auto pv = range->var.as<PrimVar>()) {
          AddRange(pv.value(), range->range);
        }
      }
    });
  }

  ffi::Optional<bool> TryProve(const PrimExpr &cond) {
    if (edges_.empty() || !cond.ty().IsScalar() || !IsBoolType(cond.ty())) {
      return std::nullopt;
    }
    if (const auto *lt = cond.as<prim::LTObj>()) {
      return CheckOrder(lt->a, lt->b, /*strict=*/true);
    }
    if (const auto *le = cond.as<prim::LEObj>()) {
      return CheckOrder(le->a, le->b, /*strict=*/false);
    }
    if (const auto *gt = cond.as<prim::GTObj>()) {
      return CheckOrder(gt->b, gt->a, /*strict=*/true);
    }
    if (const auto *ge = cond.as<prim::GEObj>()) {
      return CheckOrder(ge->b, ge->a, /*strict=*/false);
    }
    if (const auto *eq = cond.as<prim::EQObj>()) {
      auto le_ab = CheckOrder(eq->a, eq->b, /*strict=*/false);
      auto le_ba = CheckOrder(eq->b, eq->a, /*strict=*/false);
      if (le_ab == true && le_ba == true)
        return true;
      if (le_ab == false || le_ba == false)
        return false;
      return std::nullopt;
    }
    if (const auto *ne = cond.as<prim::NEObj>()) {
      auto le_ab = CheckOrder(ne->a, ne->b, /*strict=*/false);
      auto le_ba = CheckOrder(ne->b, ne->a, /*strict=*/false);
      if (le_ab == false || le_ba == false)
        return true;
      if (le_ab == true && le_ba == true)
        return false;
      return std::nullopt;
    }
    return std::nullopt;
  }

private:
  static constexpr size_t kMaxNodes = 64;
  struct Edge {
    int from;
    int to;
    int64_t weight;
  };

  static bool IsIntScalar(const PrimExpr &e) {
    return e.ty().IsScalar() && (IsIntType(e.ty()) || IsUIntType(e.ty()));
  }

  static ffi::Optional<PrimExpr> MatchNegatedTerm(const PrimExpr &expr) {
    if (const auto *mul = expr.as<prim::MulObj>()) {
      if (IsConstInt(mul->b, -1))
        return mul->a;
      if (IsConstInt(mul->a, -1))
        return mul->b;
    }
    return std::nullopt;
  }

  int GetOrInsertNode(const PrimExpr &expr) {
    for (size_t i = 1; i < nodes_.size(); ++i) {
      if (prim::ExprDeepEqual()(nodes_[i], expr)) {
        return static_cast<int>(i);
      }
    }
    if (nodes_.size() >= kMaxNodes) {
      return -1;
    }
    nodes_.push_back(expr);
    return static_cast<int>(nodes_.size() - 1);
  }

  // Decompose diff into node[u] - node[v] + c.
  std::optional<std::tuple<int, int, int64_t>>
  SplitDifference(const PrimExpr &diff) {
    PrimExpr s = ana_->Simplify(diff);
    if (auto c = AsConstInt(s)) {
      return std::make_tuple(0, 0, *c);
    }
    int64_t c = 0;
    if (const auto *add = s.as<prim::AddObj>()) {
      if (auto imm = AsConstInt(add->b)) {
        c = *imm;
        s = add->a;
      } else if (auto imm = AsConstInt(add->a)) {
        c = *imm;
        s = add->b;
      }
    } else if (const auto *sub = s.as<prim::SubObj>()) {
      if (auto imm = AsConstInt(sub->b)) {
        c = -(*imm);
        s = sub->a;
      } else if (auto imm = AsConstInt(sub->a)) {
        int v = GetOrInsertNode(sub->b);
        return v >= 0
                   ? std::optional<std::tuple<int, int, int64_t>>{{0, v, *imm}}
                   : std::nullopt;
      }
    }

    if (const auto *sub = s.as<prim::SubObj>()) {
      int u = GetOrInsertNode(sub->a);
      int v = GetOrInsertNode(sub->b);
      if (u < 0 || v < 0)
        return std::nullopt;
      return std::make_tuple(u, v, c);
    }
    if (const auto *add = s.as<prim::AddObj>()) {
      if (auto neg = MatchNegatedTerm(add->b)) {
        int u = GetOrInsertNode(add->a);
        int v = GetOrInsertNode(*neg);
        if (u < 0 || v < 0)
          return std::nullopt;
        return std::make_tuple(u, v, c);
      }
      if (auto neg = MatchNegatedTerm(add->a)) {
        int u = GetOrInsertNode(add->b);
        int v = GetOrInsertNode(*neg);
        if (u < 0 || v < 0)
          return std::nullopt;
        return std::make_tuple(u, v, c);
      }
      return std::nullopt;
    }
    if (auto neg = MatchNegatedTerm(s)) {
      int v = GetOrInsertNode(*neg);
      if (v < 0)
        return std::nullopt;
      return std::make_tuple(0, v, c);
    }
    int u = GetOrInsertNode(s);
    if (u < 0)
      return std::nullopt;
    return std::make_tuple(u, 0, c);
  }

  void AddLeq(PrimExpr a, PrimExpr b, bool strict) {
    if (!IsIntScalar(a) || !IsIntScalar(b))
      return;
    if (a.ty() != b.ty())
      return;
    if (SideEffect(a) > CallEffectKind::kPure ||
        SideEffect(b) > CallEffectKind::kPure) {
      return;
    }
    auto split = SplitDifference(a - b);
    if (!split.has_value())
      return;
    auto [u, v, c] = *split;
    // u - v + c <= (strict ? -1 : 0)  ==>  u - v <= (strict ? -1 : 0) - c
    edges_.push_back(Edge{v, u, (strict ? -1 : 0) - c});
  }

  void AddPredicate(const PrimExpr &pred) {
    if (const auto *and_op = pred.as<prim::AndObj>()) {
      AddPredicate(and_op->a);
      AddPredicate(and_op->b);
    } else if (const auto *lt = pred.as<prim::LTObj>()) {
      AddLeq(lt->a, lt->b, /*strict=*/true);
    } else if (const auto *le = pred.as<prim::LEObj>()) {
      AddLeq(le->a, le->b, /*strict=*/false);
    } else if (const auto *gt = pred.as<prim::GTObj>()) {
      AddLeq(gt->b, gt->a, /*strict=*/true);
    } else if (const auto *ge = pred.as<prim::GEObj>()) {
      AddLeq(ge->b, ge->a, /*strict=*/false);
    } else if (const auto *eq = pred.as<prim::EQObj>()) {
      AddLeq(eq->a, eq->b, /*strict=*/false);
      AddLeq(eq->b, eq->a, /*strict=*/false);
    } else if (const auto *not_op = pred.as<prim::NotObj>()) {
      if (const auto *lt = not_op->a.as<prim::LTObj>()) {
        AddLeq(lt->b, lt->a, /*strict=*/false);
      } else if (const auto *le = not_op->a.as<prim::LEObj>()) {
        AddLeq(le->b, le->a, /*strict=*/true);
      } else if (const auto *gt = not_op->a.as<prim::GTObj>()) {
        AddLeq(gt->a, gt->b, /*strict=*/false);
      } else if (const auto *ge = not_op->a.as<prim::GEObj>()) {
        AddLeq(ge->a, ge->b, /*strict=*/true);
      }
    }
  }

  void AddRange(const PrimVar &var, const Range &range) {
    if (!IsIntScalar(var))
      return;
    if (SideEffect(range->begin) > CallEffectKind::kPure ||
        SideEffect(range->extent) > CallEffectKind::kPure) {
      return;
    }
    PrimExpr begin = range->begin.ty() == var.ty()
                         ? range->begin
                         : prim::cast(range->begin, var.ty());
    PrimExpr raw_end = range->begin + range->extent;
    PrimExpr end =
        raw_end.ty() == var.ty() ? raw_end : prim::cast(raw_end, var.ty());
    AddLeq(begin, var, /*strict=*/false);
    AddLeq(var, end, /*strict=*/true);
  }

  bool CanProveDiffLeq(int u, int v, int64_t bound) const {
    const size_t n = nodes_.size();
    constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist(n, kInf);
    dist[v] = 0;
    for (size_t iter = 0; iter + 1 < n; ++iter) {
      bool changed = false;
      for (const Edge &e : edges_) {
        if (dist[e.from] < kInf && dist[e.from] + e.weight < dist[e.to]) {
          dist[e.to] = dist[e.from] + e.weight;
          changed = true;
        }
      }
      if (!changed)
        break;
    }
    for (const Edge &e : edges_) {
      if (dist[e.from] < kInf && dist[e.from] + e.weight < dist[e.to]) {
        // Negative cycle in constraint graph: refuse to conclude.
        return false;
      }
    }
    return dist[u] < kInf && dist[u] <= bound;
  }

  ffi::Optional<bool> CheckOrder(PrimExpr a, PrimExpr b, bool strict) {
    if (!IsIntScalar(a) || !IsIntScalar(b) || a.ty() != b.ty()) {
      return std::nullopt;
    }
    auto split = SplitDifference(a - b);
    if (!split.has_value())
      return std::nullopt;
    auto [u, v, c] = *split;
    int64_t true_bound = (strict ? -1 : 0) - c;
    if (CanProveDiffLeq(u, v, true_bound)) {
      return true;
    }
    // Negation of (u - v + c <= strict ? -1 : 0) is (v - u <= (strict ? 0 : -1)
    // + c).
    int64_t false_bound = (strict ? 0 : -1) + c;
    if (CanProveDiffLeq(v, u, false_bound)) {
      return false;
    }
    return std::nullopt;
  }

  sym::AnalyzerObj *ana_;
  std::vector<PrimExpr> nodes_;
  std::vector<Edge> edges_;
};

class StmtSimplifier : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  StmtSimplifier(const sym::ConstraintContext &context, SimplifyConfig config)
      : Parent(context), config_(std::move(config)) {}

  static tirx::Function
  Apply(tirx::Function func, const sym::Analyzer &analyzer,
        const ffi::Optional<SimplifyConfig> &config_opt = std::nullopt,
        bool simplify_arguments = false) {
    auto config = config_opt.value_or(
        tvm::transform::PassConfigWithDefaults<SimplifyConfig>());
    auto simplifier = ffi::make_object<StmtSimplifier>(
        analyzer->GetConstraintContext(), std::move(config));
    return simplifier->Run(std::move(func), simplify_arguments);
  }

private:
  tirx::Function Run(tirx::Function func, bool simplify_arguments) {
    BindUseInfo init_info = CollectBindUseInfo(func);
    volatile_vars_ = std::move(init_info.volatile_vars);
    alias_parent_ = std::move(init_info.alias_parent);

    AddParamConstraints(func);
    auto *n = func.CopyOnWrite();

    // Shared string literals do not enter the primitive analyzer. Inline their
    // SSA bindings so literal arguments remain constants during lowering.
    ffi::Map<Var, StringImm> string_bindings;
    n->body = ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(
                  std::move(n->body),
                  [&](const Bind &bind) -> ffi::UnchangedOr<ffi::Any> {
                    if (!bind.defined())
                      return ffi::Unchanged();
                    if (auto value = bind->value.as<StringImm>()) {
                      string_bindings.Set(bind->var, *value);
                      return ffi::Any(Evaluate(0));
                    }
                    return ffi::Unchanged();
                  },
                  [&](const Var &var) -> ffi::UnchangedOr<ffi::Any> {
                    if (auto value = string_bindings.Get(var))
                      return ffi::Any(*value);
                    return ffi::Unchanged();
                  })
                  .as_or_throw<SeqStmt>();

    auto body_res = Mutate(n->body, ffi::InplaceMode::kAllow);
    if (!body_res.UnchangedOrSameAs(n->body)) {
      n->body = std::move(body_res).ValueUnchecked();
    }

    func = UnusedBindRemover::Apply(std::move(func));

    // Optionally prune unused TensorVar parameters while preserving scalar and
    // non-tensor parameters.
    if (simplify_arguments) {
      std::unordered_set<const VarObj *> used_in_body =
          CollectVarsUsedInBody(func->body);
      bool param_updated = false;
      ffi::Array<Var> new_params;
      std::unordered_set<const VarObj *> dropped_params;

      for (const Var &var : func->params) {
        if (var->ty.as<TensorTypeObj>() != nullptr) {
          if (used_in_body.count(var.get())) {
            new_params.push_back(var);
          } else {
            dropped_params.insert(var.get());
            param_updated = true;
          }
        } else {
          // Non-tensor parameters (scalars, opaque pointers) are always
          // retained.
          new_params.push_back(var);
        }
      }

      if (param_updated) {
        DictAttrs new_attrs = func->attrs;
        if (auto tags_opt =
                new_attrs.GetAttr<ffi::Map<Var, ffi::String>>(kDtypeTagsAttr)) {
          ffi::Map<Var, ffi::String> filtered_tags;
          for (const auto &[v, tag] : tags_opt.value()) {
            if (!dropped_params.count(v.get())) {
              filtered_tags.Set(v, tag);
            }
          }
          auto *dict_node = new_attrs.CopyOnWrite();
          if (filtered_tags.empty()) {
            dict_node->dict.erase(kDtypeTagsAttr);
          } else {
            dict_node->dict.Set(kDtypeTagsAttr, std::move(filtered_tags));
          }
        }
        return tirx::Function(std::move(new_params), func->body, func->ret_type,
                              std::move(new_attrs), func->loc);
      }
    }

    return func;
  }

  static bool IsCacheableKnownValue(const PrimExpr &val) {
    if (SideEffect(val) > CallEffectKind::kPure) {
      return false;
    }
    bool has_tensor_load = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        val, [&](const TensorLoadObj *) -> ffi::Expected<ffi::WalkResult> {
          has_tensor_load = true;
          return ffi::WalkResult::Interrupt();
        });
    return !has_tensor_load;
  }

  static bool AllConstIntIndices(const ffi::Array<PrimExpr> &indices) {
    for (const PrimExpr &idx : indices) {
      if (!AsConstInt(idx).has_value()) {
        return false;
      }
    }
    return true;
  }

  const VarObj *ResolveAliasRoot(const VarObj *v) const {
    const VarObj *cur = v;
    std::unordered_set<const VarObj *> seen;
    while (cur != nullptr && seen.insert(cur).second) {
      auto it = alias_parent_.find(cur);
      if (it == alias_parent_.end()) {
        break;
      }
      cur = it->second;
    }
    return cur;
  }

  ffi::Optional<PrimExpr>
  LookupKnownValue(const VarObj *tv,
                   const ffi::Array<PrimExpr> &indices) const {
    auto it = known_values_.find(tv);
    if (it == known_values_.end()) {
      return std::nullopt;
    }
    for (const auto &[known_idx, known_val] : it->second) {
      if (ArrayDeepEqual(known_idx, indices)) {
        return known_val;
      }
    }
    return std::nullopt;
  }

  void InvalidateKnownValuesForRoot(const VarObj *root) {
    for (auto it = known_values_.begin(); it != known_values_.end();) {
      if (ResolveAliasRoot(it->first) == root) {
        it = known_values_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void RecordKnownStore(const VarObj *dest, const ffi::Array<PrimExpr> &indices,
                        const PrimExpr &value) {
    if (!config_->propagate_knowns_to_prove_conditional &&
        !config_->propagate_knowns_to_simplify_expressions) {
      return;
    }
    const VarObj *root = ResolveAliasRoot(dest);
    if (volatile_vars_.count(dest) || volatile_vars_.count(root)) {
      InvalidateKnownValuesForRoot(root);
      return;
    }
    if (!AllConstIntIndices(indices)) {
      InvalidateKnownValuesForRoot(root);
      return;
    }
    // Invalidate other aliases sharing the same root, and update exact index on
    // dest.
    for (auto it = known_values_.begin(); it != known_values_.end();) {
      if (it->first != dest && ResolveAliasRoot(it->first) == root) {
        it = known_values_.erase(it);
      } else {
        ++it;
      }
    }
    auto &entries = known_values_[dest];
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [&](const auto &entry) {
                                   return ArrayDeepEqual(entry.first, indices);
                                 }),
                  entries.end());
    if (IsCacheableKnownValue(value)) {
      entries.emplace_back(indices, value);
    }
  }

  using KnownValueMap = std::unordered_map<
      const VarObj *, std::vector<std::pair<ffi::Array<PrimExpr>, PrimExpr>>>;

  static KnownValueMap IntersectKnownValues(const KnownValueMap &lhs,
                                            const KnownValueMap &rhs) {
    KnownValueMap out;
    for (const auto &[var, lhs_entries] : lhs) {
      auto rit = rhs.find(var);
      if (rit == rhs.end())
        continue;
      std::vector<std::pair<ffi::Array<PrimExpr>, PrimExpr>> common;
      for (const auto &[lidx, lval] : lhs_entries) {
        for (const auto &[ridx, rval] : rit->second) {
          if (ArrayDeepEqual(lidx, ridx) && prim::ExprDeepEqual()(lval, rval)) {
            common.emplace_back(lidx, lval);
            break;
          }
        }
      }
      if (!common.empty()) {
        out.emplace(var, std::move(common));
      }
    }
    return out;
  }

  PrimExpr SubstituteKnownTensorLoads(const PrimExpr &expr) const {
    if (known_values_.empty()) {
      return expr;
    }
    return ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(
               expr,
               [this](const TensorLoad &load) -> ffi::UnchangedOr<ffi::Any> {
                 if (const auto *tv = load->source.as<VarObj>()) {
                   if (auto repl = LookupKnownValue(tv, load->indices)) {
                     return ffi::Any(*repl);
                   }
                 }
                 return ffi::Unchanged();
               })
        .as_or_throw<PrimExpr>();
  }

  static PrimExpr NegateCondition(const PrimExpr &condition) {
    if (condition.ty().MatchesCode(DLDataTypeCode::kDLBool)) {
      return prim::Not(condition);
    }
    return condition == MakeZero(condition.ty());
  }

  PrimExpr DistributeOrOverAnd(const PrimExpr &lhs, const PrimExpr &rhs,
                               const Location &loc) {
    if (const auto *and_lhs = lhs.as<prim::AndObj>()) {
      return prim::And(DistributeOrOverAnd(and_lhs->a, rhs, loc),
                       DistributeOrOverAnd(and_lhs->b, rhs, loc), loc);
    }
    if (const auto *and_rhs = rhs.as<prim::AndObj>()) {
      return prim::And(DistributeOrOverAnd(lhs, and_rhs->a, loc),
                       DistributeOrOverAnd(lhs, and_rhs->b, loc), loc);
    }
    return prim::Or(lhs, rhs, loc);
  }

  bool CanInlineBind(const BindObj *op) const {
    if (!config_->enable_simplify_let_inline) {
      return false;
    }
    auto prim_val = op->value.as<PrimExpr>();
    if (!prim_val.has_value()) {
      return false;
    }
    const PrimExpr &val = prim_val.value();
    if (val.as<IntImmObj>() != nullptr || val.as<FloatImmObj>() != nullptr) {
      return true;
    }
    if (val.as<VarObj>() != nullptr) {
      return true;
    }
    if (!IsIntType(val.ty())) {
      return false;
    }
    return SideEffect(val) <= CallEffectKind::kPure;
  }

  PrimExpr SimplifyPrimExpr(const PrimExpr &expr) {
    PrimExpr cur = expr;
    if (config_->propagate_knowns_to_simplify_expressions &&
        !known_values_.empty()) {
      cur = SubstituteKnownTensorLoads(cur);
    }
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    PrimExpr simplified = ana->Simplify(cur);
    if (config_->transitively_prove_inequalities &&
        !simplified.as<IntImmObj>()) {
      TransitiveInequalityProver prover(constraints, ana);
      if (auto proved = prover.TryProve(simplified)) {
        return IntImm::Bool(*proved);
      }
    }
    auto folder = ffi::make_object<ContextSingletonFloorDivFolder>(ana);
    PrimExpr folded = folder->Fold(simplified);
    if (!folded.same_as(simplified)) {
      // Clean up arithmetic exposed by singleton folding, e.g.
      // 1 * 64 + i - 64 -> i.
      simplified = ana->Simplify(folded);
    }
    auto mutate_attr = [this](const Expr &e) -> Expr {
      return this->Mutate(e, ffi::InplaceMode::kDisallow).ValueOrUnchanged(e);
    };
    auto attr_mutator =
        ffi::make_object<CallAttrExprMutator<decltype(mutate_attr)>>(
            mutate_attr);
    return attr_mutator->Apply(simplified);
  }

  ffi::UnchangedOr<ffi::Any> Mutate(ffi::AnyView input,
                                    ffi::InplaceMode inplace_mode) final {
    if (input.as<TensorType>()) {
      return ffi::Unchanged();
    }
    if (def_region_kind() != kTVMFFIDefRegionKindNone && input.as<Var>()) {
      return Parent::Mutate(input, inplace_mode);
    }
    // Preserve structural hooks for assume_always (records scope-wide premise)
    // and dispatch if_then_else through Mutate_(const CallObj*) for branch
    // pruning and branch-scoped constraints.
    if (auto call = input.as<Call>()) {
      if (call.value()->op.same_as(tirx::assume_always_op()) ||
          call.value()->op.same_as(prim::if_then_else_op()) ||
          call.value()->attrs.has_value()) {
        return Parent::Mutate(input, inplace_mode);
      }
    }
    if ((config_->apply_constraints_to_boolean_branches ||
         config_->convert_boolean_to_and_of_ors) &&
        (input.as<prim::AndObj>() || input.as<prim::OrObj>())) {
      return Parent::Mutate(input, inplace_mode);
    }
    if (auto expr = input.as<PrimExpr>()) {
      PrimExpr simplified = SimplifyPrimExpr(*expr);
      if (simplified.same_as(*expr))
        return ffi::Unchanged();
      return simplified;
    }
    return Parent::Mutate(input, inplace_mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::AndObj *op,
                                     ffi::InplaceMode inplace_mode) final {
    PrimExpr lhs = Mutate(op->a, inplace_mode).ValueOrUnchanged(op->a);
    PrimExpr rhs = op->b;
    if (config_->apply_constraints_to_boolean_branches) {
      rhs = WithConstraintScope([&]() -> ffi::Expected<PrimExpr> {
              if (lhs.ty().IsScalar() &&
                  SideEffect(lhs) <= CallEffectKind::kPure) {
                AppendConstraint(sym::PredicateConstraint(lhs));
              }
              return Mutate(op->b, inplace_mode).ValueOrUnchanged(op->b);
            }).value();
      lhs = WithConstraintScope([&]() -> ffi::Expected<PrimExpr> {
              if (rhs.ty().IsScalar() &&
                  SideEffect(rhs) <= CallEffectKind::kPure) {
                AppendConstraint(sym::PredicateConstraint(rhs));
              }
              return Mutate(lhs, inplace_mode).ValueOrUnchanged(lhs);
            }).value();
    } else {
      rhs = Mutate(op->b, inplace_mode).ValueOrUnchanged(op->b);
    }
    PrimExpr res = SimplifyPrimExpr(lhs && rhs);
    if (res.same_as(ffi::GetRef<PrimExpr>(op))) {
      return ffi::Unchanged();
    }
    return res;
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const prim::OrObj *op,
                                     ffi::InplaceMode inplace_mode) final {
    PrimExpr lhs = Mutate(op->a, inplace_mode).ValueOrUnchanged(op->a);
    PrimExpr rhs = op->b;
    if (config_->apply_constraints_to_boolean_branches) {
      rhs =
          WithConstraintScope([&]() -> ffi::Expected<PrimExpr> {
            if (lhs.ty().IsScalar() &&
                SideEffect(lhs) <= CallEffectKind::kPure) {
              AppendConstraint(sym::PredicateConstraint(NegateCondition(lhs)));
            }
            return Mutate(op->b, inplace_mode).ValueOrUnchanged(op->b);
          }).value();
      lhs =
          WithConstraintScope([&]() -> ffi::Expected<PrimExpr> {
            if (rhs.ty().IsScalar() &&
                SideEffect(rhs) <= CallEffectKind::kPure) {
              AppendConstraint(sym::PredicateConstraint(NegateCondition(rhs)));
            }
            return Mutate(lhs, inplace_mode).ValueOrUnchanged(lhs);
          }).value();
    } else {
      rhs = Mutate(op->b, inplace_mode).ValueOrUnchanged(op->b);
    }
    PrimExpr res = SimplifyPrimExpr(lhs || rhs);
    if (config_->convert_boolean_to_and_of_ors) {
      if (const auto *or_node = res.as<prim::OrObj>()) {
        res = DistributeOrOverAnd(or_node->a, or_node->b, or_node->loc);
      }
    }
    if (res.same_as(ffi::GetRef<PrimExpr>(op))) {
      return ffi::Unchanged();
    }
    return res;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    (void)inplace_mode;
    auto is_noop = [](const Stmt &s) {
      if (const auto *eval = s.as<EvaluateObj>()) {
        if (const auto *imm = eval->value.as<IntImmObj>()) {
          return imm->value == 0;
        }
      }
      return false;
    };
    std::function<void(const Stmt &)> record_stmt = [&](const Stmt &stmt) {
      if (const auto *bind = stmt.as<BindObj>()) {
        if (CanInlineBind(bind)) {
          if (auto rhs = bind->value.as<PrimExpr>()) {
            AppendConstraint(sym::BindingConstraint(bind->var, rhs.value()));
          }
        }
      } else if (const auto *assertion = stmt.as<AssertStmtObj>()) {
        if (SideEffect(assertion->condition) <= CallEffectKind::kPure) {
          AppendConstraint(sym::PredicateConstraint(assertion->condition));
        }
      } else if (const auto *seq = stmt.as<SeqStmtObj>()) {
        for (const Stmt &child : seq->seq) {
          record_stmt(child);
        }
      }
    };
    return WithConstraintScope([&]() -> ffi::Expected<ffi::UnchangedOr<Stmt>> {
             ffi::Array<Stmt> results;
             results.reserve(op->seq.size());
             bool changed = false;
             for (const Stmt &elem : op->seq) {
               ffi::Optional<Var> old_var;
               if (const auto *bind = elem.as<BindObj>()) {
                 old_var = bind->var;
               }
               auto mapped = Mutate(elem, ffi::InplaceMode::kDisallow);
               Stmt result = mapped.IsUnchanged()
                                 ? elem
                                 : std::move(mapped).ValueUnchecked();
               if (!result.same_as(elem)) {
                 changed = true;
               }
               if (const auto *bind = result.as<BindObj>();
                   bind != nullptr && old_var.has_value() &&
                   !old_var.value().same_as(bind->var)) {
                 VarRemapSetImpl(old_var.value(), bind->var).value();
               }
               record_stmt(result);
               if (is_noop(result)) {
                 changed = true;
                 continue;
               }
               if (const auto *nested = result.as<SeqStmtObj>()) {
                 changed = true;
                 for (const Stmt &child : nested->seq) {
                   if (!is_noop(child)) {
                     results.push_back(child);
                   }
                 }
               } else {
                 results.push_back(std::move(result));
               }
             }
             if (!changed) {
               return ffi::UnchangedOr<Stmt>(ffi::Unchanged());
             }
             return ffi::UnchangedOr<Stmt>(
                 Stmt(SeqStmt(std::move(results), op->loc)));
           })
        .value();
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    PrimExpr zero = MakeZero(op->step.ty());
    if ((ana->CanProve(op->step > zero) &&
         ana->CanProve(op->end <= op->begin)) ||
        (ana->CanProve(op->step < zero) &&
         ana->CanProve(op->end >= op->begin))) {
      // Remove loops with provably empty iteration range.
      return Evaluate(0);
    }
    known_values_.clear();
    auto res = MutateForWithAnnotations(
        Parent::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) -> Expr {
          // Preserve bare Var references inside loop metadata annotations so
          // constant Bind inlining keeps annotation-referenced bindings live.
          if (e.as<VarObj>() != nullptr) {
            return e;
          }
          return this->Mutate(e, ffi::InplaceMode::kDisallow)
              .ValueOrUnchanged(e);
        },
        [](const Var &) { return std::nullopt; });
    known_values_.clear();
    return res;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    known_values_.clear();
    auto res = Parent::Mutate_(op, inplace_mode);
    known_values_.clear();
    return res;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    bool is_isolated = op->op.same_as(tirx::launch_thread_op()) ||
                       op->op.same_as(tl::region_op::grid_launch());
    if (is_isolated) {
      known_values_.clear();
    }
    auto res = Parent::Mutate_(op, inplace_mode);
    if (is_isolated) {
      known_values_.clear();
    }
    return res;
  }

  bool ShouldDropMultiDimTensorAlias(const Expr &value) {
    // TileLang emits aliases like `X_shared = buffer[0:128, 0:32]` to annotate
    // fragment types. Drop aliases spanning more than one non-unit dimension so
    // downstream layout/flattening passes do not substitute vector lanes that
    // cannot be lowered.
    ffi::Array<Range> ranges;
    if (const auto *region = value.as<TensorRegionObj>()) {
      ranges = region->region;
    } else if (const auto *load = value.as<TensorLoadObj>()) {
      for (const PrimExpr &index : load->indices) {
        if (const auto *ramp = index.as<prim::RampObj>()) {
          ranges.push_back(Range::FromMinExtent(ramp->base, ramp->lanes));
        } else {
          ranges.push_back(Range::FromMinExtent(index, IntImm::Int32(1)));
        }
      }
    } else {
      return false;
    }

    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    int non_unit_dims = 0;
    for (const Range &range : ranges) {
      PrimExpr extent = ana->Simplify(range->extent);
      if (IsConstInt(extent, 1) ||
          ana->CanProveEqual(extent, MakeOne(extent.ty()))) {
        continue;
      }
      ++non_unit_dims;
      if (non_unit_dims > 1) {
        return true;
      }
    }
    return false;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      // Preserve tensor type metadata; only declaration data is simplified.
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return ffi::Unchanged();
      }
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        auto data = this->Mutate(call->args[0], ffi::InplaceMode::kDisallow);
        if (data.UnchangedOrSameAs(call->args[0]))
          return ffi::Unchanged();
        auto value = ffi::make_object<CallObj>(*call);
        value->args.Set(0, std::move(data).ValueUnchecked());
        if (inplace_mode == ffi::InplaceMode::kAllow) {
          const_cast<BindObj *>(op)->value = Expr(std::move(value));
          return ffi::Unchanged();
        }
        auto copy = ffi::make_object<BindObj>(*op);
        copy->value = Expr(std::move(value));
        return Stmt(std::move(copy));
      }
    }

    if (ShouldDropMultiDimTensorAlias(op->value)) {
      return Evaluate(0);
    }

    auto prim_value = op->value.as<PrimExpr>();
    if (!prim_value.has_value()) {
      return Parent::Mutate_(op, inplace_mode);
    }

    PrimExpr value = this->Mutate(prim_value.value(), inplace_mode)
                         .ValueOrUnchanged(prim_value.value());
    if (ShouldDropMultiDimTensorAlias(value)) {
      return Evaluate(0);
    }

    // Keep the statement: the shared sequence collector records its transformed
    // binding for following siblings after this callback returns, and
    // UnusedBindRemover eliminates dead scalar bindings afterward.
    if (SideEffect(value) <= CallEffectKind::kPure) {
      non_inlined_bindings_.Set(op->var, value);
    } else if (SideEffect(value) > CallEffectKind::kReadState) {
      known_values_.clear();
    }

    if (value.same_as(op->value)) {
      return ffi::Unchanged();
    }
    if (inplace_mode == ffi::InplaceMode::kAllow) {
      const_cast<BindObj *>(op)->value = std::move(value);
      return ffi::Unchanged();
    }
    auto n = ffi::make_object<BindObj>(*op);
    n->value = std::move(value);
    return Stmt(std::move(n));
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (ffi::Optional<bool> cond = ProveCondition(op->condition)) {
      if (cond.value()) {
        return this->Mutate(op->then_case, inplace_mode)
            .ValueOrUnchanged(op->then_case);
      } else if (op->else_case.has_value()) {
        return this->Mutate(op->else_case.value(), inplace_mode)
            .ValueOrUnchanged(op->else_case.value());
      } else {
        return Evaluate(0);
      }
    }
    if (known_values_.empty()) {
      return Parent::Mutate_(op, inplace_mode);
    }
    PrimExpr condition = Mutate(op->condition, ffi::InplaceMode::kDisallow)
                             .ValueOrUnchanged(op->condition);
    KnownValueMap saved = known_values_;
    SeqStmt new_then =
        WithConstraintScope([&]() -> ffi::Expected<SeqStmt> {
          if (SideEffect(condition) <= CallEffectKind::kPure) {
            AppendConstraint(sym::PredicateConstraint(condition));
          }
          return Mutate(op->then_case, ffi::InplaceMode::kDisallow)
              .ValueOrUnchanged(op->then_case);
        }).value();
    KnownValueMap after_then = std::move(known_values_);
    ffi::Optional<SeqStmt> new_else;
    if (op->else_case.has_value()) {
      known_values_ = std::move(saved);
      new_else =
          WithConstraintScope([&]() -> ffi::Expected<SeqStmt> {
            if (SideEffect(condition) <= CallEffectKind::kPure) {
              AppendConstraint(
                  sym::PredicateConstraint(NegateCondition(condition)));
            }
            return Mutate(op->else_case.value(), ffi::InplaceMode::kDisallow)
                .ValueOrUnchanged(op->else_case.value());
          }).value();
      known_values_ = IntersectKnownValues(after_then, known_values_);
    } else {
      known_values_ = IntersectKnownValues(after_then, saved);
    }
    if (condition.same_as(op->condition) && new_then.same_as(op->then_case) &&
        ((!new_else.has_value() && !op->else_case.has_value()) ||
         (new_else.has_value() && op->else_case.has_value() &&
          new_else.value().same_as(op->else_case.value())))) {
      return ffi::Unchanged();
    }
    return Stmt(If(std::move(condition), std::move(new_then),
                   std::move(new_else), op->loc));
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3U) {
      if (auto cond_expr = op->args[0].as<PrimExpr>()) {
        if (ffi::Optional<bool> cond = ProveCondition(cond_expr.value())) {
          const Expr &branch = op->args[cond.value() ? 1 : 2];
          return this->Mutate(branch, inplace_mode).ValueOrUnchanged(branch);
        }
      }
    }
    auto res = MutateCallWithAttrs(
        Parent::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) {
          return this->Mutate(e, ffi::InplaceMode::kDisallow)
              .ValueOrUnchanged(e);
        },
        [](const Var &) { return std::nullopt; });
    if (SideEffect(ffi::GetRef<Call>(op)) > CallEffectKind::kReadState) {
      known_values_.clear();
    }
    return res;
  }

  // Eliminate self-stores `A[idx] = A[idx]` and track constant/pure stores.
  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    TensorStore store = Parent::Mutate_(op, inplace_mode)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    if (const auto *load = store->value.as<TensorLoadObj>()) {
      if (load->source.same_as(store->dest) &&
          ArrayDeepEqual(load->indices, store->indices)) {
        return Evaluate(0);
      }
    }
    if (const auto *dest_var = store->dest.as<VarObj>()) {
      RecordKnownStore(dest_var, store->indices, store->value);
    } else {
      known_values_.clear();
    }
    return store;
  }

  static bool ArrayDeepEqual(const ffi::Array<PrimExpr> &lhs,
                             const ffi::Array<PrimExpr> &rhs) {
    if (lhs.size() != rhs.size()) {
      return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (!prim::ExprDeepEqual()(lhs[i], rhs[i])) {
        return false;
      }
    }
    return true;
  }

  // Internal utility for checking conditionals with binding substitution and
  // symbolic-bound proving.
  ffi::Optional<bool> ProveCondition(PrimExpr condition) {
    if ((config_->propagate_knowns_to_prove_conditional ||
         config_->propagate_knowns_to_simplify_expressions) &&
        !known_values_.empty()) {
      condition = SubstituteKnownTensorLoads(condition);
    }
    if (!non_inlined_bindings_.empty()) {
      auto f_substitute =
          [this](const Var &var) -> ffi::Expected<ffi::UnchangedOr<ffi::Any>> {
        if (auto repl = non_inlined_bindings_.Get(var))
          return ffi::Any(*std::move(repl));
        return ffi::Unchanged();
      };
      condition = ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(condition,
                                                                 f_substitute)
                      .as_or_throw<PrimExpr>();
      if ((config_->propagate_knowns_to_prove_conditional ||
           config_->propagate_knowns_to_simplify_expressions) &&
          !known_values_.empty()) {
        condition = SubstituteKnownTensorLoads(condition);
      }
    }
    if (SideEffect(condition) > CallEffectKind::kPure) {
      return std::nullopt;
    }
    sym::AnalyzerObj *ana = GetSyncedAnalyzer();
    condition = ana->Simplify(condition);
    if (auto as_int = AsConstInt(condition)) {
      return *as_int != 0;
    }
    if (ana->CanProve(condition) ||
        ana->CanProve(condition, sym::ProofStrength::kSymbolicBound)) {
      return true;
    }
    PrimExpr negated = prim::Not(condition);
    if (ana->CanProve(negated) ||
        ana->CanProve(negated, sym::ProofStrength::kSymbolicBound)) {
      return false;
    }
    if (config_->transitively_prove_inequalities) {
      TransitiveInequalityProver prover(constraints, ana);
      if (auto proved = prover.TryProve(condition)) {
        return proved;
      }
    }
    return std::nullopt;
  }

  SimplifyConfig config_;
  ffi::Map<Var, PrimExpr> non_inlined_bindings_;
  std::unordered_set<const VarObj *> volatile_vars_;
  std::unordered_map<const VarObj *, const VarObj *> alias_parent_;
  KnownValueMap known_values_;
};

} // namespace

namespace transform {

tvm::transform::Pass Simplify(bool simplify_arguments = true) {
  auto pass_func = [simplify_arguments](tirx::Function f, IRModule m,
                                        tvm::transform::PassContext ctx) {
    (void)m;
    sym::Analyzer analyzer;
    auto cfg = ctx->GetConfig<SimplifyConfig>("tl.Simplify");
    return StmtSimplifier::Apply(std::move(f), analyzer, cfg,
                                 simplify_arguments);
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0, "tl.Simplify");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  SimplifyConfigObj::RegisterReflection();
  tvm::transform::PassContext::RegisterConfigOption<SimplifyConfig>(
      "tl.Simplify");
  refl::GlobalDef().def("tl.transform.Simplify", Simplify);
}

} // namespace transform
} // namespace tl
} // namespace tvm
