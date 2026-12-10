/*!
 * \file restore_while_loops.cc
 * \brief Restore `while` loops that NormalizeControlFlowForSchedule turned into
 *        bounded serial for loops so AutoSchedule could pipeline their bodies.
 *
 * For every For tagged with the `synthetic_while` annotation, rewrite
 *   `for w in range(0, W): BODY`
 * back into
 *   `while(true): BODY[w := counter]`
 * The real termination test is the `if (not cond): loop_break()` guard that
 * NormalizeControlFlowForSchedule placed at the top of BODY; it is preserved.
 *
 * Most synthetic loop variables simplify away from version and flag ring
 * indices because the synthetic for is not itself pipelined. If w occurs,
 * simplify the body before checking for residual uses so those terms do not
 * create unnecessary counters. A frontend buffer-version override can
 * nevertheless make a write-first while-local buffer multi-versioned at this
 * level. When the simplified body still uses w, retain a monotonically
 * increasing local counter so version and flag ring indices survive while
 * restoration.
 */

#include <string>
#include <utility>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/tirx_compat.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

inline SeqStmt FlattenSeq(ffi::Array<Stmt> stmts) {
  ffi::Array<Stmt> flat;
  flat.reserve(stmts.size());
  for (const Stmt &stmt : stmts) {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &sub : seq->seq) {
        flat.push_back(sub);
      }
    } else {
      flat.push_back(stmt);
    }
  }
  return SeqStmt(std::move(flat));
}

bool StmtUsesVar(const Stmt &stmt, const Var &target) {
  class VarUseFinder : public StmtExprVisitor {
   public:
    explicit VarUseFinder(const Var &target_var) : target_(target_var) {}

    bool found{false};

    ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
      if (op == target_.get()) {
        found = true;
        return ffi::VisitInterrupt{};
      }
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
      tl::VisitCallAttrsWith(
          op->attrs,
          [this](const Expr &e) {
            if (!found) {
              Visit(e);
            }
          },
          [this](const Var &v) {
            if (!found && v.get() == target_.get()) {
              found = true;
            }
          });
      if (found) {
        return ffi::VisitInterrupt{};
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
      tl::VisitAnnotationsMapWith(
          op->annotations,
          [this](const Expr &e) {
            if (!found) {
              Visit(e);
            }
          },
          [this](const Var &v) {
            if (!found && v.get() == target_.get()) {
              found = true;
            }
          });
      if (found) {
        return ffi::VisitInterrupt{};
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      if (op->attrs.defined()) {
        tl::VisitAnnotationsMapWith(
            op->attrs->dict,
            [this](const Expr &e) {
              if (!found) {
                Visit(e);
              }
            },
            [this](const Var &v) {
              if (!found && v.get() == target_.get()) {
                found = true;
              }
            });
      }
      if (found) {
        return ffi::VisitInterrupt{};
      }
      return StmtExprVisitor::Visit_(op);
    }

   private:
    Var target_;
  };
  auto finder = ffi::make_object<VarUseFinder>(target);
  finder->Visit(stmt);
  return finder->found;
}

}  // namespace

class ExpressionSimplifier : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Simplify(const Stmt &stmt) {
    auto simplifier = ffi::make_object<ExpressionSimplifier>();
    return simplifier->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  ffi::UnchangedOr<ffi::Any> Mutate(ffi::AnyView input,
                                    ffi::InplaceMode inplace_mode) final {
    auto res = StmtExprMutator::Mutate(input, inplace_mode);
    if (input.as<ExprObj>() != nullptr) {
      Expr orig = input.cast<Expr>();
      Expr cur = res.IsUnchanged()
                     ? orig
                     : std::move(res).ValueUnchecked().cast<Expr>();
      if (auto pe = cur.as<PrimExpr>()) {
        if (!pe.value().as<IntImmObj>() && !pe.value().as<VarObj>()) {
          PrimExpr simplified = analyzer_.Simplify(pe.value());
          if (!simplified.same_as(orig)) {
            return ffi::Any(Expr(std::move(simplified)));
          }
          return ffi::Unchanged();
        }
      }
      if (!cur.same_as(orig)) {
        return ffi::Any(std::move(cur));
      }
      return ffi::Unchanged();
    }
    return res;
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    return tl::MutateCallWithAttrs(
        std::move(base), op,
        [this, mode](const Expr &e) {
          return Mutate(e, mode).ValueOrUnchanged(e);
        },
        [](const Var &) -> ffi::Optional<Var> { return std::nullopt; });
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    return tl::MutateForWithAnnotations(
        std::move(base), op,
        [this, mode](const Expr &e) {
          return Mutate(e, mode).ValueOrUnchanged(e);
        },
        [](const Var &) -> ffi::Optional<Var> { return std::nullopt; });
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    RegionStmt reg = std::move(base)
                         .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                         .as_or_throw<RegionStmt>();
    if (!reg->attrs.defined()) {
      return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                                : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
    }
    bool ann_changed = false;
    ffi::Map<ffi::String, ffi::Any> new_dict = tl::MutateAnnotationsMapWith(
        reg->attrs->dict,
        [this, mode](const Expr &e) {
          return Mutate(e, mode).ValueOrUnchanged(e);
        },
        [](const Var &) -> ffi::Optional<Var> { return std::nullopt; },
        &ann_changed);
    if (!ann_changed) {
      return reg.same_as(ffi::GetRef<RegionStmt>(op))
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(Stmt(std::move(reg)));
    }
    return Stmt(RegionStmt(reg->op, reg->args, reg->body_params,
                           DictAttrs(std::move(new_dict)), reg->body,
                           reg->result_vars, reg->loc));
  }

  AnalyzerContext analyzer_;
};

class WhileLoopRestorer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    auto rewriter = ffi::make_object<WhileLoopRestorer>();
    auto res = rewriter->Mutate(f->body, ffi::InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    return f;
  }

  WhileLoopRestorer() = default;

private:
  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode mode) final {
    // Recurse first so nested synthetic-while fors are restored bottom-up.
    auto base = StmtExprMutator::Mutate_(op, mode);
    For for_node = std::move(base)
                       .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                       .as_or_throw<For>();
    auto tag = for_node->annotations.Get("synthetic_while");
    if (!tag.has_value()) {
      return for_node.same_as(ffi::GetRef<For>(op))
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(Stmt(std::move(for_node)));
    }
    Var loop_var = for_node->var;
    SeqStmt body = for_node->body;
    if (!StmtUsesVar(body, loop_var)) {
      return Stmt(While(IntImm::Bool(true), body, for_node->loc));
    }
    Stmt simplified_body = ExpressionSimplifier::Simplify(body);
    if (!StmtUsesVar(simplified_body, loop_var)) {
      return Stmt(
          While(IntImm::Bool(true), FlattenSeq({simplified_body}), for_node->loc));
    }

    tl::RegisterTileLangMemoryScopes();
    PrimType loop_ty = loop_var->ty.as_or_throw<PrimType>();
    PrimExpr zero_index = IntImm::Int32(0);
    TensorType counter_ty({IntImm::Int32(1)}, loop_ty,
                          runtime::MemoryScope("local.var"));
    TensorVar counter(loop_var->name + "_counter", std::move(counter_ty));
    PrimExpr counter_value = TensorLoad(counter, {zero_index});
    Stmt subst_body = tl::SubstituteStmtWithCallAttrs(
        simplified_body, ffi::Map<Var, PrimExpr>{{loop_var, counter_value}});
    PrimExpr next_value = counter_value + tl::MakeConst(loop_ty, 1);
    Stmt increment = TensorStore(counter, {zero_index}, next_value);
    Stmt loop = While(IntImm::Bool(true),
                      FlattenSeq({subst_body, std::move(increment)}),
                      for_node->loc);
    Stmt initialize = TensorStore(counter, {zero_index}, for_node->begin);
    return Stmt(SeqStmt(
        {tl::MakeAllocTensorStmt(counter), std::move(initialize), std::move(loop)},
        for_node->loc));
  }
};

using namespace tirx::transform;
tvm::transform::Pass RestoreWhileLoops() {
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return WhileLoopRestorer::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.RestoreWhileLoops");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RestoreWhileLoops", RestoreWhileLoops);
}

} // namespace tl
} // namespace tvm
