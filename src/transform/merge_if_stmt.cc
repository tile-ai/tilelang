/*!
 * \file merge_if_stmt.cc
 * \brief Merge consecutive If statements with the same condition in SeqStmt.
 */

#include "merge_if_stmt.h"

#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class MergeIfStmtRewriter : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function &f) {
    Stmt new_body = MergeIfStmtRewriter::Apply(f->body);
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(new_body));
    }
    return f;
  }

  static Stmt Apply(Stmt stmt) {
    auto rewriter = ffi::make_object<MergeIfStmtRewriter>();
    return rewriter->Mutate(stmt, ffi::InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

 private:
  void FlattenAppend(const Stmt &s, Array<Stmt> *out) {
    if (const auto *seq = s.as<SeqStmtObj>()) {
      for (const Stmt &e : seq->seq) {
        FlattenAppend(e, out);
      }
    } else {
      out->push_back(s);
    }
  }

  Stmt BuildMergedIf(const PrimExpr &cond, const Location &loc,
                     const Array<Stmt> &bodies) {
    if (bodies.size() == 1) {
      return If(cond, SeqStmt(bodies[0]), std::nullopt, loc);
    }
    SeqStmt combined(bodies, loc);
    Stmt merged = this->Mutate(combined, ffi::InplaceMode::kDisallow)
                      .ValueOrUnchanged(combined);
    return If(cond, SeqStmt(std::move(merged)), std::nullopt, loc);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            ffi::InplaceMode inplace_mode) final {
    (void)inplace_mode;
    // First, recursively flatten nested SeqStmt so that
    //   SeqStmt{ if, SeqStmt{ if, SeqStmt{ if } } }
    // becomes a single-level sequence of [if, if, if].
    Array<Stmt> flat_seq;
    for (const Stmt &stmt : op->seq) {
      Stmt new_stmt = this->Mutate(stmt, ffi::InplaceMode::kDisallow)
                          .ValueOrUnchanged(stmt);
      FlattenAppend(new_stmt, &flat_seq);
    }

    // Then, merge consecutive If (without else) that share the same condition.
    Array<Stmt> new_seq;
    Optional<PrimExpr> current_condition;
    Location current_loc = UnknownLoc();
    Array<Stmt> current_if_bodies;

    for (const Stmt &stmt : flat_seq) {
      if (const auto *if_node = stmt.as<IfObj>()) {
        if (!if_node->else_case.has_value()) {
          if (current_condition.has_value() &&
              SideEffect(current_condition.value()) <= CallEffectKind::kPure &&
              prim::ExprDeepEqual()(current_condition.value(),
                                    if_node->condition)) {
            current_if_bodies.push_back(if_node->then_case);
            continue;
          } else {
            if (!current_if_bodies.empty()) {
              new_seq.push_back(BuildMergedIf(current_condition.value(),
                                              current_loc, current_if_bodies));
              current_if_bodies.clear();
            }

            current_condition = if_node->condition;
            current_loc = if_node->loc;
            current_if_bodies.push_back(if_node->then_case);
            continue;
          }
        }
      }

      if (!current_if_bodies.empty()) {
        new_seq.push_back(BuildMergedIf(current_condition.value(), current_loc,
                                        current_if_bodies));
        current_condition = std::nullopt;
        current_if_bodies.clear();
      }

      new_seq.push_back(stmt);
    }

    if (!current_if_bodies.empty()) {
      new_seq.push_back(BuildMergedIf(current_condition.value(), current_loc,
                                      current_if_bodies));
    }

    return SeqStmt(std::move(new_seq), op->loc);
  }
};

tirx::Function MergeIfStmtSubstitute(tirx::Function &f) {
  return MergeIfStmtRewriter::Substitute(f);
}

Stmt ApplyMergeIfStmt(Stmt stmt) { return MergeIfStmtRewriter::Apply(stmt); }

using namespace tirx::transform;

tvm::transform::Pass MergeIfStmt() {
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return MergeIfStmtRewriter::Substitute(f);
  };
  return CreateFunctionPass(pass_func, 0, "tl.MergeIfStmt");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.MergeIfStmt", MergeIfStmt);
}

}  // namespace tl
}  // namespace tvm
