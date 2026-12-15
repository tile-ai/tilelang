/*!
 * \file if_stmt_binding.cc
 * \brief Bind the If Stmt to each Stmt in SeqStmt
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/operator.h"
#include "../op/parallel.h"
#include "../op/utils.h"
#include "common/access_ptr_utils.h"
#include "common/bind_utils.h"
#include "common/stmt_attr_utils.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

SeqStmt AsSeqStmt(const Stmt &stmt, const Location &loc) {
  if (auto seq = stmt.as<SeqStmt>()) {
    return seq.value();
  }
  return SeqStmt({stmt}, loc);
}

ffi::Optional<TensorVar> ExtractTensorVarFromExpr(const Expr &expr) {
  if (auto root = ExtractPointerRootVar(expr)) {
    return root.value().as<TensorVar>();
  }
  return std::nullopt;
}

class IfStmtAccessCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::pair<Array<TensorRegion>, Array<TensorRegion>>
  Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<IfStmtAccessCollector>();
    collector->Visit(stmt);
    return {std::move(collector->reads_), std::move(collector->writes_)};
  }

private:
  void AddRead(const TensorVar &buffer) {
    reads_.push_back(FullTensorRegion(buffer));
  }

  void AddWrite(const TensorVar &buffer) {
    writes_.push_back(FullTensorRegion(buffer));
  }

  void AddAccess(const TensorVar &buffer, int access_mask) {
    if (access_mask & kAccessRead) {
      AddRead(buffer);
    }
    if (access_mask & kAccessWrite) {
      AddWrite(buffer);
    }
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      AddWrite(tv.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      AddRead(tv.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (auto tile_op = ParseOperator(ffi::GetRef<Call>(op));
        tile_op.defined()) {
      if (const auto *parallel = tile_op.as<ParallelOpNode>()) {
        this->Visit(parallel->GetRoot());
      } else {
        AccessRegions access = tile_op->GetAccessRegions();
        for (const TensorRegion &r : access.reads)
          reads_.push_back(r);
        for (const TensorRegion &w : access.writes)
          writes_.push_back(w);
      }
      return StmtExprVisitor::Visit_(op);
    }
    if (op->op.same_as(tirx::address_of_op()) && !op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          AddRead(tv.value());
        }
      } else if (auto tv = ExtractTensorVarFromExpr(op->args[0])) {
        AddRead(tv.value());
      }
    } else if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3U);
      const int access_mask =
          GetConservativeAccessMask(op->args[2].as_or_throw<PrimExpr>());
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          AddAccess(tv.value(), access_mask);
        }
        for (const PrimExpr &index : load->indices) {
          this->Visit(index);
        }
      } else {
        if (auto tv = ExtractTensorVarFromExpr(op->args[0])) {
          AddAccess(tv.value(), access_mask);
        }
        this->Visit(op->args[0]);
      }
      this->Visit(op->args[1]);
      this->Visit(op->args[2]);
      return std::nullopt;
    } else if (op->op.same_as(tirx::masked_load_op()) && !op->args.empty()) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        AddRead(tv.value());
      }
    } else if (op->op.same_as(tirx::masked_store_op()) && !op->args.empty()) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        AddWrite(tv.value());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Array<TensorRegion> reads_;
  Array<TensorRegion> writes_;
};

class IfStmtBindingRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function f,
                                   bool inline_replayable_binds) {
    auto rewriter =
        ffi::make_object<IfStmtBindingRewriter>(inline_replayable_binds);
    auto body_res = rewriter->Mutate(f->body, ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  }

  explicit IfStmtBindingRewriter(bool inline_replayable_binds)
      : inline_replayable_binds_(inline_replayable_binds) {}

private:
  static Stmt MakeSeq(Array<Stmt> seq, Location loc = UnknownLoc()) {
    ICHECK(!seq.empty());
    return seq.size() == 1 ? seq[0] : SeqStmt(std::move(seq), loc);
  }

  static std::pair<Array<TensorRegion>, Array<TensorRegion>>
  CollectStmtAccessRegions(const Stmt &stmt) {
    return IfStmtAccessCollector::Collect(stmt);
  }

  static BufferSet CollectWriteBuffers(const Array<Stmt> &stmts) {
    BufferSet write_buffers;
    for (const Stmt &stmt : stmts) {
      auto [_, writes] = CollectStmtAccessRegions(stmt);
      for (const TensorRegion &write : writes) {
        if (auto tv = write->source.as<TensorVar>()) {
          write_buffers.insert(tv.value());
        }
      }
    }
    return write_buffers;
  }

  static bool IsReplayableBindStmt(const Stmt &stmt,
                                   const BufferSet &write_buffers) {
    auto [reads, _] = CollectStmtAccessRegions(stmt);
    return IsReplayableScalarBind(stmt, reads, write_buffers);
  }

  static PrimExpr
  RewriteWithReplayableBinds(const PrimExpr &expr,
                             const Map<Var, PrimExpr> &replayable_binds) {
    return replayable_binds.empty() ? expr
                                    : SubstituteMap(expr, replayable_binds);
  }

  static Stmt
  RewriteWithReplayableBinds(const Stmt &stmt,
                             const Map<Var, PrimExpr> &replayable_binds) {
    return replayable_binds.empty()
               ? stmt
               : SubstituteStmtWithCallAttrs(stmt, replayable_binds);
  }

  static Stmt
  RewriteBindWithReplayableBinds(const BindObj *bind,
                                 const Map<Var, PrimExpr> &replayable_binds) {
    if (replayable_binds.empty()) {
      return ffi::GetRef<Stmt>(bind);
    }
    if (auto prim_val = bind->value.as<PrimExpr>()) {
      PrimExpr value =
          RewriteWithReplayableBinds(prim_val.value(), replayable_binds);
      if (value.same_as(prim_val.value())) {
        return ffi::GetRef<Stmt>(bind);
      }
      return Bind(bind->var, std::move(value), bind->loc);
    }
    return SubstituteStmtWithCallAttrs(ffi::GetRef<Stmt>(bind),
                                       replayable_binds);
  }

  static Stmt GuardStmt(const PrimExpr &condition, const Stmt &stmt,
                        const Location &loc) {
    return If(condition, AsSeqStmt(stmt, loc), std::nullopt, loc);
  }

  static Stmt GuardStmts(const Array<Stmt> &stmts, const PrimExpr &condition,
                         const Location &loc) {
    ICHECK(!stmts.empty());
    if (stmts.size() == 1U) {
      return GuardStmt(condition, stmts[0], loc);
    }

    Array<Stmt> guarded_stmts;
    PrimExpr guard_condition = condition;
    PrimVar condition_snapshot("if_condition", condition.ty(), loc);
    Stmt condition_bind = Bind(condition_snapshot, condition, loc);
    auto [condition_reads, _] = CollectStmtAccessRegions(condition_bind);
    const BufferSet write_buffers = CollectWriteBuffers(stmts);
    // Replay a read-only condition when no guarded body can change its inputs.
    // Otherwise preserve the original if's single condition evaluation.
    if (!IsReplayableScalarBind(condition_bind, condition_reads,
                                write_buffers)) {
      guarded_stmts.push_back(condition_bind);
      guard_condition = condition_snapshot;
    }
    for (const Stmt &stmt : stmts) {
      guarded_stmts.push_back(GuardStmt(guard_condition, stmt, loc));
    }
    return MakeSeq(std::move(guarded_stmts), loc);
  }

  static Stmt BindIfStmtLegacy(const SeqStmt &body, const PrimExpr &condition,
                               const Location &loc) {
    if (body->seq.empty()) {
      return Evaluate(0, loc);
    }
    Array<Stmt> guarded_bodies;
    const size_t n = body->seq.size();
    size_t i = 0;
    for (; i < n && body->seq[i].as<BindObj>() == nullptr; ++i) {
      guarded_bodies.push_back(body->seq[i]);
    }

    // A direct Bind is emitted as a C/CUDA declaration. Keep it and the
    // following statements in one lexical block, matching old LetStmt scope
    // semantics.
    if (i < n) {
      Array<Stmt> bind_scope;
      for (; i < n; ++i) {
        bind_scope.push_back(body->seq[i]);
      }
      guarded_bodies.push_back(MakeSeq(std::move(bind_scope), loc));
    }
    return GuardStmts(guarded_bodies, condition, loc);
  }

  Stmt BindIfStmtWithReplayableBindInlining(const SeqStmt &body,
                                            const PrimExpr &condition,
                                            const Location &loc) const {
    if (!inline_replayable_binds_) {
      return BindIfStmtLegacy(body, condition, loc);
    }
    if (body->seq.empty()) {
      return Evaluate(0, loc);
    }
    if (body->seq.size() == 1U) {
      return GuardStmt(condition, body->seq[0], loc);
    }

    const BufferSet write_buffers = CollectWriteBuffers(body->seq);
    Map<Var, PrimExpr> replayable_binds;
    Array<Stmt> guarded_bodies;
    Array<Stmt> bind_scope;
    bool in_bind_scope = false;

    for (const Stmt &stmt : body->seq) {
      if (!in_bind_scope) {
        if (const auto *bind = stmt.as<BindObj>()) {
          if (IsReplayableBindStmt(stmt, write_buffers)) {
            PrimExpr val = bind->value.as_or_throw<PrimExpr>();
            replayable_binds.Set(
                bind->var, RewriteWithReplayableBinds(val, replayable_binds));
            continue;
          }
          bind_scope.push_back(
              RewriteBindWithReplayableBinds(bind, replayable_binds));
          in_bind_scope = true;
          continue;
        }
        guarded_bodies.push_back(
            RewriteWithReplayableBinds(stmt, replayable_binds));
        continue;
      }
      bind_scope.push_back(RewriteWithReplayableBinds(stmt, replayable_binds));
    }

    if (!bind_scope.empty()) {
      guarded_bodies.push_back(MakeSeq(std::move(bind_scope), loc));
    }
    if (guarded_bodies.empty()) {
      return Evaluate(0, loc);
    }
    return GuardStmts(guarded_bodies, condition, loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const IfObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    PrimExpr condition =
        Mutate(op->condition, inplace_mode).ValueOrUnchanged(op->condition);
    SeqStmt then_case =
        Mutate(op->then_case, inplace_mode).ValueOrUnchanged(op->then_case);
    if (op->else_case.has_value()) {
      SeqStmt new_else = Mutate(op->else_case.value(), inplace_mode)
                             .ValueOrUnchanged(op->else_case.value());
      if (condition.same_as(op->condition) &&
          then_case.same_as(op->then_case) &&
          new_else.same_as(op->else_case.value())) {
        return ffi::Unchanged();
      }
      return If(std::move(condition), std::move(then_case), std::move(new_else),
                op->loc);
    }

    return BindIfStmtWithReplayableBindInlining(then_case, condition, op->loc);
  }

  bool inline_replayable_binds_{true};
};

} // namespace

using namespace tirx::transform;
tvm::transform::Pass IfStmtBinding() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    bool inline_replayable_binds =
        ctx->GetConfig<bool>(kIfStmtBindingInlineReplayableBinds)
            .value_or(true);
    return IfStmtBindingRewriter::Substitute(std::move(f),
                                             inline_replayable_binds);
  };
  return CreateFunctionPass(pass_func, 0, "tl.IfStmtBinding");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.IfStmtBinding", IfStmtBinding);
}

} // namespace tl
} // namespace tvm
