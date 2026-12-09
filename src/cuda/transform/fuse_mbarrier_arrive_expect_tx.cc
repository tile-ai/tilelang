/*!
 * \file fuse_mbarrier_arrive_expect_tx.cc
 * \brief Fuse simple expect_tx -> TMA issue -> arrive sequences back into
 *        arrive_and_expect_tx before LowerOpaqueBlock.
 */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "cuda/op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/merge_if_stmt.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

class MBarrierArriveExpectTxFuser : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Rewrite(tirx::Function f) {
    Stmt merged = ApplyMergeIfStmt(f->body);
    auto fuser = ffi::make_object<MBarrierArriveExpectTxFuser>();
    Stmt rewritten =
        fuser->Mutate(merged, InplaceMode::kDisallow).ValueOrUnchanged(merged);
    f.CopyOnWrite()->body = SeqStmt(std::move(rewritten));
    return f;
  }

private:
  static bool Is1DTmaLoad(const CallObj *op) {
    if (!op->op.same_as(tma_load())) {
      return false;
    }
    auto arg0 = op->args[0].as<Call>();
    return arg0.has_value() &&
           !arg0.value()->op.same_as(create_tma_descriptor()) &&
           !arg0.value()->op.same_as(create_tma_im2col_descriptor());
  }

  static Optional<Call> GetEvaluateCall(const Stmt &stmt) {
    if (const auto *eval = stmt.as<EvaluateObj>()) {
      if (const auto *call = eval->value.as<CallObj>()) {
        return GetRef<Call>(call);
      }
    }
    return std::nullopt;
  }

  static Optional<Expr> GetTmaBarrier(const Call &call) {
    if (call->op.same_as(tma_load())) {
      return call->args[Is1DTmaLoad(call.get()) ? 2 : 1];
    }
    if (call->op.same_as(tma_load_im2col())) {
      return call->args[1];
    }
    return std::nullopt;
  }

  static bool ExprEqual(const Expr &lhs, const Expr &rhs) {
    return ffi::StructuralEqual()(lhs, rhs);
  }

  static bool MatchExpectTx(const Stmt &stmt, Optional<Expr> *barrier,
                            Optional<Expr> *bytes) {
    Optional<Call> call = GetEvaluateCall(stmt);
    if (!call.has_value() ||
        !call.value()->op.same_as(mbarrier_expect_tx())) {
      return false;
    }
    *barrier = call.value()->args[0];
    *bytes = call.value()->args[1];
    return true;
  }

  static bool MatchArrive(const Stmt &stmt, const Expr &barrier) {
    Optional<Call> call = GetEvaluateCall(stmt);
    return call.has_value() &&
           (call.value()->op.same_as(tl::ptx_arrive_barrier()) ||
            call.value()->op.same_as(tl::ptx_arrive_cluster_barrier())) &&
           ExprEqual(call.value()->args[0], barrier);
  }

  static bool IsTransparentTmaIssueStmt(const Stmt &stmt, const Expr &barrier,
                                        bool *saw_tma_load) {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &sub_stmt : seq->seq) {
        if (!IsTransparentTmaIssueStmt(sub_stmt, barrier, saw_tma_load)) {
          return false;
        }
      }
      return true;
    }

    if (const auto *loop = stmt.as<ForObj>()) {
      return IsTransparentTmaIssueStmt(loop->body, barrier, saw_tma_load);
    }

    Optional<Call> call = GetEvaluateCall(stmt);
    if (!call.has_value()) {
      return false;
    }

    if (call.value()->op.same_as(fence_proxy_async())) {
      return true;
    }

    if (call.value()->op.same_as(tirx::gpu_storage_sync_op())) {
      if (call.value()->args.size() == 1) {
        if (const auto *scope = call.value()->args[0].as<StringImmObj>()) {
          return scope->value == "shared" || scope->value == "shared.dyn";
        }
      }
      return false;
    }

    Optional<Expr> load_barrier = GetTmaBarrier(call.value());
    if (!load_barrier.has_value() ||
        !ExprEqual(load_barrier.value(), barrier)) {
      return false;
    }

    *saw_tma_load = true;
    return true;
  }

  void FlattenAppend(const Stmt &stmt, Array<Stmt> *out) {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &sub_stmt : seq->seq) {
        FlattenAppend(sub_stmt, out);
      }
      return;
    }
    out->push_back(stmt);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    Array<Stmt> flat_seq;
    for (const Stmt &stmt : op->seq) {
      Stmt visited =
          this->Mutate(stmt, inplace_mode).ValueOrUnchanged(stmt);
      FlattenAppend(visited, &flat_seq);
    }

    Array<Stmt> new_seq;
    for (int i = 0, n = static_cast<int>(flat_seq.size()); i < n; ++i) {
      Optional<Expr> barrier;
      Optional<Expr> bytes;
      if (!MatchExpectTx(flat_seq[i], &barrier, &bytes)) {
        new_seq.push_back(flat_seq[i]);
        continue;
      }

      int j = i + 1;
      bool saw_tma_load = false;
      while (j < n && IsTransparentTmaIssueStmt(flat_seq[j], barrier.value(),
                                                &saw_tma_load)) {
        ++j;
      }

      if (!saw_tma_load || j >= n ||
          !MatchArrive(flat_seq[j], barrier.value())) {
        new_seq.push_back(flat_seq[i]);
        continue;
      }

      new_seq.push_back(Evaluate(Call(PrimType::Void(),
                                      tl::ptx_arrive_barrier_expect_tx(),
                                      {barrier.value(), bytes.value()})));
      for (int k = i + 1; k < j; ++k) {
        new_seq.push_back(flat_seq[k]);
      }
      i = j;
    }

    return SeqStmt(std::move(new_seq), op->loc);
  }
};

} // namespace

tvm::transform::Pass FuseMBarrierArriveExpectTx() {
  auto pass_func = [](tirx::Function f, IRModule,
                      const tvm::transform::PassContext &) {
    return MBarrierArriveExpectTxFuser::Rewrite(std::move(f));
  };
  return tirx::transform::CreateFunctionPass(
      pass_func, 0, "tl.FuseMBarrierArriveExpectTx");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.FuseMBarrierArriveExpectTx",
                        FuseMBarrierArriveExpectTx);
}

} // namespace tl
} // namespace tvm
