/*!
 * \file inject_tcgen05_fence.cc
 * \brief Inject tcgen05.fence::before_thread_sync / after_thread_sync at
 *        conservative TCGEN05/TMEM synchronization boundaries on Blackwell
 *        (SM100+) targets.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using tvm::transform::PassContext;

namespace {

bool IsSharedStorageSync(const CallObj *call) {
  if (!call || (!call->op.same_as(tirx::gpu_storage_sync_op()) &&
                !call->op.same_as(tl::sync_thread_partial()))) {
    return false;
  }
  if (call->args.empty()) {
    return false;
  }
  const auto *scope = call->args[0].as<StringImmObj>();
  if (!scope) {
    return false;
  }
  return scope->value == "shared" || scope->value == "shared.dyn";
}

bool IsMbarrierWaitParity(const CallObj *call) {
  return call && call->op.same_as(mbarrier_wait_parity());
}

bool IsPlainBarrierArrive(const CallObj *call) {
  return call && (call->op.same_as(tl::ptx_arrive_barrier()) ||
                  call->op.same_as(ptx_arrive_cluster_barrier()));
}

bool IsBeforeFenceCall(const CallObj *call) {
  return call && call->op.same_as(tcgen05_before_thread_sync());
}

bool IsAfterFenceCall(const CallObj *call) {
  return call && call->op.same_as(tcgen05_after_thread_sync());
}

const CallObj *GetEvaluateCall(const Stmt &stmt) {
  if (const auto *eval = stmt.as<EvaluateObj>()) {
    return eval->value.as<CallObj>();
  }
  return nullptr;
}

bool IsTcgen05OrTmemCall(const CallObj *call) {
  if (!call || IsBeforeFenceCall(call) || IsAfterFenceCall(call)) {
    return false;
  }

  return call->op.same_as(ptx_tcgen05_mma_ss()) ||
         call->op.same_as(ptx_tcgen05_mma_ts()) ||
         call->op.same_as(ptx_tcgen05_mma_blockscaled_ss()) ||
         call->op.same_as(tcgen05_ld()) || call->op.same_as(tcgen05_st()) ||
         call->op.same_as(tcgen05_mma_arrive()) ||
         call->op.same_as(ptx_init_tensor_memory()) ||
         call->op.same_as(ptx_deallocate_tensor_memory());
}

bool StmtUsesTcgen05OrTmem(const Stmt &stmt) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (found) {
          return ffi::WalkResult::Interrupt();
        }
        if (IsTcgen05OrTmemCall(call)) {
          found = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

bool IsBeforeFenceStmt(const Stmt &stmt) {
  return IsBeforeFenceCall(GetEvaluateCall(stmt));
}

bool IsAfterFenceStmt(const Stmt &stmt) {
  return IsAfterFenceCall(GetEvaluateCall(stmt));
}

bool IsFenceSyncBoundary(const CallObj *call) {
  return IsSharedStorageSync(call) || IsMbarrierWaitParity(call) ||
         IsPlainBarrierArrive(call) ||
         (call && call->op.same_as(tcgen05_mma_arrive()));
}

bool HasUpcomingTcgen05Use(const Array<Stmt> &seq, int start_index) {
  for (int i = start_index + 1; i < static_cast<int>(seq.size()); ++i) {
    const Stmt &stmt = seq[i];
    if (IsAfterFenceStmt(stmt)) {
      return false;
    }
    if (StmtUsesTcgen05OrTmem(stmt)) {
      return true;
    }
    if (IsBeforeFenceStmt(stmt) || IsFenceSyncBoundary(GetEvaluateCall(stmt))) {
      return false;
    }
  }
  return false;
}

bool HasPriorTcgen05Use(const Array<Stmt> &seq, int start_index) {
  for (int i = start_index - 1; i >= 0; --i) {
    const Stmt &stmt = seq[i];
    if (IsBeforeFenceStmt(stmt)) {
      return false;
    }
    if (StmtUsesTcgen05OrTmem(stmt)) {
      return true;
    }
    if (IsAfterFenceStmt(stmt) || IsFenceSyncBoundary(GetEvaluateCall(stmt))) {
      return false;
    }
  }
  return false;
}

bool HasTcgen05Operations(const Stmt &body) {
  return StmtUsesTcgen05OrTmem(body);
}

inline Stmt MakeBeforeFenceStmt() {
  return Evaluate(Call(PrimType::Void(), tcgen05_before_thread_sync(), {}));
}

inline Stmt MakeAfterFenceStmt() {
  return Evaluate(Call(PrimType::Void(), tcgen05_after_thread_sync(), {}));
}

inline void AppendFlattened(Array<Stmt> *out, const Stmt &stmt) {
  if (!stmt.defined()) {
    return;
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &inner : seq->seq) {
      out->push_back(inner);
    }
    return;
  }
  out->push_back(stmt);
}

class Tcgen05FenceRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    bool saved_in_seq = in_seq_rewrite_;
    in_seq_rewrite_ = true;

    Array<Stmt> mutated_children;
    mutated_children.reserve(op->seq.size());
    for (const Stmt &stmt : op->seq) {
      mutated_children.push_back(
          this->Mutate(stmt, inplace_mode).ValueOrUnchanged(stmt));
    }

    in_seq_rewrite_ = saved_in_seq;

    Array<Stmt> flat_seq;
    for (const Stmt &stmt : mutated_children) {
      AppendFlattened(&flat_seq, stmt);
    }

    Array<Stmt> rewritten;
    for (int i = 0; i < static_cast<int>(flat_seq.size()); ++i) {
      const Stmt &stmt = flat_seq[i];
      const CallObj *call = GetEvaluateCall(stmt);

      if (IsSharedStorageSync(call)) {
        if (i == 0 || !IsBeforeFenceStmt(flat_seq[i - 1])) {
          rewritten.push_back(MakeBeforeFenceStmt());
        }
        rewritten.push_back(stmt);
        if (i + 1 >= static_cast<int>(flat_seq.size()) ||
            !IsAfterFenceStmt(flat_seq[i + 1])) {
          rewritten.push_back(MakeAfterFenceStmt());
        }
        continue;
      }

      if (IsMbarrierWaitParity(call)) {
        rewritten.push_back(stmt);
        bool has_manual_after = i + 1 < static_cast<int>(flat_seq.size()) &&
                                IsAfterFenceStmt(flat_seq[i + 1]);
        if (!has_manual_after && HasUpcomingTcgen05Use(flat_seq, i)) {
          rewritten.push_back(MakeAfterFenceStmt());
        }
        continue;
      }

      if (IsPlainBarrierArrive(call)) {
        bool has_manual_before = i > 0 && IsBeforeFenceStmt(flat_seq[i - 1]);
        if (!has_manual_before && HasPriorTcgen05Use(flat_seq, i)) {
          rewritten.push_back(MakeBeforeFenceStmt());
        }
        rewritten.push_back(stmt);
        continue;
      }

      rewritten.push_back(stmt);
    }

    return SeqStmt(std::move(rewritten), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Stmt stmt = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
    if (in_seq_rewrite_) {
      return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                          : UnchangedOr<Stmt>(std::move(stmt));
    }
    const auto *call = GetEvaluateCall(stmt);
    if (IsSharedStorageSync(call)) {
      return SeqStmt(
          {MakeBeforeFenceStmt(), std::move(stmt), MakeAfterFenceStmt()});
    }
    return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                        : UnchangedOr<Stmt>(std::move(stmt));
  }

private:
  bool in_seq_rewrite_{false};
};

} // namespace

tvm::transform::Pass InjectTcgen05Fence() {
  auto pass_func = [](tirx::Function f, IRModule, const PassContext &) {
    // Only apply on SM100+ (Blackwell) targets.
    Optional<Target> opt_target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!opt_target.has_value() ||
        !TargetHasSMVersionGE(opt_target.value(), 100)) {
      return f;
    }
    // Only apply if the function actually uses tcgen05 / TMEM operations.
    if (!HasTcgen05Operations(f->body)) {
      return f;
    }
    auto rewriter = ffi::make_object<Tcgen05FenceRewriter>();
    auto new_body = rewriter->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
    }
    return f;
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.InjectTcgen05Fence");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.InjectTcgen05Fence",
                        InjectTcgen05Fence);
}

} // namespace tl
} // namespace tvm
