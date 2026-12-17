/*!
 * \file lower_shared_barrier.cc
 * \brief Convert shared.barrier tensors to plain shared + ptx init.
 */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "support/check.h"
#include "support/memory_scope.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

namespace attr {
// Region attr recording the arrive counts for each barrier allocation.
constexpr const char *kBarrierInit = "barrier_init";
} // namespace attr

using namespace tirx;
using namespace ffi;

class SharedBarrierRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit SharedBarrierRewriter(bool disable_shuffle_elect)
      : disable_shuffle_elect_(disable_shuffle_elect) {}

  static SeqStmt Rewrite(const SeqStmt &body,
                         bool disable_shuffle_elect = false) {
    auto rewriter =
        ffi::make_object<SharedBarrierRewriter>(disable_shuffle_elect);
    return rewriter->Mutate(body, InplaceMode::kDisallow)
        .ValueOrUnchanged(body);
  }

private:
  static Optional<TensorVar> MatchBarrierAllocBind(const Stmt &stmt,
                                                   bool *is_cluster) {
    const auto *bind = stmt.as<BindObj>();
    if (bind == nullptr) {
      return std::nullopt;
    }
    const auto *call = bind->value.as<CallObj>();
    if (call == nullptr || !call->op.same_as(tirx::alloc_tensor_op())) {
      return std::nullopt;
    }
    auto tv = bind->var.as<TensorVar>();
    if (!tv.has_value()) {
      return std::nullopt;
    }
    const runtime::MemoryScope &scope = tv.value().scope();
    if (scope == memory_scope::SharedBarrier()) {
      *is_cluster = false;
      return tv.value();
    }
    if (scope == memory_scope::SharedClusterBarrier()) {
      *is_cluster = true;
      return tv.value();
    }
    return std::nullopt;
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
        !op->body_params.empty()) {
      if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
        if (tag_imm->value == "threadIdx.x") {
          ICHECK(AsConstInt(op->args[1].as_or_throw<PrimExpr>()).has_value());
          Optional<PrimVar> prev_thread_var = thread_var_;
          thread_var_ = op->body_params[0].as<PrimVar>();
          auto res = StmtExprMutator::Mutate_(op, inplace_mode);
          thread_var_ = std::move(prev_thread_var);
          return res;
        }
      }
    }

    // Collect barrier allocations directly inside this region's sequence.
    Array<TensorVar> barrier_buffers;
    bool has_cluster_barrier = false;
    int last_barrier_bind_idx = -1;
    const Array<Stmt> &seq = op->body->seq;
    for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
      bool is_cluster = false;
      if (auto tv = MatchBarrierAllocBind(seq[i], &is_cluster)) {
        barrier_buffers.push_back(tv.value());
        if (is_cluster) {
          has_cluster_barrier = true;
        }
        last_barrier_bind_idx = i;
      }
    }

    if (barrier_buffers.empty()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    ICHECK(thread_var_.has_value()) << "thread_var_ is not defined";

    // Extract the arrive counts from the region attr "barrier_init".
    // The attr is a Map<Var, Array<PrimExpr>> where key is the barrier
    // TensorVar and value is its arrive counts.
    ICHECK(op->attrs.defined() && op->attrs->dict.count(attr::kBarrierInit))
        << "barrier_init is not defined";
    auto barrier_init_map = op->attrs->dict.at(attr::kBarrierInit)
                                .as_or_throw<Map<Var, Array<PrimExpr>>>();

    Array<Stmt> init_mbarrier_calls;
    for (const TensorVar &buffer : barrier_buffers) {
      ICHECK(barrier_init_map.count(buffer))
          << "Barrier buffer " << buffer->name
          << " not found in barrier_init annotation";
      Array<PrimExpr> arrive_counts = barrier_init_map.at(buffer);
      ICHECK(!buffer.shape().empty());
      auto dim0 = AsConstInt(buffer.shape()[0]);
      ICHECK(dim0.has_value() &&
             arrive_counts.size() == static_cast<size_t>(*dim0))
          << "The number of arrive counts (" << arrive_counts.size()
          << ") must match the barrier buffer size (" << buffer.shape()[0]
          << ") for buffer " << buffer->name;

      for (size_t i = 0; i < arrive_counts.size(); ++i) {
        auto call =
            Call(PrimType::Void(), tl::ptx_init_barrier_thread_count(),
                 {TensorLoad(buffer, {IntImm::Int32(static_cast<int>(i))}),
                  arrive_counts[i]});
        init_mbarrier_calls.push_back(Evaluate(std::move(call)));
      }
    }

    if (init_mbarrier_calls.empty()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    PrimExpr condition =
        !disable_shuffle_elect_
            ? Call(PrimType::Bool(), tl_shuffle_elect(), {IntImm::Int32(0)})
                  .as_or_throw<PrimExpr>()
            : (thread_var_.value() == MakeZero(thread_var_.value().ty()));

    Array<Stmt> new_seq;
    new_seq.reserve(seq.size() + 3);
    for (int i = 0; i <= last_barrier_bind_idx; ++i) {
      Stmt visited =
          this->Mutate(seq[i], inplace_mode).ValueOrUnchanged(seq[i]);
      new_seq.push_back(std::move(visited));
    }

    new_seq.push_back(If(condition, SeqStmt(std::move(init_mbarrier_calls))));
    new_seq.push_back(
        Evaluate(Call(PrimType::Void(), ptx_fence_barrier_init(), {})));
    if (has_cluster_barrier) {
      new_seq.push_back(
          Evaluate(Call(PrimType::Void(), tl::cluster_sync(), {})));
    } else {
      new_seq.push_back(
          Evaluate(Call(PrimType::Void(), tirx::gpu_storage_sync_op(),
                        {StringImm("shared")})));
    }

    for (int i = last_barrier_bind_idx + 1; i < static_cast<int>(seq.size());
         ++i) {
      Stmt visited =
          this->Mutate(seq[i], inplace_mode).ValueOrUnchanged(seq[i]);
      new_seq.push_back(std::move(visited));
    }

    return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                      SeqStmt(std::move(new_seq), op->body->loc),
                      op->result_vars, op->loc);
  }

  Optional<PrimVar> thread_var_;
  bool disable_shuffle_elect_{false};
};

tirx::Function LowerSharedBarrier(tirx::Function f,
                                  bool disable_shuffle_elect) {
  SeqStmt new_body =
      SharedBarrierRewriter::Rewrite(f->body, disable_shuffle_elect);
  if (!new_body.same_as(f->body)) {
    f.CopyOnWrite()->body = std::move(new_body);
  }
  return f;
}

namespace transform {
using namespace tirx::transform;

tvm::transform::Pass LowerSharedBarrier() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    bool disable_shuffle_elect =
        ctx->GetConfig<bool>(kDisableShuffleElect).value_or(false);
    return tl::LowerSharedBarrier(std::move(f), disable_shuffle_elect);
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerSharedBarrier");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.LowerSharedBarrier",
                        LowerSharedBarrier);
}

} // namespace transform
} // namespace tl
} // namespace tvm
