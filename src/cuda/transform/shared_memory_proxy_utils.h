/*!
 * \file cuda/transform/shared_memory_proxy_utils.h
 * \brief Shared CUDA helpers for classifying shared-memory generic writes and
 *        async-proxy operations across InjectFenceProxy,
 *        PTXAsyncCopyInjector, and ReconcileWSAsyncBarriers.
 */
#pragma once

#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt_functor.h>

#include <string>

#include "cuda/op/builtin.h"
#include "tir/transforms/ir_utils.h"

namespace tvm {
namespace tl {

inline bool IsSharedDataStorageScope(const std::string &scope_str) {
  if (scope_str == "shared") {
    return true;
  }
  if (scope_str.rfind("shared.", 0) != 0) {
    return false;
  }
  return scope_str != "shared.barrier" &&
         scope_str != "shared.cluster_barrier" && scope_str != "shared.tmem";
}

inline bool IsSharedDataPointerVar(const tirx::VarNode *var) {
  if (var == nullptr) {
    return false;
  }
  const auto *ptr_type = var->type_annotation.as<PointerTypeNode>();
  if (ptr_type == nullptr) {
    return false;
  }
  return IsSharedDataStorageScope(ptr_type->storage_scope);
}

inline bool ExprContainsSharedDataPointerVar(const PrimExpr &expr) {
  bool found = false;
  tirx::PostOrderVisit(expr, [&](const ffi::ObjectRef &node) {
    if (found) {
      return;
    }
    if (const auto *var = node.as<tirx::VarNode>()) {
      if (IsSharedDataPointerVar(var)) {
        found = true;
      }
    }
  });
  return found;
}

inline bool IsPtxCpAsyncCall(const tirx::CallNode *call) {
  return call != nullptr && (call->op.same_as(tirx::builtin::ptx_cp_async()) ||
                             call->op.same_as(tl::ptx_cp_async()));
}

// Async-proxy ops that read from shared memory (SM90+ WGMMA, SM100+ TCGEN05,
// TMA stores, and bulk async copies) and therefore require fence.proxy.async
// after generic producer shared writes.
inline bool IsAsyncProxySharedReaderOp(const tirx::CallNode *call) {
  if (call == nullptr) {
    return false;
  }
  return call->op.same_as(ptx_wgmma_ss()) || call->op.same_as(ptx_wgmma_rs()) ||
         call->op.same_as(ptx_wgmma_sp_ss()) ||
         call->op.same_as(ptx_wgmma_sp_rs()) ||
         call->op.same_as(ptx_tcgen05_mma_ss()) ||
         call->op.same_as(ptx_tcgen05_mma_ts()) ||
         call->op.same_as(ptx_tcgen05_mma_blockscaled_ss()) ||
         call->op.same_as(ptx_tcgen05_cp_warpx4()) ||
         call->op.same_as(tma_store()) ||
         call->op.same_as(tma_store_scatter4()) ||
         call->op.same_as(tma_store_cluster()) ||
         call->op.same_as(tirx::builtin::ptx_cp_async_bulk());
}

// All SM90+ async-proxy ops (TMA loads plus async-proxy shared readers).
inline bool IsAsyncProxyOp(const tirx::CallNode *call) {
  if (call == nullptr) {
    return false;
  }
  return call->op.same_as(tma_load()) || call->op.same_as(tma_load_im2col()) ||
         call->op.same_as(tma_load_multicast()) ||
         call->op.same_as(tma_load_gather4()) ||
         IsAsyncProxySharedReaderOp(call);
}

// Intrinsics that are async-proxy, cp.async, synchronization/control, or
// read-only shared-memory helpers rather than generic shared-memory writes.
inline bool IsAsyncOrNonGenericSharedWriteCall(const tirx::CallNode *call) {
  if (call == nullptr) {
    return false;
  }
  return IsPtxCpAsyncCall(call) || IsAsyncProxyOp(call) ||
         call->op.same_as(tirx::builtin::ptx_commit_group()) ||
         call->op.same_as(tirx::builtin::ptx_wait_group()) ||
         call->op.same_as(tirx::builtin::ptx_cp_async_barrier()) ||
         call->op.same_as(tl::ptx_cp_async_barrier_noinc()) ||
         call->op.same_as(tirx::builtin::ptx_arrive_barrier()) ||
         call->op.same_as(tl::ptx_arrive_cluster_barrier()) ||
         call->op.same_as(tirx::builtin::ptx_arrive_barrier_expect_tx()) ||
         call->op.same_as(tcgen05_mma_arrive()) ||
         call->op.same_as(named_barrier_arrive()) ||
         call->op.same_as(mbarrier_wait_parity()) ||
         call->op.same_as(mbarrier_expect_tx()) ||
         call->op.same_as(tirx::builtin::ptx_init_barrier_thread_count()) ||
         call->op.same_as(ptx_fence_barrier_init()) ||
         call->op.same_as(fence_proxy_async()) ||
         call->op.same_as(tirx::builtin::tvm_storage_sync()) ||
         call->op.same_as(tma_store_arrive()) ||
         call->op.same_as(tma_store_wait()) ||
         call->op.same_as(ptx_ldmatrix()) ||
         call->op.same_as(initialize_wgmma_descriptor()) ||
         call->op.same_as(initialize_tcgen05_descriptor()) ||
         call->op.same_as(prefetch_tma_descriptor());
}

namespace detail {

class WritableSharedPointerArgFinder : public tirx::StmtExprVisitor {
public:
  bool Check(const PrimExpr &arg) {
    found_ = false;
    VisitExpr(arg);
    return found_;
  }

private:
  void VisitExpr_(const tirx::CallNode *op) final {
    if (found_) {
      return;
    }
    if (op->op.same_as(tirx::builtin::tvm_access_ptr())) {
      if (op->args.size() != 5) {
        if (op->args.size() >= 2 &&
            ExprContainsSharedDataPointerVar(op->args[1])) {
          found_ = true;
        }
        return;
      }
      const auto *mask_imm = op->args[4].as<IntImmNode>();
      if ((mask_imm == nullptr || (mask_imm->value & 2) != 0) &&
          ExprContainsSharedDataPointerVar(op->args[1])) {
        found_ = true;
      }
      // Do not recurse into args[1] when mask proves read-only access.
      return;
    }
    if (op->op.same_as(tl::access_ptr()) && op->args.size() >= 3) {
      if (const auto *load = op->args[0].as<tirx::BufferLoadNode>()) {
        if (IsSharedDataStorageScope(
                tirx::GetPtrStorageScope(load->buffer->data))) {
          const auto *mask_imm = op->args[2].as<IntImmNode>();
          if (mask_imm == nullptr || (mask_imm->value & 2) != 0) {
            found_ = true;
          }
        }
      }
      return;
    }
    if (op->op.same_as(tirx::builtin::address_of()) && op->args.size() == 1) {
      if (const auto *load = op->args[0].as<tirx::BufferLoadNode>()) {
        if (IsSharedDataStorageScope(
                tirx::GetPtrStorageScope(load->buffer->data))) {
          found_ = true;
        }
      } else if (const auto *var = op->args[0].as<tirx::VarNode>()) {
        if (IsSharedDataPointerVar(var)) {
          found_ = true;
        }
      }
      return;
    }
    tirx::StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const tirx::BufferLoadNode *op) final {
    if (found_) {
      return;
    }
    // Reading an element from a shared buffer does not pass a writable pointer;
    // only check index/predicate expressions.
    for (const PrimExpr &idx : op->indices) {
      VisitExpr(idx);
    }
    if (op->predicate.defined()) {
      VisitExpr(op->predicate.value());
    }
  }

  void VisitExpr_(const tirx::VarNode *op) final {
    if (found_) {
      return;
    }
    if (IsSharedDataPointerVar(op)) {
      found_ = true;
    }
  }

  bool found_{false};
};

} // namespace detail

// Conservative detector for opaque/extern calls (such as stmatrix, atomics, or
// call_extern helpers) that may perform generic-proxy writes to shared memory.
inline bool CallMayWriteGenericShared(const tirx::CallNode *call) {
  if (call == nullptr || IsAsyncOrNonGenericSharedWriteCall(call)) {
    return false;
  }
  if (call->op.same_as(tirx::builtin::tvm_access_ptr()) ||
      call->op.same_as(tl::access_ptr()) ||
      call->op.same_as(tirx::builtin::address_of())) {
    return false;
  }
  detail::WritableSharedPointerArgFinder finder;
  for (const PrimExpr &arg : call->args) {
    if (finder.Check(arg)) {
      return true;
    }
  }
  return false;
}

} // namespace tl
} // namespace tvm
