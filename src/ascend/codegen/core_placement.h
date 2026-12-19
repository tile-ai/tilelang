/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#pragma once

#include <tvm/tirx/analysis.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>

#include "ascend/transform/ascend_pipe.h"
#include "ascend/transform/core_mask.h"

namespace tvm {
namespace tl {
namespace core_placement_detail {
using namespace tirx;
using namespace ascend;

struct CorePlacementResult {
  bool has_cube{false};
  bool has_vector{false};
  bool has_cube_block{false};
  bool has_vector_block{false};
  bool has_vector_subcores{false};
  int vector_count{2};
};

// Facts used for the launch decision. Synchronization is deliberately absent:
// an endpoint has a placement, but does not require another execution core.
struct CorePlacementFacts {
  CoreMask operation_cores{kCoreUnassigned};
  CoreMask explicit_regions{kCoreUnassigned};
  ffi::Optional<Integer> vector_count;
  bool cross_core_transfer{false};
  bool unplaced_work{false};
  bool unknown_unplaced_work{false};
};

// Collect operation and region facts while checking each local placement once.
class CorePlacementChecker : public StmtExprVisitor {
public:
  CorePlacementResult Check(const PrimFunc &func) {
    VisitStmt(func->body);
    const bool mixed = facts_.operation_cores == kCoreAll ||
                       facts_.explicit_regions == kCoreAll ||
                       facts_.cross_core_transfer;
    ICHECK(!facts_.unknown_unplaced_work)
        << "Cannot infer the execution core of an unknown side-effecting "
           "operation outside T.Cube/T.Vector. Place the call in its owning "
           "core region; pointer arguments do not prove its execution core.";
    ICHECK(!mixed || (facts_.explicit_regions & kCoreCube &&
                      facts_.explicit_regions & kCoreVector &&
                      !facts_.unplaced_work))
        << "Ascend core placement is incomplete: mixed Cube/Vector work or a "
           "cross-core transfer needs complete explicit regions, with no "
           "executable work outside them. In manual mode, write Cube "
           "operations in with T.Cube(): and Vector operations in "
           "with T.Vector(G):, then provide the required cross-core "
           "synchronization. In automatic mode, inspect task placement. "
           "MixedKernel(sids=G) sets the sid range, not core placement.";

    const CoreMask participating =
        facts_.operation_cores | facts_.explicit_regions;
    CorePlacementResult result;
    result.has_cube = (participating & kCoreCube) != 0;
    result.has_vector = (participating & kCoreVector) != 0;
    result.has_cube_block = (facts_.explicit_regions & kCoreCube) != 0;
    result.has_vector_block = (facts_.explicit_regions & kCoreVector) != 0;
    result.has_vector_subcores = facts_.vector_count.has_value();
    if (facts_.vector_count.has_value())
      result.vector_count = facts_.vector_count.value()->value;
    return result;
  }

private:
  void RecordOperation(CoreMask core) {
    if (core != kCoreAll)
      facts_.operation_cores |= core;
    if (placement_ == kCoreUnassigned)
      facts_.unplaced_work = true;
    ICHECK(placement_ == kCoreUnassigned || core == kCoreAll ||
           (core & placement_) == core)
        << "Operation conflicts with explicit "
        << (placement_ == kCoreCube ? "T.Cube" : "T.Vector")
        << " placement. Move it into the region of its issuing core.";
  }

  static CoreMask MemoryCore(const Buffer &buffer) {
    if (IsSharedBuffer(buffer))
      return kCoreVector;
    if (IsL1Buffer(buffer) || IsL0ABuffer(buffer) || IsL0BBuffer(buffer) ||
        IsL0CBuffer(buffer) || IsL0SFBuffer(buffer))
      return kCoreCube;
    return kCoreAll;
  }

  // MTE2 is shared by GM->L1, GM->UB, and L1 fill. Its destination
  // address identifies the issuing core without branching on the operation.
  static CoreMask MTE2DestinationCore(const CallNode *call) {
    ICHECK(!call->args.empty()) << "MTE2 call has no destination address";
    const auto *address = call->args[0].as<CallNode>();
    ICHECK(address && !address->args.empty() &&
           (address->op.same_as(builtin::address_of()) ||
            address->op.same_as(tl::access_ptr()) ||
            address->op.same_as(builtin::tvm_access_ptr())))
        << "MTE2 destination must describe a Buffer address: "
        << ffi::GetRef<Call>(call);
    const auto *load = address->args[0].as<BufferLoadNode>();
    ICHECK(load) << "MTE2 destination has no Buffer: "
                 << ffi::GetRef<Call>(call);
    CoreMask core = MemoryCore(load->buffer);
    ICHECK(core == kCoreCube || core == kCoreVector)
        << "MTE2 destination must be L1 or UB, got " << load->buffer;
    return core;
  }

  static CoreMask PipeCore(uint16_t pipes) {
    CoreMask core = kCoreUnassigned;
    if (pipes & (PipeMask(ResourcePipe::kCube) | PipeMask(ResourcePipe::kMTE1) |
                 PipeMask(ResourcePipe::kFixpipe)))
      core |= kCoreCube;
    if (pipes & (PipeMask(ResourcePipe::kVector) |
                 PipeMask(ResourcePipe::kMTE3)))
      core |= kCoreVector;
    return core;
  }

  static bool IsSyncEndpoint(const CallNode *op) {
    return op->op.same_as(ascend_set_flag()) ||
           op->op.same_as(ascend_wait_flag()) ||
           op->op.same_as(ascend_pipe_barrier()) ||
           op->op.same_as(ascend_cross_core_set_flag()) ||
           op->op.same_as(ascend_cross_core_wait_flag()) ||
           op->op.same_as(ascend_get_buf()) ||
           op->op.same_as(ascend_rls_buf());
  }

  // Check the endpoint's location without adding its pipe to operation_cores.
  void CheckSyncPlacement(const Call &call) {
    uint16_t pipes = GetAscendCallPipeMask(call);
    CoreMask core =
        pipes == kAllResourcePipes ? kCoreUnassigned : PipeCore(pipes);
    if (placement_ == kCoreUnassigned)
      facts_.unplaced_work = true;
    ICHECK(placement_ == kCoreUnassigned || core == kCoreUnassigned ||
           (core & placement_) == core)
        << "Synchronization pipe conflicts with explicit core placement; "
           "move this endpoint into its owning T.Cube/T.Vector region.";
  }

  void VisitStmt_(const SBlockNode *op) final {
    CoreMask previous = placement_;
    if (op->name_hint == "CUBE" || op->name_hint == "VECTOR") {
      CoreMask core = op->name_hint == "CUBE" ? kCoreCube : kCoreVector;
      ICHECK(previous == kCoreUnassigned || previous == core)
          << "T.Cube and T.Vector cannot be nested across execution cores; "
             "write sibling regions instead.";
      facts_.explicit_regions |= core;
      placement_ = core;
      if (auto count = op->annotations.Get("vector_count")) {
        Integer requested = count.value().cast<Integer>();
        ICHECK(requested->value == 1 || requested->value == 2)
            << "Mixed-kernel vector_count must be 1 or 2, got " << requested;
        ICHECK(!facts_.vector_count.has_value() ||
               facts_.vector_count.value()->value == requested->value)
            << "Conflicting AIV counts between VECTOR regions. "
               "Use the same vector_count in all T.Vector(G) regions.";
        facts_.vector_count = requested;
      }
    } else if (op->name_hint == "SIMD_VF" || op->name_hint == "SIMT_VF") {
      ICHECK(previous != kCoreCube)
          << "Vector VF cannot run inside T.Cube(); use T.Vector() instead.";
      RecordOperation(kCoreVector);
      placement_ = kCoreVector;
    }
    if (op->init.defined())
      VisitStmt(op->init.value());
    VisitStmt(op->body);
    placement_ = previous;
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    RecordOperation(MemoryCore(op->buffer));
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    RecordOperation(MemoryCore(op->buffer));
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::address_of())) {
      // The addressed buffer is an operand, not a scalar read. Its index
      // expressions can still read another buffer and must be checked.
      if (const auto *load = op->args[0].as<BufferLoadNode>()) {
        for (const PrimExpr &index : load->indices)
          VisitExpr(index);
      } else {
        StmtExprVisitor::VisitExpr_(op);
      }
      return;
    }
    if (op->op.same_as(tl::access_ptr()) ||
        op->op.same_as(builtin::tvm_access_ptr()) ||
        op->op.same_as(tl::region()))
      return; // Address metadata is not a scalar load on the opposite core.

    // T.copy/T.fill are lowered before AddFunction. Their address operands
    // are metadata, so classify the emitted call rather than BufferLoad.
    Call call = ffi::GetRef<Call>(op);
    if (IsSyncEndpoint(op)) {
      CheckSyncPlacement(call);
    } else {
      uint16_t pipes = GetAscendCallPipeMask(call);
      CoreMask core =
          pipes == kAllResourcePipes ? kCoreUnassigned : PipeCore(pipes);
      if (pipes & PipeMask(ResourcePipe::kMTE2))
        core = MTE2DestinationCore(op);
      if (core != kCoreUnassigned) {
        RecordOperation(core);
      } else if (!pipes && SideEffect(call) > CallEffectKind::kPure) {
        if (placement_ == kCoreUnassigned)
          facts_.unknown_unplaced_work = true;
        else
          RecordOperation(placement_);
      }
      facts_.cross_core_transfer |=
          op->op.same_as(ascend_copy_matrix_cc_to_ub()) ||
          op->op.same_as(ascend_copy_ubuf_to_cbuf()) ||
          op->op.same_as(ascend_nd2nz_post_copy());
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  CoreMask placement_{kCoreUnassigned};
  CorePlacementFacts facts_;
};
} // namespace core_placement_detail

inline core_placement_detail::CorePlacementResult
AnalyzeAscendCorePlacement(const tirx::PrimFunc &func) {
  return core_placement_detail::CorePlacementChecker().Check(func);
}

} // namespace tl
} // namespace tvm
