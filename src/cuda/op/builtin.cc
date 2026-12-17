/*!
 * \file tl/cuda/op/builtin.cc
 * \brief Registration of CUDA-specific TileLang intrinsic Ops.
 */

#include "builtin.h"

#include <tvm/ir/transform.h>
#include <tvm/tirx/op/attr.h>

#include "op/builtin_registry.h"
#include "support/memory_scope.h"

namespace tvm {
namespace tl {

using namespace tirx;

TVM_FFI_STATIC_INIT_BLOCK() {
  using Prop = runtime::MemoryAllocProperty;
  const std::pair<const char *, Prop> kCudaScopes[] = {
      {"local.descriptor", Prop::kSeparateAllocations},
      {"local.descriptor.wgmma", Prop::kSeparateAllocations},
      {"local.descriptor.tcgen05_smem", Prop::kSeparateAllocations},
      {"local.descriptor.tcgen05_instr", Prop::kSeparateAllocations},
      {"shared.barrier", Prop::kNormal},
      {"shared.cluster_barrier", Prop::kNormal},
  };
  for (const auto &[name, prop] : kCudaScopes) {
    memory_scope::RegisterIfMissing(name, prop);
  }
  ::tvm::transform::PassContext::RegisterConfigOption<bool>(
      kDisableWarpSpecialized);
  ::tvm::transform::PassContext::RegisterConfigOption<ffi::String>(
      kEnableAutoWarpSpecialization);
  ::tvm::transform::PassContext::RegisterConfigOption<bool>(kDisableTMALower);
  ::tvm::transform::PassContext::RegisterConfigOption<int64_t>(
      kPtxasRegisterUsageLevel);
  ::tvm::transform::PassContext::RegisterConfigOption<bool>(
      kEnableFP32x2Reduction);
  ::tvm::transform::PassContext::RegisterConfigOption<bool>(kDisableWGMMA);
  ::tvm::transform::PassContext::RegisterConfigOption<bool>(
      kDisableShuffleElect);
  ::tvm::transform::PassContext::RegisterConfigOption<bool>(kEnableLowerLDGSTG);
  ::tvm::transform::PassContext::RegisterConfigOption<bool>(
      kEnableLowerLDGSTGPredicated);
}

TIR_DEFINE_TL_BUILTIN(clamp_symmetric, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__exp, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__exp10, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__log, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__log2, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__log10, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__tan, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__cos, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__sin, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(fast_rcp, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(max_nan, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(min_nan, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_add, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_sub, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_mul, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_fmaf, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_frcp, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_fsqrt, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_frsqrt, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ieee_fdiv, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(fma, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(fmul, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(max2_nan, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(min2_nan, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(create_tma_descriptor, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(create_tma_im2col_descriptor, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(prefetch_tma_descriptor, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(prefetch_l1, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(prefetchu_l1, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(prefetch_l2, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_load, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_load_im2col, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_load_multicast, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_store, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_load_gather4, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_store_scatter4, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_fence_barrier_init, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_arrive_cluster_barrier, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_wgmma_ss, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_wgmma_rs, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_wgmma_sp_ss, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_wgmma_sp_rs, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_mma_block_scale, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_tcgen05_mma_ss, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_tcgen05_mma_ts, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_tcgen05_mma_blockscaled_ss, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_tcgen05_cp_warpx4, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_tcgen05_sf_warp_transpose, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(deallocate_tmem, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_init_tensor_memory, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_deallocate_tensor_memory, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_mma_sm70, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_cp_async_barrier_noinc, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_st_bulk_shared, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(fence_proxy_async, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tcgen05_before_thread_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tcgen05_after_thread_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_store_arrive, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_store_wait, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(set_max_nreg, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warpgroup_arrive, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warpgroup_commit_batch, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warpgroup_wait, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warpgroup_fence_operand, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(get_lane_idx, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(get_warp_idx_sync, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(get_warp_idx, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(get_warp_group_idx, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(pack_b8x4, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(cluster_arrive_relaxed, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(cluster_arrive, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(cluster_wait, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(cluster_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(block_rank_in_cluster, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(clc_try_cancel, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(clc_try_cancel_multicast, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(clc_is_canceled, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(clc_get_first_ctaid_x, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(clc_get_first_ctaid_y, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(clc_get_first_ctaid_z, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(named_barrier_arrive, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(pdl_trigger, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(pdl_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tl_shuffle_elect, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(initialize_wgmma_descriptor, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(initialize_tcgen05_descriptor, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(increase_descriptor_offset, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tcgen05_mma_arrive, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tcgen05_ld, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tcgen05_st, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(__ffs, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(__fns, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(ldg32, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(ldg64, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(ldg128, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(lds32, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(lds64, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(lds128, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(ldg256, CallEffectKind::kReadState)
TIR_DEFINE_TL_BUILTIN(stg32, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(stg64, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(stg128, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(sts32, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(sts64, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(sts128, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(stg256, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_cluster_store, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(tma_store_cluster, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(mvb_stage_index, CallEffectKind::kPure)

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.clamp_symmetric")
      .set_attr(tirx::op_attr::kVectorizable, true, /*override=*/true);
  OpDef("tl.fma").set_attr(tirx::op_attr::kVectorizable, true,
                           /*override=*/true);
  OpDef("tl.fmul").set_attr(tirx::op_attr::kVectorizable, true,
                            /*override=*/true);
}

} // namespace tl
} // namespace tvm

#undef TIR_DEFINE_TL_BUILTIN
