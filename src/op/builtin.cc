/*!
 * \file tl/op/builtin.cc
 * \brief Registration of backend-neutral TileLang intrinsic Ops and PassConfig
 *        options.
 */

#include "builtin.h"

#include <tvm/ir/transform.h>

#include "builtin_registry.h"

namespace tvm {
namespace tl {

using namespace tirx;

TVM_FFI_STATIC_INIT_BLOCK() {
  using tvm::transform::PassContext;
  PassContext::RegisterConfigOption<bool>(kDebugMergeSharedMemoryAllocations);
  PassContext::RegisterConfigOption<bool>(kDisableSafeMemoryLegalize);
  PassContext::RegisterConfigOption<bool>(kDisableThreadStorageSync);
  PassContext::RegisterConfigOption<int64_t>(kConfigIndexBitwidth);
  PassContext::RegisterConfigOption<bool>(kEnableAggressiveSharedMemoryMerge);
  PassContext::RegisterConfigOption<bool>(kDisableSharedMemoryReuse);
  PassContext::RegisterConfigOption<bool>(kForceLetInline);
  PassContext::RegisterConfigOption<bool>(kEnableFastMath);
  PassContext::RegisterConfigOption<bool>(kEnableAsyncCopy);
  PassContext::RegisterConfigOption<bool>(kReducerForceBaseline);
  PassContext::RegisterConfigOption<bool>(kEnableReducerPlanVerbose);
  PassContext::RegisterConfigOption<ffi::String>(kLayoutCostModel);
  PassContext::RegisterConfigOption<bool>(kEnableVectorizePlannerVerbose);
  PassContext::RegisterConfigOption<bool>(kStorageRewriteDetectInplace);
  PassContext::RegisterConfigOption<bool>(kASTPrintEnable);
  PassContext::RegisterConfigOption<bool>(kLayoutVisualizationEnable);
  PassContext::RegisterConfigOption<ffi::String>(kLayoutVisualizationFormats);
  PassContext::RegisterConfigOption<ffi::Array<ffi::String>>(
      kDeviceCompileFlags);
  PassContext::RegisterConfigOption<ffi::String>(kCUDACompiler);
  PassContext::RegisterConfigOption<int64_t>(kEmitLineDirectives);
  PassContext::RegisterConfigOption<bool>(kDisableDataRaceCheck);
  PassContext::RegisterConfigOption<bool>(kDisablePrelowerSemanticCheck);
  PassContext::RegisterConfigOption<bool>(kDisableVectorize256);
  PassContext::RegisterConfigOption<ffi::String>(kCUDAKernelsOutputDir);
  PassContext::RegisterConfigOption<ffi::String>(kHIPKernelsOutputDir);
  PassContext::RegisterConfigOption<bool>(kDisableBufferInitCheck);
  PassContext::RegisterConfigOption<bool>(kDisableLoopUnswitching);
  PassContext::RegisterConfigOption<bool>(kLoopUnswitchingAllowNonTrivialElse);
  PassContext::RegisterConfigOption<bool>(kIfStmtBindingInlineReplayableBinds);
  PassContext::RegisterConfigOption<bool>(kDisableOutOfBoundWarning);
  PassContext::RegisterConfigOption<bool>(kEnableDumpIR);
  PassContext::RegisterConfigOption<ffi::String>(kDumpIRDir);
  PassContext::RegisterConfigOption<bool>(kPassProfile);
  PassContext::RegisterConfigOption<double>(kPassProfileThresholdMs);
}

// TileLang-owned replacements for ops removed from tvm-tirx core builtins.
TIR_DEFINE_TL_BUILTIN(ptx_commit_group, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_wait_group, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_cp_async_barrier, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_init_barrier_thread_count, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_arrive_barrier, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_arrive_barrier_expect_tx, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_wait_barrier, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_cp_async_bulk, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_ldmatrix, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_mma, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_mma_sp, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(create_barriers, CallEffectKind::kOpaque)

// Backend-neutral TileLang intrinsic ops.
TIR_DEFINE_TL_BUILTIN(access_ptr, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(region, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(launch_thread_idx, CallEffectKind::kOpaque)

TIR_DEFINE_TL_BUILTIN(add2, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(sub2, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(mul2, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(fma2, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(max2, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(min2, CallEffectKind::kPure)
TIR_DEFINE_TL_BUILTIN(abs2, CallEffectKind::kPure)

TIR_DEFINE_TL_BUILTIN(mbarrier_wait_parity, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(mbarrier_expect_tx, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_stmatrix, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ptx_cp_async, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(annotate_producer_reg_dealloc, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(annotate_consumer_reg_alloc, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(no_set_max_nreg, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(wait_wgmma, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(pack_b16, CallEffectKind::kPure)

TIR_DEFINE_TL_BUILTIN(sync_grid, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(sync_warp, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(any_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(all_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ballot_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(ballot, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(activemask, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(syncthreads_count, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(syncthreads_and, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(syncthreads_or, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(sync_thread_partial, CallEffectKind::kOpaque)

TIR_DEFINE_TL_BUILTIN(shfl_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(shfl_xor_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(shfl_down_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(shfl_up_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(match_any_sync, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(match_all_sync, CallEffectKind::kOpaque)

TIR_DEFINE_TL_BUILTIN(atomic_add_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_add_ret_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_addx2_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_addx2_ret_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_addx4_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_addx4_ret_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_load_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_store_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_or_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_max_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_max_ret_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_min_elem_op, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(atomic_min_ret_elem_op, CallEffectKind::kOpaque)

TIR_DEFINE_TL_BUILTIN(warp_reduce_sum, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warp_reduce_max, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warp_reduce_min, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warp_reduce_bitand, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(warp_reduce_bitor, CallEffectKind::kOpaque)

TIR_DEFINE_TL_BUILTIN(__ldg, CallEffectKind::kReadState)

TIR_DEFINE_TL_BUILTIN(rng_init, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(rng_rand, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(rng_rand_float, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(device_assert, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(device_assert_with_msg, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(mma_store, CallEffectKind::kOpaque)
TIR_DEFINE_TL_BUILTIN(mma_fill, CallEffectKind::kOpaque)

} // namespace tl
} // namespace tvm

#undef TIR_DEFINE_TL_BUILTIN
#undef TL_DEFINE_BUILTIN_ACCESSOR
