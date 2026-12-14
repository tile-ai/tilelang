/*!
 * \file tl/op/builtin.h
 * \brief Backend-neutral and cross-backend TileLang intrinsic Ops.
 */

#ifndef TVM_TL_OP_BUILTIN_H_
#define TVM_TL_OP_BUILTIN_H_

#include "op/tl_ops.h"
#include "operator.h"

#include <tvm/runtime/logging.h>

namespace tvm {
namespace tl {

namespace attr {

static constexpr const char *kSafeValueMap = "safe_value_map";

// Async-copy annotations shared by CUDA and ROCm lowering.
static constexpr const char *kLoopPreferAsync = "parallel_prefer_async";
static constexpr const char *kParallelAsyncWithoutAsyncCommitWait =
    "parallel_async_without_async_commit_wait";
static constexpr const char *kAsyncCopyNoImplicitCommitWait =
    "no_implicit_async_commit_wait";

// Pipeline annotation carrying an explicit mbarrier parity expression.
static constexpr const char *kPipelineMbarPhaseExpr =
    "tl.pipeline_mbar_phase_expr";

static constexpr const char *kLocalVarInit = "tl.local_var_init";
static constexpr const char *kNonRestrictParams = "tl.non_restrict_params";
static constexpr const char *kLexicalAllocScope = "lexical_alloc_scope";

// Annotation on the kernel_root region recording the SIMT thread-block
// extents requested by T.Kernel(threads=...). It is a launch hint: SIMT
// backends materialize it as threadIdx.* launch_thread scopes, other
// backends ignore it.
static constexpr const char *kLaunchThreads = "tl.launch_threads";

} // namespace attr

inline ffi::Optional<PrimExpr> GetAnnotatedMbarPhaseExpr(
    const ffi::Map<ffi::String, ffi::Any> &annotations) {
  if (auto val = annotations.Get(attr::kPipelineMbarPhaseExpr)) {
    if (auto expr = val.value().try_cast<PrimExpr>()) {
      return expr.value();
    }
    LOG(FATAL) << "Annotation `" << attr::kPipelineMbarPhaseExpr
               << "` expects a PrimExpr value, but got "
               << val.value().GetTypeKey();
  }
  return std::nullopt;
}

// Backend-neutral pass configuration and Function attribute keys.
static constexpr const char *kDebugMergeSharedMemoryAllocations =
    "tl.debug_merge_shared_memory_allocations";
static constexpr const char *kSmemAlignmentMap = "tl.smem_alignment_map";
static constexpr const char *kDisableSafeMemoryLegalize =
    "tl.disable_safe_memory_legalize";
static constexpr const char *kConfigIndexBitwidth = "tl.config_index_bitwidth";
static constexpr const char *kEnableAggressiveSharedMemoryMerge =
    "tl.enable_aggressive_shared_memory_merge";
static constexpr const char *kDisableSharedMemoryReuse =
    "tl.disable_shared_memory_reuse";
static constexpr const char *kEnableFastMath = "tl.enable_fast_math";
static constexpr const char *kEnableAsyncCopy = "tl.enable_async_copy";
static constexpr const char *kReducerForceBaseline =
    "tl.reducer_force_baseline";
static constexpr const char *kEnableReducerPlanVerbose =
    "tl.enable_reducer_plan_verbose";
static constexpr const char *kLayoutCostModel = "tl.layout_cost_model";
static constexpr const char *kEnableVectorizePlannerVerbose =
    "tl.enable_vectorize_planner_verbose";
static constexpr const char *kDisableLoopUnswitching =
    "tl.disable_loop_unswitching";
static constexpr const char *kLoopUnswitchingAllowNonTrivialElse =
    "tl.loop_unswitching_allow_non_trivial_else";
static constexpr const char *kIfStmtBindingInlineReplayableBinds =
    "tl.if_stmt_binding_inline_replayable_binds";
static constexpr const char *kStorageRewriteDetectInplace =
    "tl.storage_rewrite_detect_inplace";
static constexpr const char *kASTPrintEnable = "tl.ast_print_enable";
static constexpr const char *kLayoutVisualizationEnable =
    "tl.layout_visualization_enable";
static constexpr const char *kLayoutVisualizationFormats =
    "tl.layout_visualization_formats";
static constexpr const char *kDeviceCompileFlags = "tl.device_compile_flags";
static constexpr const char *kCUDACompiler = "tl.cuda_compiler";
/*! \brief Emit #line directives in generated C-family source from TIR locations,
 * mapping generated statements back to their Python source lines. The value is
 * a level: 0 = off (default), 1 = one directive per spanned statement, and
 * 2 or more = every emitted line is re-anchored. */
static constexpr const char *kEmitLineDirectives = "tl.emit_line_directives";
static constexpr const char *kDisableDataRaceCheck =
    "tl.disable_data_race_check";
/*! \brief Disable the buffer-initialization check.
 *
 * The check warns when a non-global-scope buffer is read before anything
 * writes it. It is enabled by default.
 */
static constexpr const char *kDisableBufferInitCheck =
    "tl.disable_buffer_init_check";
static constexpr const char *kDisableThreadStorageSync =
    "tl.disable_thread_storage_sync";
static constexpr const char *kForceLetInline = "tl.force_let_inline";
static constexpr const char *kDisableOutOfBoundWarning =
    "tl.disable_out_of_bound_warning";
static constexpr const char *kEnableDumpIR = "tl.enable_dump_ir";
static constexpr const char *kDumpIRDir = "tl.dump_ir_path";
static constexpr const char *kPassProfile = "tl.pass_profile";
static constexpr const char *kPassProfileThresholdMs =
    "tl.pass_profile_threshold_ms";

// ---------------------------------------------------------------------------
// TileLang-owned replacements for ops removed from tvm-tirx core builtins
// ---------------------------------------------------------------------------

/*!
 * \brief Lowered 5-arg access pointer:
 *        tvm_access_ptr(type_annotation, data, offset, extent, rw_mask)
 */
TL_DLL const Op &tvm_access_ptr();

/*!
 * \brief Pure type annotation marker op; TypeAnnotation(ty) produces a PrimExpr
 *        whose `.ty()` is `ty`.
 */
TL_DLL const Op &type_annotation();

inline PrimExpr TypeAnnotation(const PrimType &ty,
                               Location loc = UnknownLoc()) {
  return Call(ty, type_annotation(), {}, std::nullopt, {}, loc)
      .as_or_throw<PrimExpr>();
}

TL_DLL const Op &ptx_commit_group();
TL_DLL const Op &ptx_wait_group();
TL_DLL const Op &ptx_cp_async_barrier();
TL_DLL const Op &ptx_init_barrier_thread_count();
TL_DLL const Op &ptx_arrive_barrier();
TL_DLL const Op &ptx_arrive_barrier_expect_tx();
TL_DLL const Op &ptx_wait_barrier();
TL_DLL const Op &ptx_cp_async_bulk();
TL_DLL const Op &ptx_ldmatrix();
TL_DLL const Op &ptx_mma();
TL_DLL const Op &ptx_mma_sp();
TL_DLL const Op &ptx_ldg32();
TL_DLL const Op &create_barriers();

// ---------------------------------------------------------------------------
// Backend-neutral TileLang intrinsic ops
// ---------------------------------------------------------------------------

/*!
 * \brief Call a TVM-FFI packed function with an existing argument array and
 * result slot.
 *
 * tvm_ffi_call_with_result(func_name, args, num_args, result)
 */
TL_DLL const Op &tvm_ffi_call_with_result();

/*!
 * \brief TileLang intrinsic for carrying pointer access metadata in frontend.
 *
 * access_ptr(base_load, extent, rw_mask)
 */
TL_DLL const Op &access_ptr();

/*!
 * \brief Tile memory region descriptor: a transport-only bridge that carries
 * a TensorRegion (plus an access mask) through Call args.
 *
 * region(TensorLoad(tensor, [min_0, ..., min_{n-1}]), access_mask,
 *        extent_0, ..., extent_{n-1})
 */
TL_DLL const Op &region();

/*!
 * \brief Placeholder for the thread index along one launch axis.
 *
 * int32 launch_thread_idx(axis)
 */
TL_DLL const Op &launch_thread_idx();

// Packed x2 element-wise math (float32x2, bfloat16x2, float16x2)
TL_DLL const Op &add2();
TL_DLL const Op &sub2();
TL_DLL const Op &mul2();
TL_DLL const Op &fma2();
TL_DLL const Op &max2();
TL_DLL const Op &min2();
TL_DLL const Op &abs2();

// Cross-backend NaN-propagating min/max (registered in cuda/op/builtin.cc;
// declared here so backend/common/op/reduce.h avoids a header dependency on
// cuda/op/builtin.h).
TL_DLL const Op &max_nan();
TL_DLL const Op &min_nan();
TL_DLL const Op &max2_nan();
TL_DLL const Op &min2_nan();

// Historical PTX-named IR markers shared by CUDA and ROCm lowerings.
TL_DLL const Op &mbarrier_wait_parity();
TL_DLL const Op &mbarrier_expect_tx();
TL_DLL const Op &ptx_stmatrix();
TL_DLL const Op &ptx_cp_async();
TL_DLL const Op &pack_b16();
TL_DLL const Op &annotate_producer_reg_dealloc();
TL_DLL const Op &annotate_consumer_reg_alloc();
TL_DLL const Op &no_set_max_nreg();
TL_DLL const Op &wait_wgmma();
TL_DLL const Op &sync_grid();
TL_DLL const Op &sync_warp();

// RNG ops.
TL_DLL const Op &rng_init();
TL_DLL const Op &rng_rand();
TL_DLL const Op &rng_rand_float();

// Device assert ops.
TL_DLL const Op &device_assert();
TL_DLL const Op &device_assert_with_msg();

// Warp-vote & block barrier ops.
TL_DLL const Op &any_sync();
TL_DLL const Op &all_sync();
TL_DLL const Op &ballot_sync();
TL_DLL const Op &ballot();
TL_DLL const Op &activemask();
TL_DLL const Op &syncthreads_count();
TL_DLL const Op &syncthreads_and();
TL_DLL const Op &syncthreads_or();

// Warp shuffle & match ops.
TL_DLL const Op &shfl_sync();
TL_DLL const Op &shfl_xor_sync();
TL_DLL const Op &shfl_down_sync();
TL_DLL const Op &shfl_up_sync();
TL_DLL const Op &match_any_sync();
TL_DLL const Op &match_all_sync();

// Loop break marker.
TL_DLL const Op &loop_break();

// Element-wise atomic intrinsics.
TL_DLL const Op &atomic_add_elem_op();
TL_DLL const Op &atomic_add_ret_elem_op();
TL_DLL const Op &atomic_addx2_elem_op();
TL_DLL const Op &atomic_addx2_ret_elem_op();
TL_DLL const Op &atomic_addx4_elem_op();
TL_DLL const Op &atomic_addx4_ret_elem_op();
TL_DLL const Op &atomic_load_elem_op();
TL_DLL const Op &atomic_store_elem_op();
TL_DLL const Op &atomic_or_elem_op();
TL_DLL const Op &atomic_max_elem_op();
TL_DLL const Op &atomic_max_ret_elem_op();
TL_DLL const Op &atomic_min_elem_op();
TL_DLL const Op &atomic_min_ret_elem_op();

// Warp reduction intrinsics.
TL_DLL const Op &warp_reduce_sum();
TL_DLL const Op &warp_reduce_max();
TL_DLL const Op &warp_reduce_min();
TL_DLL const Op &warp_reduce_bitand();
TL_DLL const Op &warp_reduce_bitor();

// Read-only cache load (__ldg).
TL_DLL const Op &__ldg();

// MMA fragment store/fill intrinsics (removed from core tvm-tirx builtins).
TL_DLL const Op &mma_store();
TL_DLL const Op &mma_fill();

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_BUILTIN_H_
