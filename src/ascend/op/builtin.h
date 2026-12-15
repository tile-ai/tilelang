/*!
 * \file tl/ascend/op/builtin.h
 * \brief Ascend-specific TileLang intrinsic Ops.
 */

#ifndef TVM_TL_ASCEND_OP_BUILTIN_H_
#define TVM_TL_ASCEND_OP_BUILTIN_H_

#include "../../op/builtin.h"

namespace tvm {
namespace tl {

// Ascend-specific pass configuration keys. Their string values remain stable
// because they are part of the Python PassContext interface.
static constexpr const char *kEnableAutoSchedule = "tl.enable_auto_schedule";

/*!
 * \brief Marker op for user-declared auto-schedule conflict facts.
 *
 * One no-op marker carries both conflict polarities as statements:
 *   Evaluate(Call(tl.conflict_hint, a, b, level, cross, group, is_conflict))
 * The marker is consumed by NormalizeConflictHints before AutoSchedule.
 * Registered as `kPure` so that, when auto-schedule is disabled and the marker
 * is left unconsumed, RemoveNoOp drops it -- it never reaches codegen. It has
 * no `TLOpBuilder`: ParseOperator returns an empty TileOperator, which every
 * tile-op consumer skips via `.defined()`.
 */
TL_DLL const Op &conflict_hint();

/*!
 * \brief Ascend pipeline barrier intrinsic.
 *
 * ascend_pipe_barrier(pipe_t_string)
 *
 */
TL_DLL const Op &ascend_pipe_barrier();

// Ascend SIMD raw CCE intrinsics (T.simd.* API).
// TIR ops registered as tl.simd.<name>. Emit raw CCE intrinsics
// (vadd/vld/vst/vfcvt/...) from __clang_cce_vector_intrinsics.h.
// Fragment registers use vector_<T> types; masks are vector_bool.

// -- Mask
TL_DLL const Op &simd_pset();
TL_DLL const Op &simd_pge();
TL_DLL const Op &simd_pand();
TL_DLL const Op &simd_por();
TL_DLL const Op &simd_pxor();
TL_DLL const Op &simd_pnot();
TL_DLL const Op &simd_psel();

// -- Load / Store
TL_DLL const Op &simd_pld();
TL_DLL const Op &simd_pst();
TL_DLL const Op &simd_vld();
TL_DLL const Op &simd_vld2(); // dual-dest load (e.g. DINTLV_B16) → vec_pair
TL_DLL const Op &simd_vsts();
TL_DLL const Op &simd_vst2();
TL_DLL const Op &simd_vsstb();

// -- Binary arithmetic
TL_DLL const Op &simd_vadd();
TL_DLL const Op &simd_vaddc();
TL_DLL const Op &simd_vsubc();
TL_DLL const Op &simd_vaddcs();
TL_DLL const Op &simd_vsubcs();
TL_DLL const Op &simd_vmull();
TL_DLL const Op &simd_vlrelu();
TL_DLL const Op &simd_vprelu();
TL_DLL const Op &simd_update_mask();
TL_DLL const Op &simd_ppack();
TL_DLL const Op &simd_punpack();
TL_DLL const Op &simd_pintlv();
TL_DLL const Op &simd_pdintlv();
TL_DLL const Op &simd_vunpack();
TL_DLL const Op &simd_vusqz();
TL_DLL const Op &simd_vsub();
TL_DLL const Op &simd_vmul();
TL_DLL const Op &simd_vmula();
TL_DLL const Op &simd_vmadd();
TL_DLL const Op &simd_vaxpy();
TL_DLL const Op &simd_vdiv();
TL_DLL const Op &simd_vmax();
TL_DLL const Op &simd_vmin();
TL_DLL const Op &simd_vand();
TL_DLL const Op &simd_vor();
TL_DLL const Op &simd_vxor();
TL_DLL const Op &simd_vshl();
TL_DLL const Op &simd_vshr();

// -- Unary
TL_DLL const Op &simd_vexp();
TL_DLL const Op &simd_vln();
TL_DLL const Op &simd_vsqrt();
TL_DLL const Op &simd_vabs();
TL_DLL const Op &simd_vneg();
TL_DLL const Op &simd_vrelu();
TL_DLL const Op &simd_vnot();

// -- Broadcast
TL_DLL const Op &simd_vdup();
TL_DLL const Op &simd_vdupv(); // 5-arg vector→vector lane-N broadcast

// -- Cross-lane reduction
TL_DLL const Op &simd_vcpadd();
TL_DLL const Op &simd_vcadd();
TL_DLL const Op &simd_vcmax();
TL_DLL const Op &simd_vcmin();
TL_DLL const Op &simd_vcgadd();
TL_DLL const Op &simd_vcgmax();
TL_DLL const Op &simd_vcgmin();
TL_DLL const Op &simd_vsqz();
TL_DLL const Op &simd_dhistv2();
TL_DLL const Op &simd_chistv2();

// -- Index ramp / compare
TL_DLL const Op &simd_vci();
TL_DLL const Op &simd_vcmp();
TL_DLL const Op &simd_vcmps();

// -- Register permutation
TL_DLL const Op &simd_vintlv();
TL_DLL const Op &simd_vgatherb();
TL_DLL const Op &simd_vgather2();
TL_DLL const Op &simd_vscatter();
TL_DLL const Op &simd_vdintlv();
TL_DLL const Op &simd_pair_get();
TL_DLL const Op &simd_vpack();

// -- Type conversion
TL_DLL const Op &simd_vcvt();

// -- Special
TL_DLL const Op &simd_vsel();
TL_DLL const Op &simd_vselr();
TL_DLL const Op &simd_vmaxs();
TL_DLL const Op &simd_vmins();
TL_DLL const Op &simd_vmuls();
TL_DLL const Op &simd_vadds();
TL_DLL const Op &simd_vshls();
TL_DLL const Op &simd_vshrs();
TL_DLL const Op &simd_mem_bar();
TL_DLL const Op &simd_vexpdif();
TL_DLL const Op &simd_vabsdif();

// Ascend VMI virtual vector intrinsics (T.vmi.* API).
// TIR ops registered as tl.vmi.<name>. These mirror PTODSL's public pto.vmi
// surface.
//
// ABI notes:
// - The TIR positional operands only carry dataflow values such as
//   ptr/offset/values/mask. Python keyword-only API parameters like size,
//   to_dtype, group, pmode, and order are lowered as call annotations instead
//   of extra positional operands.
// - vload(ptr, offset) with annotations {size, stride?, block_stride?, group?}
// - vstore(values, destination_ptr, offset, mask?) with annotations
//   {stride?, block_stride?, group?}
// - create_mask(active_lanes) with annotations {size, group?}
// - vci(base) with annotations {size, order?}
// - vbrc(value) with annotations {size, group?}
// - vintlv(lhs, rhs, mask) / vdintlv(lhs, rhs, mask)
// - pair_get(pair, index) is an internal pure helper for tuple-style unpacking
//   of multi-result VMI calls.

// -- Load / Store / Predicates
TL_DLL const Op &vmi_vload();
TL_DLL const Op &vmi_vstore();
TL_DLL const Op &vmi_create_mask();

// -- Index / Broadcast / Rearrange
TL_DLL const Op &vmi_vci();
TL_DLL const Op &vmi_vbrc();
TL_DLL const Op &vmi_vintlv();
TL_DLL const Op &vmi_vdintlv();
TL_DLL const Op &vmi_vunzip();
TL_DLL const Op &vmi_vzip();
TL_DLL const Op &vmi_pair_get();

// -- Binary arithmetic / bitwise / shifts
TL_DLL const Op &vmi_vadd();
TL_DLL const Op &vmi_vsub();
TL_DLL const Op &vmi_vmul();
TL_DLL const Op &vmi_vdiv();
TL_DLL const Op &vmi_vmax();
TL_DLL const Op &vmi_vmin();
TL_DLL const Op &vmi_vand();
TL_DLL const Op &vmi_vor();
TL_DLL const Op &vmi_vxor();
TL_DLL const Op &vmi_vshl();
TL_DLL const Op &vmi_vshr();

// -- Unary / math
TL_DLL const Op &vmi_vabs();
TL_DLL const Op &vmi_vneg();
TL_DLL const Op &vmi_vrelu();
TL_DLL const Op &vmi_vexp();
TL_DLL const Op &vmi_vln();
TL_DLL const Op &vmi_vsqrt();
TL_DLL const Op &vmi_vnot();

// -- Vector-scalar arithmetic / shifts
TL_DLL const Op &vmi_vadds();
TL_DLL const Op &vmi_vmuls();
TL_DLL const Op &vmi_vmaxs();
TL_DLL const Op &vmi_vmins();
TL_DLL const Op &vmi_vshls();
TL_DLL const Op &vmi_vshrs();

// -- Compare / select / reduce / convert
TL_DLL const Op &vmi_vcmp();
TL_DLL const Op &vmi_vcmps();
TL_DLL const Op &vmi_vsel();
TL_DLL const Op &vmi_vselr();
TL_DLL const Op &vmi_vcadd();
TL_DLL const Op &vmi_vcmax();
TL_DLL const Op &vmi_vcmin();
TL_DLL const Op &vmi_vcvt();
TL_DLL const Op &vmi_vinterpret_cast();

// -- SFU / irregular / histogram
TL_DLL const Op &vmi_vexpdif();
TL_DLL const Op &vmi_vaxpy();
TL_DLL const Op &vmi_vlrelu();
TL_DLL const Op &vmi_vprelu();
TL_DLL const Op &vmi_vmull();
TL_DLL const Op &vmi_vmula();
TL_DLL const Op &vmi_vdhist();
TL_DLL const Op &vmi_vchist();
TL_DLL const Op &vmi_vgather();
TL_DLL const Op &vmi_vscatter();

/*!
 * \brief Ascend SetFlag intrinsic for pipeline synchronization.
 *
 * ascend_set_flag(hard_event_string, event_id)
 *
 */
TL_DLL const Op &ascend_set_flag();

/*!
 * \brief Ascend WaitFlag intrinsic for pipeline synchronization.
 *
 * ascend_wait_flag(hard_event_string, event_id)
 *
 */
TL_DLL const Op &ascend_wait_flag();

/*!
 * \brief Ascend thread fence intrinsic.
 *
 * ascend_threadfence()
 *
 */
TL_DLL const Op &ascend_threadfence();

/*!
 * \brief Ascend CrossCoreSetFlag intrinsic for cross-core synchronization.
 *
 * ascend_cross_core_set_flag(mode_id_string, pipe_string, flag_id)
 *
 */
TL_DLL const Op &ascend_cross_core_set_flag();

/*!
 * \brief Ascend CrossCoreWaitFlag intrinsic for cross-core synchronization.
 *
 * ascend_cross_core_wait_flag(mode_id, pipe_string, flag_id)
 *
 */
TL_DLL const Op &ascend_cross_core_wait_flag();

/*!
 * \brief Ascend DMA copy from GM to UBuf.
 *
 * ascend_copy_gm_to_ubuf(dst, src, sid, nBurst, burstLen,
 * leftPadding, rightPadding, dataSelect, l2CacheCtl,
 * burstSrcStride, burstDstStride)
 *
 */
TL_DLL const Op &ascend_copy_gm_to_ubuf();

/*!
 * \brief Ascend set padding fill value for subsequent padded MTE copies.
 *
 * ascend_set_copy_pad_value(value)
 *
 * The single argument is a typed scalar PrimExpr; its dtype selects the
 * AscendC::SetPadValue<T> template instantiation. Configures stateful hardware
 * pad value consumed by a following padded GM -> UB/L1 copy.
 *
 */
TL_DLL const Op &ascend_set_copy_pad_value();

/*!
 * \brief Ascend DMA copy from UBuf to GM.
 *
 * ascend_copy_ubuf_to_gm(dst, src, sid, burst_num, burst_len, l2_cache_ctl,
 * burst_dst_stride, burst_src_stride)
 *
 */
TL_DLL const Op &ascend_copy_ubuf_to_gm();

/*!
 * \brief Ascend DMA copy from GM to CBuf (L1).
 *
 * ascend_copy_gm_to_cbuf(dst, src, sid, loop1_src_stride, l2_cache_ctrl,
 * n_value, d_value, loop4_src_stride, smallc0_en, transpose, dst_n_value,
 * physical_dtype)
 *
 * When transpose=0 emits copy_gm_to_cbuf_multi_nd2nz (row-major → NZ).
 * When transpose!=0 emits copy_gm_to_cbuf_multi_dn2nz (col-major → NZ),
 * which transposes the N/D mapping — useful for NN matmul on Ascend.
 */
TL_DLL const Op &ascend_copy_gm_to_cbuf();

/*!
 * \brief Fill an L1 (CBuf) NZ matrix region with a scalar value.
 *
 * ascend_fill_l1(dst, byte_offset, raw_value, repeat_times, block_num,
 *                dst_gap, fill_word_bits)
 *
 * Codegen emits asc_fill_l1 at dst + byte_offset. repeat_times is the number
 * of fill iterations; block_num is the number of 32-byte blocks written by
 * each iteration; dst_gap is the number of skipped 32-byte blocks between
 * adjacent iterations. fill_word_bits selects a raw uint16_t or uint32_t
 * destination view, and raw_value carries the repeated element bit pattern.
 */
TL_DLL const Op &ascend_fill_l1();

/*!
 * \brief Ascend load from CBuf (L1) to CA (L0A).
 *
 * ascend_load_cbuf_to_ca(dst, src, mStartPosition, kStartPosition,
 * mStep, kStep, srcStride, dstStride, transpose)
 */
TL_DLL const Op &ascend_load_cbuf_to_ca();

/*!
 * \brief Ascend load from CBuf (L1) to CB (L0B).
 *
 * ascend_load_cbuf_to_cb(dst, src, mStartPosition, kStartPosition,
 * mStep, kStep, srcStride, dstStride, transpose)
 */
TL_DLL const Op &ascend_load_cbuf_to_cb();

/*!
 * \brief Ascend standalone MX scale-factor load into the L0A slot shadow of a
 *        data tile.
 *
 * ascend_load_ca_sf(dst_data_ptr, sf_ptr, x_start, y_start, x_step, y_step,
 * src_stride, dst_stride)
 *
 * `dst_data_ptr` addresses the L0A DATA tile whose MX scale slots are
 * written: the hardware keys the slot positions to that address
 * (asc_copy_l12l0a_mx consumes it in 16-byte units; codegen appends the /16).
 * x/y are the L1-source fractal coordinates of the scales, exactly as in the
 * 16-arg companion form of ascend_load_cbuf_to_ca.
 */
TL_DLL const Op &ascend_load_ca_sf();

/*!
 * \brief Ascend standalone MX scale-factor load into the L0B slot shadow of a
 *        data tile. Argument protocol mirrors ascend_load_ca_sf.
 */
TL_DLL const Op &ascend_load_cb_sf();

/*!
 * \brief Ascend copy matrix from CC (L0C) to UBuf.
 *
 * ascend_copy_matrix_cc_to_ub(dst, src, sid, n_size, m_size,
 * loop_dst_stride, loop_src_stride, dual_dst_ctl, sub_blockid, clip_relu_pre,
 * unit_flag_ctl, quant_pre, relu_pre, split_en, NZ2ND_en, quant_post,
 * relu_post, clip_relu_post, loop_enhance_en, eltwise_op, eltwise_antq_en,
 * loop_enhance_merge_en, C0_pad_en, wino_post_en, broadcast_en, NZ2DN_en)
 *
 */
TL_DLL const Op &ascend_copy_matrix_cc_to_ub();

/*!
 * \brief Ascend DMA copy from UBuf to CBuf (L1).
 *
 * ascend_copy_ubuf_to_cbuf(dst, src, sub_blockid, burst_num, burst_len,
 * src_gap, dst_gap)
 *
 */
TL_DLL const Op &ascend_copy_ubuf_to_cbuf();

/*!
 * \brief Ascend ND→NZ scatter (SimdVF) from UB ND tile to UB NZ tile.
 *
 * ascend_nd2nz_scatter(src_ub, tmp_nz_ub, rows, cols,
 *                      dst_pitch, src_dtype_str, dst_dtype_str)
 *
 */
TL_DLL const Op &ascend_nd2nz_scatter();

/*!
 * \brief Ascend post-scatter UB→L1 raw DMA with NZ-fractal stride correction.
 *
 * ascend_nd2nz_post_copy(dst_l1, src_ub, rows, cols, src_pitch, dst_pitch,
 * dtype_str)
 *
 */
TL_DLL const Op &ascend_nd2nz_post_copy();

TL_DLL const Op &ascend_copy_matrix_cc_to_gm();

/*!
 * \brief Ascend Cube MAD (matrix multiply-add) instruction.
 *
 * ascend_mad(dst, src_a, src_b, M, K, N, unit_flag_ctrl, gemv_ctrl, BTbuf_ctrl,
 * zero_Cmatrix)
 *
 */
TL_DLL const Op &ascend_mad();

/*!
 * \brief Ascend Cube block-scaled MAD (MXFP8) instruction.
 *
 * ascend_mad_mx(dst, src_a, src_b, M, K, N, unit_flag_ctrl, gemv_ctrl,
 * BTbuf_ctrl, zero_Cmatrix)
 *
 * Same arguments as ascend_mad. The per-block scale factors are read from the
 * L0A/L0B MX scale registers that must be loaded beforehand (e.g. via
 * T.copy(l1_data, l0, sf=l1_sf) which emits load_cbuf_to_ca_mx/cb_mx).
 */
TL_DLL const Op &ascend_mad_mx();

/*!
 * \brief Ascend GEMM with L1-scoped inputs (auto sub-K pipeline).
 *
 * ascend_gemm_l1(cc_ptr, cbuf_a_ptr, cbuf_b_ptr, M, K, N, tile_k_sub,
 * trans_b, clear_accum, dtype_str)
 *
 */
TL_DLL const Op &ascend_gemm_l1();

/*!
 * \brief Ascend block-scaled GEMM with L1-scoped inputs (MXFP8).
 *
 * ascend_blockscaled_gemm_l1(cc_ptr, a_ptr, b_ptr, sfa_ptr, sfb_ptr,
 * M, K, N, tile_k_sub, trans_b, clear_accum, in_dtype_str, sf_dtype_str,
 * accum_dtype_str, buf_offset, sf_k_offset, sf_nz_stride, unit_flag_ctrl)
 *
 * Uses blockscaled_gemm.h template with mad_mx instruction.
 */
TL_DLL const Op &ascend_blockscaled_gemm_l1();

/*!
 * \brief Ascend scalar GM read bypassing dcache.
 *
 * ascend_read_gm_bypass_dcache(address_of(BufferLoad))
 *
 * Replaces a scalar BufferLoad from a global buffer that has writes
 * elsewhere.  The codegen emits tl::read_gm_bypass_dcache(ptr).
 */
TL_DLL const Op &ascend_read_gm_bypass_dcache();

/*!
 * \brief Ascend scalar GM write bypassing dcache.
 *
 * ascend_write_gm_bypass_dcache(address_of(BufferLoad), value)
 *
 * Replaces a scalar BufferStore to a global buffer that has writes
 * elsewhere.  The codegen emits tl::write_gm_bypass_dcache(ptr, val).
 */
TL_DLL const Op &ascend_write_gm_bypass_dcache();

/*!
 * \brief Ascend get_buf for pipe buffer acquisition.
 *
 * ascend_get_buf(pipe_string, buf_id, mode)
 *
 */
TL_DLL const Op &ascend_get_buf();

/*!
 * \brief Ascend rls_buf for pipe buffer release.
 *
 * ascend_rls_buf(pipe_string, buf_id, mode)
 *
 */
TL_DLL const Op &ascend_rls_buf();

/*!
 * \brief Ascend set HF32 mode for fp32 matmul.
 *
 * ascend_set_hf32_mode(mode_int)
 *   mode_int: 0=disable, 1=enable nearest_zero, 2=enable nearest_even
 *
 */
TL_DLL const Op &ascend_set_hf32_mode();

/*!
 * \brief Set the preferred M/N result traversal direction for Ascend MAD.
 * ascend_set_mmad_direction(direction), where direction is "m" or "n".
 */
TL_DLL const Op &ascend_set_mmad_direction();

/*!
 * \brief Ascend arm a hardware store-mode atomic op for GM stores.
 *
 * ascend_set_atomic(op_str, typed_zero)
 *   op_str:     "add" | "max" | "min"
 *   typed_zero: a constant whose dtype selects the accumulate type T
 *               (float / half / int16 / int32 / int8 / bfloat16).
 *
 * Emits AscendC::SetAtomic{Add,Max,Min}<T>(). Arm once; subsequent L0C->GM /
 * UB->GM stores reduce into GM in hardware. Clear with
 * ascend_set_atomic_none().
 */
TL_DLL const Op &ascend_set_atomic();

/*!
 * \brief Ascend clear the store-mode atomic flag (restore plain store).
 *
 * ascend_set_atomic_none()
 */
TL_DLL const Op &ascend_set_atomic_none();

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_OP_BUILTIN_H_
