"""CUDA-specific low-level TIR language operators."""

from __future__ import annotations

from tvm_tirx import ir
from tvm_tirx.ir import IntImm, StringImm

from tilelang.language.tir.exports import CUDA_ONLY_TIR_EXPORTS, SHARED_LEGACY_TIR_EXPORTS
from tilelang.language.tir.ir import (
    _dtype_forward,
    _op_wrapper,
    ptx_arrive_barrier as ptx_arrive_barrier,
    ptx_arrive_barrier_expect_tx as ptx_arrive_barrier_expect_tx,
    ptx_commit_group as ptx_commit_group,
    ptx_cp_async as ptx_cp_async,
    ptx_cp_async_barrier as ptx_cp_async_barrier,
    ptx_init_barrier_thread_count as ptx_init_barrier_thread_count,
    ptx_wait_group as ptx_wait_group,
)
from tilelang.language.tir.op import call_intrin as _call_intrin


@_dtype_forward
def mma_store(dtype, m, n, dst_ptr, src_ptr, src_offset, dst_stride):
    """TileLang intrinsic for storing MMA accumulator registers to memory."""
    return _call_intrin(dtype, "tl.mma_store", m, n, dst_ptr, src_ptr, src_offset, dst_stride)


@_dtype_forward
def ptx_cp_async_bulk(dtype, dst_shared, dst_offset, src_global, src_offset, size, barrier_id):
    """TileLang intrinsic for PTX cp.async.bulk copy."""
    return _call_intrin(dtype, "tl.ptx_cp_async_bulk", dst_shared, dst_offset, src_global, src_offset, size, barrier_id)


@_dtype_forward
def ptx_mma(
    dtype,
    shape,
    A_layout,
    B_layout,
    A_dtype,
    B_dtype,
    C_dtype,
    multiplicand_a,
    a_index,
    multiplicand_b,
    b_index,
    accumulator,
    c_index,
    saturate,
    *extra,
):
    """TileLang intrinsic for dense tensor core PTX MMA instructions."""
    return _call_intrin(
        dtype,
        "tl.ptx_mma",
        shape,
        A_layout,
        B_layout,
        A_dtype,
        B_dtype,
        C_dtype,
        multiplicand_a,
        a_index,
        multiplicand_b,
        b_index,
        accumulator,
        c_index,
        saturate,
        *extra,
    )


@_op_wrapper
def ptx_wait_barrier(barrier_id):
    """TileLang intrinsic for waiting on a PTX mbarrier."""
    return _call_intrin("void", "tl.ptx_wait_barrier", barrier_id)


@_dtype_forward
def ptx_mma_sp(
    dtype,
    shape,
    A_layout,
    B_layout,
    A_dtype,
    B_dtype,
    C_dtype,
    multiplicand_a,
    a_index,
    multiplicand_b,
    b_index,
    accumulator,
    c_index,
    metadata,
    meta_index,
    sparse_selector,
    saturate,
):
    """TileLang intrinsic for sparse tensor core PTX MMA instructions."""
    return _call_intrin(
        dtype,
        "tl.ptx_mma_sp",
        shape,
        A_layout,
        B_layout,
        A_dtype,
        B_dtype,
        C_dtype,
        multiplicand_a,
        a_index,
        multiplicand_b,
        b_index,
        accumulator,
        c_index,
        metadata,
        meta_index,
        sparse_selector,
        saturate,
    )


@_dtype_forward
def ptx_mma_block_scale(
    accum_dtype,
    shape,
    A_layout,
    B_layout,
    kind,
    scale_vec_size,
    A_dtype,
    B_dtype,
    scale_type,
    multiplicand_a,
    a_index,
    multiplicand_b,
    b_index,
    accumulator,
    c_index,
    scale_a,
    scale_b,
    scale_a_byte_id=0,
    scale_a_thread_id=0,
    scale_b_byte_id=0,
    scale_b_thread_id=0,
):
    """TileLang intrinsic for SM120a warp-level NVF4 block-scaled MMA."""

    def _selector_value(value):
        return IntImm("int32", value) if isinstance(value, int) else value

    return _call_intrin(
        accum_dtype,
        ir.Op.get("tl.ptx_mma_block_scale"),
        StringImm(str(accum_dtype)),
        StringImm(str(shape)),
        StringImm(str(A_layout)),
        StringImm(str(B_layout)),
        StringImm(str(kind)),
        IntImm("int32", scale_vec_size),
        StringImm(str(A_dtype)),
        StringImm(str(B_dtype)),
        StringImm(str(scale_type)),
        multiplicand_a,
        a_index,
        multiplicand_b,
        b_index,
        accumulator,
        c_index,
        scale_a,
        scale_b,
        _selector_value(scale_a_byte_id),
        _selector_value(scale_a_thread_id),
        _selector_value(scale_b_byte_id),
        _selector_value(scale_b_thread_id),
    )


@_dtype_forward
def ptx_wgmma_ss(
    dtype,
    wgmma_prefix,
    a_is_k_major,
    b_is_k_major,
    a_dtype_abbrv,
    b_dtype_abbrv,
    accum_dtype_abbrv,
    A_desc,
    A_offset,
    B_desc,
    B_offset,
    C_data,
    C_offset,
    scale_out,
    scale_in_a,
    scale_in_b,
):
    """TileLang intrinsic for Hopper WGMMA SS instructions."""
    return _call_intrin(
        dtype,
        ir.Op.get("tl.ptx_wgmma_ss"),
        wgmma_prefix,
        a_is_k_major,
        b_is_k_major,
        a_dtype_abbrv,
        b_dtype_abbrv,
        accum_dtype_abbrv,
        A_desc,
        A_offset,
        B_desc,
        B_offset,
        C_data,
        C_offset,
        scale_out,
        scale_in_a,
        scale_in_b,
    )


@_dtype_forward
def ptx_wgmma_rs(
    dtype,
    wgmma_prefix,
    b_is_k_major,
    a_dtype_abbrv,
    b_dtype_abbrv,
    accum_dtype_abbrv,
    A_buf,
    A_offset,
    B_desc,
    B_offset,
    C_data,
    C_offset,
    scale_out,
    scale_in_a,
    scale_in_b,
):
    return _call_intrin(
        dtype,
        ir.Op.get("tl.ptx_wgmma_rs"),
        wgmma_prefix,
        b_is_k_major,
        a_dtype_abbrv,
        b_dtype_abbrv,
        accum_dtype_abbrv,
        A_buf,
        A_offset,
        B_desc,
        B_offset,
        C_data,
        C_offset,
        scale_out,
        scale_in_a,
        scale_in_b,
    )


@_dtype_forward
def ptx_wgmma_sp_ss(
    dtype,
    wgmma_prefix,
    a_is_k_major,
    b_is_k_major,
    a_dtype_abbrv,
    b_dtype_abbrv,
    accum_dtype_abbrv,
    A_desc,
    A_offset,
    E_data,
    E_offset,
    sparse_selector,
    B_desc,
    B_offset,
    C_data,
    C_offset,
    scale_out,
    scale_in_a,
    scale_in_b,
):
    return _call_intrin(
        dtype,
        ir.Op.get("tl.ptx_wgmma_sp_ss"),
        wgmma_prefix,
        a_is_k_major,
        b_is_k_major,
        a_dtype_abbrv,
        b_dtype_abbrv,
        accum_dtype_abbrv,
        A_desc,
        A_offset,
        E_data,
        E_offset,
        sparse_selector,
        B_desc,
        B_offset,
        C_data,
        C_offset,
        scale_out,
        scale_in_a,
        scale_in_b,
    )


@_dtype_forward
def ptx_wgmma_sp_rs(
    dtype,
    wgmma_prefix,
    b_is_k_major,
    a_dtype_abbrv,
    b_dtype_abbrv,
    accum_dtype_abbrv,
    A_buf,
    A_offset,
    E_buf,
    E_offset,
    sparse_selector,
    B_desc,
    B_offset,
    C_data,
    C_offset,
    scale_out,
    scale_in_a,
    scale_in_b,
):
    return _call_intrin(
        dtype,
        ir.Op.get("tl.ptx_wgmma_sp_rs"),
        wgmma_prefix,
        b_is_k_major,
        a_dtype_abbrv,
        b_dtype_abbrv,
        accum_dtype_abbrv,
        A_buf,
        A_offset,
        E_buf,
        E_offset,
        sparse_selector,
        B_desc,
        B_offset,
        C_data,
        C_offset,
        scale_out,
        scale_in_a,
        scale_in_b,
    )


@_dtype_forward
def ptx_tcgen05_mma_ss(
    kind_dtype,
    desc_a,
    A_offset,
    desc_b,
    B_offset,
    C_ptr,
    C_offset,
    desc_val,
    scale_out,
    mask0,
    mask1,
    mask2,
    mask3,
    enable_ws=False,
    enable_2cta=False,
    ws=None,
    warp_specialized=None,
    variant=None,
):
    """TileLang intrinsic for tcgen05.mma shared-memory x shared-memory instructions."""
    if ws is not None:
        enable_ws = bool(ws)
    if warp_specialized is not None:
        enable_ws = bool(warp_specialized)
    if variant is not None:
        if isinstance(variant, str):
            v = variant.lower()
            if v in ("ws", "warp_specialized", "warp-specialized"):
                enable_ws = True
            elif v in ("default", "std", "ss"):
                enable_ws = False
            else:
                raise ValueError(f"ptx_tcgen05_mma_ss: unknown variant: {variant}")
        else:
            enable_ws = bool(variant)

    return _call_intrin(
        "handle",
        ir.Op.get("tl.ptx_tcgen05_mma_ss"),
        kind_dtype,
        desc_a,
        A_offset,
        desc_b,
        B_offset,
        C_ptr,
        C_offset,
        desc_val,
        scale_out,
        mask0,
        mask1,
        mask2,
        mask3,
        enable_ws,
        enable_2cta,
    )


@_dtype_forward
def ptx_tcgen05_mma_ts(
    kind_dtype,
    A_ptr,
    A_offset,
    desc_b,
    B_offset,
    C_ptr,
    C_offset,
    desc_val,
    scale_out,
    mask0,
    mask1,
    mask2,
    mask3,
    enable_2cta=False,
):
    """TileLang intrinsic for tcgen05.mma tensor-memory x shared-memory instructions."""
    return _call_intrin(
        "handle",
        ir.Op.get("tl.ptx_tcgen05_mma_ts"),
        kind_dtype,
        A_ptr,
        A_offset,
        desc_b,
        B_offset,
        C_ptr,
        C_offset,
        desc_val,
        scale_out,
        mask0,
        mask1,
        mask2,
        mask3,
        enable_2cta,
    )


@_dtype_forward
def ptx_tcgen05_mma_blockscaled_ss(
    kind_dtype,
    desc_a,
    A_offset,
    desc_b,
    B_offset,
    C_ptr,
    C_offset,
    desc_val,
    scale_out,
    sfa_ptr,
    sfa_offset,
    sfb_ptr,
    sfb_offset,
    reserved0=0,
    reserved1=0,
    enable_2cta=False,
):
    """TileLang intrinsic for tcgen05.mma block-scaled (mxf8f6f4.block_scale) instructions."""
    return _call_intrin(
        "handle",
        ir.Op.get("tl.ptx_tcgen05_mma_blockscaled_ss"),
        kind_dtype,
        desc_a,
        A_offset,
        desc_b,
        B_offset,
        C_ptr,
        C_offset,
        desc_val,
        scale_out,
        sfa_ptr,
        sfa_offset,
        sfb_ptr,
        sfb_offset,
        reserved0,
        reserved1,
        enable_2cta,
    )


@_dtype_forward
def mma_fill(dtype, local_size, local_ptr, offset):
    """TileLang intrinsic for zero-initializing an MMA accumulation register."""
    return _call_intrin(dtype, "tl.mma_fill", local_size, local_ptr, offset)


@_dtype_forward
def ptx_ldmatrix(trans, num, src_access_ptr, dst_access_ptr):
    """TileLang intrinsic for PTX ldmatrix from shared memory."""
    return _call_intrin(
        "handle",
        ir.Op.get("tl.ptx_ldmatrix"),
        trans,
        num,
        src_access_ptr,
        dst_access_ptr,
    )


@_op_wrapper
def ptx_fence_barrier_init():
    """TileLang intrinsic for PTX fence barrier initialization."""
    return _call_intrin("handle", ir.Op.get("tl.ptx_fence_barrier_init"))


__all__ = tuple(sorted(CUDA_ONLY_TIR_EXPORTS | SHARED_LEGACY_TIR_EXPORTS))
