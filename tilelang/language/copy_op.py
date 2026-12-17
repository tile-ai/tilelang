"""Copy operations exposed on the TileLang language surface."""

from __future__ import annotations

from typing import Any, Literal

from tvm_tirx import ir, prim, tirx
from tvm_tirx.ir import Expr, Stmt, TensorLoad, TensorRegion, TensorStore, Var

from tilelang._typing import BufferLikeType
from tilelang.language.dtypes import expr_dtype, get_tvm_dtype
from tilelang.language.tir.op import call_intrin
from tilelang.language.utils import (
    _normalize_annotations,
    buffer_region_to_tile_region,
    get_extent,
    get_tensor_strides,
)
from tilelang.utils.deprecated import deprecated
from tilelang.utils.language import (
    legalize_pairwise_extents,
    to_buffer_region,
)


def _normalize_copy_regions(
    src: BufferLikeType, dst: BufferLikeType
) -> tuple[
    TensorRegion | TensorLoad | Var,
    TensorRegion | TensorLoad | Var,
]:
    # If both sides are TensorVars, make sure their shapes are equal.
    if tirx.is_tensor_var(src) and tirx.is_tensor_var(dst):
        ir.assert_structural_equal(src.shape, dst.shape)

    src_extent = get_extent(src)
    dst_extent = get_extent(dst)

    src_is_scalar_load = src_extent is None and isinstance(src, TensorLoad)
    dst_is_scalar_load = dst_extent is None and isinstance(dst, TensorLoad)

    # copy(buffer_a[i], buffer_b[i]) where both are TensorLoad nodes:
    # lower directly to TensorStore: buffer_b[i] = buffer_a[i]
    if src_is_scalar_load and dst_is_scalar_load:
        return src, dst

    assert src_extent or dst_extent, "Can't deduce copy extents from args. Both src and dst miss extents info."
    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)

    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)

    src = to_buffer_region(src, access_type="r", extents=src_extent)
    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)
    return src, dst


# Cache eviction priority names -> integer ids used in the tile-op call
# protocol (consumed by CUDA codegen; see the CUDA dialect's copy/im2col).
EVICTION_POLICY_IDS = {"evict_normal": 0, "evict_first": 1, "evict_last": 2}


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> Expr | Stmt:
    """Copy data between memory regions.

    Args:
        src: Source memory region (TensorVar, TensorLoad, or TensorRegion)
        dst: Destination memory region (TensorVar, TensorLoad, or TensorRegion)
        coalesced_width: Width for coalesced memory access. Defaults to None.
        annotations: Additional annotations dict. Values in annotations take
            precedence over individual arguments.
        loop_layout: A parallel loop layout hint for the SIMT copy.

    Returns:
        Expr | Stmt: A ``tl.tileop.copy`` call or a direct ``TensorStore`` on the scalar fast path.
    """
    src, dst = _normalize_copy_regions(src, dst)

    ann = _normalize_annotations(annotations)

    if "coalesced_width" not in ann and coalesced_width is not None:
        ann["coalesced_width"] = coalesced_width

    if loop_layout is not None and "parallel_loop_layout" not in ann:
        ann["parallel_loop_layout"] = loop_layout

    barrier = ann.pop("barrier", None)
    if isinstance(src, TensorLoad) and isinstance(dst, TensorLoad) and not ann and barrier is None:
        value: Expr = src
        src_dt = expr_dtype(src)
        dst_dt = expr_dtype(dst)
        if src_dt != dst_dt:
            value = prim.Cast(dst_dt, src)
        return TensorStore(dst.source, list(dst.indices), value)

    args = [src, dst]
    if barrier is not None:
        args.append(barrier)
    return call_intrin("handle", ir.Op.get("tl.tileop.copy"), *args, annotations=ann)


def copy_cluster(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    dst_block: int | Expr | None = None,
    cluster_mask: int | None = None,
    remote_barrier: TensorLoad | None = None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    coalesced_width: int | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> Expr | Stmt:
    """Cluster-aware copy for TMA multicast or SM-to-SM shared-memory copy."""
    src, dst = _normalize_copy_regions(src, dst)

    ann = _normalize_annotations(annotations)
    eff_dst_block = ann.pop("dst_block", dst_block)
    if isinstance(eff_dst_block, int) and eff_dst_block == -1:
        eff_dst_block = None
    eff_barrier = ann.pop("barrier", remote_barrier)
    if "cluster_mask" not in ann and cluster_mask is not None:
        ann["cluster_mask"] = cluster_mask
    if "eviction_policy" not in ann and eviction_policy is not None:
        ann["eviction_policy"] = EVICTION_POLICY_IDS[eviction_policy]
    if "coalesced_width" not in ann and coalesced_width is not None:
        ann["coalesced_width"] = coalesced_width
    if loop_layout is not None and "parallel_loop_layout" not in ann:
        ann["parallel_loop_layout"] = loop_layout

    if eff_dst_block is not None:
        if isinstance(eff_dst_block, int):
            eff_dst_block = ir.const(eff_dst_block, "int32")
        args = [src, dst, eff_dst_block]
        if eff_barrier is not None:
            args.append(eff_barrier)
        return call_intrin("handle", ir.Op.get("tl.tileop.copy_cluster"), *args, annotations=ann)

    args = [src, dst]
    if eff_barrier is not None:
        args.append(eff_barrier)
    return call_intrin("handle", ir.Op.get("tl.tileop.copy"), *args, annotations=ann)


def async_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> Expr | Stmt:
    """Asynchronous copy primitive lowered through cp.async."""
    src, dst = _normalize_copy_regions(src, dst)
    ann = _normalize_annotations(annotations)
    if "coalesced_width" not in ann and coalesced_width is not None:
        ann["coalesced_width"] = coalesced_width
    if loop_layout is not None and "parallel_loop_layout" not in ann:
        ann["parallel_loop_layout"] = loop_layout

    if isinstance(src, TensorLoad) and isinstance(dst, TensorLoad) and not ann:
        return TensorStore(dst.source, list(dst.indices), src)

    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.async_copy"),
        src,
        dst,
        annotations=ann,
    )


def tma_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    barrier=None,
    cluster_mask: int | None = None,
    leader_scope_threads: int | None = None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
) -> Expr | Stmt:
    """TMA copy with user-managed synchronization."""
    if tirx.is_tensor_var(src) and tirx.is_tensor_var(dst):
        ir.assert_structural_equal(src.shape, dst.shape)

    src_extent = get_extent(src)
    dst_extent = get_extent(dst)

    assert src_extent or dst_extent, "Can't deduce copy extents from args. Both src and dst miss extents info."
    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)

    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)

    src = to_buffer_region(src, access_type="r", extents=src_extent)
    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)

    ann = _normalize_annotations(annotations)

    bar_expr = ann.pop("barrier", None)
    if barrier is not None:
        from .builtin import _mbar_to_buffer_load

        bar_expr = _mbar_to_buffer_load(barrier)

    if cluster_mask is not None:
        if not isinstance(cluster_mask, int) or cluster_mask <= 0:
            raise ValueError(f"cluster_mask must be a positive int bitmask, got {cluster_mask}")
        if "cluster_mask" not in ann:
            ann["cluster_mask"] = cluster_mask

    if leader_scope_threads is not None:
        if not isinstance(leader_scope_threads, int) or leader_scope_threads <= 0:
            raise ValueError(f"leader_scope_threads must be a positive int, got {leader_scope_threads}")
        if leader_scope_threads % 32 != 0:
            raise ValueError(f"leader_scope_threads must be a multiple of warp size (32), got {leader_scope_threads}")
        if "leader_scope_threads" not in ann:
            ann["leader_scope_threads"] = leader_scope_threads

    if "eviction_policy" not in ann and eviction_policy is not None:
        ann["eviction_policy"] = EVICTION_POLICY_IDS[eviction_policy]

    args = [src, dst]
    if bar_expr is not None:
        args.append(bar_expr)
    return call_intrin("handle", ir.Op.get("tl.tileop.tma_copy"), *args, annotations=ann)


_TMA_SUPPORTED_DTYPES = frozenset(
    {
        "uint8",
        "uint16",
        "uint32",
        "int32",
        "uint64",
        "int64",
        "float16",
        "float32",
        "float64",
        "bfloat16",
    }
)


def tma_gather4(
    src: Var,
    dst: Var,
    col: Expr,
    rows,
    *,
    barrier,
    swizzle=None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
):
    """Issue a TMA tile::gather4 load (sm_100a, Blackwell)."""
    if not tirx.is_tensor_var(src):
        raise TypeError("tma_gather4 src must be a TensorVar (global)")
    if not tirx.is_tensor_var(dst):
        raise TypeError("tma_gather4 dst must be a TensorVar (shared)")
    if str(src.scope()) != "global":
        raise ValueError(f"tma_gather4 src must be a global buffer, got scope={src.scope()}")
    if str(dst.scope()) not in ("shared", "shared.dyn"):
        raise ValueError(f"tma_gather4 dst must be a shared buffer, got scope={dst.scope()}")
    if len(src.shape) != 2:
        raise ValueError(f"tma_gather4 expects rank-2 global buffer, got {len(src.shape)}")
    if len(dst.shape) != 2:
        raise ValueError(f"tma_gather4 expects rank-2 shared buffer (4 x K_box), got {len(dst.shape)}")
    if src.dtype != dst.dtype:
        raise ValueError(f"tma_gather4 dtype mismatch: src={src.dtype}, dst={dst.dtype}")
    if not (isinstance(dst.shape[0], int) and dst.shape[0] == 4) and not (hasattr(dst.shape[0], "value") and int(dst.shape[0].value) == 4):
        raise ValueError(f"tma_gather4 shared tile leading dim must be 4, got {dst.shape[0]}")
    src_strides = get_tensor_strides(src)
    if src_strides:
        inner = src_strides[1]
        if not ((isinstance(inner, int) and inner == 1) or (hasattr(inner, "value") and int(inner.value) == 1)):
            raise ValueError(f"tma_gather4 requires unit innermost global stride, got {inner}")
    rows = [ir.const(row, "int32") if isinstance(row, int) else row for row in rows]
    if len(rows) != 4:
        raise ValueError(f"tma_gather4 expects exactly 4 row indices, got {len(rows)}")
    if swizzle not in (None, "none", 0):
        import warnings

        warnings.warn(
            f"tma_gather4 swizzle={swizzle!r} is deprecated; use T.annotate_layout.",
            DeprecationWarning,
            stacklevel=2,
        )

    from .builtin import _mbar_to_buffer_load

    bar_load = _mbar_to_buffer_load(barrier)

    eviction_policy_map = {"evict_normal": 0, "evict_first": 1, "evict_last": 2}
    ep = 0 if eviction_policy is None else eviction_policy_map[eviction_policy]

    K_box = dst.shape[1]
    src_region = to_buffer_region(src, access_type="r", extents=[4, K_box])
    dst_region = to_buffer_region(dst, access_type="w", extents=[4, K_box])

    ann = _normalize_annotations(annotations)
    ann["eviction_policy"] = ep
    col_expr = ir.const(col, "int32") if isinstance(col, int) else col
    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.tma_gather4"),
        src_region,
        dst_region,
        bar_load,
        col_expr,
        rows[0],
        rows[1],
        rows[2],
        rows[3],
        annotations=ann,
    )


def tma_gather4_bytes(K_box, dtype: str) -> int:
    """Transaction byte count for a 4-row gather4 of width ``K_box``."""
    if str(dtype) not in _TMA_SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype: {dtype}")
    dt = get_tvm_dtype(dtype)
    if dt.is_float4_e2m1_unpacked():
        elem_bits = 4
    else:
        elem_bits = dt.bits
    return (4 * K_box * elem_bits + 7) // 8


def tma_scatter4(
    src: Var,
    dst: Var,
    col: Expr,
    rows,
    *,
    swizzle=None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
):
    """Issue a TMA tile::scatter4 store (sm_100a, Blackwell)."""
    if not tirx.is_tensor_var(src):
        raise TypeError("tma_scatter4 src must be a TensorVar (shared)")
    if not tirx.is_tensor_var(dst):
        raise TypeError("tma_scatter4 dst must be a TensorVar (global)")
    if str(src.scope()) not in ("shared", "shared.dyn"):
        raise ValueError(f"tma_scatter4 src must be a shared buffer, got scope={src.scope()}")
    if str(dst.scope()) != "global":
        raise ValueError(f"tma_scatter4 dst must be a global buffer, got scope={dst.scope()}")
    if len(src.shape) != 2:
        raise ValueError(f"tma_scatter4 expects rank-2 shared buffer (4 x K_box), got {len(src.shape)}")
    if len(dst.shape) != 2:
        raise ValueError(f"tma_scatter4 expects rank-2 global buffer, got {len(dst.shape)}")
    if src.dtype != dst.dtype:
        raise ValueError(f"tma_scatter4 dtype mismatch: src={src.dtype}, dst={dst.dtype}")
    if not (isinstance(src.shape[0], int) and src.shape[0] == 4) and not (hasattr(src.shape[0], "value") and int(src.shape[0].value) == 4):
        raise ValueError(f"tma_scatter4 shared tile leading dim must be 4, got {src.shape[0]}")
    dst_strides = get_tensor_strides(dst)
    if dst_strides:
        inner = dst_strides[1]
        if not ((isinstance(inner, int) and inner == 1) or (hasattr(inner, "value") and int(inner.value) == 1)):
            raise ValueError(f"tma_scatter4 requires unit innermost global stride, got {inner}")
    rows = [ir.const(row, "int32") if isinstance(row, int) else row for row in rows]
    if len(rows) != 4:
        raise ValueError(f"tma_scatter4 expects exactly 4 row indices, got {len(rows)}")
    if swizzle not in (None, "none", 0):
        import warnings

        warnings.warn(
            f"tma_scatter4 swizzle={swizzle!r} is deprecated; use T.annotate_layout.",
            DeprecationWarning,
            stacklevel=2,
        )

    eviction_policy_map = {"evict_normal": 0, "evict_first": 1, "evict_last": 2}
    ep = 0 if eviction_policy is None else eviction_policy_map[eviction_policy]

    K_box = src.shape[1]
    src_region = to_buffer_region(src, access_type="r", extents=[4, K_box])
    dst_region = to_buffer_region(dst, access_type="w", extents=[4, K_box])

    ann = _normalize_annotations(annotations)
    ann["eviction_policy"] = ep
    col_expr = ir.const(col, "int32") if isinstance(col, int) else col
    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.tma_scatter4"),
        src_region,
        dst_region,
        col_expr,
        rows[0],
        rows[1],
        rows[2],
        rows[3],
        annotations=ann,
    )


def transpose(
    src: BufferLikeType,
    dst: BufferLikeType,
    annotations: dict | None = None,
) -> Expr:
    """Transpose a 2D buffer in shared memory: dst[j, i] = src[i, j]."""
    src_extent = get_extent(src)
    dst_extent = get_extent(dst)

    assert src_extent is not None, "Cannot deduce extent for transpose src."
    assert dst_extent is not None, "Cannot deduce extent for transpose dst."
    assert len(src_extent) >= 2, "Transpose requires at least 2D buffers."
    assert len(dst_extent) >= 2, "Transpose requires at least 2D buffers."

    src_region = to_buffer_region(src)
    dst_region = to_buffer_region(dst)
    src = buffer_region_to_tile_region(src_region, "r", list(src_extent))
    dst = buffer_region_to_tile_region(dst_region, "w", list(dst_extent))

    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.transpose"),
        src,
        dst,
        annotations=_normalize_annotations(annotations),
    )


def im2col_impl(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: Expr,
    c_step: Expr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
) -> Expr:
    """Shared im2col implementation behind the common and dialect wrappers."""
    ann = _normalize_annotations(annotations)
    if eviction_policy is not None and "eviction_policy" not in ann:
        ann["eviction_policy"] = EVICTION_POLICY_IDS[eviction_policy]
    img_region = to_buffer_region(img)
    col_region = to_buffer_region(col)
    img_extents = [r.extent for r in img_region.region]
    col_extents = [r.extent for r in col_region.region]
    img_region = buffer_region_to_tile_region(img_region, "r", img_extents)
    col_region = buffer_region_to_tile_region(col_region, "w", col_extents)
    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.im2col"),
        img_region,
        col_region,
        nhw_step,
        c_step,
        kernel,
        stride,
        dilation,
        pad,
        annotations=ann,
    )


def im2col(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: Expr,
    c_step: Expr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    annotations: dict | None = None,
) -> Expr:
    """Perform im2col transformation for 2D convolution."""
    return im2col_impl(img, col, nhw_step, c_step, kernel, stride, dilation, pad, annotations=annotations)


@deprecated("T.c2d_im2col", "T.im2col", "0.14.0")
def c2d_im2col(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: Expr,
    c_step: Expr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
) -> Expr:
    """Deprecated alias for :func:`im2col`."""
    return im2col_impl(
        img,
        col,
        nhw_step,
        c_step,
        kernel,
        stride,
        dilation,
        pad,
        eviction_policy,
        annotations=annotations,
    )
