"""Scan operations exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import ir, prim, tirx
from tvm_tirx.ir import Expr

from tilelang._typing import BufferLikeType
from tilelang.language.allocate import alloc_shared
from tilelang.language.copy_op import copy
from tilelang.language.dtypes import resolve_tensor_logical_dtype
from tilelang.language.eager.builder import macro
from tilelang.language.tir.op import call_intrin
from tilelang.language.utils import _normalize_annotations
from tilelang.utils.language import _get_buffer, is_fragment, retrieve_shape, to_tile_region

_CUMSUM_OP_KEY = "tl.tileop.cumsum"
_CUMMAX_OP_KEY = "tl.tileop.cummax"


@macro
def _scan_fragment(
    src: BufferLikeType,
    dst: BufferLikeType,
    dim: int,
    reverse: bool,
    op_key: str,
    annotations: dict | None = None,
) -> None:
    src_shape = retrieve_shape(src)
    src_buffer = src if tirx.is_tensor_var(src) else _get_buffer(src)
    dtype = resolve_tensor_logical_dtype(src_buffer)
    scan_smem = alloc_shared(src_shape, dtype, "shared.dyn")
    copy(src, scan_smem)
    call_intrin(
        "handle",
        ir.Op.get(op_key),
        to_tile_region(scan_smem, access_type="r"),
        to_tile_region(scan_smem, access_type="w"),
        dim,
        reverse,
        annotations=_normalize_annotations(annotations),
    )
    copy(scan_smem, dst)


@macro
def cumsum_fragment(
    src: BufferLikeType,
    dst: BufferLikeType,
    dim: int,
    reverse: bool,
    annotations: dict | None = None,
) -> None:
    """Compute cumulative sum for fragment buffers by copying to shared memory first."""
    _scan_fragment(src, dst, dim, reverse, _CUMSUM_OP_KEY, annotations)


def _prepare_scan_args(src: BufferLikeType, dst: BufferLikeType | None, dim: int, op_name: str) -> tuple[BufferLikeType, int]:
    shape = retrieve_shape(src)
    if dim >= len(shape) or dim < -len(shape):
        raise ValueError(f"Dimension {dim} is out of bounds for buffer with shape {shape}")
    if dim < 0:
        dim = len(shape) + dim

    if dst is None:
        dst = src
    else:
        dst_shape = retrieve_shape(dst)
        if len(dst_shape) != len(shape):
            raise ValueError(f"{op_name} dst shape {dst_shape} must match src shape {shape} (rank mismatch)")
        for i in range(len(shape)):
            if not prim.expr_deep_equal(dst_shape[i], shape[i]):
                raise ValueError(f"{op_name} dst shape {dst_shape} must match src shape {shape} (dim {i} mismatch)")

    return dst, dim


# NOTE(chaofan): T.cumsum returns None if it goes to macro implementations
def cumsum(
    src: BufferLikeType,
    dst: BufferLikeType | None = None,
    dim: int = 0,
    reverse: bool = False,
    annotations: dict | None = None,
) -> Expr | None:
    """Compute the cumulative sum of ``src`` along ``dim``, writing results to ``dst``."""
    dst, dim = _prepare_scan_args(src, dst, dim, "cumsum")

    if is_fragment(src) or is_fragment(dst):
        cumsum_fragment(src, dst, dim, reverse, annotations)
        return

    return call_intrin(
        "handle",
        ir.Op.get(_CUMSUM_OP_KEY),
        to_tile_region(src, access_type="r"),
        to_tile_region(dst, access_type="w"),
        dim,
        reverse,
        annotations=_normalize_annotations(annotations),
    )


@macro
def cummax_fragment(
    src: BufferLikeType,
    dst: BufferLikeType,
    dim: int,
    reverse: bool,
    annotations: dict | None = None,
) -> None:
    """Compute cumulative maximum for fragment buffers by staging through shared memory."""
    _scan_fragment(src, dst, dim, reverse, _CUMMAX_OP_KEY, annotations)


def cummax(
    src: BufferLikeType,
    dst: BufferLikeType | None = None,
    dim: int = 0,
    reverse: bool = False,
    annotations: dict | None = None,
) -> Expr | None:
    """Compute the cumulative maximum of ``src`` along ``dim``, writing results to ``dst``."""
    dst, dim = _prepare_scan_args(src, dst, dim, "cummax")

    if is_fragment(src) or is_fragment(dst):
        cummax_fragment(src, dst, dim, reverse, annotations)
        return

    return call_intrin(
        "handle",
        ir.Op.get(_CUMMAX_OP_KEY),
        to_tile_region(src, access_type="r"),
        to_tile_region(dst, access_type="w"),
        dim,
        reverse,
        annotations=_normalize_annotations(annotations),
    )
