"""Atomic operations exposed on the TileLang language surface."""

from __future__ import annotations

import tvm_ffi
from tvm_tirx import ir, tirx
from tvm_tirx.ir import Expr, Var

from tilelang._typing import BufferLikeType
from tilelang.language.builtin import access_ptr
from tilelang.language.dtypes import expr_dtype
from tilelang.language.frame import get_let_value, has_let_value
from tilelang.language.tir.op import call_intrin
from tilelang.language.utils import _normalize_annotations, get_extent
from tilelang.utils.language import legalize_pairwise_extents, to_buffer_region

_MEMORY_ORDER_ID_MAP = {
    "relaxed": 0,
    "consume": 1,
    "acquire": 2,
    "release": 3,
    "acq_rel": 4,
    "seq_cst": 5,
}

_ATOMIC_LOAD_MEMORY_ORDERS = frozenset({"relaxed", "consume", "acquire", "seq_cst"})
_ATOMIC_STORE_MEMORY_ORDERS = frozenset({"relaxed", "release", "seq_cst"})


def _vector_atomic_return_dtype(dst: BufferLikeType | Var, lanes: int) -> tvm_ffi.dtype:
    if isinstance(dst, Var) and not tirx.is_tensor_var(dst) and has_let_value(dst):
        dst = get_let_value(dst)
    buffer = dst if tirx.is_tensor_var(dst) else dst.source
    return buffer.dtype.with_lanes(lanes)


def _get_memory_order_id(operation: str, memory_order: str, valid_orders: frozenset[str]) -> int:
    if memory_order not in valid_orders:
        raise ValueError(f"{operation} does not support memory_order={memory_order!r}; expected one of {sorted(valid_orders)}")
    return _MEMORY_ORDER_ID_MAP[memory_order]


def atomic_max(
    dst: BufferLikeType,
    value: Expr,
    memory_order: str | None = None,
    return_prev: bool = False,
    annotations: dict | None = None,
) -> Expr:
    """Perform an atomic maximum on the value stored at ``dst`` with an optional memory-order."""
    src_extent = get_extent(value)
    dst_extent = get_extent(dst)
    ann = _normalize_annotations(annotations)

    if dst_extent is None and src_extent is None:
        return_type = expr_dtype(dst) if return_prev else "handle"
        atomic_max_op = ir.Op.get("tl.atomic_max_ret_elem_op") if return_prev else ir.Op.get("tl.atomic_max_elem_op")
        memory_order_id = _MEMORY_ORDER_ID_MAP[memory_order] if memory_order else 0

        return call_intrin(
            return_type,
            atomic_max_op,
            access_ptr(dst, "rw"),
            value,
            memory_order_id,
            annotations=ann,
        )

    if tirx.is_tensor_var(dst) and tirx.is_tensor_var(value):
        ir.assert_structural_equal(dst.shape, value.shape)

    assert src_extent or dst_extent, "Can't deduce atomicmax extents from args"

    if src_extent:
        value = to_buffer_region(value, access_type="r", extents=src_extent)

    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)
    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)

    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)

    if return_prev:
        raise NotImplementedError("return_prev is not supported for tile-region-based atomic operations")

    if memory_order is not None:
        ann["memory_order"] = _MEMORY_ORDER_ID_MAP[memory_order]

    return call_intrin("handle", ir.Op.get("tl.tileop.atomicmax"), value, dst, annotations=ann)


def atomic_min(
    dst: BufferLikeType,
    value: Expr,
    memory_order: str | None = None,
    return_prev: bool = False,
    annotations: dict | None = None,
) -> Expr:
    """Atomically update the value at ``dst`` to the minimum of its current value and ``value``."""
    src_extent = get_extent(value)
    dst_extent = get_extent(dst)
    ann = _normalize_annotations(annotations)

    if dst_extent is None and src_extent is None:
        return_type = expr_dtype(dst) if return_prev else "handle"
        atomic_min_op = ir.Op.get("tl.atomic_min_ret_elem_op") if return_prev else ir.Op.get("tl.atomic_min_elem_op")
        memory_order_id = _MEMORY_ORDER_ID_MAP[memory_order] if memory_order else 0

        return call_intrin(
            return_type,
            atomic_min_op,
            access_ptr(dst, "rw"),
            value,
            memory_order_id,
            annotations=ann,
        )

    if tirx.is_tensor_var(dst) and tirx.is_tensor_var(value):
        ir.assert_structural_equal(dst.shape, value.shape)

    assert src_extent or dst_extent, "Can't deduce atomicmin extents from args"

    if src_extent:
        value = to_buffer_region(value, access_type="r", extents=src_extent)

    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)
    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)

    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)

    if return_prev:
        raise NotImplementedError("return_prev is not supported for tile-region-based atomic operations")

    if memory_order is not None:
        ann["memory_order"] = _MEMORY_ORDER_ID_MAP[memory_order]

    return call_intrin("handle", ir.Op.get("tl.tileop.atomicmin"), value, dst, annotations=ann)


def atomic_add(
    dst: BufferLikeType,
    value: Expr,
    memory_order: str | None = None,
    return_prev: bool = False,
    annotations: dict | None = None,
) -> Expr:
    """Atomically add ``value`` into ``dst``, returning a handle or the previous value."""
    src_extent = get_extent(value)
    dst_extent = get_extent(dst)
    ann = _normalize_annotations(annotations)

    if dst_extent is None and src_extent is None:
        atomic_add_op = ir.Op.get("tl.atomic_add_ret_elem_op") if return_prev else ir.Op.get("tl.atomic_add_elem_op")
        return_type = expr_dtype(dst) if return_prev else "handle"

        if memory_order is None:
            return call_intrin(return_type, atomic_add_op, access_ptr(dst, "rw"), value, annotations=ann)
        return call_intrin(
            return_type,
            atomic_add_op,
            access_ptr(dst, "rw"),
            value,
            _MEMORY_ORDER_ID_MAP[memory_order],
            annotations=ann,
        )

    if tirx.is_tensor_var(dst) and tirx.is_tensor_var(value):
        ir.assert_structural_equal(dst.shape, value.shape)

    assert src_extent or dst_extent, "Can't deduce atomicadd extents from args"

    if src_extent:
        value = to_buffer_region(value, access_type="r", extents=src_extent)

    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)
    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)

    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)

    if return_prev:
        raise NotImplementedError("return_prev is not supported for tile-region-based atomic operations")

    if memory_order is not None:
        ann["memory_order"] = _MEMORY_ORDER_ID_MAP[memory_order]

    return call_intrin("handle", ir.Op.get("tl.tileop.atomicadd"), value, dst, annotations=ann)


def atomic_addx2(dst: BufferLikeType, value: BufferLikeType, return_prev: bool = False) -> Expr:
    """Perform an atomic addition operation with double-width operands."""
    atomic_addx2_op = ir.Op.get("tl.atomic_addx2_ret_elem_op") if return_prev else ir.Op.get("tl.atomic_addx2_elem_op")
    return_type = _vector_atomic_return_dtype(dst, 2) if return_prev else "handle"
    return call_intrin(return_type, atomic_addx2_op, access_ptr(dst, "rw"), access_ptr(value, "r"))


def atomic_addx4(dst: BufferLikeType, value: BufferLikeType, return_prev: bool = False) -> Expr:
    """Perform an atomic addition operation with quad-width operands."""
    atomic_addx4_op = ir.Op.get("tl.atomic_addx4_ret_elem_op") if return_prev else ir.Op.get("tl.atomic_addx4_elem_op")
    return_type = _vector_atomic_return_dtype(dst, 4) if return_prev else "handle"
    return call_intrin(return_type, atomic_addx4_op, access_ptr(dst, "rw"), access_ptr(value, "r"))


def atomic_load(src: BufferLikeType, memory_order: str = "seq_cst") -> Expr:
    """Load a value from ``src`` using the specified atomic memory ordering."""
    return call_intrin(
        expr_dtype(src),
        ir.Op.get("tl.atomic_load_elem_op"),
        access_ptr(src, "r"),
        _get_memory_order_id("atomic_load", memory_order, _ATOMIC_LOAD_MEMORY_ORDERS),
    )


def atomic_store(dst: BufferLikeType, src: Expr, memory_order: str = "seq_cst") -> Expr:
    """Perform an atomic store of ``src`` into ``dst`` with the given memory ordering."""
    return call_intrin(
        "handle",
        ir.Op.get("tl.atomic_store_elem_op"),
        access_ptr(dst, "w"),
        src,
        _get_memory_order_id("atomic_store", memory_order, _ATOMIC_STORE_MEMORY_ORDERS),
    )


def atomic_or(dst: BufferLikeType, value: Expr, memory_order: str | None = None) -> Expr:
    """Atomically bitwise-or an integer scalar address."""
    if get_extent(dst) is not None or get_extent(value) is not None:
        raise NotImplementedError("atomic_or currently supports scalar addresses only")
    memory_order_id = _MEMORY_ORDER_ID_MAP[memory_order] if memory_order else 0
    return call_intrin(
        "handle",
        ir.Op.get("tl.atomic_or_elem_op"),
        access_ptr(dst, "rw"),
        value,
        memory_order_id,
    )
