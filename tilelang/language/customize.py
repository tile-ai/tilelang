"""Some customized operations frequently used in tensor programming, exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import ir, prim, sym
from tvm_tirx.ir import Expr, Var

from tilelang._typing import BufferLikeType, DType, ShapeType
from tilelang.utils.language import bits_product, prim_expr_equal, retrieve_buffer_and_offset
from .atomic import (
    atomic_add,  # noqa: F401
    atomic_addx2,  # noqa: F401
    atomic_addx4,  # noqa: F401
    atomic_load,  # noqa: F401
    atomic_max,  # noqa: F401
    atomic_min,  # noqa: F401
    atomic_or,  # noqa: F401
    atomic_store,  # noqa: F401
)
from .builtin import access_ptr
from .dtypes import dtype as tl_dtype, int8, int32, resolve_tensor_logical_dtype
from .proxy import StridedTensor, Tensor
from .tir.op import call_extern, call_intrin
from .utils import get_tensor_elem_offset, get_tensor_strides


def dp4a(A: BufferLikeType, B: BufferLikeType, C: BufferLikeType) -> Expr:
    """Perform a four-element signed int8 dot product accumulated into int32."""
    a_dtype = tl_dtype(retrieve_buffer_and_offset(A)[0].dtype)
    b_dtype = tl_dtype(retrieve_buffer_and_offset(B)[0].dtype)
    c_dtype = tl_dtype(retrieve_buffer_and_offset(C)[0].dtype)
    if a_dtype != int8:
        raise ValueError(f"dp4a requires int8 inputs, got A.dtype='{a_dtype}'")
    if b_dtype != int8:
        raise ValueError(f"dp4a requires int8 inputs, got B.dtype='{b_dtype}'")
    if c_dtype != int32:
        raise ValueError(f"dp4a requires an int32 accumulator, got C.dtype='{c_dtype}'")
    return call_extern(
        "handle",
        "DP4A",
        access_ptr(A, "r"),
        access_ptr(B, "r"),
        access_ptr(C, "rw"),
    )


def clamp(dst: Expr, min_val: Expr, max_val: Expr) -> Expr:
    """Clamp ``dst`` between ``[min_val, max_val]``."""
    dst = prim.max(dst, min_val)
    dst = prim.min(dst, max_val)
    return dst


def reshape(src: Var, shape: ShapeType) -> Var:
    """Reshape the input tensor variable to the specified shape."""
    logical_dtype = resolve_tensor_logical_dtype(src)
    bits, src_bits = bits_product(shape, logical_dtype), bits_product(src.shape, logical_dtype)
    assert prim_expr_equal(bits, src_bits) or sym.Analyzer().can_prove_equal(bits, src_bits), (
        f"T.reshape/view shape check failed. {bits}, {src_bits}"
    )
    return Tensor(shape, logical_dtype, src.data)


def view(
    src: Var,
    shape: ShapeType | None = None,
    dtype: DType | None = None,
    strides: ShapeType | None = None,
) -> Var:
    """Return a Tensor view with an optional new shape, dtype, and explicit strides."""
    src_logical_dtype = resolve_tensor_logical_dtype(src)
    if shape is None:
        shape = src.shape
    if dtype is None:
        dtype = src_logical_dtype

    analyzer = sym.Analyzer()

    # A view must describe the same logical storage starting at the same address.
    view_bits = bits_product(shape, dtype)
    src_bits = bits_product(src.shape, src_logical_dtype)
    if not (prim_expr_equal(view_bits, src_bits) or bool(analyzer.can_prove_equal(view_bits, src_bits))):
        raise ValueError(
            f"T.view shape and dtype must preserve the logical bit count of '{src.name}': {view_bits} bits != {src_bits} bits."
        )
    elem_offset = get_tensor_elem_offset(src)
    if not (prim_expr_equal(elem_offset, 0) or bool(analyzer.can_prove_equal(elem_offset, 0))):
        raise ValueError("T.view does not support a source buffer with non-zero elem_offset.")

    if strides is None:
        src_strides = get_tensor_strides(src)
        if len(src_strides) != 0:
            if len(src_strides) != len(src.shape):
                raise ValueError(f"T.view requires explicit strides for non-contiguous buffer '{src.name}'.")
            expected_stride = 1
            for extent, stride in zip(reversed(list(src.shape)), reversed(list(src_strides))):
                extent_is_singleton = prim_expr_equal(extent, 1) or bool(analyzer.can_prove_equal(extent, 1))
                stride_is_compact = prim_expr_equal(stride, expected_stride) or bool(analyzer.can_prove_equal(stride, expected_stride))
                if not (extent_is_singleton or stride_is_compact):
                    raise ValueError(f"T.view requires explicit strides for non-contiguous buffer '{src.name}'.")
                expected_stride = expected_stride * extent
        return Tensor(shape, dtype, src.data)

    if len(strides) != len(shape):
        raise ValueError(f"T.view expected {len(shape)} strides for shape {tuple(shape)}, but got {len(strides)}.")
    for dim, stride in enumerate(strides):
        is_negative = stride < 0 if isinstance(stride, int) else analyzer.can_prove(stride < 0)
        if is_negative:
            raise ValueError(f"T.view stride at dim {dim} must be non-negative, but got {stride}.")

    return StridedTensor(shape, tuple(strides), dtype, data=src.data)


def loop_break() -> Expr:
    """Break out of the current loop."""
    return call_intrin("handle", ir.Op.get("tl.loop_break"))
