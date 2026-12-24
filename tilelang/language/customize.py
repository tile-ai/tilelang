"""Some customized operations frequently used in tensor programming, exposed on the TileLang language surface."""

from __future__ import annotations
from tilelang._typing import ShapeType, DType, BufferLikeType
import tilelang.language as T
from tvm import arith, tirx
from tvm.tirx import PrimExpr, Buffer, op
from tvm.tirx.script.builder import buffer as _tir_buffer
from tilelang.utils.language import bits_product, prim_expr_equal, retrieve_buffer_and_offset
from .atomic import atomic_max, atomic_min, atomic_add, atomic_addx2, atomic_addx4, atomic_load, atomic_or, atomic_store  # noqa: F401


def dp4a(A: BufferLikeType, B: BufferLikeType, C: BufferLikeType) -> PrimExpr:
    """Perform a four-element signed int8 dot product accumulated into int32.

    Args:
        A: First int8 input buffer.
        B: Second int8 input buffer.
        C: Int32 accumulator buffer.

    Returns:
        Handle to the DP4A operation.

    Raises:
        ValueError: If A or B is not int8, or C is not int32.
    """
    a_dtype = T.dtype(retrieve_buffer_and_offset(A)[0].dtype)
    b_dtype = T.dtype(retrieve_buffer_and_offset(B)[0].dtype)
    c_dtype = T.dtype(retrieve_buffer_and_offset(C)[0].dtype)
    if a_dtype != T.int8:
        raise ValueError(f"dp4a requires int8 inputs, got A.dtype='{a_dtype}'")
    if b_dtype != T.int8:
        raise ValueError(f"dp4a requires int8 inputs, got B.dtype='{b_dtype}'")
    if c_dtype != T.int32:
        raise ValueError(f"dp4a requires an int32 accumulator, got C.dtype='{c_dtype}'")
    return T.call_extern(
        "handle",
        "DP4A",
        T.access_ptr(A, "r"),
        T.access_ptr(B, "r"),
        T.access_ptr(C, "rw"),
    )


def clamp(dst: PrimExpr, min_val: PrimExpr, max_val: PrimExpr) -> PrimExpr:
    """Clamps the input value dst between [min_val, max_val]

    Equivalent to ``T.min(T.max(dst, min_val), max_val)``. NaN behavior follows
    the target's min/max operations without additional checks.

    Args:
        dst: Input value to be clamped
        min_val: Minimum value
        max_val: Maximum value

    Returns:
        Value clamped to the specified range
    """
    dst = T.max(dst, min_val)  # Ensure value is not less than minimum
    dst = T.min(dst, max_val)  # Ensure value is not greater than maximum
    return dst


def _is_expr_equal(lhs: PrimExpr | int, rhs: PrimExpr | int, analyzer: arith.Analyzer) -> bool:
    """Compare integer or PrimExpr values using structural equality and arithmetic proving."""
    if isinstance(lhs, int) and isinstance(rhs, int):
        return lhs == rhs
    if isinstance(lhs, int) and not (-(1 << 31) <= lhs < (1 << 31)):
        lhs = tirx.IntImm("int64", lhs)
    if isinstance(rhs, int) and not (-(1 << 31) <= rhs < (1 << 31)):
        rhs = tirx.IntImm("int64", rhs)
    return prim_expr_equal(lhs, rhs) or bool(analyzer.can_prove_equal(lhs, rhs))


def _simplify_stride(expr: PrimExpr | int, analyzer: arith.Analyzer) -> PrimExpr | int:
    """Simplify a computed stride expression while preserving int and int64 literals."""
    if isinstance(expr, int):
        return expr
    simplified = analyzer.simplify(expr)
    if isinstance(simplified, tirx.IntImm) and simplified.dtype == "int32":
        return int(simplified.value)
    return simplified


def _is_negative_expr(expr: PrimExpr | int, analyzer: arith.Analyzer) -> bool:
    """Return True when an integer or PrimExpr is provably negative."""
    if isinstance(expr, int):
        return expr < 0
    return bool(analyzer.can_prove(expr < 0))


def _compute_reshape_strides(
    src: Buffer,
    target_shape: tuple[PrimExpr | int, ...],
    analyzer: arith.Analyzer,
) -> tuple[PrimExpr | int, ...]:
    """Compute zero-copy view strides for ``T.reshape`` or raise ``ValueError``."""
    from tilelang.language.eager.utils import construct_strides

    for dim, extent in enumerate(target_shape):
        if _is_negative_expr(extent, analyzer):
            raise ValueError(f"T.reshape shape at dim {dim} must be non-negative, but got {extent}.")

    if len(src.strides) == 0:
        return construct_strides(target_shape)

    if len(src.strides) != len(src.shape):
        raise ValueError(f"T.reshape expected {len(src.shape)} strides on source buffer '{src.name}', but got {len(src.strides)}.")

    if any(_is_expr_equal(dim, 0, analyzer) for dim in src.shape):
        return construct_strides(target_shape)

    # Collapse contiguous non-singleton source axes (inner-to-outer) into
    # (block_numel, base_stride) chunks; singleton axes impose no stride constraint.
    blocks: list[tuple[PrimExpr | int, PrimExpr | int]] = []
    cur_size: PrimExpr | int | None = None
    cur_base_stride: PrimExpr | int | None = None
    next_contiguous_stride: PrimExpr | int | None = None

    for extent, stride in zip(reversed(list(src.shape)), reversed(list(src.strides))):
        if _is_expr_equal(extent, 1, analyzer):
            continue
        if cur_size is not None and _is_expr_equal(stride, next_contiguous_stride, analyzer):
            cur_size = cur_size * extent
        else:
            if cur_size is not None:
                blocks.append((cur_size, cur_base_stride))
            cur_size = extent
            cur_base_stride = stride
        next_contiguous_stride = stride * extent

    if cur_size is not None:
        blocks.append((cur_size, cur_base_stride))

    if not blocks:
        # All source dimensions are 1 (or rank-0); any unit-volume target shape is compact.
        return construct_strides(target_shape)

    dst_strides: list[PrimExpr | int | None] = [None] * len(target_shape)
    block_idx = 0
    in_block = False
    block_size: PrimExpr | int = 1
    chunk_prod: PrimExpr | int = 1
    cur_stride: PrimExpr | int = 1

    for j in range(len(target_shape) - 1, -1, -1):
        extent = target_shape[j]
        if _is_expr_equal(extent, 1, analyzer):
            dst_strides[j] = _simplify_stride(cur_stride, analyzer)
            continue

        if not in_block:
            if block_idx >= len(blocks):
                raise ValueError(
                    f"T.reshape cannot reshape buffer '{src.name}' with shape {tuple(src.shape)} "
                    f"and strides {tuple(src.strides)} to {target_shape} without copying."
                )
            block_size, block_stride = blocks[block_idx]
            cur_stride = block_stride
            chunk_prod = 1
            in_block = True

        dst_strides[j] = _simplify_stride(cur_stride, analyzer)
        chunk_prod = chunk_prod * extent
        cur_stride = cur_stride * extent

        if _is_expr_equal(chunk_prod, block_size, analyzer):
            block_idx += 1
            in_block = False

    if in_block or block_idx != len(blocks):
        raise ValueError(
            f"T.reshape cannot reshape buffer '{src.name}' with shape {tuple(src.shape)} "
            f"and strides {tuple(src.strides)} to {target_shape} without copying: "
            "target shape crosses a non-contiguous stride boundary."
        )

    return tuple(dst_strides)  # type: ignore[return-value]


def reshape(src: Buffer, shape: ShapeType) -> Buffer:
    """Reshapes the input buffer to the specified shape as a zero-copy view.

    Args:
        src (Buffer): Input buffer to be reshaped
        shape (ShapeType): New shape for the buffer

    Returns:
        Buffer: A new buffer view with the specified shape and compatible strides

    Raises:
        AssertionError: If the target shape does not preserve the source bit count
        ValueError: If ``src`` cannot be reshaped to ``shape`` without copying
            (e.g., crosses a non-contiguous stride boundary) or has unsupported
            ``axis_separators`` / negative ``elem_offset``
    """
    from tilelang.language.eager.utils import construct_strides

    analyzer = arith.Analyzer()
    target_shape = tuple(shape)
    bits, src_bits = bits_product(target_shape, src.dtype), bits_product(src.shape, src.dtype)
    assert _is_expr_equal(bits, src_bits, analyzer), f"T.reshape/view shape check failed. {bits}, {src_bits}"

    if len(src.axis_separators) != 0:
        raise ValueError(f"T.reshape does not support buffer '{src.name}' with non-empty axis_separators.")

    elem_offset = 0 if src.elem_offset is None else src.elem_offset
    if _is_negative_expr(elem_offset, analyzer):
        raise ValueError(f"T.reshape source buffer '{src.name}' must have non-negative elem_offset, got {elem_offset}.")

    dst_strides = _compute_reshape_strides(src, target_shape, analyzer)
    default_strides = construct_strides(target_shape)
    is_zero_offset = _is_expr_equal(elem_offset, 0, analyzer)
    is_dense = len(dst_strides) == len(default_strides) and all(
        _is_expr_equal(a, b, analyzer) for a, b in zip(dst_strides, default_strides)
    )

    if is_zero_offset and is_dense:
        return T.Tensor(target_shape, src.dtype, src.data)
    if is_zero_offset:
        return T.StridedTensor(target_shape, dst_strides, src.dtype, scope=src.scope(), data=src.data)
    return _tir_buffer(
        target_shape,
        dtype=src.dtype,
        data=src.data,
        strides=dst_strides,
        elem_offset=elem_offset,
        scope=src.scope(),
    )


def view(
    src: Buffer,
    shape: ShapeType | None = None,
    dtype: DType | None = None,
    strides: ShapeType | None = None,
) -> Buffer:
    """Return a Tensor view with an optional new shape, dtype, and explicit strides.

    If ``shape`` is None, the source buffer's shape is used. If ``dtype`` is None,
    the source buffer's dtype is used. The returned buffer shares its data with
    ``src`` without copying.

    Without ``strides``, ``src`` must be densely packed and the result uses a dense
    layout. A non-contiguous source requires explicit ``strides``. Explicit strides are
    expressed in units of ``dtype`` elements and allow rank changes.

    The source must have zero ``elem_offset``. The caller must guarantee that explicit
    strides are valid for the backing storage, including dtype alignment and physical
    contiguity between any source dimensions merged by a rank-changing view.
    """
    if shape is None:
        shape = src.shape
    if dtype is None:
        dtype = src.dtype

    analyzer = arith.Analyzer()

    # A view must describe the same logical storage starting at the same address.
    view_bits = bits_product(shape, dtype)
    src_bits = bits_product(src.shape, src.dtype)
    if not (prim_expr_equal(view_bits, src_bits) or bool(analyzer.can_prove_equal(view_bits, src_bits))):
        raise ValueError(
            f"T.view shape and dtype must preserve the logical bit count of '{src.name}': {view_bits} bits != {src_bits} bits."
        )
    if not (prim_expr_equal(src.elem_offset, 0) or bool(analyzer.can_prove_equal(src.elem_offset, 0))):
        raise ValueError("T.view does not support a source buffer with non-zero elem_offset.")

    if strides is None:
        # Only an already-compact source may use the implicit dense layout.
        if len(src.strides) != 0:
            if len(src.strides) != len(src.shape):
                raise ValueError(f"T.view requires explicit strides for non-contiguous buffer '{src.name}'.")
            expected_stride = 1
            for extent, stride in zip(reversed(list(src.shape)), reversed(list(src.strides))):
                extent_is_singleton = prim_expr_equal(extent, 1) or bool(analyzer.can_prove_equal(extent, 1))
                stride_is_compact = prim_expr_equal(stride, expected_stride) or bool(analyzer.can_prove_equal(stride, expected_stride))
                if not (extent_is_singleton or stride_is_compact):
                    raise ValueError(f"T.view requires explicit strides for non-contiguous buffer '{src.name}'.")
                expected_stride = expected_stride * extent
        return T.Tensor(shape, dtype, src.data)

    # Explicit strides are expressed in destination elements.
    if len(strides) != len(shape):
        raise ValueError(f"T.view expected {len(shape)} strides for shape {tuple(shape)}, but got {len(strides)}.")
    for dim, stride in enumerate(strides):
        is_negative = stride < 0 if isinstance(stride, int) else analyzer.can_prove(stride < 0)
        if is_negative:
            raise ValueError(f"T.view stride at dim {dim} must be non-negative, but got {stride}.")

    return T.StridedTensor(shape, tuple(strides), dtype, data=src.data)


def loop_break() -> PrimExpr:
    """Break out of the current loop.

    Returns:
        tir.Call: A call to the `tl.loop_break` intrinsic.
    """
    return T.call_intrin("handle", op.Op.get("tl.loop_break"))
