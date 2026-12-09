"""Reduce operations exposed on the TileLang language surface."""

from __future__ import annotations

from typing import Literal

from tvm_tirx import ir, prim
from tvm_tirx.ir import Expr, TensorLoad, Var
from tvm_tirx.script.ir_builder import IRBuilder, tirx as T_ib

from tilelang._typing import BufferLikeType
from tilelang.language.allocate import alloc_fragment
from tilelang.language.copy_op import copy
from tilelang.language.dtypes import expr_dtype, resolve_tensor_logical_dtype
from tilelang.language.eager.builder import macro
from tilelang.language.tir.op import call_intrin
from tilelang.language.utils import _normalize_annotations
from tilelang.utils.language import (
    _get_buffer,
    is_fragment,
    is_local,
    is_shared,
    retrieve_shape,
    to_buffer_region,
    to_tile_region,
)


def _legalize_dim(buffer: Var, dim: int):
    if dim < 0:
        dim = len(retrieve_shape(buffer)) + dim
    return dim


_REDUCE_OP_KEY = "tl.tileop.reduce"

ReduceKind = Literal["sum", "abssum", "max", "absmax", "min", "bitand", "bitor", "bitxor"]


# NOTE(chaofan): T.reduce is implemented as a macro, so no return
def reduce(
    buffer: Var,
    out: Var,
    reduce_type: ReduceKind,
    dim: int,
    clear: bool,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """Perform a reduction operation on a buffer along a specified dimension."""
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    out_region = to_buffer_region(out)
    out_buffer = out_region.source
    if reduce_type in ("bitand", "bitor", "bitxor"):
        buf_dtype = str(_get_buffer(buffer).dtype)
        out_dtype = str(out_buffer.dtype)
        if not (buf_dtype.startswith(("int", "uint")) or buf_dtype == "bool"):
            raise ValueError(f"reduce_{reduce_type} requires an integer/bool input buffer, got dtype {buf_dtype}")
        if not (out_dtype.startswith(("int", "uint")) or out_dtype == "bool"):
            raise ValueError(f"reduce_{reduce_type} requires an integer/bool buffer, got dtype {out_dtype}")

    buf_shape = retrieve_shape(buffer)
    out_shape = retrieve_shape(out_region)
    expected_shapes = [buf_shape[:dim] + buf_shape[dim + 1 :], buf_shape[:dim] + [1] + buf_shape[dim + 1 :]]
    if list(out_shape) not in expected_shapes:
        expected_shapes_str = " or ".join(map(str, expected_shapes))
        raise ValueError(
            f"Invalid reduce output shape, buffer shape is {buf_shape}, dim is {dim}, "
            f"output shape is {out_shape}, expected shapes are {expected_shapes_str}"
        )

    annotations = _normalize_annotations(annotations)
    if batch > 1:
        annotations["batch"] = batch

    # Emit local reductions before macro expansion so alloc_var retains its
    # underlying TensorVar rather than becoming a scalar expression.
    if is_local(buffer) and str(out_buffer.scope()) in ("local", "local.var"):
        return T_ib.evaluate(
            call_intrin(
                "handle",
                ir.Op.get(_REDUCE_OP_KEY),
                to_tile_region(buffer, access_type="r"),
                to_tile_region(out_buffer, access_type="w"),
                reduce_type,
                dim,
                clear,
                annotations=annotations,
            )
        )

    @macro
    def reduce_macro(buffer: BufferLikeType, out: BufferLikeType, reduce_type: str, dim: int, clear: bool) -> None:
        buf_shape = retrieve_shape(buffer)
        out_shape = retrieve_shape(out)
        buf_tv = _get_buffer(buffer)
        out_tv = _get_buffer(out)
        buf_dtype = resolve_tensor_logical_dtype(buf_tv)
        out_dtype = resolve_tensor_logical_dtype(out_tv)
        buf_name = buf_tv.name
        out_name = out_tv.name
        buf_scope = str(buf_tv.scope())
        out_scope = str(out_tv.scope())
        if is_shared(buffer) and is_shared(out):
            red_frag_in = alloc_fragment(buf_shape, buf_dtype)
            red_frag_out = alloc_fragment(out_shape, out_dtype)

            IRBuilder.name(buf_name + "_frag", red_frag_in)
            IRBuilder.name(out_name + "_frag", red_frag_out)

            if not clear:
                copy(out, red_frag_out)

            copy(buffer, red_frag_in)
            call_intrin(
                "handle",
                ir.Op.get(_REDUCE_OP_KEY),
                to_tile_region(red_frag_in, access_type="r"),
                to_tile_region(red_frag_out, access_type="w"),
                reduce_type,
                dim,
                clear,
                annotations=annotations,
            )
            copy(red_frag_out, out)
        elif is_shared(buffer) and is_fragment(out):
            red_frag_in = alloc_fragment(buf_shape, buf_dtype)
            IRBuilder.name(buf_name + "_frag", red_frag_in)

            copy(buffer, red_frag_in)
            call_intrin(
                "handle",
                ir.Op.get(_REDUCE_OP_KEY),
                to_tile_region(red_frag_in, access_type="r"),
                to_tile_region(out, access_type="w"),
                reduce_type,
                dim,
                clear,
                annotations=annotations,
            )
        elif is_fragment(buffer) and is_shared(out):
            red_frag_out = alloc_fragment(out_shape, out_dtype)
            IRBuilder.name(out_name + "_frag", red_frag_out)

            if not clear:
                copy(out, red_frag_out)

            call_intrin(
                "handle",
                ir.Op.get(_REDUCE_OP_KEY),
                to_tile_region(buffer, access_type="r"),
                to_tile_region(red_frag_out, access_type="w"),
                reduce_type,
                dim,
                clear,
                annotations=annotations,
            )
            copy(red_frag_out, out)
        elif is_fragment(buffer) and is_fragment(out):
            call_intrin(
                "handle",
                ir.Op.get(_REDUCE_OP_KEY),
                to_tile_region(buffer, access_type="r"),
                to_tile_region(out, access_type="w"),
                reduce_type,
                dim,
                clear,
                annotations=annotations,
            )
        else:
            raise ValueError(f"Invalid buffer scopes: {buf_scope} and {out_scope}")

    reduce_macro(buffer, out, reduce_type, dim, clear)


def reduce_max(
    buffer: Var,
    out: Var,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """Perform reduce max on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "max", dim, clear, batch=batch, annotations=annotations)


def reduce_min(
    buffer: Var,
    out: Var,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """Perform reduce min on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "min", dim, clear, batch=batch, annotations=annotations)


def reduce_sum(
    buffer: Var, out: Var, dim: int = -1, clear: bool = True, batch: int = 1, annotations: dict | None = None
) -> None:
    """Perform reduce sum on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "sum", dim, clear, batch=batch, annotations=annotations)


def reduce_abssum(buffer: Var, out: Var, dim: int = -1, batch: int = 1, annotations: dict | None = None) -> None:
    """Perform reduce absolute sum on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "abssum", dim, True, batch=batch, annotations=annotations)


def reduce_absmax(
    buffer: Var,
    out: Var,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """Perform reduce absolute max on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "absmax", dim, clear, batch=batch, annotations=annotations)


def reduce_bitand(
    buffer: Var, out: Var, dim: int = -1, clear: bool = True, batch: int = 1, annotations: dict | None = None
) -> None:
    """Perform reduce bitwise-and on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "bitand", dim, clear, batch=batch, annotations=annotations)


def reduce_bitor(
    buffer: Var, out: Var, dim: int = -1, clear: bool = True, batch: int = 1, annotations: dict | None = None
) -> None:
    """Perform reduce bitwise-or on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "bitor", dim, clear, batch=batch, annotations=annotations)


def reduce_bitxor(
    buffer: Var, out: Var, dim: int = -1, clear: bool = True, batch: int = 1, annotations: dict | None = None
) -> None:
    """Perform reduce bitwise-xor on input buffer, store the result to output buffer."""
    dim = _legalize_dim(buffer, dim)
    reduce(buffer, out, "bitxor", dim, clear, batch=batch, annotations=annotations)


def reducer_init(reducer: Var, init=None) -> Expr:
    """Open a reducer epoch, optionally with a logical starting value."""
    args = [to_tile_region(reducer, access_type="w")]
    if init is not None:
        if isinstance(init, (bool, int, float)):
            init = ir.const(init, reducer.dtype)
        args.append(init)
    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.reducer_init"),
        *args,
    )


def reducer_update(target: TensorLoad, value) -> Expr:
    """Contribute ``value`` to one logical output of a reducer."""
    if not isinstance(target, TensorLoad):
        raise ValueError(
            f"reducer_update expects `acc[indices]` as its first argument, got {type(target)}; the reducer cannot be read or aliased."
        )
    dt = target.source.dtype
    if isinstance(value, (bool, int, float)):
        value = ir.const(value, dt)
    elif ir.is_prim_expr(value) and expr_dtype(value) != dt:
        value = prim.Cast(dt, value)
    return call_intrin(
        "handle",
        ir.Op.get("tl.reducer_update"),
        target,
        value,
    )


def finalize_reducer(
    reducer: Var, dst: Var | None = None, batch: int = 1, annotations: dict | None = None
) -> Expr:
    """Close a reducer epoch."""
    if batch < 1:
        raise ValueError(f"finalize_reducer: batch must be >= 1, got {batch}")
    annotations = _normalize_annotations(annotations)
    if batch > 1:
        annotations["batch"] = batch
    if dst is not None:
        return call_intrin(
            "handle",
            ir.Op.get("tl.tileop.finalize_reducer_v2"),
            to_tile_region(reducer, access_type="rw"),
            to_tile_region(dst, access_type="w"),
            annotations=annotations,
        )
    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.finalize_reducer"),
        to_tile_region(reducer, access_type="w"),
        annotations=annotations,
    )


def warp_reduce_sum(value: Expr) -> Expr:
    """Perform warp reduction sum on a register value."""
    return call_intrin(expr_dtype(value), ir.Op.get("tl.warp_reduce_sum"), value)


def warp_reduce_max(value: Expr) -> Expr:
    """Perform warp reduction max on a register value."""
    return call_intrin(expr_dtype(value), ir.Op.get("tl.warp_reduce_max"), value)


def warp_reduce_min(value: Expr) -> Expr:
    """Perform warp reduction min on a register value."""
    return call_intrin(expr_dtype(value), ir.Op.get("tl.warp_reduce_min"), value)


def warp_reduce_bitand(value: Expr) -> Expr:
    """Perform warp reduction bitwise-and on a register value."""
    return call_intrin(expr_dtype(value), ir.Op.get("tl.warp_reduce_bitand"), value)


def warp_reduce_bitor(value: Expr) -> Expr:
    """Perform warp reduction bitwise-or on a register value."""
    return call_intrin(expr_dtype(value), ir.Op.get("tl.warp_reduce_bitor"), value)
