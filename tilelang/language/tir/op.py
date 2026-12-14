from __future__ import annotations

from numbers import Integral
from typing import Any

from tvm_tirx import ir, prim, tirx
from tvm_tirx.ir import Expr, IntImm, Location, UNKNOWN_LOC
from tvm_tirx.ir.prim import Shuffle as Shuffle
import tvm_tirx.tirx.op as _tvm_op

from tilelang.language.dtypes import (
    _is_any_dtype,
    expr_dtype,
    get_storage_dtype,
    split_storage_dtype_and_tag,
)
from tilelang.utils.deprecated import deprecated_warning


def _buffer_data(value):
    if tirx.is_tensor_var(value):
        return value.data
    return value


def _normalize_primexpr_args(args):
    return tuple(_buffer_data(arg) for arg in args)


def _normalize_loc(span: Location | None) -> Location:
    return span if isinstance(span, Location) else UNKNOWN_LOC


def _normalize_call_ty(dtype) -> ir.Type:
    if isinstance(dtype, ir.Type):
        return dtype
    if dtype is None or dtype == "" or dtype == "void":
        return ir.PrimType("void")
    if dtype == "handle":
        return ir.PtrType(ir.PrimType("void"))
    storage_dtype, _ = split_storage_dtype_and_tag(dtype)
    return ir.PrimType(storage_dtype)


# Legacy TVM operator names still referenced on the TileLang surface.
tvm_thread_allreduce = _tvm_op.gpu_thread_allreduce
TVMBackendAllocWorkspace = _tvm_op.alloc_workspace


def isfinite(x, span: Location | None = None):
    """Return whether a floating-point value is finite."""
    if isinstance(x, (bool, int, float)):
        x = prim.convert(x)
    lanes = expr_dtype(x).lanes
    ret_dtype = "bool" if lanes == 1 else f"boolx{lanes}"
    return call_intrin(ret_dtype, "tl.isfinite", x, span=span)


def ret(val):
    """Construct a first-class TIRx Return statement."""
    return ir.Return(val)


def tvm_storage_sync(storage_scope, *args, span: Location | None = None):
    if args:
        return call_intrin("int32", "tirx.gpu_storage_sync", storage_scope, *args, span=span)
    return _tvm_op.gpu_storage_sync(storage_scope, loc=_normalize_loc(span))


def min_value(dtype, span: Location | None = None):
    return _tvm_op.min_value(ty=get_storage_dtype(dtype), loc=_normalize_loc(span))


def max_value(dtype, span: Location | None = None):
    return _tvm_op.max_value(ty=get_storage_dtype(dtype), loc=_normalize_loc(span))


def extract_lane(vector: Expr, lane: int | IntImm, span: Location | None = None) -> Expr:
    """Extract one scalar lane from a fixed-width vector expression."""
    if not ir.is_prim_expr(vector):
        raise TypeError(f"extract_lane expects a primitive Expr, but got {type(vector).__name__}")

    vec_dtype = expr_dtype(vector)
    lanes = vec_dtype.lanes
    if lanes <= 1:
        raise ValueError(f"extract_lane expects a vector expression, but got dtype {vec_dtype}")

    if isinstance(lane, IntImm):
        lane = int(lane.value)
    elif not isinstance(lane, Integral):
        raise TypeError(f"extract_lane expects a compile-time integer lane, but got {type(lane).__name__}")

    lane = int(lane)
    if lane < 0 or lane >= lanes:
        raise IndexError(f"Lane index {lane} is out of bounds for dtype {vec_dtype} with {lanes} lanes")

    return Shuffle([vector], [IntImm("int32", lane)], _normalize_loc(span))


def call_intrin(dtype, func_name, *args, annotations=None, span: Location | None = None):
    """Build expression by calling an intrinsic function.

    Adapts TileLang's ``(dtype, func_name, *args, annotations=..., span=...)``
    calling convention onto ``tvm_tirx.ir.Call`` (supporting ``TensorRegion``
    arguments and ``DictAttrs`` annotations).
    """
    args = _normalize_primexpr_args(args)
    ty = _normalize_call_ty(dtype)
    if annotations is None or (isinstance(annotations, dict) and not annotations):
        attrs = None
    elif isinstance(annotations, ir.Attrs):
        attrs = annotations
    else:
        attrs = ir.DictAttrs(annotations)
    return ir.Call(func_name, list(args), attrs=attrs, loc=_normalize_loc(span), ty=ty)


def call_pure_extern(dtype, func_name, *args, span: Location | None = None):
    """Build expression by calling a pure extern function."""
    args = _normalize_primexpr_args(args)
    return _tvm_op.call_pure_extern(func_name, *args, ty=_normalize_call_ty(dtype), loc=_normalize_loc(span))


def call_extern(dtype, func_name, *args, span: Location | None = None):
    """Build expression by calling an extern function."""
    args = _normalize_primexpr_args(args)
    return _tvm_op.call_extern(func_name, *args, ty=_normalize_call_ty(dtype), loc=_normalize_loc(span))


def call_llvm_intrin(dtype, name, *args, span: Location | None = None):
    """Build expression by calling an LLVM intrinsic."""
    return _tvm_op.call_llvm_intrin(name, *args, ty=_normalize_call_ty(dtype), loc=_normalize_loc(span))


def call_llvm_pure_intrin(dtype, name, *args, span: Location | None = None):
    """Build expression by calling a pure LLVM intrinsic."""
    return _tvm_op.call_llvm_pure_intrin(name, *args, ty=_normalize_call_ty(dtype), loc=_normalize_loc(span))


def tvm_access_ptr(ptype, data, offset, extent, rw_mask):
    """Get head access address with memory access pattern info."""
    data = _buffer_data(data)
    return call_intrin("handle", "tl.tvm_access_ptr", ptype, data, offset, extent, rw_mask)


def ptx_commit_group():
    return call_intrin("void", "tl.ptx_commit_group")


def ptx_wait_group(num):
    return call_intrin("void", "tl.ptx_wait_group", num)


def ptx_cp_async_barrier(barrier_id):
    return call_intrin("void", "tl.ptx_cp_async_barrier", barrier_id)


def ptx_init_barrier_thread_count(barrier_id, thread_count):
    return call_intrin("void", "tl.ptx_init_barrier_thread_count", barrier_id, thread_count)


def ptx_arrive_barrier(barrier_id):
    return call_intrin("void", "tl.ptx_arrive_barrier", barrier_id)


def ptx_arrive_barrier_expect_tx(barrier_id, byte_count):
    return call_intrin("void", "tl.ptx_arrive_barrier_expect_tx", barrier_id, byte_count)


def create_barriers(barrier_count):
    return call_intrin("void", "tl.create_barriers", barrier_count)


def ptx_cp_async(dst_access_ptr, src_access_ptr, num_elems, predicate=None):
    """TileLang intrinsic for PTX async copy from global to shared memory using cp.async."""
    if predicate is None:
        return call_intrin("void", "tl.ptx_cp_async", dst_access_ptr, src_access_ptr, num_elems)
    else:
        return call_intrin("void", "tl.ptx_cp_async", dst_access_ptr, src_access_ptr, num_elems, predicate)


def infinity(dtype: str, span: Location | None = None) -> Any:
    """Infinity value of dtype."""
    storage_dtype = get_storage_dtype(dtype)
    return call_intrin(storage_dtype, "tl.infinity", span=span)


# NOTE(chaofan): Here we use the argument order (value, dtype, ...) instead of (dtype, value, ...) in TVM
# to be consistent with T.cast.
def reinterpret(value, dtype, span: Location | None = None) -> Any:
    """Reinterpret cast a value to dtype."""
    # NOTE(chaofan): For compatibility, we allow the old API where dtype comes first
    if _is_any_dtype(value):
        deprecated_warning("T.reinterpret(dtype, value)", "reinterpret(value, dtype)")
        value, dtype = dtype, value
    storage_dtype = get_storage_dtype(dtype)
    return _tvm_op.reinterpret(value, ty=storage_dtype, loc=_normalize_loc(span))


def round(x, rounding_mode="ties-to-even", span: Location | None = None):
    """Round elements of the array to the nearest integer."""
    if rounding_mode is None:
        rounding_mode = "ties-to-even"
    elif not isinstance(rounding_mode, str):
        if span is not None:
            raise TypeError("T.round received both a positional span and span=.")
        span = rounding_mode
        rounding_mode = "ties-to-even"

    if rounding_mode == "ties-to-even":
        return _tvm_op.round(x, _normalize_loc(span))
    if rounding_mode == "ties-away-from-zero":
        x = prim.convert(x)
        return call_intrin(expr_dtype(x), "tl.round_ties_away_from_zero", x, span=span)
    raise ValueError(f"Unsupported T.round rounding_mode {rounding_mode!r}; expected 'ties-to-even' or 'ties-away-from-zero'.")


def pow_of_int(x: Expr, y: int) -> Expr:
    """Fast power operation than pow(float, float)."""
    return call_intrin(
        expr_dtype(x),
        "tl.pow_of_int",
        x,
        y,
    )


def pow(x, y, span: Location | None = None):
    """x power y."""
    if isinstance(y, (int, IntImm)):
        # pow_of_int's `for (i = 1; i < y; ...)` loop only computes x**y for y >= 1.
        yv = int(y.value) if isinstance(y, IntImm) else int(y)
        if yv == 0:
            return ir.const(1, expr_dtype(x))
        if yv >= 1:
            return pow_of_int(x, yv)
        return _tvm_op.pow(x, yv, _normalize_loc(span))
    return _tvm_op.pow(x, y, _normalize_loc(span))
