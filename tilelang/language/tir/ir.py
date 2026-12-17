from __future__ import annotations

import functools
from typing import Any

from tvm_tirx import ir, prim
from tvm_tirx.ir import Expr, IntImm, Location, UNKNOWN_LOC
from tvm_tirx.ir._prim_expr_overload import EqualOp, NotEqualOp
import tvm_tirx.script.ir_builder.tirx as _ir

from tilelang.language.dtypes import split_storage_dtype_and_tag
import tilelang.language.tir.op as _tir_op

# Compatibility alias re-exported on the TileLang language surface (e.g. `T.PrimExpr`).
PrimExpr = Expr
PyPrimExpr = Expr | int | float | bool


def thread_binding(
    start: Expr,
    stop: Expr | str | None = None,
    thread: str | None = None,
    *,
    annotations: dict[str, Any] | None = None,
):
    """The thread-binding loop backed by ``tirx.launch_thread`` RegionFrame.

    Supports both ``T.thread_binding(extent, "threadIdx.x")`` and
    ``T.thread_binding(start, stop, "threadIdx.x")``.
    """
    if thread is None and isinstance(stop, str):
        thread = stop
        stop = start
        start = 0
    elif stop is None:
        stop = start
        start = 0
    if not isinstance(thread, str):
        raise ValueError(f"thread_binding expects a thread tag string (e.g. 'threadIdx.x'), got {thread!r}")

    is_zero_start = (isinstance(start, int) and start == 0) or (isinstance(start, IntImm) and int(start.value) == 0)
    extent = stop if is_zero_start else (stop - start)
    if annotations:
        if not thread.startswith("blockIdx."):
            raise ValueError(f"thread_binding annotations are only supported for 'blockIdx.*' threads, got {thread!r}")
        launch_frame = _ir.region("tl.grid_launch", [thread, extent], attrs=annotations)
    else:
        launch_frame = _ir.launch_thread(thread, extent)
    if is_zero_start:
        return launch_frame
    from tilelang.language.eager.builder import ThreadBindingWithOffset

    return ThreadBindingWithOffset(frame=launch_frame, offset=start)


def _dtype_forward(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        if "dtype" in kwargs:
            args = (kwargs.pop("dtype"),) + args
        return func(*args, **kwargs)

    return wrapped


Shuffle = _tir_op.Shuffle
While = _ir.while_
cdiv = _ir.ceildiv


def align_up(x, y):
    return cdiv(x, y) * y


extract_lane = _tir_op.extract_lane
ceil = prim.ceil
clz = prim.clz
floor = prim.floor
if_then_else = prim.if_then_else
infinity = _tir_op.infinity
isfinite = _tir_op.isfinite
likely = prim.likely
max_value = _tir_op.max_value
min_value = _tir_op.min_value
nearbyint = prim.nearbyint
pow = _tir_op.pow  # pylint: disable=redefined-builtin
reinterpret = _tir_op.reinterpret
ret = _tir_op.ret
round = _tir_op.round  # pylint: disable=redefined-builtin
trunc = prim.trunc
tvm_storage_sync = _tir_op.tvm_storage_sync
tvm_thread_allreduce = _tir_op.tvm_thread_allreduce
ptx_wait_group = _tir_op.ptx_wait_group
ptx_commit_group = _tir_op.ptx_commit_group
ptx_cp_async = _tir_op.ptx_cp_async
ptx_cp_async_barrier = _tir_op.ptx_cp_async_barrier
ptx_init_barrier_thread_count = _tir_op.ptx_init_barrier_thread_count
ptx_arrive_barrier = _tir_op.ptx_arrive_barrier
ptx_arrive_barrier_expect_tx = _tir_op.ptx_arrive_barrier_expect_tx
create_barriers = _tir_op.create_barriers
TVMBackendAllocWorkspace = _tir_op.TVMBackendAllocWorkspace

call_extern = _dtype_forward(_tir_op.call_extern)
call_intrin = _dtype_forward(_tir_op.call_intrin)
call_llvm_intrin = _dtype_forward(_tir_op.call_llvm_intrin)
call_llvm_pure_intrin = _dtype_forward(_tir_op.call_llvm_pure_intrin)
call_pure_extern = _dtype_forward(_tir_op.call_pure_extern)

# ---------------------------------------------------------------------------
# Cast with optional CUDA/PTX rounding hints and tagged logical dtypes.
#
# Plain casts emit ``prim.Cast``. Annotated casts (rounding mode, saturation
# override, stochastic-rounding rbits, or tagged logical dtypes such as
# ``T.tfloat32``) emit ``Call(Op.get("tl.cast"), [value[, rbits]], attrs)``.
# ---------------------------------------------------------------------------

_VALID_CAST_ROUNDING_MODES = {"", "rn", "rz", "rp", "rm", "rs"}


def cast(value, dtype, round: str = "", sat: bool = True, rbits=None, span: Location | None = None):
    """Cast ``value`` to ``dtype`` with optional PTX-style rounding hints."""
    if round not in _VALID_CAST_ROUNDING_MODES:
        raise ValueError(f"Invalid round '{round}'. Must be one of: {sorted(_VALID_CAST_ROUNDING_MODES)}")
    if not isinstance(sat, bool):
        raise ValueError(f"Invalid sat '{sat}'. Must be a bool (True for satfinite, False for no saturation)")
    if round == "rs" and rbits is None:
        raise ValueError("rbits is required when round='rs' (stochastic rounding)")
    if round != "rs" and rbits is not None:
        raise ValueError("rbits is only valid with round='rs' (stochastic rounding)")

    if isinstance(value, (EqualOp, NotEqualOp)):
        value = value.__tvm_ffi_object__()

    storage_dtype, dtype_tag = split_storage_dtype_and_tag(dtype)
    loc = span if isinstance(span, Location) else UNKNOWN_LOC

    if not round and sat and rbits is None and dtype_tag is None:
        if isinstance(value, (bool, int, float)):
            return ir.const(value, storage_dtype, loc)
        return prim.Cast(storage_dtype, value, loc)

    if isinstance(value, (bool, int, float)):
        value = ir.const(value, storage_dtype, loc)

    annotations: dict[str, Any] = {}
    if dtype_tag is not None:
        annotations["tl.cast_dtype"] = dtype_tag
    if round:
        annotations["round"] = round
    if not sat:
        annotations["sat"] = IntImm("bool", 0)

    cast_args = (value, rbits) if rbits is not None else (value,)
    return _tir_op.call_intrin(
        storage_dtype,
        ir.Op.get("tl.cast"),
        *cast_args,
        annotations=annotations,
        span=loc,
    )


__all__ = (
    "PrimExpr",
    "Shuffle",
    "TVMBackendAllocWorkspace",
    "While",
    "align_up",
    "call_extern",
    "call_intrin",
    "call_llvm_intrin",
    "call_llvm_pure_intrin",
    "call_pure_extern",
    "cast",
    "cdiv",
    "ceil",
    "clz",
    "create_barriers",
    "extract_lane",
    "floor",
    "if_then_else",
    "infinity",
    "isfinite",
    "likely",
    "max_value",
    "min_value",
    "nearbyint",
    "pow",
    "ptx_arrive_barrier",
    "ptx_arrive_barrier_expect_tx",
    "ptx_commit_group",
    "ptx_cp_async",
    "ptx_cp_async_barrier",
    "ptx_init_barrier_thread_count",
    "ptx_wait_group",
    "reinterpret",
    "ret",
    "round",
    "thread_binding",
    "trunc",
    "tvm_storage_sync",
    "tvm_thread_allreduce",
)
