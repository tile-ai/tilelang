from __future__ import annotations

import functools
from typing import Any

from tvm_tirx import ir, prim
from tvm_tirx.ir import Expr, IntImm, Location, StringImm, UNKNOWN_LOC
from tvm_tirx.ir._prim_expr_overload import EqualOp, NotEqualOp
from tvm_tirx.script.ir_builder import frame
import tvm_tirx.script.ir_builder.tirx as _ir

from tilelang.language.dtypes import split_storage_dtype_and_tag
import tilelang.language.tir.op as _tir_op

# Compatibility alias re-exported on the TileLang language surface (e.g. `T.PrimExpr`).
PrimExpr = Expr
PyPrimExpr = Expr | int | float | bool


def serial(start: Expr, stop: Expr = None, *, annotations: dict[str, Any] = None) -> frame.ForFrame:
    """The serial For statement."""
    return _ir.serial(start=start, stop=stop, annotations=annotations)


def parallel(start: Expr, stop: Expr = None, *, annotations: dict[str, Any] = None) -> frame.ForFrame:
    """The parallel For statement."""
    return _ir.parallel(start=start, stop=stop, annotations=annotations)


def vectorized(start: Expr, stop: Expr = None, *, annotations: dict[str, Any] = None) -> frame.ForFrame:
    """The vectorized For statement."""
    return _ir.vectorized(start=start, stop=stop, annotations=annotations)


def unroll(start: Expr, stop: Expr = None, *, annotations: dict[str, Any] = None) -> frame.ForFrame:
    """The unrolled For statement."""
    if annotations is None:
        annotations = {}
    else:
        annotations = dict(annotations)
    return _ir.unroll(start=start, stop=stop, annotations=annotations)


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


def grid(*extents: Expr) -> frame.ForFrame:
    """The grid For statement."""
    return _ir.grid(*extents)


def _dtype_forward(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        if "dtype" in kwargs:
            args = (kwargs.pop("dtype"),) + args
        return func(*args, **kwargs)

    return wrapped


def _op_wrapper(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        if "dtype" in kwargs:
            kwargs.pop("dtype")
        return func(*args, **kwargs)

    return wrapped


def Select(condition: Expr | bool, true_value: PyPrimExpr, false_value: PyPrimExpr, span: Location | None = None) -> Expr:
    """Construct a TIRx select expression.

    ``Select`` evaluates both value expressions. Use ``if_then_else`` when a
    branch must guard side effects or out-of-bounds memory accesses.
    """
    loc = span if isinstance(span, Location) else UNKNOWN_LOC
    return prim.Select(condition, true_value, false_value, loc)


def min(a: Expr, b: Expr) -> Expr:  # pylint: disable=redefined-builtin
    """Construct a binary TIRx minimum expression."""
    return _ir.min(a, b)


def max(a: Expr, b: Expr) -> Expr:  # pylint: disable=redefined-builtin
    """Construct a binary TIRx maximum expression."""
    return _ir.max(a, b)


Shuffle = _tir_op.Shuffle
abs = _op_wrapper(_tir_op.abs)  # pylint: disable=redefined-builtin
acos = _op_wrapper(_tir_op.acos)
acosh = _op_wrapper(_tir_op.acosh)
address_of = _op_wrapper(_tir_op.address_of)
asin = _op_wrapper(_tir_op.asin)
asinh = _op_wrapper(_tir_op.asinh)
atan = _op_wrapper(_tir_op.atan)
atan2 = _op_wrapper(_tir_op.atan2)
atanh = _op_wrapper(_tir_op.atanh)
bitwise_and = _op_wrapper(_tir_op.bitwise_and)
bitwise_not = _op_wrapper(_tir_op.bitwise_not)
bitwise_or = _op_wrapper(_tir_op.bitwise_or)
bitwise_xor = _op_wrapper(_tir_op.bitwise_xor)
ceil = _op_wrapper(_tir_op.ceil)
clz = _op_wrapper(_tir_op.clz)
copysign = _op_wrapper(_tir_op.copysign)
cos = _op_wrapper(_tir_op.cos)
cosh = _op_wrapper(_tir_op.cosh)
erf = _op_wrapper(_tir_op.erf)
exp = _op_wrapper(_tir_op.exp)
exp2 = _op_wrapper(_tir_op.exp2)
exp10 = _op_wrapper(_tir_op.exp10)
extract_lane = _tir_op.extract_lane
floor = _op_wrapper(_tir_op.floor)
ceildiv = _op_wrapper(_tir_op.ceildiv)
cdiv = ceildiv


def align_up(x, y):
    return cdiv(x, y) * y


floordiv = _op_wrapper(_tir_op.floordiv)
floormod = _op_wrapper(_tir_op.floormod)
fmod = _op_wrapper(_tir_op.fmod)
hypot = _op_wrapper(_tir_op.hypot)
if_then_else = _op_wrapper(_tir_op.if_then_else)
infinity = _op_wrapper(_tir_op.infinity)
isfinite = _op_wrapper(_tir_op.isfinite)
isinf = _op_wrapper(_tir_op.isinf)
isnan = _op_wrapper(_tir_op.isnan)
isnullptr = _op_wrapper(_tir_op.isnullptr)
ldexp = _op_wrapper(_tir_op.ldexp)
likely = _op_wrapper(_tir_op.likely)
log = _op_wrapper(_tir_op.log)
log1p = _op_wrapper(_tir_op.log1p)
log2 = _op_wrapper(_tir_op.log2)
log10 = _op_wrapper(_tir_op.log10)
max_value = _op_wrapper(_tir_op.max_value)
min_value = _op_wrapper(_tir_op.min_value)
nearbyint = _op_wrapper(_tir_op.nearbyint)
nextafter = _op_wrapper(_tir_op.nextafter)
popcount = _op_wrapper(_tir_op.popcount)
pow = _op_wrapper(_tir_op.pow)  # pylint: disable=redefined-builtin
ret = _op_wrapper(_tir_op.ret)
round = _op_wrapper(_tir_op.round)  # pylint: disable=redefined-builtin
rsqrt = _op_wrapper(_tir_op.rsqrt)
shift_left = _op_wrapper(_tir_op.shift_left)
shift_right = _op_wrapper(_tir_op.shift_right)
sigmoid = _op_wrapper(_tir_op.sigmoid)
sin = _op_wrapper(_tir_op.sin)
sinh = _op_wrapper(_tir_op.sinh)
sqrt = _op_wrapper(_tir_op.sqrt)
tan = _op_wrapper(_tir_op.tan)
tanh = _op_wrapper(_tir_op.tanh)
trunc = _op_wrapper(_tir_op.trunc)
truncdiv = _op_wrapper(_tir_op.truncdiv)
truncmod = _op_wrapper(_tir_op.truncmod)
tvm_access_ptr = _op_wrapper(_tir_op.tvm_access_ptr)
tvm_throw_last_error = _op_wrapper(_tir_op.tvm_throw_last_error)
tvm_stack_alloca = _op_wrapper(_tir_op.tvm_stack_alloca)
tvm_stack_make_shape = _op_wrapper(_tir_op.tvm_stack_make_shape)
tvm_stack_make_array = _op_wrapper(_tir_op.tvm_stack_make_array)
call_packed = _op_wrapper(_tir_op.call_packed)
call_cpacked = _op_wrapper(_tir_op.call_cpacked)
call_packed_lowered = _op_wrapper(_tir_op.call_packed_lowered)
call_cpacked_lowered = _op_wrapper(_tir_op.call_cpacked_lowered)
tvm_tuple = _op_wrapper(_tir_op.tvm_tuple)
tvm_struct_set = _op_wrapper(_tir_op.tvm_struct_set)
tvm_struct_get = _tir_op.tvm_struct_get
tvm_thread_invariant = _op_wrapper(_tir_op.tvm_thread_invariant)
tvm_thread_allreduce = _op_wrapper(_tir_op.tvm_thread_allreduce)
tvm_load_matrix_sync = _op_wrapper(_tir_op.tvm_load_matrix_sync)
tvm_mma_sync = _op_wrapper(_tir_op.tvm_mma_sync)
tvm_fill_fragment = _op_wrapper(_tir_op.tvm_fill_fragment)
tvm_store_matrix_sync = _op_wrapper(_tir_op.tvm_store_matrix_sync)
tvm_storage_sync = _tir_op.tvm_storage_sync
tvm_warp_shuffle = _tir_op.tvm_warp_shuffle
tvm_warp_shuffle_up = _tir_op.tvm_warp_shuffle_up
tvm_warp_shuffle_down = _tir_op.tvm_warp_shuffle_down
tvm_warp_activemask = _tir_op.tvm_warp_activemask
ptx_wait_group = _op_wrapper(_tir_op.ptx_wait_group)
ptx_commit_group = _op_wrapper(_tir_op.ptx_commit_group)
ptx_cp_async_barrier = _op_wrapper(_tir_op.ptx_cp_async_barrier)
ptx_init_barrier_thread_count = _op_wrapper(_tir_op.ptx_init_barrier_thread_count)
ptx_arrive_barrier = _op_wrapper(_tir_op.ptx_arrive_barrier)
ptx_arrive_barrier_expect_tx = _op_wrapper(_tir_op.ptx_arrive_barrier_expect_tx)
create_barriers = _op_wrapper(_tir_op.create_barriers)
assume = _op_wrapper(_tir_op.assume)
undef = _op_wrapper(_tir_op.undef)
TVMBackendAllocWorkspace = _op_wrapper(_tir_op.TVMBackendAllocWorkspace)
TVMBackendFreeWorkspace = _op_wrapper(_tir_op.TVMBackendFreeWorkspace)
vscale = _op_wrapper(_tir_op.vscale)

reinterpret = _tir_op.reinterpret

call_extern = _dtype_forward(_tir_op.call_extern)
call_intrin = _dtype_forward(_tir_op.call_intrin)
call_llvm_intrin = _dtype_forward(_tir_op.call_llvm_intrin)
call_llvm_pure_intrin = _dtype_forward(_tir_op.call_llvm_pure_intrin)
call_pure_extern = _dtype_forward(_tir_op.call_pure_extern)
ptx_cp_async = _dtype_forward(_tir_op.ptx_cp_async)
vectorlow = _dtype_forward(_tir_op.vectorlow)
vectorhigh = _dtype_forward(_tir_op.vectorhigh)
vectorcombine = _dtype_forward(_tir_op.vectorcombine)

# ---------------------------------------------------------------------------
# Cast with optional CUDA/PTX rounding hints and Scheme A tagged dtypes.
#
# Plain casts emit ``prim.Cast``. Annotated casts (rounding mode, saturation
# override, stochastic-rounding rbits, or Scheme A tagged dtypes such as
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
    "Any",
    "IntImm",
    "PrimExpr",
    "Select",
    "Shuffle",
    "StringImm",
    "TVMBackendAllocWorkspace",
    "TVMBackendFreeWorkspace",
    "abs",
    "acos",
    "acosh",
    "address_of",
    "align_up",
    "asin",
    "asinh",
    "assume",
    "atan",
    "atan2",
    "atanh",
    "bitwise_and",
    "bitwise_not",
    "bitwise_or",
    "bitwise_xor",
    "call_cpacked",
    "call_cpacked_lowered",
    "call_extern",
    "call_intrin",
    "call_llvm_intrin",
    "call_llvm_pure_intrin",
    "call_packed",
    "call_packed_lowered",
    "call_pure_extern",
    "cast",
    "cdiv",
    "ceil",
    "ceildiv",
    "clz",
    "copysign",
    "cos",
    "cosh",
    "create_barriers",
    "erf",
    "exp",
    "exp10",
    "exp2",
    "extract_lane",
    "floor",
    "floordiv",
    "floormod",
    "fmod",
    "grid",
    "hypot",
    "if_then_else",
    "infinity",
    "isfinite",
    "isinf",
    "isnan",
    "isnullptr",
    "ldexp",
    "likely",
    "log",
    "log10",
    "log1p",
    "log2",
    "max",
    "max_value",
    "min",
    "min_value",
    "nearbyint",
    "nextafter",
    "parallel",
    "popcount",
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
    "rsqrt",
    "serial",
    "shift_left",
    "shift_right",
    "sigmoid",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "thread_binding",
    "trunc",
    "truncdiv",
    "truncmod",
    "tvm_access_ptr",
    "tvm_fill_fragment",
    "tvm_load_matrix_sync",
    "tvm_mma_sync",
    "tvm_stack_alloca",
    "tvm_stack_make_array",
    "tvm_stack_make_shape",
    "tvm_storage_sync",
    "tvm_store_matrix_sync",
    "tvm_struct_get",
    "tvm_struct_set",
    "tvm_thread_allreduce",
    "tvm_thread_invariant",
    "tvm_throw_last_error",
    "tvm_tuple",
    "tvm_warp_activemask",
    "tvm_warp_shuffle",
    "tvm_warp_shuffle_down",
    "tvm_warp_shuffle_up",
    "undef",
    "unroll",
    "vectorcombine",
    "vectorhigh",
    "vectorized",
    "vectorlow",
    "vscale",
)
