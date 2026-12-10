from __future__ import annotations

import builtins
from collections.abc import Callable, Hashable, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import partial
import inspect
import logging
import re
import threading
from typing import TYPE_CHECKING, Any, ForwardRef, Generic, Literal, ParamSpec, TypeVar, _eval_type, get_origin
from typing_extensions import Self

import tvm_ffi
import tvm_tirx as tvm
from tvm_tirx import ir, prim, sym
from tvm_tirx.ir import (
    CallEffectKind,
    DictAttrs,
    Expr,
    FloatImm,
    IntImm,
    Location,
    Range,
    RegionStmt,
    Stmt,
    StringImm,
    TensorLoad,
    TensorRegion,
    TensorStore,
    UnknownLoc,
    Var,
)
from tvm_tirx.ir._prim_expr_overload import EqualOp, NotEqualOp
from tvm_tirx.script.ir_builder import AlreadyEmitted, IRBuilder, _ffi_api as _ib_ffi, frame as ib_frame, tirx
from tvm_tirx.script.ir_builder.base import IRBuilderFrame
from tvm_tirx.tirx import Function, TensorType, TileLayout, is_tensor_var
from tvm_tirx.tirx.layout import Axis, Iter

from tilelang import env
from tilelang.jit.exceptions import EagerJITBuildError, JITNoBuilderError
from tilelang.language.frame import clear_let_values, register_let_value
from tilelang.language.kernel import KernelLaunchFrame
from tilelang.utils import side_effect

from .. import dtypes as dt
from . import utils
from .ast import BaseBuilder, IRGenerator, _mutate_macro, eval_op, has_internal_prim_func, mutate
from .utils import construct_strides

logger = logging.getLogger(__name__)


# Guard iterator/container construction, not reductions (use explicit T.* ops
# for device reductions). Identity keys avoid hashing or comparing user callables.
_BUILTIN_ITERABLE_ARG_MAP = {
    id(func): (func, select_iterables)
    for funcs, select_iterables in (
        ((builtins.enumerate,), lambda args, kwargs: args[:1] or ((kwargs["iterable"],) if "iterable" in kwargs else ())),
        ((builtins.zip,), lambda args, kwargs: args),
        ((builtins.map,), lambda args, kwargs: args[1:]),
        ((builtins.filter,), lambda args, kwargs: args[1:2]),
        # iter(callable, sentinel) does not take an iterable.
        ((builtins.iter,), lambda args, kwargs: args if len(args) == 1 else ()),
        (
            (
                builtins.reversed,
                builtins.list,
                builtins.tuple,
                builtins.set,
                builtins.frozenset,
                builtins.dict,
                builtins.sorted,
            ),
            lambda args, kwargs: args[:1],
        ),
    )
    for func in funcs
}

# Region/block attribute keys whose values are maps merged across multiple calls.
_MERGE_MAP_ATTR_KEYS = frozenset(
    {
        "barrier_init",
        "layout_map",
        "safe_value_map",
        "l2_hit_ratio_map",
        "reducer_info",
        "reducer_info_v2",
        "tl.dtype_tags",
        "tl.ws_pipeline_depth",
        "tl.manual_multi_buffer",
        "tl.buffer_versions_map",
        "tl.buffer_version_mode",
        "tl.ascend_buffer_addresses",
        "tl.l0_sf_bindings",
        "tl.vmi.alloc_kind",
        "tl.simd_pointer_dtypes",
        "tl.aiv_storage_map",
        "tl.local_var_init",
    }
)

# Region/block attribute keys whose values are sequences concatenated across calls.
_MERGE_LIST_ATTR_KEYS = frozenset({"tl.non_restrict_params", "tl.unlimit_memory_scopes"})


def _merge_attr_dicts(target: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge region/block attribute dictionaries using TileLang accumulation rules."""
    merged = dict(target)
    for key, value in incoming.items():
        if key in _MERGE_MAP_ATTR_KEYS and key in merged:
            prev = dict(merged[key])
            prev.update(dict(value))
            merged[key] = prev
        elif key in _MERGE_LIST_ATTR_KEYS and key in merged:
            prev_list = list(merged[key])
            for item in value:
                if not any(
                    (isinstance(p, ir.Node) and isinstance(item, ir.Node) and p.same_as(item))
                    or (not isinstance(p, ir.Node) and not isinstance(item, ir.Node) and p == item)
                    for p in prev_list
                ):
                    prev_list.append(item)
            merged[key] = prev_list
        elif key == "pragma_import_c" and key in merged:
            merged[key] = f"{merged[key]}\n\n{value}"
        else:
            merged[key] = value
    return merged


def _make_tile_layout(shape: Sequence[Any], strides: Sequence[Any] | None) -> TileLayout | None:
    """Build a TIRx TileLayout from explicit shape and strides."""
    if not strides or len(shape) == 0:
        return None
    if len(shape) != len(strides):
        raise ValueError(f"shape length ({len(shape)}) must match strides length ({len(strides)})")
    mem_axis = Axis.m
    iters = [Iter(ext, st, mem_axis) for ext, st in zip(shape, strides)]
    return TileLayout.from_iters(iters, [])


def get_tensor_strides(tensor_var: Var) -> list[Any]:
    """Extract strides from a TensorVar's TileLayout, or return [] if implicit."""
    ty = getattr(tensor_var, "ty", None)
    layout = getattr(ty, "layout", None) if ty is not None else None
    if isinstance(layout, TileLayout) and len(layout.shard) == len(tensor_var.shape):
        return [it.stride for it in layout.shard]
    return []


def unwrap_expr(expr) -> Expr | int | float:
    """Unwrap frontend wrappers and convert into an Expr-like value."""
    if isinstance(expr, AlreadyEmitted):
        expr = expr.value
    if isinstance(expr, Ref):
        return expr.load()
    elif is_var(expr):
        load = TensorLoad(expr, [IntImm("int32", 0)])
        if _is_handle_var(expr):
            return tirx.reinterpret(load, ty=ir.PtrType(ir.PrimType("void")))
        expr = load
    elif isinstance(expr, (EqualOp, NotEqualOp)):
        expr = expr.__tvm_ffi_object__()
    return expr


def _dtype_total_bits(dtype: dt.dtype | dt.TaggedDType) -> int:
    return dtype.bits * dtype.lanes


def _read_buffer_axis(value, is_stride: bool, dim: int, packed_bits: int):
    if not is_stride:
        extent = value.shape[dim]
    elif is_tensor_var(value):
        strides = get_tensor_strides(value)
        if strides:
            return strides[dim]
        return construct_strides(tuple(value.shape))[dim]
    else:
        extent = value.stride()[dim]
    if packed_bits and not is_tensor_var(value):
        extent *= _dtype_total_bits(dt.dtype(value.dtype)) // packed_bits
    return extent


def _coerce_ifexp_arm(val: Any, other_expr: Expr) -> Any:
    if not isinstance(val, (bool, int, float)):
        return val
    ty = getattr(other_expr, "ty", None)
    if not isinstance(ty, ir.PrimType) or ty.dtype.lanes != 1:
        return val
    dtype_val = ty.dtype
    if isinstance(val, float) and not dtype_val.is_float:
        return val
    if (
        dtype_val.type_code == 1  # kDLUInt
        and isinstance(val, int)
        and not isinstance(val, bool)
        and val < 0
    ):
        return val
    return ir.const(val, ty)


def unwrap_cond(expr):
    """Unwrap expr and convert to a bool or primitive condition expression."""
    expr = unwrap_expr(expr)
    if is_tensor_var(expr):
        raise TypeError(f"Tensor `{expr}` cannot be used as condition directly.")
    if isinstance(expr, (IntImm, FloatImm, StringImm)):
        return bool(expr.value)
    elif ir.is_prim_expr(expr):
        return expr
    elif isinstance(expr, (int, bool)) or expr is None:
        return bool(expr)
    else:
        logger.warning(
            f"Python expression `{expr}` is used as condition in TileLang, this is treated as a constant expression.",
            stacklevel=3,
        )
        return bool(expr)


thread_local_storage = threading.local()


class Frame:
    """Virtual context managers used in the frontend only.

    They do not have any runtime representation in the generated TIRx.
    """

    def __enter__(self): ...

    def __exit__(self, exc_type, exc_value, traceback): ...


class MacroFrame(Frame): ...


class ExitedMacroFrame(Frame): ...


class BoolOpFrame(Frame): ...


class ContinueFrame(Frame): ...


class BreakFrame(Frame): ...


class PythonLoopFrame(Frame): ...


@dataclass
class SerialForWithStep:
    start: Expr
    stop: Expr
    step: Expr
    annotations: dict[str, Any] | None = None


@dataclass
class ThreadBindingWithOffset:
    """Wrapper for ``T.thread_binding(start, stop, thread)`` with non-zero start."""

    frame: ib_frame.RegionFrame
    offset: Expr | int


@dataclass
class OutTensor:
    shape: Sequence[Expr]
    dtype: dt.dtype | dt.TaggedDType

    @property
    def strides(self):
        return construct_strides(tuple(self.shape))


@dataclass
class Ref:
    bufload: TensorLoad

    @property
    def buffer(self):
        return self.bufload.source

    @property
    def source(self):
        return self.bufload.source

    def store(self, value):
        tirx.tensor_store(self.bufload.source, list(self.bufload.indices), value)

    def load(self):
        return self.bufload


class UnrollForWithStep(SerialForWithStep): ...


# Runtime frame checks use tuple form; AnyFrame is kept as an annotation alias.
ContinueOrBreak = (ContinueFrame, BreakFrame)
AnyFrame = IRBuilderFrame | Frame

TIR_CONTROL_FRAME = (
    ib_frame.WhileFrame,
    ib_frame.ForFrame,
    ib_frame.IfFrame,
    tirx.frame.FunctionFrame,
)

TIR_VAR_SCOPE_FRAME = (
    ib_frame.WhileFrame,
    ib_frame.ForFrame,
    ib_frame.IfFrame,
    tirx.frame.FunctionFrame,
    MacroFrame,
    KernelLaunchFrame,
)


def register_var_scope_frame(frame_type: type) -> None:
    """Register a backend-specific frame as a variable scope."""
    global TIR_VAR_SCOPE_FRAME
    if frame_type not in TIR_VAR_SCOPE_FRAME:
        TIR_VAR_SCOPE_FRAME += (frame_type,)


def is_var(v: Any) -> bool:
    return is_tensor_var(v) and str(v.scope()) == "local.var"


def _is_handle_var(v: Any) -> bool:
    return is_var(v) and (
        getattr(v, "_tl_dtype_tag", None) == "handle"
        or ((b := Builder.current()) is not None and b.lookup_dtype_tag(v) == "handle")
    )


# phase1: eager jit obtain function signature
# phase2: eager jit elaborate function
# none: not inside eager jit, i.e. it is lazyjit
EagerJITStage = Literal["phase1", "phase2", "none"]


class Builder(BaseBuilder):
    def __init__(self):
        self.frames: list[AnyFrame] = []
        self.ir_builder = IRBuilder()
        self.name_inside_frame: dict[str, AnyFrame] = {}
        self.macro_arg_annot = {}
        self.out_idx = []
        self.out_tensor_cnt = 0
        self.constexpr_var = set()
        self.eager_jit: EagerJITStage = "none"
        self.eager_jit_subs: dict[str, Expr] = {}
        self.func_pass_configs: dict[str, Any] | None = None
        self.func_compile_flags: list[str] | str | None = None
        self.host_mapped_buffers: list[Var] = []
        self.current_file = "<unknown>"
        self.current_line = 0
        self.current_macro_name = "<unknown-macro>"
        # stack to record caller fileline, not callee fileline
        self.macro_fileline_stack: list[tuple[str, int, str]] = []
        self._spans_enabled = env.is_span_enable()
        self._loc_token_stack: list[int] = []
        self._span_first_fileline: tuple[str, int] | None = None
        # Deferred RegionStmt attrs (keyed by pre-order tl.kernel_root index)
        # and Scheme A function-level tl.dtype_tags.
        self._kernel_root_counter: int = 0
        self._region_frame_to_idx: dict[int, int] = {}
        self._pending_region_attrs: dict[int, dict[str, Any]] = {}
        self._host_root_attrs: dict[str, Any] = {}
        self._func_dtype_tags: dict[Var, str] = {}
        # Map from placeholder handle param Var -> upgraded TensorVar
        self._param_replacements: dict[Var, Var] = {}

    @classmethod
    def current(cls) -> Self | None:
        builder = getattr(thread_local_storage, "builder", None)
        return builder

    def register_kernel_root(self, region_frame: ib_frame.RegionFrame) -> int:
        """Assign a stable pre-order index to a newly entered ``tl.kernel_root`` frame."""
        handle = region_frame.__chandle__()
        if handle not in self._region_frame_to_idx:
            idx = self._kernel_root_counter
            self._kernel_root_counter += 1
            self._region_frame_to_idx[handle] = idx
        return self._region_frame_to_idx[handle]

    def add_region_attrs(self, region_frame: ib_frame.RegionFrame | None, attrs: dict[str, Any]) -> None:
        """Accumulate block/region attributes for *region_frame* (or host root if None)."""
        if not attrs:
            return
        if region_frame is None:
            self._host_root_attrs = _merge_attr_dicts(self._host_root_attrs, attrs)
            return
        idx = self.register_kernel_root(region_frame)
        existing = self._pending_region_attrs.get(idx, {})
        self._pending_region_attrs[idx] = _merge_attr_dicts(existing, attrs)

    def record_func_dtype_tag(self, tensor_var: Var, tag: str) -> None:
        """Record a Scheme A logical dtype tag for a function parameter or top-level tensor."""
        self._func_dtype_tags[tensor_var] = tag

    def lookup_dtype_tag(self, tensor_var: Var) -> str | None:
        """Look up a recorded Scheme A logical dtype tag for *tensor_var*."""
        for k, v in self._func_dtype_tags.items():
            if k.same_as(tensor_var):
                return v
        for attrs in self._pending_region_attrs.values():
            tags = attrs.get(dt.DTYPE_TAGS_ATTR)
            if tags:
                for k, v in tags.items():
                    if k.same_as(tensor_var):
                        return v
        host_tags = self._host_root_attrs.get(dt.DTYPE_TAGS_ATTR)
        if host_tags:
            for k, v in host_tags.items():
                if k.same_as(tensor_var):
                    return v
        return None

    def register_param_replacement(self, old_param: Var, new_tensor: Var) -> None:
        """Upgrade a placeholder handle function parameter to a typed TensorVar."""
        self._param_replacements[old_param] = new_tensor

    def is_function_param(self, var: Var) -> bool:
        """Return True if *var* is currently a parameter of the enclosing FunctionFrame."""
        if not IRBuilder.is_in_scope():
            return False
        for frame in reversed(IRBuilder.current().frames):
            if isinstance(frame, tirx.frame.FunctionFrame):
                return any(p.same_as(var) for p in frame.args)
        return False

    @contextmanager
    def prim_func(self, name):
        thread_local_storage.builder = self
        clear_let_values()
        try:
            with self.ir_builder:
                if self._spans_enabled:
                    token = _ib_ffi.IRBuilderPushLoc(self.ir_builder, UnknownLoc())
                    self._loc_token_stack.append(token)
                try:
                    with self.with_frame(tirx.function()):
                        tirx.func_name_(name)
                        yield
                finally:
                    if self._spans_enabled and self._loc_token_stack:
                        self._loc_token_stack.pop()
                        _ib_ffi.IRBuilderPopLoc(self.ir_builder)
            if self.eager_jit != "phase1" and len(self.out_idx) != self.out_tensor_cnt:
                raise RuntimeError("Not all tensor allocated from `T.empty` are returned")
        finally:
            clear_let_values()
            del thread_local_storage.builder

    @contextmanager
    def macro(self, name=None, annotations=None):
        if self.find_frame_idx(BoolOpFrame) is not None:
            raise RuntimeError(
                f"Macro `{name}` is used inside boolean expressions, "
                "please use `if` to replace `M and M`, `M or M`, `M if xxx else M` constructs"
            )
        save = self.name_inside_frame, self.macro_arg_annot
        self.name_inside_frame = {}
        self.macro_arg_annot = annotations or {}
        pos = len(self.frames)
        self.macro_fileline_stack.append((self.current_file, self.current_line, self.current_macro_name))
        self.frames.append(MacroFrame())
        pushed_loc = False
        if self._spans_enabled and IRBuilder.is_in_scope():
            token = _ib_ffi.IRBuilderPushLoc(self.ir_builder, UnknownLoc())
            self._loc_token_stack.append(token)
            pushed_loc = True
        try:
            yield
        finally:
            if pushed_loc and self._loc_token_stack:
                self._loc_token_stack.pop()
                _ib_ffi.IRBuilderPopLoc(self.ir_builder)
            self.frames[pos] = ExitedMacroFrame()
            self.macro_fileline_stack.pop()
            self.name_inside_frame, self.macro_arg_annot = save

    def _apply_pending_region_attrs(self, func: Function) -> Function:
        body = func.body
        if self._pending_region_attrs:
            pending = self._pending_region_attrs
            region_idx = 0

            def _mutate_region(node: RegionStmt, mutator):
                nonlocal region_idx
                my_idx = None
                if node.op.name == "tl.kernel_root":
                    my_idx = region_idx
                    region_idx += 1
                node = mutator.default_mutate(node)
                if my_idx is not None and my_idx in pending:
                    existing = dict(node.attrs.dict) if node.attrs is not None else {}
                    merged = _merge_attr_dicts(existing, pending[my_idx])
                    return RegionStmt(
                        node.op,
                        node.args,
                        node.body_params,
                        DictAttrs(merged),
                        node.body,
                        node.result_vars,
                        node.loc,
                    )
                return node

            body = tvm_ffi.structural_mutate(body, (RegionStmt, _mutate_region))

        if self._host_root_attrs:
            host_attrs = {"tl.block_name": "root", **self._host_root_attrs}
            body = RegionStmt(
                ir.Op.get("tl.kernel_root"),
                [],
                [],
                DictAttrs(host_attrs),
                body,
                [],
                func.loc,
            )

        if not body.same_as(func.body):
            func = func.with_body(body)
        return func

    def _apply_param_replacements(self, func: Function) -> Function:
        if not self._param_replacements:
            return func
        new_params = []
        old_to_data: dict[Var, Expr] = {}
        for p in func.params:
            replaced = None
            for old_p, new_t in self._param_replacements.items():
                if p.same_as(old_p):
                    replaced = new_t
                    old_to_data[old_p] = new_t.data
                    break
            new_params.append(replaced if replaced is not None else p)

        body = func.body
        if old_to_data:

            def _sub_old_param(node: Var, mutator):
                for old_p, data_expr in old_to_data.items():
                    if node.same_as(old_p):
                        return data_expr
                return node

            body = tvm_ffi.structural_mutate(body, (Var, _sub_old_param))

        return Function(new_params, body, func.ret_type, func.attrs, func.loc)

    def get(self) -> Function:
        func = self.ir_builder.get()
        func = self._apply_param_replacements(func)
        func = self._apply_pending_region_attrs(func)
        if self._func_dtype_tags:
            existing_tags = {}
            if func.attrs is not None and dt.DTYPE_TAGS_ATTR in func.attrs:
                existing_tags = dict(func.attrs[dt.DTYPE_TAGS_ATTR])
            existing_tags.update(self._func_dtype_tags)
            func = func.with_attr(dt.DTYPE_TAGS_ATTR, existing_tags)
        if self._spans_enabled and self._span_first_fileline is not None:
            from tilelang.ir import make_span, set_prim_func_span

            set_prim_func_span(func, make_span(*self._span_first_fileline))
        return func

    # ------------------------------------------------------------------
    # Source location injection (TILELANG_ENABLE_IR_SPAN)
    # ------------------------------------------------------------------

    def with_buffer_span(self, buffer: Var) -> Var:
        """Stamp an unspanned TensorVar with the current user source location."""
        if not self._spans_enabled or self.current_line <= 0:
            return buffer

        from tilelang.ir import get_buffer_span, make_span, set_buffer_span

        if get_buffer_span(buffer) is None:
            set_buffer_span(buffer, make_span(self.current_file, self.current_line))
        return buffer

    def find_frame_idx(self, frame: type | tuple[type, ...], start=0) -> int | None:
        for idx in reversed(range(start, len(self.frames))):
            f = self.frames[idx]
            if isinstance(f, frame):
                return idx
        return None

    def enter_frame(self, frame: AbstractContextManager[Any]):
        self.frames.append(frame)
        res = frame.__enter__()
        if isinstance(frame, ib_frame.RegionFrame) and frame.op.name == "tl.kernel_root":
            self.register_kernel_root(frame)
        return res

    def check_continue_break(self):
        idx = self.find_frame_idx(ContinueOrBreak)
        if idx is not None:
            logger.warning("Statements after continue/break have no effect and will be ignored.", stacklevel=3)

    @contextmanager
    def with_frame(self, frame: AbstractContextManager[Any] | None):
        pop_idx = len(self.frames)
        try:
            yield self.enter_frame(frame)
        except BaseException as exc:
            # Unwind Python frame state without finalizing incomplete TIRx.
            while len(self.frames) > pop_idx:
                self.frames.pop().__exit__(type(exc), exc, exc.__traceback__)
            raise
        while len(self.frames) > pop_idx:
            self.frames.pop().__exit__(None, None, None)

    class _has_if_frame: ...

    def ctx_if(self, cond):
        self.check_continue_break()
        cond = unwrap_cond(cond)
        if ir.is_prim_expr(cond):
            with self.with_frame(tirx.if_(cond)):
                yield self._has_if_frame
        else:
            yield cond

    def ctx_then(self, val):
        if val is self._has_if_frame:
            with self.with_frame(tirx.then_()):
                yield
        else:
            if val:
                yield

    def ctx_else(self, val):
        if val is self._has_if_frame:
            with self.with_frame(tirx.else_()):
                yield
        else:
            if not val:
                yield

    def eval(self, val: Any):
        if isinstance(val, AlreadyEmitted):
            return
        val = unwrap_expr(val)
        if val is None:
            pass
        elif isinstance(val, IRBuilderFrame):
            if isinstance(val, ib_frame.ForFrame):
                logger.warning(
                    "A for-loop frame is being evaluated as a standalone expression. Did you mean to use it in a `for` statement?",
                    stacklevel=2,
                )
            self.enter_frame(val)
        elif isinstance(val, TensorStore):
            tirx.tensor_store(val.dest, list(val.indices), val.value)
        elif isinstance(val, Stmt):
            _ib_ffi.AddToParent(val, UnknownLoc())
        elif is_tensor_var(val) or isinstance(val, Var):
            pass
        elif isinstance(val, Expr):
            tirx.evaluate(val)
        elif isinstance(val, (int, bool)):
            tirx.evaluate(ir.const(val))
        elif isinstance(val, str):
            pass
        else:
            logger.warning(f"Return value `{val}` ({type(val)}) is unused and will be discarded.", stacklevel=2)

    def ctx_for(self, it):
        self.check_continue_break()
        it = unwrap_expr(it)
        if isinstance(it, range):
            from tilelang.language import serial

            it = serial(it.start, it.stop, it.step)
        is_thread_region = isinstance(it, ib_frame.RegionFrame) and len(it.body_params) > 0
        if not isinstance(it, (SerialForWithStep, UnrollForWithStep, ThreadBindingWithOffset, ib_frame.ForFrame)) and not is_thread_region:
            # Python iterables expand the body at IR construction time. TIRx
            # values must be excluded explicitly: Var carries an __iter__ shim
            # for single-binding unpacking and TensorVar.__getitem__ never raises
            # IndexError, so both would iterate instead of failing.
            self.python_iterable(it, "Invalid for loop")
            try:
                iterator = iter(it)
            except TypeError:
                raise TypeError(
                    f"Invalid for loop, got {it}({type(it)}), expect one of the following: "
                    "range, T.serial, T.grid, T.parallel, T.vectorized, T.unroll, T.thread_binding, "
                    "or a Python iterable"
                ) from None
            pos = len(self.frames)
            self.frames.append(PythonLoopFrame())
            try:
                # Keep user-owned generators resumable after a loop break.
                for value in iterator:  # noqa: UP028
                    yield value
            finally:
                # Python loops do not introduce a lexical scope. Keep emitted
                # bindings/allocations alive for later iterations and following code.
                self.frames.pop(pos)
            return
        if isinstance(it, ThreadBindingWithOffset):
            with self.with_frame(it.frame) as v:
                yield it.offset + v
        elif is_thread_region:
            with self.with_frame(it) as v:
                yield v
        elif isinstance(it, (SerialForWithStep, UnrollForWithStep)):
            # Validate and compute the trip count before constructing the frame
            if isinstance(it.step, (int, IntImm)):
                step_value = it.step if isinstance(it.step, int) else int(it.step.value)
                if step_value == 0:
                    raise ValueError("Invalid stepped serial: step must be non-zero")
                if step_value > 0:
                    real_stop = prim.ceildiv(it.stop - it.start, step_value)
                else:
                    real_stop = prim.ceildiv(it.start - it.stop, -step_value)
            else:
                logger.warning(
                    f"Non-constant step `{it.step}` in serial range may produce unexpected results. Consider using a constant step if possible.",
                    stacklevel=2,
                )
                real_stop = prim.ceildiv(it.stop - it.start, it.step)
            if isinstance(it, UnrollForWithStep):
                real_frame = tirx.unroll(real_stop, annotations=it.annotations)
            elif isinstance(it, SerialForWithStep):
                real_frame = tirx.serial(real_stop, annotations=it.annotations)
            else:
                raise TypeError(
                    f"Invalid for loop, got {it}({type(it)}), expect one of the following: "
                    "range, T.serial, T.unroll, T.grid, T.parallel, T.vectorized, T.thread_binding"
                )
            with self.with_frame(real_frame) as v:
                IRBuilder.name("_tmp", v)
                yield it.start + v * it.step
        else:
            if not isinstance(it, ib_frame.ForFrame):
                raise TypeError(
                    f"Invalid for loop, got {it}({type(it)}), expect one of the following: "
                    "range, T.serial, T.grid, T.parallel, T.vectorized, T.unroll, T.thread_binding"
                )
            with self.with_frame(it) as v:
                yield v

    def _is_python_loop_control(self):
        idx = self.find_frame_idx((PythonLoopFrame, ib_frame.ForFrame, ib_frame.WhileFrame, MacroFrame))
        if idx is None or not isinstance(self.frames[idx], PythonLoopFrame):
            return False
        if self.find_frame_idx(ib_frame.IfFrame, start=idx + 1) is not None:
            raise NotImplementedError(
                "Cannot lower break/continue targeting a compile-time Python iterable loop under a device-side condition: "
                "the expanded loop has no runtime control-flow target. Use T.serial over runtime-indexable data, "
                "or a compile-time condition."
            )
        return True

    def ctx_continue(self):
        self.check_continue_break()
        if self._is_python_loop_control():
            raise self.PythonLoopContinue
        # add a dummy frame for checking code after continue/break
        self.enter_frame(ContinueFrame())
        tirx.continue_()

    def ctx_break(self):
        self.check_continue_break()
        if self._is_python_loop_control():
            raise self.PythonLoopBreak
        # add a dummy frame for checking code after continue/break
        self.enter_frame(BreakFrame())
        tirx.break_()

    def ctx_while(self, cond):
        self.check_continue_break()
        cond_v = cond()
        cond_v_unwrap = unwrap_cond(cond_v)
        if not ir.is_prim_expr(cond_v_unwrap):
            if cond_v_unwrap:
                raise RuntimeError(
                    f"Infinite while loop detected in TileLang\n"
                    f"Condition: {cond_v}({type(cond_v)}) => {cond_v_unwrap}({type(cond_v_unwrap)})\n"
                )
            else:
                logger.warning(
                    "While loop condition is always false; the loop body will be skipped.\n"
                    f"Condition: {cond_v} ({type(cond_v)}) => {cond_v_unwrap} ({type(cond_v_unwrap)})\n",
                    stacklevel=2,
                )
        with self.with_frame(tirx.while_(cond_v_unwrap)):
            yield None

    def bind(self, name, value, annot=BaseBuilder.empty, *, loop_target=False):
        self.check_continue_break()

        if isinstance(value, AlreadyEmitted):
            value = value.value

        # At function top-level before T.match_buffer / T.Tensor annotations,
        # keep pure shape expressions as raw Exprs to avoid emitting Bind stmts.
        if (
            ir.is_prim_expr(value)
            and isinstance(self.frames[-1], tirx.frame.FunctionFrame)
            and side_effect(value) <= int(CallEffectKind.Pure)
        ):
            return value

        locals = self.get_parent_locals()

        # Handle type-annotation-only statement: `A: T.Tensor((M, N), T.float32)`
        if value is self.empty:
            orig_value = locals.get(name, value)
            if is_tensor_var(annot) and str(annot.scope()) == "global":
                from tilelang.language.proxy import match_buffer

                logical_dtype = dt.resolve_tensor_logical_dtype(annot)
                strides = get_tensor_strides(annot) or None
                matched = match_buffer(
                    orig_value,
                    annot.shape,
                    logical_dtype,
                    strides=strides,
                    name=name,
                )
                IRBuilder.name(name, matched)
                return self.with_buffer_span(matched)
            else:
                return orig_value

        # Only a live Ref/alloc_var is a store target; loop targets and the
        # rewriter's `_` temporaries always bind fresh.
        if loop_target or name == "_" or self.binding_expired(name):
            orig_value = self.empty
        else:
            orig_value = locals.get(name, self.empty)

        # Convert deferred comparison ops to Expr so Ref/alloc_var store paths recognise them.
        if isinstance(value, (EqualOp, NotEqualOp)):
            value = value.__tvm_ffi_object__()

        if isinstance(orig_value, Ref) and (isinstance(value, (int, float)) or ir.is_prim_expr(value)):
            orig_value.store(value)
            return orig_value
        if is_var(orig_value):
            if _is_handle_var(orig_value) and isinstance(getattr(value, "ty", None), ir.PtrType):
                value = tirx.reinterpret(value, ty="uint64")
                tirx.tensor_store(orig_value, [IntImm("int32", 0)], value)
                return orig_value
            if isinstance(value, (int, float)) or ir.is_prim_expr(value):
                tirx.tensor_store(orig_value, [IntImm("int32", 0)], value)
                return orig_value

        # 2. Quick return for trivial types
        if isinstance(value, (tuple, list, tvm_ffi.Array, int, float, str)):
            self.name_inside_frame.pop(name, None)
            return value
        if isinstance(value, IntImm) and value.ty.dtype == "int32":
            return int(value.value)
        if isinstance(value, Var):
            # Bind TVM Var/TensorVar names and record scope so reusing the same
            # Python name across different for-frames works cleanly.
            if is_tensor_var(value):
                self.with_buffer_span(value)
            IRBuilder.name(name, value)
            if name != "_":
                frame = self.find_frame_idx(TIR_VAR_SCOPE_FRAME)
                assert frame is not None, f"Variable `{name}` is not defined inside any control flow."
                self.name_inside_frame[name] = self.frames[frame]
            return value

        # 3. Bind immutable tilelang objects
        res = self.bind_immutable(name, value)
        if is_tensor_var(res):
            self.with_buffer_span(res)

        # 4. Check variable scope
        if name != "_":
            frame = self.find_frame_idx(TIR_VAR_SCOPE_FRAME)
            assert frame is not None, f"Variable `{name}` is not defined inside any control flow."
            self.name_inside_frame[name] = self.frames[frame]
        return res

    def binding_expired(self, name: str | None) -> bool:
        """Whether `name` was last bound inside a TIRx region that has since closed."""
        frame = self.name_inside_frame.get(name)
        return frame is not None and frame not in self.frames

    def unwrap_value(self, value):
        """Unwrap tilelang objects to get their inner value."""
        value = unwrap_expr(value)
        # handle bx, by = tl.Kernel(128, 128), rval is frame
        if isinstance(value, IRBuilderFrame):
            return self.enter_frame(value)
        else:
            return value

    def bind_immutable(self, name, value):
        """Bind an immutable tilelang object."""
        if name == "_":
            # use _tmp to make the generated tirx more readable
            name = "_tmp"
        if isinstance(value, AlreadyEmitted):
            value = value.value
        if isinstance(value, IRBuilderFrame):
            return self.enter_frame(value)
        elif isinstance(value, OutTensor):
            storage_dtype, tag = dt.split_storage_dtype_and_tag(value.dtype)
            layout = _make_tile_layout(value.shape, value.strides)
            arg = tirx.arg_(
                name,
                TensorType(
                    value.shape,
                    storage_dtype,
                    layout=layout,
                ),
            )
            if tag is not None:
                dt.record_tensor_dtype_tag(arg, tag, is_param=True)
            arg._out_idx = self.out_tensor_cnt
            self.out_tensor_cnt += 1
            return arg
        elif isinstance(value, Var):
            IRBuilder.name(name, value)
            return value
        elif isinstance(value, TensorRegion):
            if value.source.dtype.lanes == 1:
                analyzer = sym.Analyzer()
                extents = [analyzer.simplify(r.extent) for r in value.region]
                non_unit_axes = [
                    i for i, ext in enumerate(extents) if not (isinstance(ext, IntImm) and int(ext.value) == 1)
                ]
                if len(non_unit_axes) <= 1 and all(isinstance(ext, IntImm) and int(ext.value) >= 1 for ext in extents):
                    if len(non_unit_axes) == 1:
                        axis = non_unit_axes[0]
                        lanes = int(extents[axis].value)
                        indices = [
                            prim.Ramp(r.begin, ir.const(1, r.begin.ty), lanes) if i == axis else r.begin
                            for i, r in enumerate(value.region)
                        ]
                    else:
                        indices = [r.begin for r in value.region]
                    load_expr = TensorLoad(value.source, indices)
                    var = tirx.bind_(load_expr, name=name)
                    if isinstance(var, Var):
                        register_let_value(var, value)
                        IRBuilder.name(name, var)
                    return var
            return value
        elif isinstance(value, Expr):
            var = tirx.bind_(value, name=name)
            if isinstance(var, Var):
                register_let_value(var, value)
                IRBuilder.name(name, var)
            return var
        else:
            return value

    def assign_slice(self, lval: Any, sl: slice, value: Any, annot=BaseBuilder.empty):
        self.check_continue_break()
        if annot is not self.empty:
            logger.warning("Type annotation on slice assignment is not supported and will be ignored.", stacklevel=2)
        if is_tensor_var(lval):
            tirx.tensor_store(lval, sl, value)
        else:
            return super().assign_slice(lval, sl, value)

    def aug_assign(self, op, target, aug_value, name: str | None = None):
        self.check_continue_break()
        if isinstance(target, Ref):
            target.store(eval_op(op, target.bufload, aug_value))
            return target
        elif is_var(target):
            tirx.tensor_store(target, [IntImm("int32", 0)], eval_op(op, target[0], aug_value))
            return target
        elif is_tensor_var(target):
            raise RuntimeError(
                f"Attempting to update tensor `{target}` using augmented assignment.\n"
                "Please use slice assignment, e.g. `buf[0] += value` instead."
            )
        elif isinstance(target, Var):
            # Treat augmented assignment on immutable vars (SSA) as re-binding:
            #   x -= y  ==>  x = x - y
            name = name or getattr(target, "orig_name", None) or target.name  # type: ignore[attr-defined]
            res = eval_op(op, target, aug_value)

            # Mirror the `bind` fast-path at FunctionFrame top level.
            if (
                ir.is_prim_expr(res)
                and isinstance(self.frames[-1], tirx.frame.FunctionFrame)
                and side_effect(res) <= int(CallEffectKind.Pure)
            ):
                return res

            res = self.bind_immutable(name, res)
            if name != "_":
                frame = self.find_frame_idx(TIR_VAR_SCOPE_FRAME)
                assert frame is not None, f"Variable `{name}` is not defined inside any control flow."
                self.name_inside_frame[name] = self.frames[frame]
            return res
        else:
            return super().aug_assign(op, target, aug_value, name=name)

    def aug_assign_slice(self, op, target, sl, aug_value):
        self.check_continue_break()
        if is_tensor_var(target):
            tirx.tensor_store(target, sl, eval_op(op, target[sl], aug_value))
        else:
            return super().aug_assign_slice(op, target, sl, aug_value)

    def boolop(self, op, left, right=None):
        left = unwrap_cond(left)
        if ir.is_prim_expr(left):
            with self.with_frame(BoolOpFrame()):
                if op == "And":
                    return prim.And(left, right())
                if op == "Or":
                    return prim.Or(left, right())
                if op == "Not":
                    return prim.Not(left)
            raise RuntimeError(f"Unsupported boolean operator: {op}")
        else:
            return super().boolop(op, left, right)

    def unaryop(self, op, operand):
        if op == "UAdd" and ir.is_prim_expr(operand):
            # Expr overloads unary minus and invert but not unary plus.
            # Unary plus is the identity on numbers, so hand back the operand.
            return operand
        return super().unaryop(op, operand)

    def ifexp(self, cond, then, otherwise):
        cond = unwrap_cond(cond)
        if ir.is_prim_expr(cond):
            with self.with_frame(BoolOpFrame()):
                t_val = then()
                f_val = otherwise()
                if ir.is_prim_expr(t_val):
                    f_val = _coerce_ifexp_arm(f_val, t_val)
                elif ir.is_prim_expr(f_val):
                    t_val = _coerce_ifexp_arm(t_val, f_val)
                return tirx.if_then_else(cond, t_val, f_val)
        else:
            return super().ifexp(cond, then, otherwise)

    def ret(self, value=None):
        self.check_continue_break()
        if value is None:
            value = tuple()
        elif isinstance(value, tuple):
            value = tuple(self.unwrap_value(v) for v in value)
        else:
            value = self.unwrap_value(value)
        last_macro = self.find_frame_idx(MacroFrame)
        if last_macro is not None:
            frame = self.find_frame_idx(TIR_CONTROL_FRAME, start=last_macro)
            if frame is not None:
                raise NotImplementedError(
                    "In tilelang macro, return from control flow is not supported yet. \n"
                    "You should allocate a var before the control flow, assign value inside the blocks, \n"
                    "and return the var after the control flow. i.e.\n"
                    "```\n"
                    "@T.macro\n"
                    "def my_macro(cond):\n"
                    "    a = T.alloc_var(T.float16)\n"
                    "    if cond:\n"
                    "        a = 1.0\n"
                    "    return a\n"
                    "```"
                )
            return value
        else:
            if self.eager_jit == "phase1":
                return NotImplemented
            if not isinstance(value, tuple):
                value = (value,)
            for v in value:
                if not is_tensor_var(v) or not hasattr(v, "_out_idx"):
                    raise RuntimeError(f"Only tensor allocated from `T.empty` can be returned in a prim_func, got {v}({type(v)})")
                # convert 0, 1, 2 => -3, -2, -1 as the out tensor index
                self.out_idx.append(v._out_idx - self.out_tensor_cnt)
            if len(self.out_idx) != self.out_tensor_cnt:
                raise RuntimeError(f"Not all tensor from `T.empty` are returned, only got {value}")
            return NotImplemented

    def ctx_with(self, ctx):
        self.check_continue_break()
        if isinstance(ctx, IRBuilderFrame):
            return self.with_frame(ctx)
        else:
            return super().ctx_with(ctx)

    def assert_expr(self, cond, msg=None):
        self.check_continue_break()
        cond = unwrap_cond(cond)
        if msg is None:
            msg = "Assertion failed"
        if ir.is_prim_expr(cond):
            tirx.assert_(cond, msg)
        elif not cond:
            raise AssertionError(msg)

    def rval(self, name: str | None, value: Any) -> Any:
        if self.binding_expired(name):
            raise RuntimeError(
                f"Immutable variable `{name}` is used outside its defining region!\n"
                f"variable `{name}` is defined in frame: {self.name_inside_frame[name]}, current frames: {self.frames}."
            )
        return self.unwrap_value(value)

    def macro_arg(self, name, value):
        annot_value = self.macro_arg_annot.get(name, None)
        if annot_value is Var or annot_value is Ref:
            if annot_value is Var:
                logger.warning("Use `T.Var` as macro annotations is deprecated, please use `T.Ref`")
            if isinstance(value, TensorLoad):
                if is_var(value.source):
                    return value.source
                idx = [self.bind("_", idx) for idx in value.indices]
                return Ref(TensorLoad(value.source, idx))
            if isinstance(value, TensorRegion):
                region = [Range.from_min_extent(self.bind("_", x.begin), self.bind("_", x.extent)) for x in value.region]
                return TensorRegion(value.source, region, value.ty)
            raise ValueError(
                f"To pass as reference, argument `{name}` is expected to be a variable or a tensor region, but got {value}({type(value)})"
            )
        elif isinstance(value, (int, float)) or ir.is_prim_expr(value):
            return self.bind(name, value)
        else:
            return value

    def prim_func_arg(self, name, value):
        if isinstance(value, Var):
            tag = getattr(value, "_tl_dtype_tag", None)
            arg = tirx.arg_(name, value)
            if is_tensor_var(arg):
                self.with_buffer_span(arg)
            if tag is not None:
                dt.record_tensor_dtype_tag(arg, tag, is_param=True)
            return arg
        elif value is self.empty:
            raise ValueError(f"Argument `{name}` is not annotated")
        elif isinstance(value, Hashable):
            return value
        else:
            raise TypeError(f"Unsupported argument type: {value}({type(value)}) for argument `{name}`.")

    def arg(self, name, value):
        if self.find_frame_idx(MacroFrame) is not None:
            return self.macro_arg(name, value)
        else:
            return self.prim_func_arg(name, value)

    def iter_call(self, func, /, *args, **kwargs):
        from tilelang.language import serial

        if func is builtins.range:
            return serial(*args, **kwargs)
        return func(*args, **kwargs)

    def python_iterable(self, value, context):
        """Reject device values before Python can acquire an iterator over them."""
        if isinstance(value, (Expr, TensorRegion, Ref, EqualOp, NotEqualOp)):
            raise TypeError(
                f"{context}: a TIRx expression or tensor is not iterable (got {type(value).__name__}). "
                "Use range(n) or T.serial(n) in a for statement to loop over a runtime extent, "
                "or iterate over a Python container such as [expr] or tensor.shape."
            )
        if isinstance(value, (SerialForWithStep, ThreadBindingWithOffset, IRBuilderFrame)):
            raise TypeError(
                f"{context}: a TileLang loop or IR builder frame is not a compile-time Python iterable. "
                "Use TileLang loop constructors directly in a for statement; "
                "use range with compile-time bounds in a comprehension."
            )
        return value

    def resolve_call(self, func):
        entry = _BUILTIN_ITERABLE_ARG_MAP.get(id(func))
        if entry is None:
            return func
        return partial(self._call_python_builtin, *entry)

    def _call_python_builtin(self, func, select_iterables, /, *args, **kwargs):
        """Check iterable operands before a builtin hides or consumes them."""
        for value in select_iterables(args, kwargs):
            self.python_iterable(value, f"{func.__name__}()")
        return func(*args, **kwargs)

    def comprehension_filter(self, cond):
        cond = unwrap_cond(cond)
        if ir.is_prim_expr(cond):
            raise TypeError("Comprehension filters must be evaluable at compile time; use a serial loop with an if statement instead.")
        return cond

    def constexpr(self, name: str, dtype: str = "int32") -> Var:
        storage_dtype = dt.get_storage_dtype(dtype)
        var = Var(name, storage_dtype)
        self.constexpr_var.add(var)
        var.orig_name = name
        return var

    def set_fileline(self, filename: str, lineno: int, name: str):
        self.current_file = filename
        self.current_line = lineno
        self.current_macro_name = name
        if self._spans_enabled and lineno > 0:
            if self._span_first_fileline is None:
                self._span_first_fileline = (filename, lineno)
            if self._loc_token_stack and IRBuilder.is_in_scope():
                from tilelang.ir import make_span

                _ib_ffi.IRBuilderUpdateLoc(self.ir_builder, self._loc_token_stack[-1], make_span(filename, lineno))

    def get_fileline_stack(self, stacklevel=1):
        stack = self.macro_fileline_stack + [(self.current_file, self.current_line, self.current_macro_name)]
        return stack[: len(stack) - stacklevel + 1]

    def skip_kernel_ctx(self):
        return self.eager_jit == "phase1"


_P = ParamSpec("_P")
_T = TypeVar("_T")


if TYPE_CHECKING:

    class PrimFunc(Generic[_P, _T], Function):
        params: list[Var]
        body: Stmt
        ret_type: ir.Type
        attrs: ir.DictAttrs | None
        loc: Location
        ir_gen: IRGenerator[_P, _T] | None
        orig_func: Callable[_P, _T] | None

else:
    PrimFunc = Function


@dataclass
class Macro(Generic[_P, _T]):
    name: str
    orig_func: Callable[_P, _T]
    ir_gen: IRGenerator[_P, _T]
    annotations: dict[str, Any]

    @property
    def source(self) -> str:
        return self.ir_gen.source

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        builder = Builder.current()
        if builder is None:
            raise JITNoBuilderError("T.macro can only be used inside @tilelang.jit")

        with builder.macro(self.name, self.annotations):
            res = self.ir_gen.gen(builder)(*args, **kwargs)
        return res

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return id(self) == id(other)


def macro(func: Callable[_P, _T] = None) -> Macro[_P, _T]:
    """Decorator that converts a Python function into a TileLang macro."""

    def impl(func: Callable[_P, _T]) -> Macro[_P, _T]:
        annotations = get_type_hints(func)
        return Macro(name=func.__name__, orig_func=func, ir_gen=_mutate_macro(func), annotations=annotations)

    return impl(func) if func is not None else impl


def get_type_hints(func):
    annot = getattr(func, "__annotations__", None)
    if annot is None:
        raise TypeError(f"Failed to get function type hints, {func} is not a function")
    hints = {}
    globalns = func.__globals__
    localns = utils.get_func_nonlocals(func)
    for name, value in annot.items():
        if name == "return":
            continue
        if isinstance(value, (dt.dtype, dt.TaggedDType)):
            hints[name] = value
            continue
        if value is None:
            value = type(None)
        if isinstance(value, str):
            try:
                _, v = value.split(".", maxsplit=1)
            except ValueError:
                v = value
            if v in dt._all_dtypes:
                try:
                    hints[name] = eval(value, globalns, localns)
                    continue
                except Exception:
                    pass
            value = ForwardRef(value, module=func.__module__)
            hints[name] = _eval_type(value, globalns=globalns, localns=localns)
        else:
            hints[name] = value
    return hints


def const(name: str, dtype: str = "int32") -> Var | tuple[Var, ...]:
    """Declare constexpr variables for dynamic tensor dimensions (eager mode only)."""
    builder = Builder.current()
    if builder is None or builder.eager_jit == "none":
        raise JITNoBuilderError("T.const() can only be used inside @tilelang.jit (eager mode)")

    if builder.eager_jit == "phase1":
        if "," in name:
            names = re.split(r"\s*,\s*", name)
            return tuple(builder.constexpr(n, dtype) for n in names)
        if " " in name:
            names = re.split(r"\s+", name)
            return tuple(builder.constexpr(n, dtype) for n in names)
        else:
            return builder.constexpr(name, dtype)
    elif builder.eager_jit == "phase2":
        if "," in name:
            names = re.split(r"\s*,\s*", name)
            return tuple(builder.eager_jit_subs[n] for n in names)
        if " " in name:
            names = re.split(r"\s+", name)
            return tuple(builder.eager_jit_subs[n] for n in names)
        else:
            return builder.eager_jit_subs[name]


def annotate_compile_flags(flags: list[str] | str) -> None:
    """Annotate additional device compile flags inside a function body."""
    builder = Builder.current()
    if builder is None:
        raise JITNoBuilderError("T.annotate_compile_flags() can only be used inside @tilelang.jit or @T.prim_func")
    if builder.eager_jit == "phase1":
        return
    builder.func_compile_flags = flags


def annotate_pass_configs(configs: dict[str, Any]) -> None:
    """Annotate pass configuration inside a function body."""
    builder = Builder.current()
    if builder is None:
        raise JITNoBuilderError("T.annotate_pass_configs() can only be used inside @tilelang.jit or @T.prim_func")
    if builder.eager_jit == "phase1":
        return
    builder.func_pass_configs = configs


def _patch_prim_func_attrs(pf: Function, builder: Builder) -> Function:
    """Attach function-level out_idx, pass_configs, compile_flags, and host-mapped params."""
    if builder.host_mapped_buffers:
        from tilelang.engine.host_mapped import HOST_MAPPED_PARAMS_ATTR, get_host_mapped_params

        indices = set(get_host_mapped_params(pf))
        for buffer in builder.host_mapped_buffers:
            matches = [i for i, param in enumerate(pf.params) if is_tensor_var(param) and param.same_as(buffer)]
            if not matches:
                raise ValueError(f"Host-mapped tensor {buffer.name!r} must be a function parameter")
            indices.update(matches)
        pf = pf.with_attr(HOST_MAPPED_PARAMS_ATTR, sorted(indices))
    if builder.out_idx:
        pf = pf.with_attr("tilelang_out_idx", builder.out_idx)
    if builder.func_pass_configs is not None:
        pf = pf.with_attr("tilelang_pass_configs", builder.func_pass_configs)
    if builder.func_compile_flags is not None:
        flags = builder.func_compile_flags
        if isinstance(flags, str):
            flags = [flags]
        pf = pf.with_attr("tilelang_compile_flags", flags)
    return pf


@dataclass
class TirTemplate(Generic[_P, _T]):
    """Template for generating TIRx Function with dynamic shape substitution."""

    name: str
    prim_func: Function
    matcher: dict[Var, tuple[str, str, int, str, int]] | None = None
    constexprs: set[Var] = None
    is_lazy_style: bool = False
    ir_gen: IRGenerator[_P, _T] | None = None

    @staticmethod
    def _missing_constexpr_error(const_name: str, param_name: str) -> ValueError:
        return ValueError(
            f"Cannot find value for constexpr variable `{const_name}`\n"
            f"Please provide it as a keyword argument, e.g. `{const_name}=<value>`\n"
            f"Or provide the corresponding tensor argument `{param_name}`."
        )

    @classmethod
    def create(
        cls, name: str, func: Function, constexpr: set[Var], ir_gen: IRGenerator[_P, _T] | None = None
    ) -> TirTemplate[_P, _T]:
        matcher = {}
        for param in func.params:
            if not is_tensor_var(param):
                continue
            logical_bits = _dtype_total_bits(param.dtype)
            for i, s in enumerate(param.shape):
                if s in constexpr and s not in matcher:
                    packed_bits = logical_bits if (logical_bits < 8 and i == len(param.shape) - 1) else 0
                    matcher[s] = (param.name, "shape", i, s.name, packed_bits)
            strides = get_tensor_strides(param)
            for i, s in enumerate(strides):
                if s in constexpr and s not in matcher:
                    packed_bits = logical_bits if (logical_bits < 8 and i != len(strides) - 1) else 0
                    matcher[s] = (param.name, "stride", i, s.name, packed_bits)
        for s in constexpr:
            if s not in matcher:
                shapes = {p: p.shape for p in func.params if is_tensor_var(p)}
                strides_map = {p: get_tensor_strides(p) for p in func.params if is_tensor_var(p)}
                raise RuntimeError(
                    f"Constexpr variable `{s}` is not used in any tensor shape or stride.\n"
                    "At least one **DIRECT** usage is required. Please check:\n"
                    "(1) the variable is not used\n"
                    f"(2) all uses are indirect, e.g. {s} * 2, {s} * 3. (you can replace them with separate constexpr variables)\n"
                    f"Tensor shapes: {shapes}\n"
                    f"Tensor strides: {strides_map}"
                )
        matcher = {k: matcher[k] for k in constexpr}
        return cls(name=name, prim_func=func, matcher=matcher, constexprs=constexpr, is_lazy_style=False, ir_gen=ir_gen)

    @classmethod
    def from_lazy_style(cls, name: str, func: Function) -> TirTemplate[_P, _T]:
        """Create template from lazy-style function that returns Function directly."""
        return cls(name=name, prim_func=func, is_lazy_style=True)

    def _parse_phase2_key(self, **kwargs):
        if not self.matcher:
            return ()
        result = []
        for k, ty, i, name, packed_bits in self.matcher.values():
            if name in kwargs:
                result.append(kwargs[name])
            elif k in kwargs:
                result.append(_read_buffer_axis(kwargs[k], ty == "stride", i, packed_bits))
            else:
                raise self._missing_constexpr_error(name, k)
        return tuple(result)

    def get_tir(self, tensor_args, given_tensor_args, kwargs):
        if self.is_lazy_style:
            return self.prim_func
        values = self._parse_phase2_key(**given_tensor_args, **kwargs)
        subs = {name.orig_name: value for name, value in zip(self.matcher, values)}
        builder = Builder()
        builder.eager_jit = "phase2"
        builder.eager_jit_subs = subs
        with builder.prim_func(self.name):
            self.ir_gen.gen(builder)(**tensor_args, **kwargs)
        pf = builder.get()
        pf = _patch_prim_func_attrs(pf, builder)
        return pf


_MISSING_ARG = object()
_ExtraJITKwargsKey = tuple[tuple[str, Any], ...]


def _make_jit_key(values: tuple[Any, ...], *, context: str = "JIT compile-time arguments") -> tuple[Any, ...]:
    """Validate compile-time values without changing their cache-key semantics."""

    try:
        hash(values)
    except TypeError as exc:
        raise TypeError(
            f"{context} must be hashable: {exc}. Use immutable, hashable values such as tuples instead of lists or dicts."
        ) from exc
    return values


@dataclass(frozen=True)
class _BoundJITArgs:
    """JIT arguments split into phase-1 key, runtime tensors, and compile kwargs."""

    p1_key: tuple[Any, ...]
    tensor_args: dict[str, Any]
    compile_kwargs: dict[str, Any]


class _JITArgumentBinder:
    """Bind Python JIT calls into TileLang's phase-1 cache inputs."""

    def __init__(
        self,
        signature: inspect.Signature,
        tensor_arg_names: set[str],
    ):
        self.signature = signature
        self.tensor_arg_names = tensor_arg_names
        self.params = tuple(signature.parameters.values())
        for param in self.params:
            if param.name not in tensor_arg_names and param.default is not inspect.Parameter.empty:
                _make_jit_key((param.default,), context=f"Default value for JIT compile-time parameter {param.name!r}")
        self.param_names = tuple(param.name for param in self.params)
        self.arity = len(self.param_names)
        self.param_index = {name: i for i, name in enumerate(self.param_names)}
        self.defaults = tuple(param.default if param.default is not inspect.Parameter.empty else _MISSING_ARG for param in self.params)
        self.required_indices = tuple(i for i, value in enumerate(self.defaults) if value is _MISSING_ARG)
        self.positional_param_count = sum(
            1 for param in self.params if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        self.use_signature_bind = any(
            param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for param in self.params
        )
        self.tensor_indices = tuple(i for i, name in enumerate(self.param_names) if name in tensor_arg_names)
        self.num_tensors = len(self.tensor_indices)
        self.tensor_is_prefix = self.tensor_indices == tuple(range(self.num_tensors))
        self.compile_indices = tuple(i for i, name in enumerate(self.param_names) if name not in tensor_arg_names)
        self.compile_param_index = {self.param_names[i]: i for i in self.compile_indices}
        self.required_compile_indices = tuple(i for i in self.required_indices if self.param_names[i] not in tensor_arg_names)
        self.min_positional_compile_args = max(self.required_compile_indices, default=-1) + 1
        required_tensor_indices = tuple(i for i in self.tensor_indices if self.defaults[i] is _MISSING_ARG)
        self.min_positional_tensor_args = max(required_tensor_indices, default=-1) + 1
        self.all_default_p1_key: tuple[Any, ...] | None = (
            tuple(self.defaults[i] for i in self.compile_indices) if not self.required_compile_indices else None
        )

    def bind(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _BoundJITArgs:
        if self.use_signature_bind:
            return self._bind_with_signature(args, kwargs)
        p1_key, slots, extra_kwargs = self.bind_slots(args, kwargs)
        tensor_args, compile_kwargs = self.materialize_dicts(slots, extra_kwargs)
        return _BoundJITArgs(p1_key, tensor_args, compile_kwargs)

    def bind_no_tensor_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
        if self.tensor_arg_names:
            raise ValueError("bind_no_tensor_key is only valid for JIT functions without tensor arguments")
        if self.use_signature_bind:
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return self._pack_no_tensor_key(bound.arguments)
        p1_key, _, _ = self.bind_slots(args, kwargs)
        return p1_key

    @staticmethod
    def _extra_key(extra_kwargs: dict[str, Any]) -> _ExtraJITKwargsKey:
        return tuple(sorted(extra_kwargs.items()))

    def _pack_no_tensor_key(self, arguments: dict[str, Any]) -> tuple[Any, ...]:
        p1_values: list[Any] = []
        for param in self.params:
            value = arguments[param.name]
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                if value:
                    p1_values.append(self._extra_key(value))
            else:
                p1_values.append(value)
        return _make_jit_key(tuple(p1_values))

    def _pack_bound_arguments(
        self,
        arguments: dict[str, Any],
        extra_kwargs: dict[str, Any] | None = None,
    ) -> _BoundJITArgs:
        p1_values: list[Any] = []
        tensor_args: dict[str, Any] = {}
        compile_kwargs: dict[str, Any] = {}
        extra_kwargs = extra_kwargs or {}
        for param in self.params:
            name = param.name
            value = arguments[name]
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                if value:
                    p1_values.append(self._extra_key(value))
                    compile_kwargs.update(value)
                continue
            if name in self.tensor_arg_names:
                tensor_args[name] = value
            else:
                p1_values.append(value)
                compile_kwargs[name] = value
        if extra_kwargs:
            p1_values.append(self._extra_key(extra_kwargs))
            compile_kwargs.update(extra_kwargs)
        return _BoundJITArgs(_make_jit_key(tuple(p1_values)), tensor_args, compile_kwargs)

    def _bind_with_signature(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _BoundJITArgs:
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return self._pack_bound_arguments(bound.arguments)

    def bind_slots(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], Sequence[Any], dict[str, Any] | None]:
        n_args = len(args)
        if n_args > self.positional_param_count:
            raise TypeError(f"too many positional arguments for JIT function: expected at most {self.positional_param_count}, got {n_args}")

        if not kwargs:
            if n_args < self.min_positional_compile_args:
                for index in self.required_compile_indices:
                    if index >= n_args:
                        raise TypeError(f"missing a required argument: '{self.param_names[index]}'")
            slots: tuple[Any, ...] = args if n_args == self.arity else args + self.defaults[n_args:]
            if not self.tensor_indices:
                return _make_jit_key(slots), slots, None
            if not self.compile_indices:
                return (), slots, None
            if n_args <= self.compile_indices[0] and self.all_default_p1_key is not None:
                return self.all_default_p1_key, slots, None
            return _make_jit_key(tuple([slots[i] for i in self.compile_indices])), slots, None

        values = list(self.defaults)
        if n_args:
            values[:n_args] = args
        extra_kwargs: dict[str, Any] | None = None
        for name, value in kwargs.items():
            index = self.param_index.get(name)
            if index is None:
                if extra_kwargs is None:
                    extra_kwargs = {name: value}
                else:
                    extra_kwargs[name] = value
                continue
            if index < n_args:
                raise TypeError(f"got multiple values for argument '{name}'")
            values[index] = value

        for index in self.required_compile_indices:
            if values[index] is _MISSING_ARG:
                raise TypeError(f"missing a required argument: '{self.param_names[index]}'")

        if not self.tensor_indices:
            p1_raw = (*values, self._extra_key(extra_kwargs)) if extra_kwargs is not None else tuple(values)
        elif extra_kwargs is None:
            p1_raw = tuple([values[i] for i in self.compile_indices]) if self.compile_indices else ()
        else:
            p1_raw = (*[values[i] for i in self.compile_indices], self._extra_key(extra_kwargs))
        return _make_jit_key(p1_raw), values, extra_kwargs

    def extract_runtime_args(self, slots: Sequence[Any], n_positional: int, has_kwargs: bool) -> Sequence[Any]:
        if not self.tensor_indices:
            return ()
        if not has_kwargs and self.tensor_is_prefix and n_positional >= self.min_positional_tensor_args:
            return slots if len(slots) == self.num_tensors else slots[: self.num_tensors]
        return tuple([v for i in self.tensor_indices if (v := slots[i]) is not _MISSING_ARG])

    def materialize_dicts(
        self,
        slots: Sequence[Any],
        extra_kwargs: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        names = self.param_names
        tensor_args = {names[i]: v for i in self.tensor_indices if (v := slots[i]) is not _MISSING_ARG}
        compile_kwargs = {names[i]: slots[i] for i in self.compile_indices}
        if extra_kwargs is not None:
            compile_kwargs.update(extra_kwargs)
        return tensor_args, compile_kwargs

    def make_phase2_matcher(
        self,
        matcher: dict[Var, tuple[str, str, int, str, int]] | None,
    ) -> Callable[[Sequence[Any], dict[str, Any] | None], tuple[Any, ...]]:
        if not matcher:
            return lambda slots, extra_kwargs: ()

        entries = tuple(
            (name, k, self.param_index.get(k, -1), self.compile_param_index.get(name, -1), ty == "stride", i, packed_bits)
            for k, ty, i, name, packed_bits in matcher.values()
        )
        plain_shape_slots = (
            tuple((param_slot, dim) for _, _, param_slot, _, _, dim, _ in entries)
            if all(
                param_slot >= 0 and const_slot < 0 and not is_stride and not packed_bits
                for _, _, param_slot, const_slot, is_stride, _, packed_bits in entries
            )
            else None
        )

        def match_general(slots: Sequence[Any], extra_kwargs: dict[str, Any] | None) -> tuple[Any, ...]:
            result = []
            for const_name, param_name, param_slot, const_slot, is_stride, dim, packed_bits in entries:
                if extra_kwargs is not None and const_name in extra_kwargs:
                    result.append(extra_kwargs[const_name])
                elif const_slot >= 0:
                    result.append(slots[const_slot])
                elif param_slot >= 0 and slots[param_slot] is not _MISSING_ARG:
                    result.append(_read_buffer_axis(slots[param_slot], is_stride, dim, packed_bits))
                else:
                    raise TirTemplate._missing_constexpr_error(const_name, param_name)
            return tuple(result)

        if plain_shape_slots is None:
            return match_general

        def match_plain_shapes(slots: Sequence[Any], extra_kwargs: dict[str, Any] | None) -> tuple[Any, ...]:
            if extra_kwargs is None:
                try:
                    return tuple([slots[s].shape[d] for s, d in plain_shape_slots])
                except AttributeError:
                    if all(slots[s] is not _MISSING_ARG for s, _ in plain_shape_slots):
                        raise
            return match_general(slots, extra_kwargs)

        return match_plain_shapes


@dataclass
class JITFunc(Generic[_P, _T]):
    """Internal wrapper for JIT-compiled functions (lazy and eager styles)."""

    orig_func: Callable[_P, _T]
    signature: inspect.Signature
    arg_names: list[str]
    tensor_args: dict[str, Var]
    tensor_args_defaults: dict[str, Any]
    ir_gen: IRGenerator[_P, _T]
    mode: Literal["auto", "lazy", "eager"] = "auto"

    def __post_init__(self):
        self.p1_cache: dict[Any, TirTemplate[_P, _T]] = {}
        self._p2_matchers: dict[Any, Callable[[Sequence[Any], dict[str, Any] | None], tuple[Any, ...]]] = {}
        self._argument_binder = _JITArgumentBinder(self.signature, set(self.tensor_args))

    def _parse_phase1_key(self, *args, **kwargs):
        bound = self._argument_binder.bind(args, kwargs)
        return bound.p1_key, bound.tensor_args, bound.compile_kwargs

    def _is_lazy_style(self, *args, **kwargs) -> bool:
        if has_internal_prim_func(self.orig_func):
            return True
        try:
            inspect.signature(self.orig_func).bind(*args, **kwargs)
        except TypeError:
            return False
        bound = self._argument_binder.bind(args, kwargs)
        try:
            fn = self.orig_func(*args, **kwargs)
            if isinstance(fn, Function):
                self.p1_cache[bound.p1_key] = TirTemplate.from_lazy_style(self.orig_func.__name__, fn)
                return True
            return False
        except (JITNoBuilderError, EagerJITBuildError):
            return False

    def _build_tir_template(self, *args, **kwargs) -> TirTemplate[_P, _T]:
        if self.mode == "lazy":
            return TirTemplate.from_lazy_style(self.orig_func.__name__, self.orig_func(*args, **kwargs))
        elif self.mode == "eager":
            builder = Builder()
            builder.eager_jit = "phase1"
            with builder.prim_func(self.orig_func.__name__):
                self.ir_gen.gen(builder)(**self.tensor_args, **kwargs)
            pf = builder.get()
            pf.orig_func = self.orig_func
            return TirTemplate.create(self.orig_func.__name__, pf, builder.constexpr_var, self.ir_gen)
        else:
            raise ValueError(f"Invalid jit mode: {self.mode}, expected 'lazy' or 'eager'")

    def _resolve_phase2_key(
        self,
        p1_key: tuple[Any, ...],
        slots: Sequence[Any],
        extra_kwargs: dict[str, Any] | None,
    ) -> tuple[Any, ...]:
        p2_matcher = self._p2_matchers.get(p1_key)
        if p2_matcher is None:
            tir_temp = self.p1_cache.get(p1_key)
            if tir_temp is None:
                _, compile_kwargs = self._argument_binder.materialize_dicts(slots, extra_kwargs)
                tir_temp = self._build_tir_template(**compile_kwargs)
                self.p1_cache[p1_key] = tir_temp
            p2_matcher = self._argument_binder.make_phase2_matcher(tir_temp.matcher)
            self._p2_matchers[p1_key] = p2_matcher
        return p2_matcher(slots, extra_kwargs)

    def resolve_call(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, Any], Sequence[Any]]:
        binder = self._argument_binder
        if binder.use_signature_bind:
            key, kernel_args = self.parse_args(*args, **kwargs)
            return key, tuple(kernel_args.values())

        p1_key, slots, extra_kwargs = binder.bind_slots(args, kwargs)
        if not self.tensor_args:
            return (p1_key, None), ()
        p2_key = self._resolve_phase2_key(p1_key, slots, extra_kwargs)
        return (p1_key, p2_key), binder.extract_runtime_args(slots, len(args), bool(kwargs))

    def parse_args(self, *args, **kwargs):
        binder = self._argument_binder
        if not self.tensor_args:
            p1_key = binder.bind_no_tensor_key(args, kwargs)
            return (p1_key, None), {}
        if binder.use_signature_bind:
            bound = binder.bind(args, kwargs)
            tir_temp = self.p1_cache.get(bound.p1_key)
            if tir_temp is None:
                tir_temp = self._build_tir_template(**bound.compile_kwargs)
                self.p1_cache[bound.p1_key] = tir_temp
            p2_key = tir_temp._parse_phase2_key(**bound.tensor_args, **bound.compile_kwargs)
            return (bound.p1_key, p2_key), bound.tensor_args

        p1_key, slots, extra_kwargs = binder.bind_slots(args, kwargs)
        p2_key = self._resolve_phase2_key(p1_key, slots, extra_kwargs)
        tensor_args, _ = binder.materialize_dicts(slots, extra_kwargs)
        return (p1_key, p2_key), tensor_args

    def get_tir(self, *args, **kwargs):
        bound = self._argument_binder.bind(args, kwargs)
        if bound.p1_key not in self.p1_cache:
            if self.mode == "lazy":
                template = self._build_tir_template(*args, **kwargs)
            else:
                template = self._build_tir_template(**bound.compile_kwargs)
            self.p1_cache[bound.p1_key] = template
        return self.p1_cache[bound.p1_key].get_tir(
            self.tensor_args,
            bound.tensor_args,
            bound.compile_kwargs,
        )

    def __call__(self, *args, **kwargs):
        return self.get_tir(*args, **kwargs)

    def set_mode(self, mode: Literal["lazy", "eager"]):
        self.mode = mode

    _PROXIED_ATTRS = frozenset({"__closure__", "__code__", "__name__", "__globals__", "__wrapped__"})

    def __getattr__(self, name):
        if name in JITFunc._PROXIED_ATTRS:
            if name == "__wrapped__":
                return self.orig_func
            return getattr(self.orig_func, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


def substitute_primfunc(func: Function, vmap: dict[Var, Expr]) -> Function:
    """Substitute variables in a ``tirx.Function`` (including TensorType shapes/layouts)."""
    analyzer = sym.Analyzer()

    def _sub_var(node: Var, mutator):
        if node in vmap:
            return analyzer.simplify(vmap[node])
        return mutator.default_mutate(node)

    return tvm_ffi.structural_mutate(func, (Var, _sub_var))


def prim_func(func: Callable[_P, _T] = None, *, eager_jit: bool = False) -> PrimFunc[_P, _T] | JITFunc[_P, _T]:
    def impl(func: Callable[_P, _T]) -> PrimFunc[_P, _T] | Callable[_P, PrimFunc[_P, _T]]:
        sig = inspect.signature(func)
        ir_gen = mutate(func)
        func_annot = get_type_hints(func)
        annot = {}
        for param in sig.parameters.values():
            if param.kind == param.POSITIONAL_ONLY:
                raise TypeError(f"prim_func does not support positional-only parameters: `{param.name}`")
            if param.name in ir_gen.extra_type_hints:
                annot[param.name] = ir_gen.extra_type_hints[param.name]
            elif param.name in func_annot:
                annot[param.name] = func_annot[param.name]
        for k in annot:
            if not isinstance(annot[k], (type, Expr)) and callable(annot[k]) and get_origin(annot[k]) is None:
                annot[k] = annot[k]()

        if eager_jit:
            arg_names = list(sig.parameters.keys())
            tensor_args = {k: v for k, v in annot.items() if isinstance(v, Var)}
            tensor_args_defaults = {
                k: sig.parameters[k].default for k in tensor_args if sig.parameters[k].default is not sig.parameters[k].empty
            }
            return JITFunc(func, sig, arg_names, tensor_args, tensor_args_defaults, ir_gen)
        else:
            try:
                builder = Builder()
                with builder.prim_func(func.__name__):
                    ir_gen.gen(builder)(**annot)
                built = builder.get()
                built = _patch_prim_func_attrs(built, builder)
                built.orig_func = func
                return built
            except Exception as e:
                logger.fatal(f"Failed to build prim_func from {func.__name__}\nargs={annot}\nsource={ir_gen.source}")
                raise e

    return impl(func) if func is not None else impl
