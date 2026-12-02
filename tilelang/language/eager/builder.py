from __future__ import annotations
from contextlib import contextmanager, AbstractContextManager, suppress
from dataclasses import dataclass
import inspect
import builtins
from functools import partial

from tilelang import env
from tilelang.language.kernel import KernelLaunchFrame
from tvm_ffi.container import Map
from tvm.ir.base import Span
from tvm.ir.expr import Range
from tvm.tirx.stmt import BufferRegion
from tvm.tirx.stmt_functor import substitute
from .ast import BaseBuilder, IRGenerator, _mutate_macro, eval_op, has_internal_prim_func, mutate
from .utils import construct_strides
from tilelang.language.frame import clear_let_values, register_let_value
from tilelang.utils import side_effect
import tvm
from tvm.tirx import Buffer
from tvm.script.ir_builder import tirx, IRBuilder

from tvm.tirx.expr import BufferLoad, CallEffectKind, EqualOp, FloatImm, IntImm, NotEqualOp, PrimExpr, StringImm, Var
from typing import TYPE_CHECKING, Any, Generic, TypeVar, ForwardRef, Literal, get_origin, ParamSpec
from collections.abc import Callable
from typing_extensions import Self
from collections.abc import Hashable
from collections.abc import Sequence

from .. import dtypes as dt
from . import utils
from tilelang.jit.exceptions import JITNoBuilderError, EagerJITBuildError
import threading
import logging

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


def unwrap_expr(expr) -> PrimExpr | int | float:
    """
    unwrap expr and convert it into PrimExpr like
    """
    if isinstance(expr, tirx.meta_var):
        expr = expr.value
    elif isinstance(expr, Ref):
        return expr.load()
    elif is_var(expr):
        expr = tirx.BufferLoad(expr, indices=[0])
    elif isinstance(expr, (EqualOp, NotEqualOp)):
        expr = expr.asobject()
    return expr


_STORAGE_DTYPE_BITS_CACHE: dict[Any, int] = {}


def _dtype_total_bits(dtype: dt.dtype) -> int:
    return dtype.bits * dtype.lanes


def _packed_storage_factor_for_bits(logical_bits: int, value) -> int:
    if logical_bits == 0 or isinstance(value, Buffer):
        return 1

    raw_dtype = value.dtype
    storage_bits = _STORAGE_DTYPE_BITS_CACHE.get(raw_dtype)
    if storage_bits is None:
        storage_dtype = dt.dtype(raw_dtype)
        storage_bits = _dtype_total_bits(storage_dtype)
        with suppress(TypeError):
            _STORAGE_DTYPE_BITS_CACHE[raw_dtype] = storage_bits
    return storage_bits // logical_bits


def _packed_storage_factor(buffer: Buffer, value) -> int:
    if isinstance(value, Buffer):
        return 1

    logical_bits = _dtype_total_bits(buffer.dtype)
    if logical_bits >= 8:
        return 1

    return _packed_storage_factor_for_bits(logical_bits, value)


def _extract_logical_dim(value, is_stride: bool, dim: int, packed_logical_bits: int):
    if not is_stride:
        res = value.shape[dim]
    elif isinstance(value, Buffer):
        return value.strides[dim]
    else:
        res = value.stride()[dim]
    if packed_logical_bits:
        res *= _packed_storage_factor_for_bits(packed_logical_bits, value)
    return res


def _logical_shape_value(value, buffer: Buffer, dim: int):
    shape = value.shape[dim]
    if dim == len(buffer.shape) - 1:
        shape *= _packed_storage_factor(buffer, value)
    return shape


def _logical_stride_value(value, buffer: Buffer, dim: int):
    if isinstance(value, Buffer):
        return value.strides[dim]

    stride = value.stride()[dim]
    if dim != len(buffer.strides) - 1:
        stride *= _packed_storage_factor(buffer, value)
    return stride


def unwrap_cond(expr):
    """
    unwrap expr and convert to bool condition
    """
    expr = unwrap_expr(expr)
    if isinstance(expr, (IntImm, FloatImm, StringImm)):
        return bool(expr.value)
    elif isinstance(expr, PrimExpr):
        return expr
    elif isinstance(expr, Buffer):
        raise TypeError(f"Buffer `{expr}` cannot be used as condition directly.")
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
    """
    Frame are virtual context managers used in frontend only
    They do not have any runtime representation in the generated TIR.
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
    start: PrimExpr
    stop: PrimExpr
    step: PrimExpr
    annotations: dict[str, Any] | None = None


@dataclass
class OutTensor:
    shape: Sequence[PrimExpr]
    dtype: dt.dtype

    @property
    def strides(self):
        return construct_strides(tuple(self.shape))


@dataclass
class Ref:
    bufload: BufferLoad

    @property
    def buffer(self):
        return self.bufload.buffer

    def store(self, value):
        tirx.buffer_store(self.bufload.buffer, value, self.bufload.indices)

    def load(self):
        return self.bufload


class UnrollForWithStep(SerialForWithStep): ...


# Runtime frame checks use tuple form; AnyFrame is kept as an annotation alias.
ContinueOrBreak = (ContinueFrame, BreakFrame)
AnyFrame = tirx.frame.IRBuilderFrame | Frame

TIR_CONTROL_FRAME = (
    tirx.frame.WhileFrame,
    tirx.frame.ForFrame,
    tirx.frame.IfFrame,
    tirx.frame.PrimFuncFrame,
)

TIR_VAR_SCOPE_FRAME = (
    tirx.frame.WhileFrame,
    tirx.frame.ForFrame,
    tirx.frame.IfFrame,
    tirx.frame.PrimFuncFrame,
    MacroFrame,
    KernelLaunchFrame,
)


def register_var_scope_frame(frame_type: type) -> None:
    """Register a backend-specific frame as a variable scope."""
    global TIR_VAR_SCOPE_FRAME
    if frame_type not in TIR_VAR_SCOPE_FRAME:
        TIR_VAR_SCOPE_FRAME += (frame_type,)


def is_var(v: Any) -> bool:
    return isinstance(v, Buffer) and v.scope() == "local.var"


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
        self.eager_jit_subs: dict[str, PrimExpr] = {}
        self.func_pass_configs: dict[str, Any] | None = None
        self.func_compile_flags: list[str] | str | None = None
        self.host_mapped_buffers: list[Buffer] = []
        self.current_file = "<unknown>"
        self.current_line = 0
        self.current_macro_name = "<unknown-macro>"
        # stack to record caller fileline, not callee fileline
        self.macro_fileline_stack: list[tuple[str, int, str]] = []
        self._spans_enabled = env.is_span_enable()
        # Pending leaf segment: (stmt_frame, stmt_count, file, line) recorded
        # by set_fileline; stmts appended to the frame afterwards belong to
        # that source statement until the next set_fileline / frame exit.
        self._span_pending: tuple[Any, int, str, int] | None = None
        self._span_first_fileline: tuple[str, int] | None = None

    @classmethod
    def current(cls) -> Self:
        builder = getattr(thread_local_storage, "builder", None)
        return builder

    @contextmanager
    def prim_func(self, name):
        thread_local_storage.builder = self
        clear_let_values()
        try:
            with self.ir_builder, self.with_frame(tirx.prim_func()):
                tirx.func_name(name)
                yield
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
        # here we add a ExitedMacroFrame to preserve the frame stack inside macro
        # because macro may bind some variable, and return it
        #
        # ```py
        # @T.macro
        # def foo(x):
        #    y = x + 1
        #    return y
        # @T.prim_func
        # def bar():
        #    c = foo(1) # macro generates let y = x + 1
        #    d = c # d = c should lay inside frame of `let y = x + 1`
        self.macro_fileline_stack.append((self.current_file, self.current_line, self.current_macro_name))
        self.frames.append(MacroFrame())
        yield
        self.frames[pos] = ExitedMacroFrame()
        self.macro_fileline_stack.pop()
        self.name_inside_frame, self.macro_arg_annot = save

    def get(self) -> PrimFunc:
        if self._spans_enabled:
            self._flush_span_pending()
        func = self.ir_builder.get()
        if self._spans_enabled and self._span_first_fileline is not None:
            from tilelang.ir import make_span, set_prim_func_span

            set_prim_func_span(func, make_span(*self._span_first_fileline))
        return func

    # ------------------------------------------------------------------
    # Source span injection (TILELANG_ENABLE_IR_SPAN)
    # ------------------------------------------------------------------

    def with_buffer_span(self, buffer: Buffer) -> Buffer:
        """Stamp an unspanned buffer with the current user source location."""
        if not self._spans_enabled or self.current_line <= 0:
            return buffer

        from tilelang.ir import get_buffer_span, make_span, set_buffer_span

        if get_buffer_span(buffer) is None:
            set_buffer_span(buffer, make_span(self.current_file, self.current_line))
        return buffer

    def _current_stmt_frame(self):
        """The innermost open frame whose `stmts` accumulates emitted stmts."""
        for frame in reversed(self.frames):
            if isinstance(frame, tirx.frame.TIRFrame):
                f = frame
                # KernelLaunchFrame nests launch/block frames entered C++-side;
                # leaf statements accumulate in its innermost sub-frame.
                while isinstance(f, KernelLaunchFrame) and len(f.frames) > 0 and isinstance(f.frames[-1], tirx.frame.TIRFrame):
                    f = f.frames[-1]
                return f
        return None

    def _flush_span_pending(self):
        """Stamp stmts appended since the last recorded source statement."""
        if self._span_pending is None:
            return
        from tilelang.ir import get_stmt_span, make_span, set_stmt_span

        frame, start, file, line = self._span_pending
        self._span_pending = None
        if line <= 0:
            return
        try:
            stmts = frame.stmts
        except Exception:
            return
        span = make_span(file, line)
        for i in range(start, len(stmts)):
            if get_stmt_span(stmts[i]) is None:
                set_stmt_span(stmts[i], span)

    def _stamp_new_parent_stmts(self, parent, start: int, file: str, line: int):
        """Stamp stmts produced by an exited frame into its parent frame.

        Frames like KernelLaunchFrame assemble a whole subtree (launch grid
        loops, block realize) whose intermediate nodes never pass through
        `with_frame`; stamp every still-unspanned stmt in the produced
        subtree with the frame's entry line. Nodes already stamped with their
        own statement line keep their span.
        """
        if parent is None or line <= 0:
            return
        from tilelang.ir import get_stmt_span, make_span, set_stmt_span
        from tvm.tirx.stmt_functor import post_order_visit

        try:
            stmts = parent.stmts
        except Exception:
            return
        if len(stmts) <= start:
            return
        span = make_span(file, line)

        def stamp(node):
            if isinstance(node, tvm.tirx.Stmt) and get_stmt_span(node) is None:
                set_stmt_span(node, span)

        for i in range(start, len(stmts)):
            post_order_visit(stmts[i], stamp)

    def find_frame_idx(self, frame: type | tuple[type, ...], start=0) -> int | None:
        for idx in reversed(range(start, len(self.frames))):
            f = self.frames[idx]
            if isinstance(f, frame):
                return idx

    def enter_frame(self, frame: AbstractContextManager[Any]):
        self.frames.append(frame)
        return frame.__enter__()

    def check_continue_break(self):
        idx = self.find_frame_idx(ContinueOrBreak)
        if idx is not None:
            logger.warning("Statements after continue/break have no effect and will be ignored.", stacklevel=3)

    @contextmanager
    def with_frame(self, frame: AbstractContextManager[Any] | None):
        pop_idx = len(self.frames)
        span_entry = None
        if self._spans_enabled and frame is not None:
            # Record the enclosing stmt container and the entry position (the
            # `with`/`for` line), so stmts this frame produces into its parent
            # can be stamped after it exits.
            parent = self._current_stmt_frame()
            span_entry = (
                parent,
                len(parent.stmts) if parent is not None else 0,
                self.current_file,
                self.current_line,
            )
        try:
            yield self.enter_frame(frame)
        except BaseException as exc:
            # Unwind Python frame state without finalizing incomplete TIR.
            while len(self.frames) > pop_idx:
                self.frames.pop().__exit__(type(exc), exc, exc.__traceback__)
            raise
        if self._spans_enabled:
            # Flush leaf stmts of the frame being exited before its __exit__
            # moves them into the produced node.
            self._flush_span_pending()
        while len(self.frames) > pop_idx:
            self.frames.pop().__exit__(None, None, None)
        if self._spans_enabled and span_entry is not None:
            self._stamp_new_parent_stmts(*span_entry)

    class _has_if_frame: ...

    def ctx_if(self, cond):
        self.check_continue_break()
        cond = unwrap_cond(cond)
        if isinstance(cond, PrimExpr):
            with self.with_frame(tirx.If(cond)):
                yield self._has_if_frame
        else:
            yield cond

    def ctx_then(self, val):
        if val is self._has_if_frame:
            with self.with_frame(tirx.Then()):
                yield
        else:
            if val:
                yield

    def ctx_else(self, val):
        if val is self._has_if_frame:
            with self.with_frame(tirx.Else()):
                yield
        else:
            if not val:
                yield

    def eval(self, val: Any):
        val = unwrap_expr(val)
        if val is None:
            pass
        elif isinstance(val, tirx.frame.IRBuilderFrame):
            if isinstance(val, tirx.frame.ForFrame):
                logger.warning(
                    "A for-loop frame is being evaluated as a standalone expression. Did you mean to use it in a `for` statement?",
                    stacklevel=2,
                )
            self.enter_frame(val)
        elif isinstance(val, PrimExpr):
            tirx.evaluate(val)
        elif isinstance(val, (int, bool)):
            tirx.evaluate(tvm.tirx.const(val))
        elif isinstance(val, str):
            pass
        elif isinstance(val, tvm.tirx.stmt.BufferStore):
            tirx.buffer_store(val.buffer, val.value, val.indices, val.predicate)
        elif isinstance(val, (Buffer, Var)):
            pass
        else:
            logger.warning(f"Return value `{val}` ({type(val)}) is unused and will be discarded.", stacklevel=2)

    def ctx_for(self, it):
        self.check_continue_break()
        it = unwrap_expr(it)
        if isinstance(it, range):
            from tilelang.language import serial

            it = serial(it.start, it.stop, it.step)
        if not isinstance(it, (SerialForWithStep, UnrollForWithStep, tirx.frame.ForFrame)):
            # Python iterables expand the body at IR construction time. TIR
            # values must be excluded explicitly: Var carries an __iter__ shim
            # for single-binding unpacking and Buffer.__getitem__ never raises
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
                # lets/allocations alive for later iterations and following code.
                self.frames.pop(pos)
            return
        if isinstance(it, (SerialForWithStep, UnrollForWithStep)):
            # Validate and compute the trip count before constructing the frame
            if isinstance(it.step, (int, IntImm)):
                step_value = it.step if isinstance(it.step, int) else it.step.value
                if step_value == 0:
                    raise ValueError("Invalid stepped serial: step must be non-zero")
                if step_value > 0:
                    real_stop = tirx.ceildiv(it.stop - it.start, step_value)
                else:
                    real_stop = tirx.ceildiv(it.start - it.stop, -step_value)
            else:
                logger.warning(
                    f"Non-constant step `{it.step}` in serial range may produce unexpected results. Consider using a constant step if possible.",
                    stacklevel=2,
                )
                real_stop = tirx.ceildiv(it.stop - it.start, it.step)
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
            if not isinstance(it, tirx.frame.ForFrame):
                raise TypeError(
                    f"Invalid for loop, got {it}({type(it)}), expect one of the following: "
                    "range, T.serial, T.grid, T.parallel, T.vectorized, T.unroll, T.thread_binding"
                )
            with self.with_frame(it) as v:
                yield v

    def _is_python_loop_control(self):
        idx = self.find_frame_idx((PythonLoopFrame, tirx.frame.ForFrame, tirx.frame.WhileFrame, MacroFrame))
        if idx is None or not isinstance(self.frames[idx], PythonLoopFrame):
            return False
        if self.find_frame_idx(tirx.frame.IfFrame, start=idx + 1) is not None:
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
        tirx.evaluate(tirx.continue_loop())

    def ctx_break(self):
        self.check_continue_break()
        if self._is_python_loop_control():
            raise self.PythonLoopBreak
        # add a dummy frame for checking code after continue/break
        self.enter_frame(BreakFrame())
        tirx.evaluate(tirx.break_loop())

    def ctx_while(self, cond):
        self.check_continue_break()
        cond_v = cond()
        cond_v_unwrap = unwrap_cond(cond_v)
        if not isinstance(cond_v_unwrap, PrimExpr):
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
        with self.with_frame(tirx.While(cond_v_unwrap)):
            yield None

    def bind(self, name, value, annot=BaseBuilder.empty, *, loop_target=False):
        self.check_continue_break()

        # in prim func, before T.match_buffer
        # user may write some shape size expression like
        #   ```py
        #   M = T.const('M')
        #   M_2 = M * 2
        #   A = T.match_buffer(A, (M, M_2))
        #   ```
        # If not deal properly, M_2 will be treated as a LetStmt, and causes error in match_buffer
        # here we do a quick check in prim_func_frame, if the value is pure expr, we directly return it
        if (
            isinstance(value, PrimExpr)
            and isinstance(self.frames[-1], tirx.frame.PrimFuncFrame)
            and side_effect(value) <= CallEffectKind.Pure.value
        ):
            return value

        locals = self.get_parent_locals()

        # Handle type annotation
        if value is self.empty:
            orig_value = locals.get(name, value)
            if isinstance(annot, Buffer) and annot.scope() == "global":
                from tilelang.language import match_buffer

                return self.with_buffer_span(
                    IRBuilder.name(
                        name,
                        match_buffer(
                            orig_value,
                            annot.shape,
                            annot.dtype,
                            strides=annot.strides,
                        ),
                    )
                )
            else:
                return orig_value

        # Only a live Ref/alloc_var is a store target; loop targets and the
        # rewriter's `_` temporaries always bind fresh.
        if loop_target or name == "_" or self.binding_expired(name):
            orig_value = self.empty
        else:
            orig_value = locals.get(name, self.empty)

        # if orig_value is a local.var, we use buffer_store to modify it immutably
        #   however, if rvalue is not a PrimExpr, such as buffer,
        #   we should not use buffer_store, and bind it instead
        #   ```py
        #   a = tl.alloc_var('float32')  # bind var `a`
        #   a = tl.alloc_var('float32')  # bind a new var `a_1`
        #   a = tl.alloc_shared((1,), T.float32) # bind a to new buffer
        #   b = a                        # get value of var `b = a_1[0]``
        #   c = tl.alloc_var('float32')  # bind var `c`
        #   c = a                        # get and assign `c[0] = a_1[0]`
        #   ```
        # Convert deferred comparison ops to PrimExpr so that Ref/alloc_var
        # store paths below can recognise them as assignable values.
        if isinstance(value, (EqualOp, NotEqualOp)):
            value = value.asobject()

        if isinstance(orig_value, Ref) and isinstance(value, (int, float, PrimExpr)):
            orig_value.store(value)
            return orig_value
        if is_var(orig_value) and isinstance(value, (int, float, PrimExpr)):
            tirx.buffer_store(orig_value, value, 0)
            return orig_value

        # 2. Quick return for trivil types
        if isinstance(value, (tuple, list, tvm.ffi.Array, int, float, str)):
            self.name_inside_frame.pop(name, None)
            return value
        if isinstance(value, tirx.IntImm) and value.dtype == "int32":
            return value.value
        if isinstance(value, (Var, Buffer)):
            # Bind TVM Var/Buffer names and also record scope so reusing the same
            # Python name (e.g., loop vars like `i`) across different for-frames
            # works without triggering out-of-scope errors.
            if isinstance(value, Buffer):
                self.with_buffer_span(value)
            IRBuilder.name(name, value)
            if name != "_":
                frame = self.find_frame_idx(TIR_VAR_SCOPE_FRAME)
                assert frame is not None, f"Variable `{name}` is not defined inside any control flow."
                self.name_inside_frame[name] = self.frames[frame]
            return value

        # 3. Bind immutable tilelang objects
        res = self.bind_immutable(name, value)
        if isinstance(res, Buffer):
            self.with_buffer_span(res)

        # 4. Check variable scope
        if name != "_":
            frame = self.find_frame_idx(TIR_VAR_SCOPE_FRAME)
            assert frame is not None, f"Variable `{name}` is not defined inside any control flow."
            self.name_inside_frame[name] = self.frames[frame]
        return res

    def binding_expired(self, name: str | None) -> bool:
        """Whether `name` was last bound inside a TIR region that has since closed."""
        frame = self.name_inside_frame.get(name)
        return frame is not None and frame not in self.frames

    def unwrap_value(self, value):
        """
        Unwrap some tilelang objects to get their inner value
        """
        value = unwrap_expr(value)
        # handle bx, by = tl.Kernel(128, 128), rval is frame
        if isinstance(value, tirx.frame.IRBuilderFrame):
            return self.enter_frame(value)
        else:
            return value

    def bind_immutable(self, name, value):
        """
        Bind an immutable tilelang objects.
        The immutability means the result is usually not changed or re-assigned in a python block.
        """
        if name == "_":
            # use _tmp to make the generated tir more readable
            name = "_tmp"
        if isinstance(value, tirx.meta_var):
            return value.value
        elif isinstance(value, tirx.frame.IRBuilderFrame):
            return self.enter_frame(value)
        elif isinstance(value, OutTensor):
            arg = tirx.arg(
                name,
                tirx.buffer(
                    shape=value.shape,
                    dtype=value.dtype,
                    strides=value.strides,
                ),
            )
            arg._out_idx = self.out_tensor_cnt
            self.out_tensor_cnt += 1
            return arg
        elif isinstance(value, (Buffer, tirx.IterVar, tirx.Var)):
            IRBuilder.name(name, value)
            return value
        elif isinstance(value, (PrimExpr, BufferRegion)):
            var = tirx.bind(value)
            register_let_value(var, value)
            IRBuilder.name(name, var)
            return var
        else:
            return value

    def assign_slice(self, lval: Any, sl: slice, value: Any, annot=BaseBuilder.empty):
        self.check_continue_break()
        if annot is not self.empty:
            logger.warning("Type annotation on slice assignment is not supported and will be ignored.", stacklevel=2)
        if isinstance(lval, Buffer):
            tirx.buffer_store(lval, value, sl)
        else:
            return super().assign_slice(lval, sl, value)

    def aug_assign(self, op, target, aug_value, name: str | None = None):
        self.check_continue_break()
        if isinstance(target, Ref):
            target.store(eval_op(op, target.bufload, aug_value))
            return target
        elif is_var(target):
            tirx.buffer_store(target, eval_op(op, target[0], aug_value), 0)
            return target
        elif isinstance(target, Buffer):
            raise RuntimeError(
                f"Attempting to update buffer `{target}` using augmented assignment.\n"
                "Please use slice assignment, e.g. `buf[0] += value` instead."
            )
        elif isinstance(target, Var):
            # Treat augmented assignment on immutable vars (SSA) as re-binding:
            #   x -= y  ==>  x = x - y
            name = name or getattr(target, "orig_name", None) or target.name  # type: ignore[attr-defined]
            res = eval_op(op, target, aug_value)

            # Mirror the `bind` fast-path: if we're at the prim_func frame and the
            # expression is pure, keep it as a raw PrimExpr to avoid creating
            # LetStmts before match_buffer.
            if (
                isinstance(res, PrimExpr)
                and isinstance(self.frames[-1], tirx.frame.PrimFuncFrame)
                and side_effect(res) <= CallEffectKind.Pure.value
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
        if isinstance(target, Buffer):
            tirx.buffer_store(target, eval_op(op, target[sl], aug_value), sl)
        else:
            return super().aug_assign_slice(op, target, sl, aug_value)

    def boolop(self, op, left, right=None):
        left = unwrap_cond(left)
        if isinstance(left, PrimExpr):
            with self.with_frame(BoolOpFrame()):
                if op == "And":
                    return tirx.And(left, right())
                if op == "Or":
                    return tirx.Or(left, right())
                if op == "Not":
                    return tirx.Not(left)
            raise RuntimeError(f"Unsupported boolean operator: {op}")
        else:
            return super().boolop(op, left, right)

    def unaryop(self, op, operand):
        if op == "UAdd" and isinstance(operand, PrimExpr):
            # PrimExpr overloads unary minus and invert but not unary plus.
            # Unary plus is the identity on numbers, so hand back the operand.
            return operand
        return super().unaryop(op, operand)

    def ifexp(self, cond, then, otherwise):
        cond = unwrap_cond(cond)
        if isinstance(cond, PrimExpr):
            with self.with_frame(BoolOpFrame()):
                return tirx.if_then_else(cond, then(), otherwise())
        else:
            return super().ifexp(cond, then, otherwise)

    def ret(self, value=None):
        self.check_continue_break()
        # handle return T.alloc_var()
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
                if not isinstance(v, Buffer) or not hasattr(v, "_out_idx"):
                    raise RuntimeError(f"Only tensor allocated from `T.empty` can be returned in a prim_func, got {v}({type(v)})")
                # convert 0, 1, 2 => -3, -2, -1 as the out tensor index
                self.out_idx.append(v._out_idx - self.out_tensor_cnt)
            if len(self.out_idx) != self.out_tensor_cnt:
                raise RuntimeError(f"Not all tensor from `T.empty` are returned, only got {value}")
            return NotImplemented

    def ctx_with(self, ctx):
        self.check_continue_break()
        if isinstance(ctx, tirx.frame.IRBuilderFrame):
            return self.with_frame(ctx)
        else:
            return super().ctx_with(ctx)

    def assert_expr(self, cond, msg=None):
        self.check_continue_break()
        cond = unwrap_cond(cond)
        if msg is None:
            msg = "Assertion failed"
        if isinstance(cond, PrimExpr):
            self.enter_frame(tirx.Assert(cond, msg))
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
            if isinstance(value, BufferLoad):
                if is_var(value.buffer):
                    return value.buffer
                idx = [self.bind("_", idx) for idx in value.indices]
                # indices = self.bind(f'_', value.indices)
                return Ref(BufferLoad(value.buffer, indices=idx))
            if isinstance(value, BufferRegion):
                region = [Range(self.bind("_", x.begin), end=self.bind("_", x.end) if x.end is not None else None) for x in value.region]
                return BufferRegion(value.buffer, region=region)
            raise ValueError(
                f"To pass as reference, argument `{name}` is expected to be a variable or a buffer region, but got {value}({type(value)})"
            )
        elif isinstance(value, (PrimExpr, int, float)):
            return self.bind(name, value)
        else:
            return value

    def prim_func_arg(self, name, value):
        if isinstance(value, (Buffer, Var)):
            arg = tirx.arg(name, value)
            # Stamp parameter buffers with the signature line (SpanAttacher
            # emits set_fileline with the parameter's own line before each
            # `__tb.arg(...)` call), so diagnostics involving only argument
            # buffers (e.g. T.copy(A, B)) also carry a source location.
            if isinstance(arg, Buffer):
                self.with_buffer_span(arg)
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
        if isinstance(value, (PrimExpr, Buffer, BufferRegion, Ref, EqualOp, NotEqualOp)):
            raise TypeError(
                f"{context}: a TIR expression or buffer is not iterable (got {type(value).__name__}). "
                "Use range(n) or T.serial(n) in a for statement to loop over a runtime extent, "
                "or iterate over a Python container such as [expr] or buffer.shape."
            )
        if isinstance(value, (SerialForWithStep, tirx.frame.IRBuilderFrame)):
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
        if isinstance(cond, PrimExpr):
            raise TypeError("Comprehension filters must be evaluable at compile time; use a serial loop with an if statement instead.")
        return cond

    def constexpr(self, name: str, dtype: str = "int32") -> Var:
        var = tirx.Var(name, dtype)
        self.constexpr_var.add(var)
        var.orig_name = name
        return var

    def set_fileline(self, filename: str, lineno: int, name: str):
        self.current_file = filename
        self.current_line = lineno
        self.current_macro_name = name
        if self._spans_enabled:
            self._flush_span_pending()
            frame = self._current_stmt_frame()
            if frame is not None:
                self._span_pending = (frame, len(frame.stmts), filename, lineno)
                if self._span_first_fileline is None and lineno > 0:
                    self._span_first_fileline = (filename, lineno)

    def get_fileline_stack(self, stacklevel=1):
        stack = self.macro_fileline_stack + [(self.current_file, self.current_line, self.current_macro_name)]
        return stack[: len(stack) - stacklevel + 1]

    def skip_kernel_ctx(self):
        return self.eager_jit == "phase1"


_P = ParamSpec("_P")
_T = TypeVar("_T")


if TYPE_CHECKING:

    class PrimFunc(Generic[_P, _T], tvm.tirx.PrimFunc):
        params: list[tvm.tirx.Var | tvm.tirx.Buffer]
        body: tvm.tirx.Stmt
        ret_type: tvm.ir.Type
        buffer_map: Map[tvm.tirx.Var, tvm.tirx.Buffer]
        attrs: tvm.Attrs | None
        span: Span | None
        ir_gen: IRGenerator[_P, _T] | None
        orig_func: Callable[_P, _T] | None

else:
    PrimFunc = tvm.tirx.PrimFunc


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
    """
    Decorator that converts a Python function into a TileLang macro.
    TileLang macro is very similar to PrimFunc, it can be used in prim_func or another macro.
    Parameters
    ----------
    func : Callable[_P, _T]
        The Python function to be converted into a macro. This function will be analyzed
        and transformed into an IR generation function. The function can take any parameters
        (_P) and return any type (_T).
    Returns
    -------
    Macro[_P, _T]
        A Macro object that wraps the original function with IR generation capabilities.
        The returned Macro preserves the original function's signature (parameters _P and
        return type _T) while adding metaprogramming capabilities.
    Example:
    --------
        >>> @macro
        ... def my_macro(x: T.int32) -> T.int32:
        ...    return x ** 2
        >>> @prim_func
        ... def my_func(A: T.Tensor((10,), T.int32), B: T.Tensor((10,), T.int32)):
        ...    with T.Kernel(1) as _:
        ...        for i in T.serial(10):
        ...            B[i] = my_macro(A[i])
    See Also
    --------
    Macro : The class that wraps macro functions
    mutate : The function that transforms Python code into IR generators
    """

    def impl(func: Callable[_P, _T]) -> Macro[_P, _T]:
        annotations = get_type_hints(func)
        return Macro(name=func.__name__, orig_func=func, ir_gen=_mutate_macro(func), annotations=annotations)

    return impl(func) if func is not None else impl


from typing import _eval_type
import re


def get_type_hints(func):
    annot = getattr(func, "__annotations__", None)
    if annot is None:
        raise TypeError(f"Failed to get function type hints, {func} is not a function")
    hints = {}
    # Build eval namespaces from function globals plus captured closure variables
    # This lets annotations reference symbols like `n`, `h`, or dtype vars
    # defined in the outer scope of a nested function.
    globalns = func.__globals__
    # Here we add nonlocals into localns, to capture the parameters declared in the parent function
    # ```py
    # def foo():
    #   n = 128 # n is nonlocal
    #   def bar(
    #       A: T.Tensor(n, T.float32) # we add nonlocal in its eval context
    #   ):
    #      for i in range(n): ...
    # ```
    #
    # This is incomplete and buggy
    #   the only bug scenario the function body doesn't use the parameters
    #   but such define-no-use scenario is very rare in writing kernels
    #
    # ```py
    # def foo():
    #   n = 128
    #   def bar(A: T.Tensor((n,), T.float32)):
    #     ... # empty function, do not use `n`
    localns = utils.get_func_nonlocals(func)
    for name, value in annot.items():
        if name == "return":
            continue
        if isinstance(value, tvm.DataType):
            hints[name] = value
            continue
        if value is None:
            value = type(None)
        if isinstance(value, str):
            # if the annotation is string, is can be: (i) a T.float32 like annotations, (ii) a ForwardRef object
            # typing doesn't handle (i), it will try to interpret T.float32
            #    typing see: T.float32 is str('float32'), and there is no object named `flaot32` and give a NameError
            # here we manually interpret it to return T.float32 object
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
    """
    Declare constexpr variables for dynamic tensor dimensions (eager mode only).

    In eager mode, use T.const() to declare shape dimensions that will be
    inferred from actual tensor arguments at runtime.

    Example::

        @tilelang.jit
        def kernel(A, B):
            M, N = T.const("M, N")
            A: T.Tensor[[M, N], T.float32]
            ...
    """
    builder = Builder.current()
    # assert builder is not None, "T.const() can only be used inside @tilelang.jit (eager mode)"
    # assert builder.eager_jit, "T.const() can only be used inside @tilelang.jit (eager mode)"
    if builder is None or builder.eager_jit == "none":
        raise JITNoBuilderError("T.const() can only be used inside @tilelang.jit (eager mode)")

    if builder.eager_jit == "phase1":
        # in stage 1, we create constexpr variables
        if "," in name:
            names = re.split(r"\s*,\s*", name)
            return tuple(builder.constexpr(n, dtype) for n in names)
        if " " in name:
            names = re.split(r"\s+", name)
            return tuple(builder.constexpr(n, dtype) for n in names)
        else:
            return builder.constexpr(name, dtype)
    elif builder.eager_jit == "phase2":
        # in stage 2, we substitute constexpr variables with actual values
        if "," in name:
            names = re.split(r"\s*,\s*", name)
            return tuple(builder.eager_jit_subs[n] for n in names)
        if " " in name:
            names = re.split(r"\s+", name)
            return tuple(builder.eager_jit_subs[n] for n in names)
        else:
            return builder.eager_jit_subs[name]


def annotate_compile_flags(flags: list[str] | str) -> None:
    """
    Annotate additional device compile flags inside a function body.

    The flags will be merged with any externally provided compile_flags
    at compilation time. Can be placed before or after tensor type annotations.

    Example::

        @tilelang.jit
        def kernel(A, B):
            T.annotate_compile_flags(["--use_fast_math"])
            ...
    """
    builder = Builder.current()
    if builder is None:
        raise JITNoBuilderError("T.annotate_compile_flags() can only be used inside @tilelang.jit or @T.prim_func")
    if builder.eager_jit == "phase1":
        return
    builder.func_compile_flags = flags


def annotate_pass_configs(configs: dict[str, Any]) -> None:
    """
    Annotate pass configuration inside a function body.

    The configs will be merged with any externally provided pass_configs
    at compilation time (function-level configs take lower priority, i.e.
    external configs override). Can be placed before or after tensor type annotations.

    Example::

        @tilelang.jit
        def kernel(A, B):
            T.annotate_pass_configs({
                PassConfigKey.TL_ENABLE_FAST_MATH: True})
            ...
    """
    builder = Builder.current()
    if builder is None:
        raise JITNoBuilderError("T.annotate_pass_configs() can only be used inside @tilelang.jit or @T.prim_func")
    if builder.eager_jit == "phase1":
        return
    builder.func_pass_configs = configs


def _patch_prim_func_attrs(pf: PrimFunc, builder: Builder) -> PrimFunc:
    """Attach function-level out_idx, pass_configs and compile_flags as PrimFunc attrs."""
    if builder.host_mapped_buffers:
        from tilelang.engine.host_mapped import HOST_MAPPED_PARAMS_ATTR, get_host_mapped_params

        indices = set(get_host_mapped_params(pf))
        for buffer in builder.host_mapped_buffers:
            matches = [i for i, param in enumerate(pf.params) if param in pf.buffer_map and pf.buffer_map[param].data.same_as(buffer.data)]
            if not matches:
                raise ValueError(f"Host-mapped buffer {buffer.name!r} must be a function parameter")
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
    """
    Template for generating TIR PrimFunc with dynamic shape substitution.

    For lazy-style functions, the PrimFunc is used directly without substitution.
    For eager-style functions, constexpr variables are substituted based on
    actual tensor shapes at runtime.
    """

    name: str
    prim_func: PrimFunc[_P, _T]
    matcher: dict[Var, tuple[tvm.tirx.Var, str, int, str]] | None = None
    constexprs: set[Var] = None
    is_lazy_style: bool = False  # True if from lazy-style (returns PrimFunc directly)
    ir_gen: IRGenerator[_P, _T] | None = None

    def __post_init__(self):
        self._phase2_specs: tuple[tuple[str, bool, int, int, str], ...] = ()
        self._simple_shape_specs: tuple[tuple[str, int, str], ...] | None = ()
        self._slot_specs: tuple[tuple[int, str, bool, int, int, str, int], ...] | None = None
        self._fast_shape_slots: tuple[tuple[int, int], ...] | None = None
        self._max_fast_shape_slot: int = -1
        if self.matcher:
            buffers = {param.name: buffer for param, buffer in self.prim_func.buffer_map.items()}
            self._init_phase2_specs(buffers)

    def _init_phase2_specs(self, buffers: dict[str, Buffer]) -> None:
        if not self.matcher:
            self._phase2_specs = ()
            self._simple_shape_specs = ()
            return
        specs: list[tuple[str, bool, int, int, str]] = []
        simple_shape_only = True
        for param_name, ty, dim_idx, const_name in self.matcher.values():
            buffer = buffers[param_name]
            is_stride = ty == "stride"
            logical_bits = _dtype_total_bits(buffer.dtype)
            if logical_bits < 8:
                needs_pack = (dim_idx != len(buffer.strides) - 1) if is_stride else (dim_idx == len(buffer.shape) - 1)
                packed_bits = logical_bits if needs_pack else 0
            else:
                packed_bits = 0
            if is_stride or packed_bits:
                simple_shape_only = False
            specs.append((param_name, is_stride, dim_idx, packed_bits, const_name))
        self._phase2_specs = tuple(specs)
        if simple_shape_only:
            self._simple_shape_specs = tuple((param_name, dim_idx, const_name) for param_name, _, dim_idx, _, const_name in specs)
        else:
            self._simple_shape_specs = None

    def _bind_param_slots(self, param_index: dict[str, int], compile_param_index: dict[str, int]) -> None:
        if not self._phase2_specs:
            self._slot_specs = ()
            self._fast_shape_slots = ()
            self._max_fast_shape_slot = -1
            return
        slot_specs: list[tuple[int, str, bool, int, int, str, int]] = []
        fast_shape_ok = self._simple_shape_specs is not None
        for param_name, is_stride, dim_idx, packed_bits, const_name in self._phase2_specs:
            param_slot = param_index.get(param_name, -1)
            const_slot = compile_param_index.get(const_name, -1)
            if param_slot < 0 or const_slot >= 0:
                fast_shape_ok = False
            slot_specs.append((param_slot, param_name, is_stride, dim_idx, packed_bits, const_name, const_slot))
        self._slot_specs = tuple(slot_specs)
        if fast_shape_ok:
            self._fast_shape_slots = tuple((param_slot, dim_idx) for param_slot, _, _, dim_idx, _, _, _ in slot_specs)
            self._max_fast_shape_slot = max((param_slot for param_slot, _ in self._fast_shape_slots), default=-1)
        else:
            self._fast_shape_slots = None
            self._max_fast_shape_slot = -1

    @staticmethod
    def _missing_constexpr_error(const_name: str, param_name: str) -> ValueError:
        return ValueError(
            f"Cannot find value for constexpr variable `{const_name}`\n"
            f"Please provide it as a keyword argument, e.g. `{const_name}=<value>`\n"
            f"Or provide the corresponding tensor argument `{param_name}`."
        )

    @classmethod
    def create(
        cls, name: str, prim_func: PrimFunc[_P, _T], constexpr: set[Var], ir_gen: IRGenerator[_P, _T] | None = None
    ) -> TirTemplate[_P, _T]:
        matcher = {}
        buffers = {}
        for k, v in prim_func.buffer_map.items():
            param_name = k.name
            buffers[param_name] = v
            for i, s in enumerate(v.shape):
                if s in constexpr and s not in matcher:
                    matcher[s] = (param_name, "shape", i, s.name)
            for i, s in enumerate(v.strides):
                if s in constexpr and s not in matcher:
                    matcher[s] = (param_name, "stride", i, s.name)
        for s in constexpr:
            if s not in matcher:
                shapes = {k: v.shape for k, v in prim_func.buffer_map.items()}
                strides = {k: v.strides for k, v in prim_func.buffer_map.items()}
                raise RuntimeError(
                    f"Constexpr variable `{s}` is not used in any buffer shape or stride.\n"
                    "At least one **DIRECT** usage is required. Please check:\n"
                    "(1) the variable is not used\n"
                    f"(2) all uses are indirect, e.g. {s} * 2, {s} * 3. (you can replace them with separate constexpr variables)\n"
                    f"Buffer shapes: {shapes}\n"
                    f"Buffer strides: {strides}"
                )
        matcher = {k: matcher[k] for k in constexpr}
        instance = cls(name=name, prim_func=prim_func, matcher=None, constexprs=constexpr, is_lazy_style=False, ir_gen=ir_gen)
        instance.matcher = matcher
        instance._init_phase2_specs(buffers)
        return instance

    @classmethod
    def from_lazy_style(cls, name: str, prim_func: PrimFunc[_P, _T]) -> TirTemplate[_P, _T]:
        """Create template from lazy-style function that returns PrimFunc directly."""
        return cls(name=name, prim_func=prim_func, is_lazy_style=True)

    def _extract_phase2_from_dicts(self, tensor_args: dict[str, Any], compile_kwargs: dict[str, Any]) -> tuple[Any, ...]:
        if not self._phase2_specs:
            return ()
        if self._simple_shape_specs is not None:
            if not compile_kwargs:
                result = []
                for param_name, dim_idx, const_name in self._simple_shape_specs:
                    if param_name in tensor_args:
                        result.append(tensor_args[param_name].shape[dim_idx])
                    else:
                        raise self._missing_constexpr_error(const_name, param_name)
                return tuple(result)
            result = []
            for param_name, dim_idx, const_name in self._simple_shape_specs:
                if const_name in compile_kwargs:
                    result.append(compile_kwargs[const_name])
                elif param_name in tensor_args:
                    result.append(tensor_args[param_name].shape[dim_idx])
                else:
                    raise self._missing_constexpr_error(const_name, param_name)
            return tuple(result)

        result = []
        for param_name, is_stride, dim_idx, packed_bits, const_name in self._phase2_specs:
            if const_name in compile_kwargs:
                result.append(compile_kwargs[const_name])
            elif param_name in tensor_args:
                result.append(_extract_logical_dim(tensor_args[param_name], is_stride, dim_idx, packed_bits))
            else:
                raise self._missing_constexpr_error(const_name, param_name)
        return tuple(result)

    def _extract_phase2_positional(self, args: tuple[Any, ...], n_args: int, defaults: tuple[Any, ...]) -> tuple[Any, ...]:
        if not self._slot_specs:
            return ()
        result = []
        for param_slot, param_name, is_stride, dim_idx, packed_bits, const_name, const_slot in self._slot_specs:
            if const_slot >= 0:
                result.append(args[const_slot] if const_slot < n_args else defaults[const_slot])
            elif param_slot >= 0:
                value = args[param_slot] if param_slot < n_args else defaults[param_slot]
                result.append(_extract_logical_dim(value, is_stride, dim_idx, packed_bits))
            else:
                raise self._missing_constexpr_error(const_name, param_name)
        return tuple(result)

    def _extract_phase2_values(self, values: list[Any], extra_kwargs: dict[str, Any] | None) -> tuple[Any, ...]:
        if not self._slot_specs:
            return ()
        result = []
        for param_slot, param_name, is_stride, dim_idx, packed_bits, const_name, const_slot in self._slot_specs:
            if extra_kwargs is not None and const_name in extra_kwargs:
                result.append(extra_kwargs[const_name])
            elif const_slot >= 0:
                result.append(values[const_slot])
            elif param_slot >= 0:
                result.append(_extract_logical_dim(values[param_slot], is_stride, dim_idx, packed_bits))
            else:
                raise self._missing_constexpr_error(const_name, param_name)
        return tuple(result)

    def _parse_phase2_key(self, **kwargs):
        return self._extract_phase2_from_dicts(kwargs, kwargs)

    def get_tir(self, tensor_args, given_tensor_args, kwargs):
        if self.is_lazy_style:
            return self.prim_func
        values = self._extract_phase2_from_dicts(given_tensor_args, kwargs)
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
_EAGER_FAST_MISS = object()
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
    """Bind Python JIT calls into TileLang's phase-1 cache inputs.

    The binder keeps three pieces of data separate:

    - phase-1 key values: compile-time arguments that identify the TIR template
    - tensor args: runtime tensors used later for phase-2 shape/stride matching
    - compile kwargs: raw values passed back to the user's Python JIT function

    The common path avoids inspect.Signature.bind() because this code runs before
    every cache lookup. Signatures with *args or **kwargs still use Python's
    binder because their call semantics are harder to reproduce safely.
    """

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
        required_tensor_indices = tuple(i for i in self.tensor_indices if self.defaults[i] is _MISSING_ARG)
        if (
            self.use_signature_bind
            or any(i >= self.positional_param_count for i in self.required_compile_indices)
            or any(i >= self.positional_param_count for i in required_tensor_indices)
        ):
            self.fast_pos_min_args: int | None = None
        else:
            min_compile = max(self.required_compile_indices, default=-1) + 1
            min_tensor = max(required_tensor_indices, default=-1) + 1
            self.fast_pos_min_args = max(min_compile, min_tensor)
        self.all_default_p1_key: tuple[Any, ...] | None = (
            tuple(self.defaults[i] for i in self.compile_indices) if not self.required_compile_indices else None
        )

    def bind(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _BoundJITArgs:
        if self.use_signature_bind:
            return self._bind_with_signature(args, kwargs)
        return self._bind_fast(args, kwargs)

    def bind_no_tensor_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
        if self.tensor_arg_names:
            raise ValueError("bind_no_tensor_key is only valid for JIT functions without tensor arguments")
        if self.use_signature_bind:
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return self._pack_no_tensor_key(bound.arguments)
        return self._bind_fast_no_tensor_key(args, kwargs)

    @staticmethod
    def _extra_key(extra_kwargs: dict[str, Any]) -> _ExtraJITKwargsKey:
        # Extra kwargs are compile-time values for explicit T.const bindings.
        # Sort names so f(M=1, N=2) and f(N=2, M=1) share one key.
        return tuple(sorted(extra_kwargs.items()))

    def _pack_no_tensor_key(self, arguments: dict[str, Any]) -> tuple[Any, ...]:
        """Pack a lazy no-tensor call directly into a phase-1 key."""

        p1_values: list[Any] = []
        for param in self.params:
            value = arguments[param.name]
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                # Signature.bind() stores **kwargs as one dict under the
                # VAR_KEYWORD parameter. Flatten it so each keyword remains a
                # normal compile-time key component.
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
                # Keep **kwargs flattened both in the key and in compile_kwargs;
                # passing {"kwargs": {...}} would change the user's call form.
                if value:
                    p1_values.append(self._extra_key(value))
                    compile_kwargs.update(value)
                continue
            if name in self.tensor_arg_names:
                # Tensor args are runtime inputs. They do not identify the TIR
                # template, but they are needed for phase-2 shape/stride keys.
                tensor_args[name] = value
            else:
                p1_values.append(value)
                compile_kwargs[name] = value
        if extra_kwargs:
            p1_values.append(self._extra_key(extra_kwargs))
            compile_kwargs.update(extra_kwargs)
        return _BoundJITArgs(_make_jit_key(tuple(p1_values)), tensor_args, compile_kwargs)

    def _bind_with_signature(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _BoundJITArgs:
        """Slow path for signatures that need Python's full binding rules."""

        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return self._pack_bound_arguments(bound.arguments)

    def _bind_fast(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _BoundJITArgs:
        """Fast binder for normal positional/keyword-only JIT signatures."""

        if len(args) > self.positional_param_count:
            raise TypeError(
                f"too many positional arguments for JIT function: expected at most {self.positional_param_count}, got {len(args)}"
            )

        values = list(self.defaults)
        extra_kwargs: dict[str, Any] = {}
        for i, value in enumerate(args):
            values[i] = value

        for name, value in kwargs.items():
            index = self.param_index.get(name)
            if index is None:
                # TileLang allows extra compile-time kwargs for explicit T.const bindings.
                extra_kwargs[name] = value
                continue
            if index < len(args):
                raise TypeError(f"got multiple values for argument '{name}'")
            values[index] = value

        for index in self.required_indices:
            if values[index] is _MISSING_ARG and self.param_names[index] not in self.tensor_arg_names:
                raise TypeError(f"missing a required argument: '{self.param_names[index]}'")

        p1_values: list[Any] = []
        tensor_args: dict[str, Any] = {}
        compile_kwargs: dict[str, Any] = {}
        for name, value in zip(self.param_names, values):
            if name in self.tensor_arg_names:
                if value is not _MISSING_ARG:
                    tensor_args[name] = value
            else:
                p1_values.append(value)
                compile_kwargs[name] = value
        if extra_kwargs:
            p1_values.append(self._extra_key(extra_kwargs))
            compile_kwargs.update(extra_kwargs)
        return _BoundJITArgs(_make_jit_key(tuple(p1_values)), tensor_args, compile_kwargs)

    def _bind_fast_no_tensor_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
        """Fastest path for lazy factories where every argument is compile-time."""

        if len(args) > self.positional_param_count:
            raise TypeError(
                f"too many positional arguments for JIT function: expected at most {self.positional_param_count}, got {len(args)}"
            )

        if not kwargs:
            # Common lazy cache-hit form: positional values, no tensor args, no
            # kwargs. Fill omitted defaults without allocating _BoundJITArgs.
            if len(args) == len(self.param_names):
                return _make_jit_key(args)
            for index in self.required_indices:
                if index >= len(args):
                    raise TypeError(f"missing a required argument: '{self.param_names[index]}'")
            return _make_jit_key(args + self.defaults[len(args) :])

        values = list(self.defaults)
        extra_kwargs: dict[str, Any] = {}
        for i, value in enumerate(args):
            values[i] = value

        for name, value in kwargs.items():
            index = self.param_index.get(name)
            if index is None:
                # TileLang allows extra compile-time kwargs for explicit T.const bindings.
                extra_kwargs[name] = value
                continue
            if index < len(args):
                raise TypeError(f"got multiple values for argument '{name}'")
            values[index] = value

        for index in self.required_indices:
            if values[index] is _MISSING_ARG:
                raise TypeError(f"missing a required argument: '{self.param_names[index]}'")

        if extra_kwargs:
            values.append(self._extra_key(extra_kwargs))
        return _make_jit_key(tuple(values))


@dataclass
class JITFunc(Generic[_P, _T]):
    """
    Internal wrapper for JIT-compiled functions.

    This class handles both lazy and eager execution styles:

    - **lazy style**: Function explicitly returns a PrimFunc. The original function
      is called directly to obtain the TIR.

    - **eager style**: Function uses the DSL builder pattern with tensor type
      annotations. The TIR is constructed by tracing the function body through
      the Builder.

    The style is determined by `_is_lazy_style()` which checks if calling the
    original function returns a PrimFunc directly.
    """

    orig_func: Callable[_P, _T]
    signature: inspect.Signature
    arg_names: list[str]
    tensor_args: dict[str, Buffer | Var]
    tensor_args_defaults: dict[str, Any]
    ir_gen: IRGenerator[_P, _T]
    mode: Literal["auto", "lazy", "eager"] = "auto"

    def __post_init__(self):
        # we don't want it to show up in the constructor
        self.p1_cache: dict[Any, TirTemplate[_P, _T]] = {}
        self._argument_binder = _JITArgumentBinder(self.signature, set(self.tensor_args))

    def _parse_phase1_key(self, *args, **kwargs):
        bound = self._argument_binder.bind(args, kwargs)
        return bound.p1_key, bound.tensor_args, bound.compile_kwargs

    def _is_lazy_style(self, *args, **kwargs) -> bool:
        """
        Check if the function uses lazy style (explicitly returns PrimFunc).

        Lazy style functions define an inner @T.prim_func and return it:
            @jit
            def foo(M, N):
                @T.prim_func
                def kernel(...): ...
                return kernel  # <- returns PrimFunc

        Eager style functions use the builder pattern with type annotations:
            @jit
            def foo(A, B):
                A: T.Tensor[...]
                with T.Kernel(...): ...
                # no return
        """
        if has_internal_prim_func(self.orig_func):
            return True
        try:
            inspect.signature(self.orig_func).bind(*args, **kwargs)
        except TypeError:
            return False
        bound = self._argument_binder.bind(args, kwargs)
        try:
            prim_func = self.orig_func(*args, **kwargs)
            # lazy jit must return PrimFunc
            if isinstance(prim_func, PrimFunc):
                self.p1_cache[bound.p1_key] = TirTemplate.from_lazy_style(self.orig_func.__name__, prim_func)
                return True
            return False
        except (JITNoBuilderError, EagerJITBuildError):
            # In eager mode, we construct AST directly without prim_func,
            # so there's no Builder available when the function is called.
            # When eager-only features like T.const() or T.Kernel() are used,
            # they raise JITNoBuilderError because no Builder exists yet.
            # This indicates the function is eager-style, not lazy-style.
            return False

    def _build_tir_template(self, *args, **kwargs) -> TirTemplate[_P, _T]:
        """Build TIR template based on the execution mode."""
        if self.mode == "lazy":
            # lazy: function returns PrimFunc directly
            return TirTemplate.from_lazy_style(self.orig_func.__name__, self.orig_func(*args, **kwargs))
        elif self.mode == "eager":
            # eager: trace function body through Builder to construct TIR
            builder = Builder()
            builder.eager_jit = "phase1"
            with builder.prim_func(self.orig_func.__name__):
                self.ir_gen.gen(builder)(**self.tensor_args, **kwargs)
            pf = builder.get()
            pf.orig_func = self.orig_func
            tir_temp = TirTemplate.create(self.orig_func.__name__, pf, builder.constexpr_var, self.ir_gen)
            tir_temp._bind_param_slots(self._argument_binder.param_index, self._argument_binder.compile_param_index)
            return tir_temp
        else:
            raise ValueError(f"Invalid jit mode: {self.mode}, expected 'lazy' or 'eager'")

    def _try_eager_positional(self, args: tuple[Any, ...], kernel_cache: dict[tuple, Any]) -> Any:
        """Fast path for warm positional eager JIT calls without intermediate dicts or FFI."""
        binder = self._argument_binder
        min_args = binder.fast_pos_min_args
        if min_args is None:
            return _EAGER_FAST_MISS
        n_args = len(args)
        if n_args < min_args or n_args > binder.positional_param_count:
            return _EAGER_FAST_MISS

        compile_indices = binder.compile_indices
        if not self.tensor_args:
            if not compile_indices:
                p1_key = ()
            elif n_args <= compile_indices[0] and binder.all_default_p1_key is not None:
                p1_key = binder.all_default_p1_key
            elif n_args == len(binder.param_names):
                p1_key = args
            else:
                p1_key = args + binder.defaults[n_args:]
            try:
                kernel = kernel_cache.get((p1_key, None))
            except TypeError:
                _make_jit_key(p1_key)
                raise
            if kernel is None:
                return _EAGER_FAST_MISS
            return kernel()

        if not compile_indices:
            p1_key = ()
            tir_temp = self.p1_cache.get(())
        elif n_args <= compile_indices[0] and binder.all_default_p1_key is not None:
            p1_key = binder.all_default_p1_key
            tir_temp = self.p1_cache.get(p1_key)
        else:
            defaults = binder.defaults
            p1_key = tuple([args[i] if i < n_args else defaults[i] for i in compile_indices])
            try:
                tir_temp = self.p1_cache.get(p1_key)
            except TypeError:
                _make_jit_key(p1_key)
                raise

        if tir_temp is None:
            return _EAGER_FAST_MISS
        if tir_temp._slot_specs is None:
            tir_temp._bind_param_slots(binder.param_index, binder.compile_param_index)

        fast_shape_slots = tir_temp._fast_shape_slots
        if fast_shape_slots is not None:
            if not fast_shape_slots:
                p2_key = ()
            elif n_args > tir_temp._max_fast_shape_slot:
                p2_key = tuple([args[s].shape[d] for s, d in fast_shape_slots])
            else:
                defaults = binder.defaults
                p2_key = tuple([(args[s] if s < n_args else defaults[s]).shape[d] for s, d in fast_shape_slots])
        else:
            p2_key = tir_temp._extract_phase2_positional(args, n_args, binder.defaults)

        try:
            kernel = kernel_cache.get((p1_key, p2_key))
        except TypeError:
            _make_jit_key(p1_key)
            raise
        if kernel is None:
            return _EAGER_FAST_MISS

        num_tensors = binder.num_tensors
        if binder.tensor_is_prefix:
            if n_args == num_tensors:
                return kernel(*args)
            if n_args > num_tensors:
                return kernel(*args[:num_tensors])
        defaults = binder.defaults
        return kernel(*[args[i] if i < n_args else defaults[i] for i in binder.tensor_indices])

    def _try_eager_kwargs(self, args: tuple[Any, ...], kwargs: dict[str, Any], kernel_cache: dict[tuple, Any]) -> Any:
        """Fast path for warm keyword eager JIT calls without intermediate dicts or FFI."""
        binder = self._argument_binder
        if binder.use_signature_bind:
            return _EAGER_FAST_MISS
        n_args = len(args)
        if n_args > binder.positional_param_count:
            return _EAGER_FAST_MISS

        values = list(binder.defaults)
        if n_args:
            values[:n_args] = args

        param_index = binder.param_index
        extra_kwargs: dict[str, Any] | None = None
        for name, value in kwargs.items():
            index = param_index.get(name)
            if index is None:
                if extra_kwargs is None:
                    extra_kwargs = {name: value}
                else:
                    extra_kwargs[name] = value
                continue
            if index < n_args:
                return _EAGER_FAST_MISS
            values[index] = value

        for index in binder.required_compile_indices:
            if values[index] is _MISSING_ARG:
                return _EAGER_FAST_MISS

        if not self.tensor_args:
            if extra_kwargs is not None:
                values.append(binder._extra_key(extra_kwargs))
            p1_key = tuple(values)
            try:
                kernel = kernel_cache.get((p1_key, None))
            except TypeError:
                _make_jit_key(p1_key)
                raise
            if kernel is None:
                return _EAGER_FAST_MISS
            return kernel()

        for index in binder.tensor_indices:
            if values[index] is _MISSING_ARG:
                return _EAGER_FAST_MISS

        compile_indices = binder.compile_indices
        if extra_kwargs is None:
            p1_key = tuple([values[i] for i in compile_indices]) if compile_indices else ()
        else:
            p1_list = [values[i] for i in compile_indices]
            p1_list.append(binder._extra_key(extra_kwargs))
            p1_key = tuple(p1_list)

        try:
            tir_temp = self.p1_cache.get(p1_key)
        except TypeError:
            _make_jit_key(p1_key)
            raise
        if tir_temp is None:
            return _EAGER_FAST_MISS
        if tir_temp._slot_specs is None:
            tir_temp._bind_param_slots(binder.param_index, binder.compile_param_index)

        if extra_kwargs is None and tir_temp._fast_shape_slots is not None:
            fast_shape_slots = tir_temp._fast_shape_slots
            p2_key = tuple([values[s].shape[d] for s, d in fast_shape_slots]) if fast_shape_slots else ()
        else:
            p2_key = tir_temp._extract_phase2_values(values, extra_kwargs)

        try:
            kernel = kernel_cache.get((p1_key, p2_key))
        except TypeError:
            _make_jit_key(p1_key)
            raise
        if kernel is None:
            return _EAGER_FAST_MISS

        return kernel(*[values[i] for i in binder.tensor_indices])

    def parse_args(self, *args, **kwargs):
        """Parse arguments and return cache key and tensor args."""
        if not self.tensor_args:
            p1_key = self._argument_binder.bind_no_tensor_key(args, kwargs)
            return (p1_key, None), {}

        bound = self._argument_binder.bind(args, kwargs)
        tir_temp = self.p1_cache.get(bound.p1_key, None)
        if tir_temp is None:
            # mode should be set by JITImpl before calling parse_args
            tir_temp = self._build_tir_template(**bound.compile_kwargs)
            self.p1_cache[bound.p1_key] = tir_temp
        p2_key = tir_temp._extract_phase2_from_dicts(bound.tensor_args, bound.compile_kwargs)
        return (bound.p1_key, p2_key), bound.tensor_args

    def get_tir(self, *args, **kwargs):
        bound = self._argument_binder.bind(args, kwargs)
        if bound.p1_key not in self.p1_cache:
            # Lazy factories retain their positional arguments.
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
        """Set the JIT execution mode (internal use only)."""
        self.mode = mode

    # Proxy function attributes for compatibility with autotuner and inspect.
    # These attributes are needed by autotuner to extract closure variables
    # and generate cache keys.
    _PROXIED_ATTRS = frozenset({"__closure__", "__code__", "__name__", "__globals__", "__wrapped__"})

    def __getattr__(self, name):
        if name in JITFunc._PROXIED_ATTRS:
            if name == "__wrapped__":
                return self.orig_func
            return getattr(self.orig_func, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


def substitute_primfunc(prim_func, vmap):
    analyzer = tvm.arith.Analyzer()

    def sub(v):
        return analyzer.simplify(substitute(v, vmap))

    def substitute_buffer(buf):
        return tvm.tirx.decl_buffer(
            data=sub(buf.data),
            shape=[sub(dim) for dim in buf.shape],
            dtype=buf.dtype,
            strides=[sub(stride) for stride in buf.strides] if buf.strides else None,
        )

    return PrimFunc(
        params=[sub(v) for v in prim_func.params],
        body=substitute(prim_func.body, vmap),
        buffer_map={k: substitute_buffer(v) for k, v in prim_func.buffer_map.items()},
        attrs=prim_func.attrs,
    )


def prim_func(func: Callable[_P, _T] = None, *, eager_jit: bool = False) -> PrimFunc[_P, _T] | JITFunc[_P, _T]:
    def impl(func: Callable[_P, _T]) -> PrimFunc[_P, _T] | Callable[_P, PrimFunc[_P, _T]]:
        sig = inspect.signature(func)
        ir_gen = mutate(func)
        func_annot = get_type_hints(func)
        annot = {}
        for param in sig.parameters.values():
            if param.kind == param.POSITIONAL_ONLY:
                raise TypeError(f"PrimFunc does not support positional-only parameters: `{param.name}`")
            if param.name in ir_gen.extra_type_hints:
                annot[param.name] = ir_gen.extra_type_hints[param.name]
            elif param.name in func_annot:
                annot[param.name] = func_annot[param.name]
        for k in annot:
            # Call callable annotations (e.g., factory functions) to get the actual type.
            # Skip typing generics like Optional[int], Union[...], List[...] which are
            # callable but cannot be instantiated.
            if not isinstance(annot[k], type) and callable(annot[k]) and get_origin(annot[k]) is None:
                annot[k] = annot[k]()

        if eager_jit:
            arg_names = list(sig.parameters.keys())
            tensor_args = {k: v for k, v in annot.items() if isinstance(v, (Buffer, Var))}
            tensor_args_defaults = {
                k: sig.parameters[k].default for k in tensor_args if sig.parameters[k].default is not sig.parameters[k].empty
            }
            return JITFunc(func, sig, arg_names, tensor_args, tensor_args_defaults, ir_gen)
        else:
            try:
                builder = Builder()
                with builder.prim_func(func.__name__):
                    ir_gen.gen(builder)(**annot)
                prim_func = builder.get()
                prim_func = _patch_prim_func_attrs(prim_func, builder)
                prim_func.orig_func = func
                return prim_func
            except Exception as e:
                logger.fatal(f"Failed to build prim_func from {func.__name__}\nargs={annot}\nsource={ir_gen.source}")
                raise e

    return impl(func) if func is not None else impl
