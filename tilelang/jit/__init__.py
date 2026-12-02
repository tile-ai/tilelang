"""
This module provides an auto-tuning infrastructure for TileLang (tl) programs.
It includes functionality to JIT-compile TileLang programs into a runnable
kernel adapter using TVM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import inspect
import multiprocessing
import os
import threading
import traceback
from typing import (
    Any,
    Generic,
    TypeVar,
    overload,
    Literal,
    ParamSpec,
)
from collections.abc import Callable
from collections.abc import Iterable

from tilelang import tvm as tvm
from tilelang.language.eager import PrimFunc, prim_func, JITFunc
from tilelang.language.eager.builder import _EAGER_FAST_MISS, _make_jit_key
from tvm.target import Target
from contextlib import nullcontext

from tilelang.jit.kernel import JITKernel
from tilelang.cache import cached
from tilelang.utils.device import get_available_cpu_count
from os import path, makedirs
from logging import getLogger
from tilelang.jit.param import Kernel
import concurrent.futures

from tqdm.auto import tqdm
from tilelang.backend.target import determine_target

logger = getLogger(__name__)

_P = ParamSpec("_P")
_KP = ParamSpec("_KP")
_T = TypeVar("_T")
_Ret = TypeVar("_Ret")
TargetLike = str | dict[str, object] | Target
_CallFormKey = tuple[tuple[Any, ...], tuple[tuple[str, Any], ...]]
_CALL_FORM_CACHE_MISS = object()
_DEBUG_COMPILE_LOCK = threading.RLock()


@dataclass
class _CallFormCache:
    """Memoize lazy no-tensor kernel factories by raw Python call form."""

    entries: dict[_CallFormKey, Kernel] = field(default_factory=dict)
    last_args: tuple[Any, ...] | None = None
    last_kwargs: dict[str, Any] | None = None
    last_kernel: Kernel | object = _CALL_FORM_CACHE_MISS

    def clear(self) -> None:
        self.entries.clear()
        self.last_args = None
        self.last_kwargs = None
        self.last_kernel = _CALL_FORM_CACHE_MISS

    def __len__(self) -> int:
        return len(self.entries)

    def _matches_last(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        if self.last_args is None or self.last_kwargs is None:
            return False
        return args == self.last_args and kwargs == self.last_kwargs

    def _remember(self, call_form_key: _CallFormKey, kernel: Kernel) -> None:
        args, kwargs_items = call_form_key
        self.last_args = args
        self.last_kwargs = dict(kwargs_items)
        self.last_kernel = kernel

    def lookup(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Kernel | object, _CallFormKey | None]:
        # Validate even on a last-call hit: an unhashable value can compare equal
        # to a previously cached hashable argument.
        call_form_key = _make_jit_key((args, tuple(kwargs.items())))
        if self._matches_last(args, kwargs):
            return self.last_kernel, None

        kernel = self.entries.get(call_form_key, _CALL_FORM_CACHE_MISS)
        if kernel is not _CALL_FORM_CACHE_MISS:
            self._remember(call_form_key, kernel)
        return kernel, call_form_key

    def store(self, call_form_key: _CallFormKey, kernel: Kernel) -> None:
        self.entries[call_form_key] = kernel
        self._remember(call_form_key, kernel)


def _merge_func_compile_args(
    func: PrimFunc[_KP, _T],
    out_idx: list[int] | int | None,
    pass_configs: dict[str, Any] | None,
    compile_flags: list[str] | str | None,
) -> tuple[list[int] | int | None, dict[str, Any] | None, list[str] | str | None]:
    assert isinstance(func, PrimFunc), f"target function must be a PrimFunc but got {type(func)}"

    func_attrs = func.attrs
    if func_attrs and "tilelang_out_idx" in func_attrs:
        func_out_idx = list(func_attrs["tilelang_out_idx"])
        if out_idx is not None:
            raise ValueError("Out index conflict: out_idx is specified and prim_func have returned `T.empty` tensors")
        out_idx = func_out_idx
    if func_attrs and "tilelang_pass_configs" in func_attrs:
        func_pc = dict(func_attrs["tilelang_pass_configs"])
        if pass_configs is not None:
            # External pass_configs override function-level ones
            func_pc.update(pass_configs)
        pass_configs = func_pc
    if func_attrs and "tilelang_compile_flags" in func_attrs:
        func_cf = list(func_attrs["tilelang_compile_flags"])
        if compile_flags is not None:
            if isinstance(compile_flags, str):
                func_cf.append(compile_flags)
            else:
                func_cf.extend(compile_flags)
        compile_flags = func_cf
    return out_idx, pass_configs, compile_flags


def compile(
    func: PrimFunc[_KP, _T] = None,
    out_idx: list[int] | int | None = None,
    execution_backend: Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"] | None = None,
    target: TargetLike | None = None,
    target_host: TargetLike | None = None,
    verbose: bool | None = None,
    pass_configs: dict[str, Any] | None = None,
    compile_flags: list[str] | str | None = None,
) -> JITKernel[_KP, _T]:
    """
    Compile the given TileLang PrimFunc with TVM and build a JITKernel.

    Parameters
    ----------
    func : tvm.tirx.PrimFunc, optional
        The TileLang TIR function to compile and wrap.
    out_idx : Union[List[int], int], optional
        Index(es) of the output tensors to return (default: None).
    execution_backend : Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"], optional
        Execution backend to use for kernel execution. If None, reads from
        TILELANG_EXECUTION_BACKEND environment variable (defaults to "auto").
    target : str, dict, or tvm.target.Target, optional
        Compilation target. If None, reads from TILELANG_DEFAULT_TARGET environment
        variable (defaults to "auto"). Use a dict for target attributes, for example
        {"kind": "cuda", "arch": "sm_90"}.
    target_host : str, dict, or tvm.target.Target, optional
        Target host for cross-compilation (default: None).
    verbose : bool, optional
        Whether to enable verbose output. If None, reads from
        TILELANG_VERBOSE environment variable (defaults to False).
    pass_configs : dict, optional
        Additional keyword arguments to pass to the Compiler PassContext.
        Refer to `tilelang.transform.PassConfigKey` for supported options.

    Environment Variables
    ---------------------
    TILELANG_DEFAULT_TARGET : str
        Default compilation target (e.g., "cuda", "llvm", or a JSON target config string).
        Defaults to "auto".
    TILELANG_EXECUTION_BACKEND : str
        Default execution backend. Defaults to "auto".
    TILELANG_VERBOSE : str
        Set to "1", "true", "yes", or "on" to enable verbose compilation by default.
    """

    out_idx, pass_configs, compile_flags = _merge_func_compile_args(func, out_idx, pass_configs, compile_flags)

    return cached(
        func=func,
        out_idx=out_idx,
        execution_backend=execution_backend,
        target=target,
        target_host=target_host,
        verbose=verbose,
        pass_configs=pass_configs,
        compile_flags=compile_flags,
    )


@dataclass(frozen=True)
class _ProcessCompileConfig:
    target: Target
    target_host: Target
    execution_backend: str
    verbose: bool
    cache_dir: str


@dataclass(frozen=True)
class _ProcessCompileTask:
    key: str
    func: PrimFunc[Any, Any]
    out_idx: list[int] | int | None
    pass_configs: dict[str, Any]
    compile_flags: list[str] | str | None


def _compile_in_process(config: _ProcessCompileConfig, task: _ProcessCompileTask) -> str:
    try:
        from tilelang import env
        from tilelang.cache import _resolve_cache_dispatch

        env.TILELANG_CACHE_DIR = config.cache_dir
        cache, backend_context, _ = _resolve_cache_dispatch(
            config.target,
            config.target_host,
            config.execution_backend,
            config.verbose,
        )
        return cache.compile_to_disk(
            task.func,
            key=task.key,
            out_idx=task.out_idx,
            backend_context=backend_context,
            pass_configs=task.pass_configs,
            compile_flags=task.compile_flags,
            verbose=config.verbose,
        )
    except Exception as e:
        # TVM exceptions can contain FFI objects that cannot be pickled across processes.
        raise RuntimeError(f"{type(e).__name__}: {e}\n{traceback.format_exc()}") from None


def _par_compile_process(
    funcs: list[PrimFunc[_KP, _T]],
    out_idx: list[int] | int | None,
    execution_backend: Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"] | None,
    target: TargetLike | None,
    target_host: TargetLike | None,
    verbose: bool | None,
    pass_configs: dict[str, Any] | None,
    compile_flags: list[str] | str | None,
    num_workers: int | None,
    ignore_error: bool,
) -> list[JITKernel[_KP, _T]]:
    from tilelang import env
    from tilelang.cache import _resolve_cache_dispatch
    from tilelang.transform.pass_config import normalize_pass_configs

    if not env.is_cache_enabled():
        raise ValueError('executor="process" requires disk caching to be enabled')
    if num_workers is not None and num_workers <= 0:
        raise ValueError("num_workers must be greater than 0")
    if not funcs:
        return []

    cache_dir = os.pathsep.join(env.get_cache_read_dirs())
    cache, backend_context, resolved_verbose = _resolve_cache_dispatch(target, target_host, execution_backend, verbose)
    if not cache.supports_disk_cache:
        raise ValueError(
            f'executor="process" does not support execution_backend="{backend_context.execution_backend.name}" '
            "because it does not persist kernels to the disk cache"
        )

    results: list[Any] = [None] * len(funcs)
    miss_tasks: dict[str, _ProcessCompileTask] = {}
    miss_waiters: dict[str, list[int]] = {}

    for idx, func in enumerate(funcs):
        try:
            fn_out_idx, fn_pass_configs, fn_compile_flags = _merge_func_compile_args(func, out_idx, pass_configs, compile_flags)
            normalized_pc = normalize_pass_configs(fn_pass_configs)
            key, cached_kernel = cache.lookup(
                func=func,
                out_idx=fn_out_idx,
                backend_context=backend_context,
                pass_configs=normalized_pc,
                compile_flags=fn_compile_flags,
                verbose=resolved_verbose,
            )
            if cached_kernel is not None:
                results[idx] = cached_kernel
            else:
                if key not in miss_tasks:
                    miss_tasks[key] = _ProcessCompileTask(
                        key=key,
                        func=func,
                        out_idx=fn_out_idx,
                        pass_configs=normalized_pc,
                        compile_flags=fn_compile_flags,
                    )
                    miss_waiters[key] = [idx]
                else:
                    miss_waiters[key].append(idx)
        except Exception as e:
            if not ignore_error:
                raise
            logger.warning(f"Error compiling function at index {idx}: {e}")
            results[idx] = None

    if not miss_tasks:
        return results

    max_workers = min(len(miss_tasks), num_workers) if num_workers is not None else min(len(miss_tasks), get_available_cpu_count())
    config = _ProcessCompileConfig(
        target=backend_context.target,
        target_host=backend_context.target_host,
        execution_backend=backend_context.execution_backend.name,
        verbose=resolved_verbose,
        cache_dir=cache_dir,
    )
    worker = partial(_compile_in_process, config)
    pool = concurrent.futures.ProcessPoolExecutor(max_workers, mp_context=multiprocessing.get_context("spawn"))
    try:
        future_to_key = {pool.submit(worker, task): key for key, task in miss_tasks.items()}
        for future in tqdm(
            concurrent.futures.as_completed(future_to_key),
            total=len(future_to_key),
            desc="Parallel Compiling",
        ):
            key = future_to_key[future]
            indices = miss_waiters[key]
            task = miss_tasks[key]
            try:
                cache_path = future.result()
                kernel = cache.load_published_entry(
                    key,
                    cache_path,
                    func=task.func,
                    out_idx=task.out_idx,
                    backend_context=backend_context,
                    pass_configs=task.pass_configs,
                    compile_flags=task.compile_flags,
                    verbose=resolved_verbose,
                )
                for idx in indices:
                    results[idx] = kernel
            except Exception as e:
                if not ignore_error:
                    raise
                for idx in indices:
                    logger.warning(f"Error compiling function at index {idx}: {e}")
                    results[idx] = None
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    return results


def par_compile(
    funcs: Iterable[PrimFunc[_KP, _T]],
    out_idx: list[int] | int | None = None,
    execution_backend: Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"] | None = None,
    target: TargetLike | None = None,
    target_host: TargetLike | None = None,
    verbose: bool | None = None,
    pass_configs: dict[str, Any] | None = None,
    compile_flags: list[str] | str | None = None,
    num_workers: int | None = None,
    ignore_error: bool = False,
    executor: Literal["thread", "process"] = "thread",
) -> list[JITKernel[_KP, _T]]:
    """
    Parallel compile multiple TileLang PrimFunc with TVM and build JITKernels.

    Parameters
    ----------
    funcs : Iterable[tvm.tirx.PrimFunc]
        The TileLang TIR functions to compile and wrap.
    out_idx : Union[List[int], int], optional
        Index(es) of the output tensors to return (default: None).
    execution_backend : Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"], optional
        Execution backend to use for kernel execution. If None, reads from
        TILELANG_EXECUTION_BACKEND environment variable (defaults to "auto").
    target : str, dict, or tvm.target.Target, optional
        Compilation target. If None, reads from TILELANG_DEFAULT_TARGET environment
        variable (defaults to "auto"). Use a dict for target attributes, for example
        {"kind": "cuda", "arch": "sm_90"}.
    target_host : str, dict, or tvm.target.Target, optional
        Target host for cross-compilation (default: None).
    verbose : bool, optional
        Whether to enable verbose output. If None, reads from
        TILELANG_VERBOSE environment variable (defaults to False).
    pass_configs : dict, optional
        Additional keyword arguments to pass to the Compiler PassContext.
        Refer to `tilelang.transform.PassConfigKey` for supported options.
    executor : Literal["thread", "process"], optional
        Defaults to threads. Processes use ``spawn`` and require disk caching:
        cache hits are resolved in the calling process, misses are compiled into
        the disk cache by worker processes, and the parent loads each published
        cache entry directly. Script callers must use
        ``if __name__ == "__main__":``. Parent-only FFI registrations are not
        inherited by spawned workers.

    Environment Variables
    ---------------------
    TILELANG_DEFAULT_TARGET : str
        Default compilation target (e.g., "cuda", "llvm", or a JSON target config string).
        Defaults to "auto".
    TILELANG_EXECUTION_BACKEND : str
        Default execution backend. Defaults to "auto".
    TILELANG_VERBOSE : str
        Set to "1", "true", "yes", or "on" to enable verbose compilation by default.
    """

    if executor not in ("thread", "process"):
        raise ValueError(f"Invalid executor: {executor!r}")
    # funcs may be a one-shot iterable; materialize to size the pool and reuse below.
    funcs = list(funcs)

    if executor == "process":
        return _par_compile_process(
            funcs=funcs,
            out_idx=out_idx,
            execution_backend=execution_backend,
            target=target,
            target_host=target_host,
            verbose=verbose,
            pass_configs=pass_configs,
            compile_flags=compile_flags,
            num_workers=num_workers,
            ignore_error=ignore_error,
        )

    if num_workers is None and funcs:
        # Scale to available cores (affinity-aware), capped at #kernels; the stdlib
        # min(32, cpu+4) throttles large AOT batches. Lowering releases the GIL and
        # nvcc is a subprocess, so threads parallelize.
        num_workers = min(len(funcs), get_available_cpu_count())

    compile_func = partial(
        compile,
        out_idx=out_idx,
        execution_backend=execution_backend,
        target=target,
        target_host=target_host,
        verbose=verbose,
        pass_configs=pass_configs,
        compile_flags=compile_flags,
    )
    pool = concurrent.futures.ThreadPoolExecutor(num_workers, "tl-par-comp")
    try:
        futures = []
        future_map = {}
        for i, func in enumerate(funcs):
            future = pool.submit(compile_func, func)
            future_map[future] = i
            futures.append(future)
        results: list[Any] = [None] * len(futures)
        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Parallel Compiling",
        ):
            idx = future_map[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                if not ignore_error:
                    raise
                logger.warning(f"Error compiling function at index {idx}: {e}")
                results[idx] = None
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    return results


@dataclass
class JITImpl(Generic[_P, _KP, _T, _Ret]):
    """
    Just-In-Time compilation wrapper for TileLang programs.

    This class provides a unified interface for compiling and executing TileLang
    kernels. It supports two execution modes that are automatically inferred:

    Execution Modes
    ---------------
    - **lazy**: The decorated function returns a PrimFunc explicitly. Calling the
      JIT wrapper returns a compiled kernel object, which can be invoked separately.
      This mode is useful when you want to inspect or reuse the kernel object.

      Example (lazy mode)::

          @tilelang.jit(out_idx=[-1])
          def matmul(M, N, K, block_M, block_N, block_K):
              @T.prim_func
              def kernel(A: T.Tensor((M, K), dtype), ...):
                  ...
              return kernel  # explicitly return PrimFunc

          kernel = matmul(1024, 1024, 1024, 128, 128, 32)  # returns kernel
          result = kernel(a, b)  # execute separately

    - **eager**: The decorated function uses the DSL builder pattern with tensor
      type annotations. Calling the JIT wrapper compiles and immediately executes
      the kernel, returning the result directly.

      Example (eager mode)::

          @tilelang.jit
          def gemm(A, B, C, block_M: int = 64):
              M, N, K = T.const("M N K")
              A: T.Tensor[[M, K], dtype]  # tensor shape via annotation
              B: T.Tensor[[K, N], dtype]
              C: T.Tensor[[M, N], dtype]
              with T.Kernel(...):
                  ...

          gemm(A, B, C)  # compiles and executes immediately

    The mode is automatically inferred based on whether the function returns a
    PrimFunc (lazy) or uses the builder pattern (eager).

    Attributes
    ----------
    out_idx : list[int] | int | None
        Index(es) of output tensor(s) to return (lazy mode only).
    execution_backend : str | None
        Backend for kernel execution ("auto", "tvm_ffi", etc.).
    target : str | tvm.target.Target | None
        TVM compilation target (e.g., "cuda", "llvm", "auto").
    target_host : str | tvm.target.Target | None
        Host target for cross-compilation.
    verbose : bool | None
        Enable verbose compilation output.
    pass_configs : dict[str, Any] | None
        TVM pass configuration options.
    debug_root_path : str | None
        Directory to save compiled kernel source for debugging.
    compile_flags : list[str] | str | None
        Additional compiler flags.
    func_source : str
        Original Python source code of the decorated function.
    signature : inspect.Signature
        Function signature of the original function.
    mode : Literal["auto", "lazy", "eager"]
        Execution mode. "auto" infers from function behavior.
    func : JITFunc
        The wrapped function object.
    """

    out_idx: list[int] | int | None
    execution_backend: Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"] | None
    target: TargetLike | None
    target_host: TargetLike | None
    verbose: bool | None
    pass_configs: dict[str, Any] | None
    debug_root_path: str | None
    compile_flags: list[str] | str | None
    func_source: str
    signature: inspect.Signature
    mode: Literal["auto", "lazy", "eager"]
    # place func at the last element for better __repr__
    func: JITFunc[_KP, _T]

    def __post_init__(self):
        if self.debug_root_path is not None and not path.isabs(self.debug_root_path):
            try:
                base_path = path.dirname(path.dirname(path.dirname(__file__)))
                self.debug_root_path = path.join(base_path, self.debug_root_path)
            except NameError:
                self.debug_root_path = path.abspath(self.debug_root_path)
        self._kernel_cache: dict[tuple, Kernel] = {}
        self._call_form_cache: _CallFormCache = _CallFormCache()
        self._tuner_cache: dict[tuple, Kernel] = {}

    def _get_frontend_target_context(self):
        if self.target is None:
            return nullcontext()
        try:
            target = determine_target(self.target, return_object=True)
        except Exception:
            return nullcontext()
        if isinstance(target, Target):
            return target
        return nullcontext()

    def get_tir(self, *args: _P.args, **kwargs: _P.kwargs) -> PrimFunc[_KP, _T]:
        """
        Retrieve a TIR (Tensor Intermediate Representation) PrimFunc from the stored callable or object.
        """
        self.initialize_jit_mode(*args, **kwargs)
        with self._get_frontend_target_context():
            if isinstance(self.func, PrimFunc):
                tir = self.func
            elif callable(self.func):
                tir = self.func(*args, **kwargs)
            else:
                raise ValueError(f"Invalid function type: {type(self.func)}")
        assert isinstance(tir, PrimFunc), f"target function must be a PrimFunc but got {type(tir)}"
        return tir

    def _infer_jit_mode(self, *args: _P.args, **kwargs: _P.kwargs) -> Literal["lazy", "eager"]:
        """
        Infer the JIT execution mode based on function behavior.

        Returns "lazy" if the function explicitly returns a PrimFunc,
        or "eager" if it uses the DSL builder pattern.
        """
        if self.mode in ("lazy", "eager"):
            return self.mode
        # auto: infer by checking if function returns PrimFunc directly
        if not isinstance(self.func, JITFunc):
            return "lazy"
        is_lazy_style = self.func._is_lazy_style(*args, **kwargs)
        return "lazy" if is_lazy_style else "eager"

    def initialize_jit_mode(self, *args: _P.args, **kwargs: _P.kwargs) -> Literal["lazy", "eager"]:
        if self.mode == "auto":
            self.mode = self._infer_jit_mode(*args, **kwargs)
        self.func.set_mode(self.mode)
        if self.mode == "eager" and self.out_idx is not None:
            raise ValueError("out_idx is only supported in lazy mode. In eager mode, use T.empty() to declare output tensors instead.")
        return self.mode

    def par_compile(
        self,
        configs: Iterable[dict[str, Any] | tuple[str, Any]],
        num_workers: int = None,
        ignore_error: bool = False,
        executor: Literal["thread", "process"] = "thread",
    ) -> list[JITKernel[_KP, _T]]:
        """
        Parallel compile multiple TileLang PrimFunc with TVM and build JITKernels.
        Parameters
        ----------
        configs : Iterable[Union[dict[str, Any], tuple[Any, ...]]]
            The configurations to elaborate and compile. Each config can be either
            a dictionary mapping keyword arguments to values, or a tuple of positional
            arguments.
        num_workers : int, optional
            Number of parallel workers to use for compilation. Defaults to None,
            which lets the system decide.
        ignore_error : bool, optional
            If True, compilation errors for individual configs will be logged
            as warnings and the corresponding result will be None. If False,
            any compilation error will raise an exception. Defaults to False.
        executor : Literal["thread", "process"], optional
            Compilation workers; see :func:`tilelang.par_compile`. IR construction
            remains serial in the calling process.
        Returns
        -------
        List[JITKernel]
            A list of compiled JITKernel objects corresponding to the provided configs.
        """

        configs = list(configs)
        funcs = []
        for cfg in tqdm(configs, desc="Elaborating"):
            if isinstance(cfg, tuple):
                funcs.append(self.get_tir(*cfg))
            elif isinstance(cfg, dict):
                funcs.append(self.get_tir(**cfg))
            else:
                raise ValueError(f"Invalid config type: {type(cfg)}, expected tuple or dict.")
        return par_compile(
            funcs,
            out_idx=self.out_idx,
            execution_backend=self.execution_backend,
            target=self.target,
            target_host=self.target_host,
            verbose=self.verbose,
            pass_configs=self.pass_configs,
            compile_flags=self.compile_flags,
            num_workers=num_workers,
            ignore_error=ignore_error,
            executor=executor,
        )

    def compile(self, *args: _P.args, **kwargs: _P.kwargs) -> _Ret:
        prim_func = self.get_tir(*args, **kwargs)
        func_pass_configs = prim_func.attrs.get("tilelang_pass_configs", {}) if prim_func.attrs else {}
        effective_pass_configs = {**func_pass_configs, **(self.pass_configs or {})}
        writes_debug_output = (
            self.debug_root_path
            or effective_pass_configs.get("tl.enable_dump_ir", False)
            or effective_pass_configs.get("tl.layout_visualization_enable", False)
        )
        # Debug compilations write shared filenames, including across JIT copies.
        with _DEBUG_COMPILE_LOCK if writes_debug_output else nullcontext():
            kernel_result = compile(
                prim_func,
                out_idx=self.out_idx,
                execution_backend=self.execution_backend,
                target=self.target,
                target_host=self.target_host,
                verbose=self.verbose,
                pass_configs=self.pass_configs,
                compile_flags=self.compile_flags,
            )

            if self.debug_root_path:
                if isinstance(self.func, PrimFunc):
                    func_name = self.func.attrs["global_symbol"]
                else:
                    func_name = getattr(self.func, "__name__", "jit_kernel")

                # cutedsl emits python executor not `c`
                is_cutedsl = (self.execution_backend or self.target) == "cutedsl"
                kernel_suffix = "py" if is_cutedsl else "c"
                kernel_file = f"tilelang_jit_kernel_{func_name}.{kernel_suffix}"

                program_file = f"tilelang_jit_program_{func_name}.py"
                makedirs(self.debug_root_path, exist_ok=True)
                with open(path.join(self.debug_root_path, kernel_file), "w") as f:
                    print(kernel_result.get_kernel_source(), file=f)
                with open(path.join(self.debug_root_path, program_file), "w") as f:
                    print(prim_func.script(), file=f)

        return kernel_result

    def parse_cache_key(self, *args: _P.args, **kwargs: _P.kwargs):
        tune_params = kwargs.pop("__tune_params", {})
        key_args_tuple = args
        key_kwargs_tuple = tuple(sorted(kwargs.items()))
        tuned_key_kwargs_tuple = tuple(sorted(tune_params.items()))
        key = (key_args_tuple, key_kwargs_tuple, tuned_key_kwargs_tuple)
        return key

    def get_kernel_source(self, *args: _P.args, **kwargs: _P.kwargs) -> str:
        kernel = self.compile(*args, **kwargs)
        return kernel.get_kernel_source()

    def is_lazy_mode(self) -> bool:
        return self.mode == "lazy"

    def _can_use_call_form_cache(self, has_tune_params: bool) -> bool:
        # This cache returns a kernel object directly, so it is only valid for
        # JIT functions that have no runtime tensor arguments to extract.
        return not has_tune_params and isinstance(self.func, JITFunc) and not self.func.tensor_args

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _Ret:
        if not kwargs:
            if self.mode == "eager" and isinstance(self.func, JITFunc):
                result = self.func._try_eager_positional(args, self._kernel_cache)
                if result is not _EAGER_FAST_MISS:
                    return result
            has_tune_params = False
        else:
            # Separate out the tuning parameters from the user's kwargs
            # Whether to return the compile arguments (out_idx, target, target_host, etc.) for autotuner cache
            if "__return_compile_arguments" in kwargs:
                return_compile_arguments = kwargs.pop("__return_compile_arguments")
                if return_compile_arguments:
                    logger.warning("`__return_compile_arguments` is deprecated and will be removed in future versions.")
                    return {
                        "out_idx": self.out_idx,
                        "execution_backend": self.execution_backend,
                        "target": self.target,
                        "target_host": self.target_host,
                        "verbose": self.verbose,
                        "pass_configs": self.pass_configs,
                        "compile_flags": self.compile_flags,
                    }
            if "__tune_params" in kwargs:
                has_tune_params = True
                kwargs.update(kwargs.pop("__tune_params"))
            else:
                has_tune_params = False
                if self.mode == "eager" and isinstance(self.func, JITFunc):
                    result = self.func._try_eager_kwargs(args, kwargs, self._kernel_cache)
                    if result is not _EAGER_FAST_MISS:
                        return result

        # infer mode early, before parse_args needs it
        if self.mode == "auto":
            self.mode = self._infer_jit_mode(*args, **kwargs)
            self.func.set_mode(self.mode)

        call_form_key = None
        if self.is_lazy_mode() and self._can_use_call_form_cache(has_tune_params):
            kernel, call_form_key = self._call_form_cache.lookup(args, kwargs)
            if kernel is not _CALL_FORM_CACHE_MISS:
                return kernel

        key, kernel_args = self.func.parse_args(*args, **kwargs)
        kernel = self._kernel_cache.get(key, None)
        if kernel is None:
            kernel = self.compile(*args, **kwargs)
            self._kernel_cache[key] = kernel

        if call_form_key is not None and self.is_lazy_mode() and not kernel_args:
            self._call_form_cache.store(call_form_key, kernel)

        # eager mode: execute kernel immediately and return result
        # lazy mode: return kernel object for manual invocation
        if self.mode == "eager":
            return kernel(*kernel_args.values())
        else:
            return kernel


ExecutionBackend = Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"]


@overload
def jit(func: Callable[_KP, _T]) -> JITImpl[_KP, _KP, _T, _T]: ...


@overload
def jit(
    *,
    out_idx: Any = None,
    target: TargetLike | None = None,
    target_host: TargetLike | None = None,
    execution_backend: ExecutionBackend | None = None,
    verbose: bool | None = None,
    pass_configs: dict[str, Any] | None = None,
    debug_root_path: str | None = None,
    compile_flags: list[str] | str | None = None,
) -> Callable[[Callable[_KP, _T]], JITImpl[_KP, _KP, _T, _T]]: ...


def jit(
    func: Callable[_P, _T] | PrimFunc | None = None,
    *,  # Indicates subsequent arguments are keyword-only
    out_idx: list[int] | int | None = None,
    target: TargetLike | None = None,
    target_host: TargetLike | None = None,
    execution_backend: ExecutionBackend | None = None,
    verbose: bool | None = None,
    pass_configs: dict[str, Any] | None = None,
    debug_root_path: str | None = None,
    compile_flags: list[str] | str | None = None,
) -> Callable[[Callable[_P, _T]], JITImpl[_KP, _KP, _T, _T]]:
    """
    JIT compiler decorator for TileLang functions.

    Supports two execution modes (automatically inferred):
    - **lazy**: Function returns PrimFunc explicitly. Returns compiled kernel object.
    - **eager**: Function uses DSL builder pattern. Executes kernel immediately.

    Compile-time arguments and their defaults must be hashable. Their hash and
    equality semantics must remain stable while cached kernels are in use.
    Runtime tensor arguments are excluded from this requirement.

    Parameters
    ----------
    out_idx : list[int] | int | None
        Output tensor index(es). Only supported in lazy mode.
    target : str | tvm.target.Target | None
        Compilation target (e.g., "cuda", "llvm", "auto").
    target_host : str | tvm.target.Target | None
        Host target for cross-compilation.
    execution_backend : ExecutionBackend | None
        Backend for kernel execution.
    verbose : bool | None
        Enable verbose compilation output.
    pass_configs : dict[str, Any] | None
        TVM pass configuration options.
    debug_root_path : str | None
        Directory to save compiled kernel source for debugging.
    compile_flags : list[str] | str | None
        Additional compiler flags.
    """

    compile_args = dict(
        out_idx=out_idx,
        execution_backend=execution_backend,
        target=target,
        target_host=target_host,
        verbose=verbose,
        pass_configs=pass_configs,
        debug_root_path=debug_root_path,
        compile_flags=compile_flags,
    )

    def decorator(func: Callable[_P, _T]):
        mode = "auto"
        pf: JITFunc[_P, _T] = prim_func(func, eager_jit=True)
        func_source = inspect.getsource(pf.orig_func)
        signature = inspect.signature(pf.orig_func)

        return JITImpl(
            func=pf,
            **compile_args,
            func_source=func_source,
            signature=signature,
            mode=mode,
        )

    return decorator(func) if func is not None else decorator
