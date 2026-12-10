"""The auto-tune module for tilelang programs.

This module provides functionality for auto-tuning tilelang programs, including JIT compilation
and performance optimization through configuration search.
"""

from __future__ import annotations
from dataclasses import dataclass, replace

import tilelang
from tilelang import tvm as tvm
from tilelang import env
from tilelang.jit import JITImpl
from tilelang.jit.kernel import JITKernel
from tvm.tirx import PrimFunc, Var
from tvm.target import Target
import inspect
from functools import partial
from typing import Generic, Literal, Any, ParamSpec, TypeVar
from collections.abc import Callable
from tqdm.auto import tqdm
import logging
import concurrent.futures
import queue
import torch
import os
import sys
import json
import hashlib
import threading
import traceback
from pathlib import Path

from tilelang.autotuner.param import CompileArgs, ProfileArgs, AutotuneResult
from tilelang.autotuner.report import TrialReporter
from tilelang.autotuner.grouped_compile import compile_grouped_unit_tvm_ffi
from tilelang.utils.language import get_prim_func_name
from tilelang.utils.device import get_available_cpu_count, get_current_device
from tilelang.autotuner.capture import get_autotune_inputs
from tilelang.engine.param import KernelParam
from tilelang import __version__

TargetLike = str | dict[str, object] | Target

ConfigArg = dict[str, Any]
UnitItem = tuple[int, ConfigArg]
UnitResult = tuple[int, ConfigArg, tilelang.JITKernel | None, Exception | None]
CompileUnit = tuple[list[UnitItem], dict | None]
BucketItem = tuple[int, ConfigArg, dict | None]

# Reserved keys that are not kernel parameters but control compilation behavior
_RESERVED_CONFIG_KEYS = frozenset({"pass_configs"})

# Internal key used to pass per-config pass_configs through config_arg dicts
_PASS_CONFIGS_KEY = "__pass_configs__"


def _extract_tunable_keys(configs: Any) -> set[str]:
    """Extract tunable kernel parameter names from a resolved configs collection."""
    tunable_keys: set[str] = set()
    if isinstance(configs, dict):
        tunable_keys.update(k for k in configs if k not in _RESERVED_CONFIG_KEYS)
    elif configs is not None and not callable(configs):
        for cfg in configs:
            if isinstance(cfg, dict):
                tunable_keys.update(k for k in cfg if k not in _RESERVED_CONFIG_KEYS)
    return tunable_keys


def _bind_explicit_arguments(
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Bind explicit caller args without applying defaults or rejecting extra T.const kwargs."""
    var_keyword_name = next(
        (name for name, param in signature.parameters.items() if param.kind == inspect.Parameter.VAR_KEYWORD),
        None,
    )
    if var_keyword_name is not None:
        bound = signature.bind_partial(*args, **kwargs)
        bound_args = dict(bound.arguments)
        extra_kwargs = dict(bound_args.pop(var_keyword_name, {}))
        return bound_args, extra_kwargs, var_keyword_name

    known_kwargs: dict[str, Any] = {}
    extra_kwargs = {}
    for k, v in kwargs.items():
        if k in signature.parameters:
            known_kwargs[k] = v
        else:
            extra_kwargs[k] = v
    bound = signature.bind_partial(*args, **known_kwargs)
    return dict(bound.arguments), extra_kwargs, None


def _extract_explicit_overrides(
    func_parameters: dict[str, Any],
    caller_args: tuple[Any, ...],
    caller_kwargs: dict[str, Any],
    tunable_keys: set[str] | frozenset[str],
) -> dict[str, Any]:
    """Return explicitly supplied caller values whose parameter names are in tunable_keys."""
    if not tunable_keys:
        return {}
    if all(isinstance(param, inspect.Parameter) for param in func_parameters.values()):
        bound_args, extra_kwargs, _ = _bind_explicit_arguments(
            inspect.Signature(list(func_parameters.values())),
            caller_args,
            caller_kwargs,
        )
        overrides = {k: v for k, v in bound_args.items() if k in tunable_keys}
        for k, v in extra_kwargs.items():
            if k in tunable_keys and k not in overrides:
                overrides[k] = v
        return overrides
    overrides = {}
    param_names = list(func_parameters.keys())
    for idx, val in enumerate(caller_args):
        if idx < len(param_names) and param_names[idx] in tunable_keys:
            overrides[param_names[idx]] = val
    for k, v in caller_kwargs.items():
        if k in tunable_keys and k not in overrides:
            overrides[k] = v
    return overrides


# Configure logging for the autotuner module
# TODO: Consider creating a common logger in utils
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.propagate = False

# Lazy handler initialization flag
_logger_handlers_initialized = False


def _init_logger_handlers():
    global _logger_handlers_initialized
    if _logger_handlers_initialized:
        return
    formatter = logging.Formatter("%(asctime)s %(levelname)s:%(message)s")
    file_handler = logging.FileHandler("autotuner.log", mode="w")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    _logger_handlers_initialized = True


def _normalize_value(value, sort_dict_items: bool = False):
    if isinstance(value, torch.Tensor):
        return ("tensor", str(value.dtype), tuple(value.shape), value.stride())
    if isinstance(value, Var):
        return str(value)
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_value(v, sort_dict_items=sort_dict_items) for v in value)
    if isinstance(value, dict):
        items = ((str(k), _normalize_value(v, sort_dict_items=sort_dict_items)) for k, v in value.items())
        if sort_dict_items:
            return tuple(sorted(items))
        return {k: v for k, v in items}
    return value


def _can_reuse_inputs(params: list[KernelParam], cached_params: list[KernelParam] | None, inputs: list[Any]) -> bool:
    """Check cached inputs against the current signature as a whole."""
    if cached_params is None or len(params) != len(inputs) or len(params) != len(cached_params):
        return False

    symbolic_dims: dict[Var, int] = {}
    for param, cached_param, value in zip(params, cached_params, inputs):
        if not isinstance(value, torch.Tensor):
            # Python scalars do not retain their kernel dtype. Compare the
            # signatures instead of duplicating backend scalar conversion rules.
            if param.dtype != cached_param.dtype or len(param.shape) != len(cached_param.shape):
                return False
            continue

        if param.torch_dtype() != value.dtype or len(param.shape) != value.ndim:
            return False
        for dim, size in zip(param.shape, value.shape):
            if isinstance(dim, Var):
                # Bind by Var identity across all inputs, not by variable name.
                if symbolic_dims.setdefault(dim, size) != size:
                    return False
            elif dim != size:
                return False

    return True


@dataclass
class _BenchmarkWorkerState:
    jit_input_tensors: Any = None
    jit_input_params: list[KernelParam] | None = None
    ref_input_tensors: Any = None
    ref_latency_cache: float | None = None
    shared_best_latency: list[float] | None = None


class AutoTuner:
    """Auto-tuner for tilelang programs.

    This class handles the auto-tuning process by testing different configurations
    and finding the optimal parameters for program execution.

    Args:
        fn: The function to be auto-tuned.
        configs: List of configurations to try during auto-tuning.
    """

    compile_args = CompileArgs()
    profile_args = ProfileArgs()

    _kernel_parameters: tuple[tuple[Any, ...], tuple[tuple[str, Any], ...]] | None = None
    _raw_kernel_parameters: tuple[tuple[Any, ...], dict[str, Any]] | None = None
    _function_parameters: dict[str, Any] | None = None
    _lock = threading.Lock()  # For thread safety
    _memory_cache = {}  # In-memory cache dictionary

    def __init__(self, fn: Callable, configs):
        self.fn = fn
        self.configs = configs
        self.jit_compile = None
        self.jit_elaborate = None

    @staticmethod
    def _get_cache_dir(root: str) -> Path:
        from tilelang.cache.kernel_cache import KernelCache

        return Path(KernelCache._get_namespace_root(root)) / "autotuner"

    @property
    def write_cache_dir(self) -> Path:
        return self._get_cache_dir(env.get_cache_write_dir())

    @classmethod
    def from_kernel(cls, kernel: Callable, configs):
        """Create an AutoTuner instance from a kernel function.

        Args:
            kernel: The kernel function to auto-tune.
            configs: List of configurations to try.

        Returns:
            AutoTuner: A new AutoTuner instance.
        """
        return cls(kernel, configs)

    def set_compile_args(
        self,
        out_idx: list[int] | int | None = None,
        target: TargetLike | None = None,
        execution_backend: Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "pto"] | None = None,
        target_host: TargetLike | None = None,
        verbose: bool | None = None,
        pass_configs: dict[str, Any] | None = None,
        compile_flags: list[str] | str | None = None,
    ):
        """Set compilation arguments for the auto-tuner.

        Args:
            out_idx: List of output tensor indices.
            target: Target platform. If None, reads from TILELANG_DEFAULT_TARGET environment variable
                (defaults to "auto"). Use a dict for target attributes, for example
                {"kind": "cuda", "arch": "sm_90"}.
            execution_backend: Execution backend to use for kernel execution. If None, reads from
                TILELANG_EXECUTION_BACKEND environment variable (defaults to "auto").
            target_host: Target host for cross-compilation.
            verbose: Whether to enable verbose output. If None, reads from
                TILELANG_VERBOSE environment variable (defaults to False).
            pass_configs: Additional keyword arguments to pass to the Compiler PassContext.
            compile_flags: Extra flags forwarded to the device compiler. They change the
                built binary, so they take part in the cache identity.

        Environment Variables:
            TILELANG_DEFAULT_TARGET: Default compilation target (e.g., "cuda", "llvm", or a JSON
                target config string). Defaults to "auto".
            TILELANG_EXECUTION_BACKEND: Default execution backend. Defaults to "auto".
            TILELANG_VERBOSE: Set to "1", "true", "yes", or "on" to enable verbose compilation by default.

        Returns:
            AutoTuner: Self for method chaining.
        """
        # Apply environment variable defaults if parameters are not explicitly set
        if target is None:
            target = env.get_default_target()
        if execution_backend is None:
            execution_backend = env.get_default_execution_backend()
        if verbose is None:
            verbose = env.get_default_verbose()

        from tilelang.backend.module import create_backend_context

        backend_context = create_backend_context(target, target_host, execution_backend)

        self.compile_args = CompileArgs(
            out_idx=out_idx,
            target=backend_context.target,
            execution_backend=backend_context.execution_backend.name,
            target_host=backend_context.target_host,
            verbose=verbose,
            pass_configs=pass_configs,
            compile_flags=compile_flags,
        )

        return self

    def set_profile_args(
        self,
        warmup: int = 25,
        rep: int = 100,
        timeout: int = 30,
        supply_type: tilelang.TensorSupplyType = tilelang.TensorSupplyType.Auto,
        ref_prog: Callable = None,
        supply_prog: Callable = None,
        rtol: float = 1e-2,
        atol: float = 1e-2,
        max_mismatched_ratio: float = 0.01,
        skip_check: bool = False,
        manual_check_prog: Callable = None,
        cache_input_tensors: bool = False,
        backend: Literal["event", "cupti", "cudagraph"] = "event",
    ):
        """Set profiling arguments for the auto-tuner.

        Args:
            supply_type: Type of tensor supply mechanism. Ignored if `supply_prog` is provided.
            ref_prog: Reference program for validation.
            supply_prog: Supply program for input tensors.
            rtol: Relative tolerance for validation.
            atol: Absolute tolerance for validation.
            max_mismatched_ratio: Maximum allowed mismatch ratio.
            skip_check: Whether to skip validation.
            manual_check_prog: Manual check program for validation.
            cache_input_tensors: Whether to reuse compatible input tensors across trials within each run.
            warmup: Number of warmup iterations.
            rep: Number of repetitions for timing.
            timeout: Maximum time per configuration.
            backend: Profiler backend - "event", "cupti", or "cudagraph".
        Returns:
            AutoTuner: Self for method chaining.
        """
        # If the program is under `with set_autotune_inputs` context,
        # freeze captured tensors now so benchmark worker threads do not
        # lose them via thread-local storage lookups.
        captured_inputs = get_autotune_inputs()
        if captured_inputs is not None:
            if supply_prog is not None:
                logger.warning("`supply_prog` will be ignored as this program is under `with set_autotune_inputs` context.")
            frozen_inputs = list(captured_inputs)
            cached_tensors_by_device = {}

            def supply_prog(_params, _frozen_inputs=frozen_inputs, _cached_tensors_by_device=cached_tensors_by_device):
                # supply benchmark tensors on the current device of the active backend,
                # like the default tensor supply
                device = get_current_device()
                if device is None:
                    device = "cpu"
                if device not in _cached_tensors_by_device:
                    _cached_tensors_by_device[device] = [
                        tensor.to(device=device).clone() if isinstance(tensor, torch.Tensor) else tensor for tensor in _frozen_inputs
                    ]
                return _cached_tensors_by_device[device]

        self.profile_args = ProfileArgs(
            supply_type=supply_type,
            ref_prog=ref_prog,
            supply_prog=supply_prog,
            rtol=rtol,
            atol=atol,
            max_mismatched_ratio=max_mismatched_ratio,
            skip_check=skip_check,
            manual_check_prog=manual_check_prog,
            cache_input_tensors=cache_input_tensors,
            warmup=warmup,
            rep=rep,
            timeout=timeout,
            backend=backend,
        )

        # If a custom `supply_prog` is provided, the profiler's `supply_type` setting
        # becomes ineffective. The custom supply program will be used instead.
        if supply_prog is not None and supply_type != tilelang.TensorSupplyType.Auto:
            logger.warning("Ignoring `supply_type` passed to `set_profile_args` because `supply_prog` is not None.")

        return self

    def set_kernel_parameters(
        self,
        k_parameters: tuple[tuple[Any, ...], tuple[tuple[str, Any], ...]],
        f_parameters: dict[str, Any],
        raw_parameters: tuple[tuple[Any, ...], dict[str, Any]] | None = None,
    ):
        # k_parameters: normalized/filtered parameters for cache key generation
        # raw_parameters: explicit caller (args, kwargs) for callable configs and direct-JIT checks
        self._kernel_parameters = k_parameters
        self._function_parameters = f_parameters
        self._raw_kernel_parameters = raw_parameters

    def _get_caller_parameters(self) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        if self._raw_kernel_parameters is not None:
            raw_args, raw_kwargs = self._raw_kernel_parameters
            return tuple(raw_args), dict(raw_kwargs)
        if self._kernel_parameters is not None:
            key_args, key_kwargs = self._kernel_parameters
            return tuple(key_args), dict(key_kwargs)
        return None

    def _get_explicit_tunable_overrides(self, parameters: dict[str, Any], configs: Any = None) -> dict[str, Any]:
        """Return explicit caller values for tunable parameters when raw caller args are set."""
        active_configs = self.configs if configs is None else configs
        if self._raw_kernel_parameters is None or callable(active_configs):
            return {}
        tunable_keys = _extract_tunable_keys(active_configs)
        if not tunable_keys:
            return {}
        raw_args, raw_kwargs = self._raw_kernel_parameters
        func_parameters = self._function_parameters if self._function_parameters is not None else parameters
        return _extract_explicit_overrides(func_parameters, raw_args, raw_kwargs, tunable_keys)

    def _validate_input_supply_requirements(self, prim_func: PrimFunc, out_idx: list[int] | int | None):
        if self.profile_args.supply_prog is not None:
            return

        if out_idx is None:
            result_idx = []
        elif isinstance(out_idx, int):
            result_idx = [len(prim_func.params) + out_idx if out_idx < 0 else out_idx]
        else:
            result_idx = [len(prim_func.params) + idx if idx < 0 else idx for idx in out_idx]

        for i, param in enumerate(prim_func.params):
            if i in result_idx:
                continue
            if param not in prim_func.buffer_map:
                kernel_name = get_prim_func_name(prim_func, "<unknown>")
                raise ValueError(
                    f"Auto-tuning kernel '{kernel_name}' does not support auto-generated scalar inputs. "
                    f"Found scalar input parameter '{param.name}'. "
                    "Please provide concrete inputs with `with set_autotune_inputs(...)`."
                )

    def generate_cache_key(self, parameters: dict[str, Any], extra_parameters: dict[str, Any], configs: Any = None) -> str | None:
        """Generate a cache key for the auto-tuning process."""

        # Arbitrary callbacks do not have a reliable persistent identity:
        # importable functions may serialize by name, while closures may hold
        # unpicklable runtime state. Avoid cache reuse rather than risk serving
        # results produced with different input or validation behavior.
        if any(
            callback is not None
            for callback in (
                self.profile_args.ref_prog,
                self.profile_args.supply_prog,
                self.profile_args.manual_check_prog,
            )
        ):
            return None

        active_configs = self.configs if configs is None else configs

        # extract parameters from the function signature
        op_parameters = []
        for _, default_value in parameters.items():
            if default_value.default is not inspect.Parameter.empty:
                op_parameters.append(default_value.default)

        if self._kernel_parameters is not None:
            op_parameters += _normalize_value(self._kernel_parameters)
        explicit_tunable_overrides = self._get_explicit_tunable_overrides(parameters, configs=active_configs)
        if explicit_tunable_overrides:
            op_parameters.append(("explicit_tunable_overrides", _normalize_value(explicit_tunable_overrides, sort_dict_items=True)))

        func_source = inspect.getsource(self.fn)
        key_data = {
            "version": __version__,
            "op_parameters": tuple(op_parameters),
            "extra_parameters": extra_parameters,
            "func_source": func_source,
            "configs": active_configs,
            "compile_args": hash(self.compile_args),
            "profile_args": hash(self.profile_args),
        }
        # Sort keys to ensure consistency
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_string.encode()).hexdigest()

    def _save_result_to_disk(self, key, result: AutotuneResult):
        result.save_to_disk(self.write_cache_dir / key, self.compile_args.verbose)

    def _load_result_from_disk(self, key) -> AutotuneResult | None:
        for root in env.get_cache_read_dirs():
            path = self._get_cache_dir(root) / key
            result = AutotuneResult.load_from_disk(path, self.compile_args)
            if result is not None:
                return result
        return None

    # Compile-related helpers
    def _merge_pass_configs_into_compile_args(
        self,
        per_config_pass_configs: dict[str, Any] | None,
    ) -> CompileArgs:
        """Merge per-config pass_configs over global CompileArgs defaults."""
        if not per_config_pass_configs:
            return self.compile_args
        merged = dict(self.compile_args.pass_configs or {})
        merged.update(per_config_pass_configs)
        return CompileArgs(
            out_idx=self.compile_args.out_idx,
            execution_backend=self.compile_args.execution_backend,
            target=self.compile_args.target,
            target_host=self.compile_args.target_host,
            verbose=self.compile_args.verbose,
            pass_configs=merged,
            compile_flags=self.compile_args.compile_flags,
        )

    def _default_compile(
        self,
        /,
        *args,
        **config_arg,
    ) -> tilelang.JITKernel:
        per_config_pass_configs = config_arg.pop(_PASS_CONFIGS_KEY, None)
        compile_args = self._merge_pass_configs_into_compile_args(per_config_pass_configs)
        return compile_args.compile_program(self.fn(*args, **config_arg))

    def _default_elaborate(self, **config_arg) -> PrimFunc:
        config_arg.pop(_PASS_CONFIGS_KEY, None)
        return self.fn(**config_arg)

    def _ensure_jit_functions(
        self,
    ) -> tuple[Callable[..., tilelang.JITKernel], Callable[..., PrimFunc]]:
        compile_func = self.jit_compile
        elaborate_func = self.jit_elaborate
        if compile_func is None:
            compile_func = self._default_compile
        if elaborate_func is None:
            elaborate_func = self._default_elaborate
        return compile_func, elaborate_func

    def _resolve_grouped_compile_mode(
        self,
        enable_grouped_compile: bool,
        group_compile_size: int,
    ) -> tuple[str, str, bool, str]:
        target_kind = self.compile_args.target.kind.name if isinstance(self.compile_args.target, Target) else str(self.compile_args.target)
        execution_backend = str(self.compile_args.execution_backend)
        grouped_compile_requested = enable_grouped_compile and group_compile_size > 1
        grouped_compile_active = grouped_compile_requested and target_kind == "cuda" and execution_backend == "tvm_ffi"
        grouped_compile_reason = ""
        if grouped_compile_requested and not grouped_compile_active:
            grouped_compile_reason = (
                f"grouped compilation is currently implemented for CUDA+tvm_ffi only; "
                f"fallback to per-config mode (target={target_kind}, execution_backend={execution_backend})"
            )
            logger.warning("%s", grouped_compile_reason)
        return target_kind, execution_backend, grouped_compile_active, grouped_compile_reason

    def _resolve_num_compile_workers(self) -> int:
        available_cpu_count = get_available_cpu_count()
        cpu_utilizations = float(env.TILELANG_AUTO_TUNING_CPU_UTILITIES)
        cpu_counts = int(env.TILELANG_AUTO_TUNING_CPU_COUNTS)
        max_cpu_count = int(env.TILELANG_AUTO_TUNING_MAX_CPU_COUNT)
        if cpu_counts > 0:
            num_workers = min(cpu_counts, available_cpu_count)
            logger.info(f"Auto-tuning with {cpu_counts} CPU counts, {available_cpu_count} CPUs available, {num_workers} CPUs will be used")
        else:
            num_workers = max(1, int(available_cpu_count * cpu_utilizations))
            logger.info(
                f"Auto-tuning with {cpu_utilizations} CPU utilizations, {available_cpu_count} CPUs available, {num_workers} CPUs will be used"
            )

        if max_cpu_count > 0 and num_workers > max_cpu_count:
            logger.warning(
                f"Auto-tuning with {cpu_utilizations} CPU utilizations, {available_cpu_count} CPUs available, {num_workers} CPUs will be used, but the max CPU count is {max_cpu_count}, so we will use {max_cpu_count} CPUs"
            )
            num_workers = max_cpu_count
        return num_workers

    def _prepare_compile_execution(
        self,
        config_args: list[ConfigArg],
        grouped_compile_active: bool,
        group_compile_size: int,
        compile_func: Callable[..., tilelang.JITKernel],
        elaborate_func: Callable[..., PrimFunc],
    ) -> tuple[
        concurrent.futures.ThreadPoolExecutor,
        list[concurrent.futures.Future],
        dict[concurrent.futures.Future, list[UnitItem]],
        str,
    ]:
        num_workers = self._resolve_num_compile_workers()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=num_workers)
        futures: list[concurrent.futures.Future] = []
        future_to_unit: dict[concurrent.futures.Future, list[UnitItem]] = {}

        def cuda_device_wrapper(func: Callable[..., Any], device: int):
            def inner(**config_arg):
                torch.cuda.set_device(device)
                return func(**config_arg)

            return inner

        def get_compile_func():
            compile_impl = compile_func
            if torch.cuda.is_available():
                device = torch.cuda.current_device()
                compile_impl = cuda_device_wrapper(compile_func, device)
            return compile_impl

        def get_elaborate_func():
            elaborate_impl = elaborate_func
            if torch.cuda.is_available():
                device = torch.cuda.current_device()
                elaborate_impl = cuda_device_wrapper(elaborate_func, device)
            return elaborate_impl

        def compile_unit(unit_items: list[UnitItem], per_config_pass_configs=None):
            if grouped_compile_active:
                effective_compile_args = self._merge_pass_configs_into_compile_args(per_config_pass_configs)
                return compile_grouped_unit_tvm_ffi(
                    unit_items=unit_items,
                    compile_args=effective_compile_args,
                    elaborate_func=get_elaborate_func(),
                )
            compile_impl = get_compile_func()
            unit_results: list[UnitResult] = []
            for idx, config_arg in unit_items:
                try:
                    jit_kernel = compile_impl(**config_arg)
                    unit_results.append((idx, config_arg, jit_kernel, None))
                except Exception as e:
                    unit_results.append((idx, config_arg, None, e))
            return unit_results

        compile_units: list[CompileUnit] = []
        if grouped_compile_active:
            # Bucket configs by per-config pass_configs value
            buckets: dict[tuple | None, list[BucketItem]] = {}
            for i, cfg in enumerate(config_args):
                pc = cfg.pop(_PASS_CONFIGS_KEY, None)
                key = tuple(sorted(pc.items())) if pc else None
                buckets.setdefault(key, []).append((i, cfg, pc))
            for bucket_items in buckets.values():
                per_pc = bucket_items[0][2]  # all items in bucket share same pass_configs
                items = [(idx, cfg) for idx, cfg, _ in bucket_items]
                for start in range(0, len(items), group_compile_size):
                    end = min(start + group_compile_size, len(items))
                    compile_units.append((items[start:end], per_pc))
        else:
            for i, config_arg in enumerate(config_args):
                compile_units.append(([(i, config_arg)], None))

        for unit_items, per_pc in compile_units:
            future = pool.submit(compile_unit, unit_items, per_pc)
            futures.append(future)
            future_to_unit[future] = unit_items

        compile_desc = "Compiling configurations (grouped)" if grouped_compile_active else "Compiling configurations"
        return pool, futures, future_to_unit, compile_desc

    # Benchmark-related helpers
    def _benchmark_worker_loop(
        self,
        worker_device: int,
        worker_queue: queue.Queue,
        result_queue: queue.Queue,
        start_event: threading.Event,
        target_kind: str,
        benchmark_target: Callable[..., tuple[float, float | None]],
        timeout: int,
        worker_state: _BenchmarkWorkerState,
    ) -> None:
        if target_kind == "cuda":
            try:
                torch.cuda.set_device(worker_device)
            except Exception:
                logger.warning("Failed to bind benchmark worker to cuda:%s", worker_device)
                logger.debug("Error: %s", traceback.format_exc())

        benchmark_device = worker_device if torch.cuda.is_available() and target_kind == "cuda" else None

        def _call_benchmark_target(
            jit_kernel: tilelang.JITKernel,
            benchmark_state: _BenchmarkWorkerState,
        ) -> tuple[float, float | None]:
            # Timeout mode runs benchmark_target in a fresh daemon thread, so
            # scope the device at the actual call site.
            def invoke():
                return benchmark_target(
                    jit_kernel=jit_kernel,
                    benchmark_state=benchmark_state,
                    benchmark_device=benchmark_device,
                )

            if benchmark_device is None:
                return invoke()
            with torch.cuda.device(benchmark_device):
                return invoke()

        start_event.wait()
        queue_poll_timeout_s = 0.1
        while True:
            try:
                item = worker_queue.get(timeout=queue_poll_timeout_s)
            except queue.Empty:
                continue
            if item is None:
                break
            jit_kernel, config, idx = item
            try:
                if timeout > 0:
                    call_result_queue: queue.Queue = queue.Queue()
                    call_state = _BenchmarkWorkerState(
                        jit_input_tensors=worker_state.jit_input_tensors,
                        jit_input_params=worker_state.jit_input_params,
                        ref_input_tensors=worker_state.ref_input_tensors,
                        ref_latency_cache=worker_state.ref_latency_cache,
                        shared_best_latency=worker_state.shared_best_latency,
                    )

                    def _run_benchmark_target(
                        _jit_kernel: tilelang.JITKernel = jit_kernel,
                        _worker_state: _BenchmarkWorkerState = call_state,
                        _call_result_queue: queue.Queue = call_result_queue,
                    ):
                        try:
                            latency, worker_ref_latency = _call_benchmark_target(_jit_kernel, _worker_state)
                            _call_result_queue.put(("ok", latency, worker_ref_latency, ""))
                        except Exception:
                            _call_result_queue.put(("error", None, None, traceback.format_exc()))

                    benchmark_call_thread = threading.Thread(target=_run_benchmark_target, daemon=True)
                    benchmark_call_thread.start()
                    benchmark_call_thread.join(timeout=timeout)
                    if benchmark_call_thread.is_alive():
                        # The timed-out call may still mutate its cached inputs.
                        worker_state.jit_input_tensors = None
                        result_queue.put((idx, config, jit_kernel, None, None, "timeout", ""))
                        continue

                    try:
                        status, latency, worker_ref_latency, error_text = call_result_queue.get_nowait()
                    except queue.Empty:
                        result_queue.put(
                            (
                                idx,
                                config,
                                jit_kernel,
                                None,
                                None,
                                "error",
                                "Benchmark call thread exited without returning a result.",
                            )
                        )
                        continue

                    if status == "ok":
                        worker_state.jit_input_tensors = call_state.jit_input_tensors
                        worker_state.jit_input_params = call_state.jit_input_params
                        worker_state.ref_input_tensors = call_state.ref_input_tensors
                        worker_state.ref_latency_cache = call_state.ref_latency_cache
                        result_queue.put((idx, config, jit_kernel, latency, worker_ref_latency, None, ""))
                    elif status == "timeout":
                        result_queue.put((idx, config, jit_kernel, None, None, "timeout", ""))
                    else:
                        result_queue.put((idx, config, jit_kernel, None, None, "error", error_text))
                else:
                    latency, worker_ref_latency = _call_benchmark_target(jit_kernel, worker_state)
                    result_queue.put((idx, config, jit_kernel, latency, worker_ref_latency, None, ""))
            except Exception:
                result_queue.put((idx, config, jit_kernel, None, None, "error", traceback.format_exc()))

    def _benchmark_target(
        self,
        jit_kernel: tilelang.JITKernel,
        warmup: int,
        rep: int,
        early_stop_factor: float,
        benchmark_state: _BenchmarkWorkerState,
        benchmark_device: int | torch.device | None = None,
    ) -> tuple[float, float | None]:
        profile_args = self.profile_args
        supply_type = profile_args.supply_type
        skip_check = profile_args.skip_check
        manual_check_prog = profile_args.manual_check_prog
        cache_input_tensors = profile_args.cache_input_tensors
        ref_prog = profile_args.ref_prog
        supply_prog = profile_args.supply_prog
        rtol = profile_args.rtol
        atol = profile_args.atol
        max_mismatched_ratio = profile_args.max_mismatched_ratio
        backend = profile_args.backend

        profiler = jit_kernel.get_profiler(tensor_supply_type=supply_type)

        def get_input_tensors_supply(with_output: bool):
            def func():
                if supply_prog is not None:
                    return supply_prog(profiler._get_params(with_output=with_output))
                else:
                    return profiler._get_inputs(with_output=with_output)

            return func

        jit_input_tensors_supply = get_input_tensors_supply(with_output=False)
        ref_input_tensors_supply = get_input_tensors_supply(with_output=False)

        jit_input_tensors_cache = benchmark_state.jit_input_tensors
        ref_input_tensors_cache = benchmark_state.ref_input_tensors
        ref_latency_cache = benchmark_state.ref_latency_cache
        params = profiler._get_params(with_output=False)

        if not cache_input_tensors or jit_input_tensors_cache is None:
            jit_input_tensors_cache = jit_input_tensors_supply()
        elif not _can_reuse_inputs(params, benchmark_state.jit_input_params, jit_input_tensors_cache):
            logger.warning(
                "\nIncompatible input properties detected between cached inputs and "
                "the current configuration trial. "
                "This can happen if different tuning configurations require different input shapes/dtypes "
                "and input tensor caching is enabled.\n"
                "To ensure fresh, compatible inputs are generated for every trial "
                "you can disable caching by setting:\n"
                "  `cache_input_tensors=False`\n"
                "within your `.set_profile_args(...)` call.\n"
            )
            jit_input_tensors_cache = jit_input_tensors_supply()

        if (not skip_check) and (ref_prog is not None):
            if manual_check_prog is not None:
                profiler.manual_assert_close(ref_prog, input_tensors=jit_input_tensors_cache, manual_check_prog=manual_check_prog)
            else:
                profiler.assert_allclose(
                    ref_prog, input_tensors=jit_input_tensors_cache, rtol=rtol, atol=atol, max_mismatched_ratio=max_mismatched_ratio
                )
        latency = profiler.do_bench(
            n_warmup=warmup,
            n_repeat=rep,
            input_tensors=jit_input_tensors_cache,
            backend=backend,
            early_stop_baseline=(
                benchmark_state.shared_best_latency[0] * early_stop_factor if benchmark_state.shared_best_latency is not None else None
            ),
        )

        if ref_latency_cache is None and ref_prog is not None:
            ref_input_tensors_cache = ref_input_tensors_supply()
            ref_latency_cache = profiler.do_bench(
                ref_prog,
                n_warmup=warmup,
                n_repeat=rep,
                input_tensors=ref_input_tensors_cache,
                backend=backend,
                device=benchmark_device,
            )

        benchmark_state.jit_input_tensors = jit_input_tensors_cache
        benchmark_state.jit_input_params = params
        benchmark_state.ref_input_tensors = ref_input_tensors_cache
        benchmark_state.ref_latency_cache = ref_latency_cache

        return latency, ref_latency_cache

    def _resolve_benchmark_devices(
        self,
        benchmark_multi_gpu: bool,
        benchmark_devices: list[int] | None,
        target_kind: str,
    ) -> tuple[bool, list[int]]:
        current_device = torch.cuda.current_device() if torch.cuda.is_available() else 0
        single_device = [current_device]

        if not benchmark_multi_gpu:
            return False, single_device

        if target_kind != "cuda":
            logger.warning(
                "Multi-GPU benchmark requested but target is '%s'. Falling back to single-device benchmark on cuda:%s.",
                target_kind,
                current_device,
            )
            return False, single_device

        if not torch.cuda.is_available():
            logger.warning("Multi-GPU benchmark requested but CUDA is unavailable. Falling back to single-device benchmark.")
            return False, single_device

        visible_device_count = torch.cuda.device_count()
        if visible_device_count <= 0:
            logger.warning("Multi-GPU benchmark requested but no visible CUDA devices found. Falling back to single-device benchmark.")
            return False, single_device

        requested_devices: list[int] = []
        if benchmark_devices:
            requested_devices = list(dict.fromkeys(int(device) for device in benchmark_devices))
        else:
            raw_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            parsed_visible_devices = [token.strip() for token in raw_visible_devices.split(",") if token.strip()]
            if parsed_visible_devices:
                requested_devices = list(range(len(parsed_visible_devices)))
            else:
                requested_devices = list(range(visible_device_count)) if visible_device_count > 0 else single_device

        valid_devices: list[int] = []
        invalid_devices: list[int] = []
        for device in requested_devices:
            if 0 <= device < visible_device_count:
                valid_devices.append(device)
            else:
                invalid_devices.append(device)

        valid_devices = list(dict.fromkeys(valid_devices))
        if invalid_devices:
            logger.warning(
                "Ignoring invalid benchmark device ids %s. Visible CUDA device ordinals are [0, %d].",
                invalid_devices,
                max(0, visible_device_count - 1),
            )

        if not valid_devices:
            logger.warning(
                "No valid benchmark devices resolved for multi-GPU benchmark. Falling back to single-device benchmark on cuda:%s.",
                current_device,
            )
            return False, single_device

        return len(valid_devices) > 1, valid_devices

    def run(
        self,
        warmup: int = 25,
        rep: int = 100,
        timeout: int = 180,
        use_pipeline: bool = False,
        enable_grouped_compile: bool = False,
        group_compile_size: int = 2,
        benchmark_devices: list[int] | None = None,
        benchmark_multi_gpu: bool = False,
        early_stop: bool = False,
        early_stop_factor: float = 2.0,
        on_trial: Callable[[dict], None] | None = None,
    ):
        """Run the auto-tuning process.

        Args:
            warmup: Number of warmup iterations.
            rep: Number of repetitions for timing.
            timeout: Maximum time per configuration.
            use_pipeline: Whether to pipeline benchmarking with compilation.
            enable_grouped_compile: Whether to enable grouped compilation.
            group_compile_size: Number of configurations in one compile unit.
            benchmark_devices: CUDA device ordinals used for benchmark workers when benchmark_multi_gpu=True.
            benchmark_multi_gpu: Whether to benchmark configurations across multiple CUDA GPUs.
            early_stop: Whether to skip full benchmark when estimate exceeds best * early_stop_factor.
            early_stop_factor: Multiplier for best latency to compute early stop threshold.
            on_trial: Experimental, synchronous observer of detached outcome records.
                Not part of the cache identity. Cache hits have no trial history.
                Ordinary sink errors disable reporting without failing tuning.
                Not supported with early_stop until estimated latency is distinguishable.

        Returns:
            AutotuneResult: Results of the auto-tuning process.
        """
        _init_logger_handlers()

        if early_stop and early_stop_factor < 1.0:
            raise ValueError(f"early_stop_factor must be >= 1.0, got {early_stop_factor}")
        if on_trial is not None and early_stop:
            raise ValueError("Trial reporting with early_stop is not supported in this prototype")
        reporter = TrialReporter(on_trial, logger)

        sig = inspect.signature(self.fn)
        parameters = sig.parameters

        # NOTE(chaofan):  We need to extract some parameters from the closure.
        # Consider the case:
        #   def gemm(M, N, K):
        #       def kernel(...)
        # If we only extract source, M/N/K will be symbolic and there will be cache problem.
        extra_parameters: dict[str, Any] = {}
        cells = self.fn.__closure__
        var_names = self.fn.__code__.co_freevars
        if cells is not None:
            assert len(var_names) == len(cells), "Number of free variables does not match"
            for var_name, cell in zip(var_names, cells):
                if var_name in parameters:
                    continue
                # Cell content must be serializable
                assert isinstance(cell.cell_contents, (int, float, str, bool, type(None))), (
                    f"Cell contents {cell.cell_contents} is not serializable: {type(cell.cell_contents)}"
                )
                extra_parameters[var_name] = cell.cell_contents

        if callable(self.configs):
            caller_parameters = self._get_caller_parameters()
            if caller_parameters is not None:
                kernel_args, kernel_kwargs = caller_parameters
            else:
                kernel_args, kernel_kwargs = (), {}
            resolved_configs = self.configs(*kernel_args, **kernel_kwargs)
        else:
            resolved_configs = self.configs

        key = self.generate_cache_key(parameters, extra_parameters, configs=resolved_configs)

        cached_result = None
        with self._lock:
            if key is not None and env.is_cache_enabled() and not env.is_autotune_cache_disabled():
                # First check in-memory cache
                if key in self._memory_cache:
                    # Include PrimFunc name when hitting autotuner memory cache
                    cached_result = self._memory_cache[key]
                    prim = getattr(cached_result, "func", None)
                    kernel_name = get_prim_func_name(prim, "<unknown>")
                    logger.warning(
                        "Found kernel '%s' in memory cache. For better performance, consider using `@tilelang.autotune` instead of direct AutoTuner.from_kernel.",
                        kernel_name,
                    )
                else:
                    # Then check disk cache
                    cached_result = self._load_result_from_disk(key)
                    if cached_result is not None:
                        self._memory_cache[key] = cached_result

        if cached_result is not None:
            # Never invoke user code while holding the shared cache lock.
            reporter.emit("cache_hit")
            return cached_result

        best_latency: float = float("inf")
        best_config: dict[str, Any] | None = None
        best_kernel: tilelang.JITKernel | None = None
        shared_best_latency_ref: list[float] | None = [float("inf")] if early_stop else None

        compile_func, elaborate_func = self._ensure_jit_functions()
        is_default_compile = compile_func is self._default_compile or (
            getattr(compile_func, "__func__", None) is getattr(type(self), "_default_compile", None)
            and getattr(compile_func, "__self__", None) is self
        )
        self.jit_compile = compile_func
        self.jit_elaborate = elaborate_func

        config_args = []
        for config in resolved_configs:
            new_kwargs = {}
            per_config_pass_configs = config.get("pass_configs", None)
            keys = config.keys()
            for name, _ in parameters.items():
                if name in config:
                    new_kwargs[name] = config[name]
            unused_keys = set(keys) - set(new_kwargs.keys()) - _RESERVED_CONFIG_KEYS
            if len(unused_keys) > 0:
                raise ValueError(f"Unused keys in config: {unused_keys}")
            new_kwargs[_PASS_CONFIGS_KEY] = per_config_pass_configs
            config_args.append(new_kwargs)

        if len(config_args) == 0:
            raise ValueError("No configurations to tune, please check your `@autotune` decorator")

        target_kind, _, grouped_compile_active, _ = self._resolve_grouped_compile_mode(
            enable_grouped_compile=enable_grouped_compile,
            group_compile_size=group_compile_size,
        )

        benchmark_multi_gpu_active, benchmark_device_list = self._resolve_benchmark_devices(
            benchmark_multi_gpu=benchmark_multi_gpu,
            benchmark_devices=benchmark_devices,
            target_kind=target_kind,
        )

        # check if the tunable arguments has been set.
        # get the back config argument
        top_config, *rest = config_args

        caller_parameters = self._get_caller_parameters()
        if caller_parameters is not None:
            caller_args, caller_kwargs = caller_parameters
            tunable_arguments = list(
                dict.fromkeys(
                    param for cfg in config_args for param in cfg if param != _PASS_CONFIGS_KEY and param not in _RESERVED_CONFIG_KEYS
                )
            )
            func_parameters = self._function_parameters if self._function_parameters is not None else parameters
            explicit_overrides = _extract_explicit_overrides(
                func_parameters,
                caller_args,
                caller_kwargs,
                set(tunable_arguments),
            )

            # Check if any tunable argument was explicitly provided by the caller
            if explicit_overrides:
                logger.warning(
                    f"Tunable parameters {tunable_arguments} already provided during auto-tuning. Skipping compilation and using direct JIT"
                )
                # compile the kernel with the provided parameters
                if is_default_compile:
                    jit_kernel = compile_func(*caller_args, **caller_kwargs)
                else:
                    jit_kernel = self.jit_compile()
                autotuner_result = AutotuneResult(libcode=jit_kernel.get_kernel_source(), func=jit_kernel.prim_func, kernel=jit_kernel)
                if key is not None:
                    self._memory_cache[key] = autotuner_result
                reporter.emit("direct_jit")
                return autotuner_result

        # After confirming tuning will actually run, validate that scalar
        # inputs can be supplied (either via supply_prog or set_autotune_inputs).
        # Build the prim_func from a concrete config so tunable parameters are
        # bound to real values instead of their ``None`` defaults, which would
        # otherwise crash inside TVM (e.g. ceildiv with a None extent).
        prim_func_for_validation = elaborate_func(**top_config)
        self._validate_input_supply_requirements(prim_func_for_validation, self.compile_args.out_idx)

        # Launch compile tasks
        pool, futures, future_to_unit, compile_desc = self._prepare_compile_execution(
            config_args=config_args,
            grouped_compile_active=grouped_compile_active,
            group_compile_size=group_compile_size,
            compile_func=compile_func,
            elaborate_func=elaborate_func,
        )

        ref_latency = None
        # Keep inputs and reference timings local to this run. A later run may
        # use another device or input supplier even with the same signature.
        main_thread_benchmark_state = _BenchmarkWorkerState(shared_best_latency=shared_best_latency_ref)

        def _record_benchmark_result(latency: float, config: dict[str, Any], jit_kernel: tilelang.JITKernel, idx: int, progress_bar):
            nonlocal best_latency, best_config, best_kernel
            if latency < best_latency:
                best_latency = latency
                best_config = dict(resolved_configs[idx])
                best_kernel = jit_kernel
                if shared_best_latency_ref is not None:
                    shared_best_latency_ref[0] = latency

            progress_bar.set_postfix({"best_latency": best_latency})
            tqdm.write(f"Tuned Latency {latency} with config {resolved_configs[idx]} at index {idx}")

        benchmark_worker_devices = benchmark_device_list if benchmark_multi_gpu_active else [benchmark_device_list[0]]
        benchmark_task_queues = [queue.Queue() for _ in benchmark_worker_devices]
        benchmark_result_queue: queue.Queue = queue.Queue()
        benchmark_start_event = threading.Event()
        benchmark_threads: list[threading.Thread] = []
        benchmark_expected_results = 0
        benchmark_processed_results = 0

        if use_pipeline:
            benchmark_start_event.set()

        if timeout > 0:
            logger.warning(
                "Benchmark timeout is enforced in benchmark workers by running each benchmark call "
                "in a daemon sub-thread and waiting up to the configured timeout."
            )
        benchmark_target = partial(
            self._benchmark_target,
            warmup=warmup,
            rep=rep,
            early_stop_factor=early_stop_factor,
        )

        def _enqueue_benchmark_task(jit_kernel: tilelang.JITKernel, config: dict[str, Any], idx: int):
            nonlocal benchmark_expected_results
            queue_idx = min(len(benchmark_task_queues) - 1, idx * len(benchmark_task_queues) // max(1, len(config_args)))
            benchmark_task_queues[queue_idx].put((jit_kernel, config, idx))
            benchmark_expected_results += 1

        def _process_benchmark_result(result_item, progress_bar):
            nonlocal benchmark_processed_results, ref_latency
            idx, config, jit_kernel, latency, worker_ref_latency, status, error_text = result_item
            benchmark_processed_results += 1
            progress_bar.update(1)

            if status == "timeout":
                reporter.emit("timeout", idx, resolved_configs[idx], validation="unknown")
                logger.warning(f"A timeout occurred while testing config {resolved_configs[idx]}, checkout autotuner.log for more details")
                return
            if status == "error":
                reporter.emit("benchmark_error", idx, resolved_configs[idx], validation="unknown", error=error_text)
                logger.warning(f"An error occurred while testing config {resolved_configs[idx]}, checkout autotuner.log for more details")
                if error_text:
                    logger.debug(f"Error: {error_text}")
                return

            if worker_ref_latency is not None:
                ref_latency = worker_ref_latency
            assert latency is not None
            _record_benchmark_result(latency=latency, config=config, jit_kernel=jit_kernel, idx=idx, progress_bar=progress_bar)
            validation = "passed" if not self.profile_args.skip_check and self.profile_args.ref_prog is not None else "not_run"
            reporter.emit("ok", idx, resolved_configs[idx], latency=latency, validation=validation)

        def _drain_benchmark_results(progress_bar, block: bool):
            while benchmark_processed_results < benchmark_expected_results:
                try:
                    if block:
                        result_item = benchmark_result_queue.get(timeout=0.1)
                    else:
                        result_item = benchmark_result_queue.get_nowait()
                except queue.Empty:
                    break
                _process_benchmark_result(result_item, progress_bar)

        # Start benchmark worker threads
        for worker_idx, worker_device in enumerate(benchmark_worker_devices):
            worker_state = (
                _BenchmarkWorkerState(shared_best_latency=shared_best_latency_ref)
                if benchmark_multi_gpu_active
                else main_thread_benchmark_state
            )
            worker_thread = threading.Thread(
                target=self._benchmark_worker_loop,
                args=(
                    worker_device,
                    benchmark_task_queues[worker_idx],
                    benchmark_result_queue,
                    benchmark_start_event,
                    target_kind,
                    benchmark_target,
                    timeout,
                    worker_state,
                ),
                daemon=True,
            )
            worker_thread.start()
            benchmark_threads.append(worker_thread)

        compile_progress = tqdm(total=len(config_args), desc=compile_desc)
        progress_bar = tqdm(total=len(config_args), desc="Bench configurations")
        pending_futures = set(futures)

        # Main thread loop to process compile results and feed benchmark tasks, end when all compile tasks are done.
        try:
            while pending_futures:
                done, pending_futures = concurrent.futures.wait(
                    pending_futures,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                for future in done:
                    unit_items = future_to_unit[future]
                    try:
                        unit_results = future.result()
                    except Exception as e:
                        compile_progress.update(len(unit_items))
                        unit_indexes = [idx for idx, _ in unit_items]
                        logger.debug("Compilation unit failed for indexes %s with error: %s", unit_indexes, e)
                        for idx, _ in unit_items:
                            reporter.emit("compile_error", idx, resolved_configs[idx], error=e)
                        continue

                    compile_progress.update(len(unit_results))
                    for idx, config, jit_kernel, error in unit_results:
                        if error is not None:
                            reporter.emit("compile_error", idx, resolved_configs[idx], error=error)
                            logger.debug(f"Compilation failed for config {resolved_configs[idx]} at index {idx} with error: {error}")
                            continue
                        assert jit_kernel is not None
                        _enqueue_benchmark_task(jit_kernel=jit_kernel, config=config, idx=idx)

                _drain_benchmark_results(progress_bar=progress_bar, block=False)

            benchmark_start_event.set()
            for worker_queue in benchmark_task_queues:
                worker_queue.put(None)

            while benchmark_processed_results < benchmark_expected_results:
                _drain_benchmark_results(progress_bar=progress_bar, block=True)

            # Avoid misleading unfinished progress bars when compile failures happen.
            progress_bar.total = max(progress_bar.n, benchmark_processed_results)
            progress_bar.refresh()
        finally:
            benchmark_start_event.set()
            for worker_queue in benchmark_task_queues:
                worker_queue.put(None)
            for worker_thread in benchmark_threads:
                worker_thread.join(timeout=1.0)
                if worker_thread.is_alive():
                    logger.warning("Benchmark worker thread did not exit cleanly before shutdown.")
            compile_progress.close()
            progress_bar.close()
            pool.shutdown()

        if best_kernel is None:
            error_msg = "Auto-tuning failed: No configuration successfully compiled and passed benchmarking/validation."
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        best_kernel: tilelang.JITKernel = best_kernel.update_tuner_result(
            latency=best_latency,
            config=best_config,
            ref_latency=ref_latency,
        )

        autotuner_result = AutotuneResult(
            latency=best_latency,
            config=best_config,
            ref_latency=ref_latency,
            libcode=best_kernel.get_kernel_source(),
            func=best_kernel.prim_func,
            kernel=best_kernel,
        )

        if self.compile_args.execution_backend == "torch":
            logger.warning("Torch backend does not support cache saving to disk.")
        else:
            with self._lock:
                if key is not None and env.is_cache_enabled() and not env.is_autotune_cache_disabled():
                    self._save_result_to_disk(key, autotuner_result)

        if key is not None:
            self._memory_cache[key] = autotuner_result

        return autotuner_result

    def __call__(self) -> Any:
        """Make the AutoTuner callable, running the auto-tuning process.

        Returns:
            AutotuneResult: Results of the auto-tuning process.
        """
        return self.run()


_P = ParamSpec("_P")
_T = TypeVar("_T")


@dataclass
class AutoTuneImpl(Generic[_P, _T]):
    jit_impl: JITImpl

    warmup: int = 25
    rep: int = 100
    timeout: int = 100
    configs: dict | Callable = None
    supply_type: tilelang.TensorSupplyType = tilelang.TensorSupplyType.Auto
    ref_prog: Callable = None
    supply_prog: Callable = None
    rtol: float = 1e-2
    atol: float = 1e-2
    max_mismatched_ratio: float = 0.01
    skip_check: bool = False
    manual_check_prog: Callable = None
    cache_input_tensors: bool = False
    do_not_specialize: tuple[str, ...] | list[str] | None = None
    early_stop: bool = False
    early_stop_factor: float = 2.0

    def __post_init__(self):
        self._tuner_cache = {}
        self._tunable_keys_by_base_key: dict[Any, set[str]] = {}
        self._cache_keys_with_dropped_dns: set[Any] = set()

    def _get_dropped_dns_keys(
        self,
        bound_arguments: dict[str, Any],
        extra_kwargs: dict[str, Any],
        tunable_keys: set[str],
        var_keyword_name: str | None = None,
    ) -> set[str]:
        dns_set = set(self.do_not_specialize or ())
        if not dns_set:
            return set()
        dropped = (bound_arguments.keys() & dns_set) - tunable_keys
        if var_keyword_name is not None and var_keyword_name in dns_set:
            if extra_kwargs.keys() - tunable_keys:
                dropped.add(var_keyword_name)
        else:
            dropped |= (extra_kwargs.keys() & dns_set) - tunable_keys
        return dropped

    def _build_do_not_specialize_key(
        self,
        bound_arguments: dict[str, Any],
        extra_kwargs: dict[str, Any],
        tunable_keys: set[str],
        var_keyword_name: str | None = None,
    ) -> tuple[tuple, Any]:
        dns = self.do_not_specialize or ()
        exclude_extra = var_keyword_name is not None and var_keyword_name in dns
        filtered_bound = {k: v for k, v in bound_arguments.items() if k not in dns or k in tunable_keys}
        filtered_extra = {k: v for k, v in extra_kwargs.items() if (not exclude_extra and k not in dns) or k in tunable_keys}
        norm_bound = _normalize_value(filtered_bound, sort_dict_items=True)
        if not filtered_extra:
            return (), norm_bound
        return (), (norm_bound, ("__extra_kwargs__", _normalize_value(filtered_extra, sort_dict_items=True)))

    def _make_jit_compile_func(self, mode: str, args: tuple, kwargs: dict) -> Callable[..., JITKernel]:
        """Compile configurations with their own JIT pass configurations."""
        key_locks = {}
        key_locks_guard = threading.Lock()

        def jit_compile(**config_arg):
            per_config_pass_configs = config_arg.pop(_PASS_CONFIGS_KEY, None)
            jit_impl = self.jit_impl
            merged = dict(kwargs)
            merged.update(config_arg)
            key, _, _ = jit_impl.func._parse_phase1_key(*args, **merged)
            with key_locks_guard:
                key_lock = key_locks.setdefault(key, threading.Lock())
            # Keep equivalent configurations on the same cold compilation.
            with key_lock:
                if per_config_pass_configs is None and mode == "lazy":
                    return jit_impl(*args, **kwargs, __tune_params=config_arg)
                if per_config_pass_configs is not None:
                    merged_pc = dict(jit_impl.pass_configs or {})
                    merged_pc.update(per_config_pass_configs)
                    jit_impl = replace(jit_impl, pass_configs=merged_pc)
                return jit_impl.compile(*args, **merged)

        return jit_compile

    def get_tunner(self):
        autotuner = (
            AutoTuner(self.jit_impl.func, configs=self.configs)
            .set_profile_args(
                warmup=self.warmup,
                rep=self.rep,
                timeout=self.timeout,
                supply_type=self.supply_type,
                ref_prog=self.ref_prog,
                supply_prog=self.supply_prog,
                rtol=self.rtol,
                atol=self.atol,
                max_mismatched_ratio=self.max_mismatched_ratio,
                skip_check=self.skip_check,
                manual_check_prog=self.manual_check_prog,
                cache_input_tensors=self.cache_input_tensors,
            )
            .set_compile_args(
                out_idx=self.jit_impl.out_idx,
                execution_backend=self.jit_impl.execution_backend,
                target=self.jit_impl.target,
                target_host=self.jit_impl.target_host,
                verbose=self.jit_impl.verbose,
                pass_configs=self.jit_impl.pass_configs,
                compile_flags=self.jit_impl.compile_flags,
            )
        )
        autotuner.run = partial(
            autotuner.run,
            self.warmup,
            self.rep,
            self.timeout,
            early_stop=self.early_stop,
            early_stop_factor=self.early_stop_factor,
        )
        return autotuner

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> JITKernel | _T:
        return_kernel = kwargs.pop("__return_kernel", False)

        mode = self.jit_impl.initialize_jit_mode(*args, **kwargs)
        autotuner = self.get_tunner()

        # Compute the cache key, excluding non-tunable do_not_specialize parameters
        # so that changing them does not trigger re-autotuning, while keeping
        # explicitly supplied tunable overrides distinct from untuned calls.
        resolved_configs = None
        resolved_base_key = None
        resolved_tunable_keys: set[str] | None = None
        if self.do_not_specialize:
            if not self._tuner_cache:
                self._tunable_keys_by_base_key.clear()
                self._cache_keys_with_dropped_dns.clear()
            # Bind explicit caller args to parameter names so positional vs keyword
            # passing shares the same cache key without injecting unpassed defaults
            # or rejecting extra T.const keyword arguments.
            bound_args, extra_kwargs, var_keyword_name = _bind_explicit_arguments(self.jit_impl.signature, args, kwargs)
            if callable(self.configs):
                base_key = self._build_do_not_specialize_key(bound_args, extra_kwargs, set(), var_keyword_name=var_keyword_name)
                resolved_base_key = base_key
                known_tunable_keys = self._tunable_keys_by_base_key.get(base_key)
                if known_tunable_keys is None:
                    resolved_configs = self.configs(*args, **kwargs)
                    resolved_tunable_keys = _extract_tunable_keys(resolved_configs)
                    known_tunable_keys = resolved_tunable_keys
                key = self._build_do_not_specialize_key(bound_args, extra_kwargs, known_tunable_keys, var_keyword_name=var_keyword_name)
                dropped_dns_keys = self._get_dropped_dns_keys(bound_args, extra_kwargs, known_tunable_keys, var_keyword_name)
                # Before accepting a cache hit that excluded explicitly passed
                # do_not_specialize arguments (or hit an entry originally cached
                # with dropped do_not_specialize arguments), resolve callable
                # configs so caller-dependent tunable keys determine the dispatch key.
                if resolved_configs is None and (
                    key not in self._tuner_cache or dropped_dns_keys or key in self._cache_keys_with_dropped_dns
                ):
                    resolved_configs = self.configs(*args, **kwargs)
                    resolved_tunable_keys = _extract_tunable_keys(resolved_configs)
                    if resolved_tunable_keys != known_tunable_keys:
                        key = self._build_do_not_specialize_key(
                            bound_args, extra_kwargs, resolved_tunable_keys, var_keyword_name=var_keyword_name
                        )
            else:
                tunable_keys = _extract_tunable_keys(self.configs)
                key = self._build_do_not_specialize_key(bound_args, extra_kwargs, tunable_keys, var_keyword_name=var_keyword_name)
        else:
            norm_args = _normalize_value(args, sort_dict_items=True)
            norm_kwargs = _normalize_value(kwargs, sort_dict_items=True)
            key = (norm_args, norm_kwargs)
        if key not in self._tuner_cache:
            if resolved_configs is not None:
                autotuner.configs = resolved_configs

            def jit_elaborate(**config_arg):
                config_arg.pop(_PASS_CONFIGS_KEY, None)
                merged = dict(kwargs)
                merged.update(config_arg)
                return self.jit_impl.get_tir(*args, **merged)

            autotuner.jit_compile = self._make_jit_compile_func(mode, args, kwargs)
            autotuner.jit_elaborate = jit_elaborate
            autotuner.set_kernel_parameters(key, self.jit_impl.signature.parameters, (args, dict(kwargs)))

            artifact = autotuner.run()
            self._tuner_cache[key] = artifact.kernel, artifact.config
            if self.do_not_specialize and callable(self.configs):
                final_tunable_keys = resolved_tunable_keys if resolved_tunable_keys is not None else known_tunable_keys
                if self._get_dropped_dns_keys(bound_args, extra_kwargs, final_tunable_keys, var_keyword_name):
                    self._cache_keys_with_dropped_dns.add(key)
        if resolved_base_key is not None and resolved_tunable_keys is not None:
            self._tunable_keys_by_base_key.setdefault(resolved_base_key, set()).update(resolved_tunable_keys)

        best_kernel, best_config = self._tuner_cache[key]

        if mode == "lazy":
            return best_kernel
        else:
            if return_kernel:
                return best_kernel
            exec_kwargs = dict(kwargs)
            if best_config is not None:
                exec_kwargs.update({k: v for k, v in best_config.items() if k not in _RESERVED_CONFIG_KEYS})
            _, kernel_args = self.jit_impl.func.parse_args(*args, **exec_kwargs)
            return best_kernel(*kernel_args.values())

    def compile(self, *args: _P.args, **kwargs: _P.kwargs) -> JITKernel:
        return self(*args, **kwargs, __return_kernel=True)


def autotune(  # This is the new public interface
    func: Callable[_P, _T] | PrimFunc | None = None,
    *,  # Indicates subsequent arguments are keyword-only
    configs: dict | Callable,
    # profile arguments
    warmup: int = 25,
    rep: int = 100,
    timeout: int = 100,
    # compile arguments
    supply_type: tilelang.TensorSupplyType = tilelang.TensorSupplyType.Auto,
    ref_prog: Callable = None,
    supply_prog: Callable = None,
    rtol: float = 1e-2,
    atol: float = 1e-2,
    max_mismatched_ratio: float = 0.01,
    skip_check: bool = False,
    manual_check_prog: Callable = None,
    cache_input_tensors: bool = False,
    do_not_specialize: tuple[str, ...] | list[str] | None = None,
    early_stop: bool = False,
    early_stop_factor: float = 2.0,
):
    """
    Just-In-Time (JIT) compiler decorator for TileLang functions.

    This decorator can be used without arguments (e.g., `@tilelang.jit`):
       Applies JIT compilation with default settings.

    Tips:
        - If you want to skip the auto-tuning process, you can set override the tunable parameters in the function signature.
            ```python
                if enable_autotune:
                    kernel = flashattn(batch, heads, seq_len, dim, is_causal)
                else:
                    kernel = flashattn(
                        batch, heads, seq_len, dim, is_causal, groups=groups, block_M=128, block_N=128, num_stages=2, threads=256)
            ```

    Parameters
    ----------
    func_or_out_idx : Any, optional
        If using `@tilelang.jit(...)` to configure, this is the `out_idx` parameter.
        If using `@tilelang.jit` directly on a function, this argument is implicitly
        the function to be decorated (and `out_idx` will be `None`).
    configs : Dict or Callable
        Configuration space to explore during auto-tuning.
    warmup : int, optional
        Number of warmup iterations before timing.
    rep : int, optional
        Number of repetitions for timing measurements.
    timeout : int, optional
    target : Union[str, dict, Target], optional
        Compilation target for TVM (e.g., "cuda", "llvm"). Defaults to "auto".
    target_host : Union[str, dict, Target], optional
        Target host for cross-compilation. Defaults to None.
    execution_backend : Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "pto"], optional
        Backend for kernel execution and argument passing. Use "auto" to pick a sensible
        default declared by the target backend (e.g., cuda->tvm_ffi, metal->torch, pto->pto).
    verbose : bool, optional
        Enables verbose logging during compilation. Defaults to False.
    pass_configs : Optional[Dict[str, Any]], optional
        Configurations for TVM's pass context. Defaults to None.
    debug_root_path : Optional[str], optional
        Directory to save compiled kernel source for debugging. Defaults to None.

    Returns
    -------
    Callable
        Either a JIT-compiled wrapper around the input function, or a configured decorator
        instance that can then be applied to a function.
    """
    if callable(func):
        # Case 1: Used as @autotune (func_or_out_idx is the function, others are defaults)
        # This is a placeholder for a real auto tuner implementation
        raise ValueError("Use tilelang.autotune to decorate func without arguments is not supported yet.")
    elif isinstance(func, PrimFunc):
        raise ValueError("Use tilelang.jit to decorate prim_func is not supported yet.")
    else:

        def decorator(impl):
            assert isinstance(impl, JITImpl), "The @autotune decorator can only be applied to @tilelang.jit decorated instances."
            return AutoTuneImpl(
                jit_impl=impl,
                configs=configs,
                warmup=warmup,
                rep=rep,
                timeout=timeout,
                supply_type=supply_type,
                ref_prog=ref_prog,
                supply_prog=supply_prog,
                rtol=rtol,
                atol=atol,
                max_mismatched_ratio=max_mismatched_ratio,
                skip_check=skip_check,
                manual_check_prog=manual_check_prog,
                cache_input_tensors=cache_input_tensors,
                do_not_specialize=do_not_specialize,
                early_stop=early_stop,
                early_stop_factor=early_stop_factor,
            )

        return decorator
