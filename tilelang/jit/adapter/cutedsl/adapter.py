from __future__ import annotations
import logging
import weakref
from typing import Any
from collections.abc import Callable

import torch
from tvm import tirx
from tvm.target import Target

from tilelang import tvm as tvm
from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.wrapper import TLPyWrapper
from tilelang.jit.adapter.cutedsl.checks import check_cutedsl_available, fp8_conversion_compile_hint
from tilelang.jit.adapter.cutedsl.libgen import CuTeDSLLibraryGenerator
from tilelang.utils.language import retrieve_func_from_module
from tilelang.backend.target import determine_target
from tilelang.jit.adapter.base import BaseKernelAdapter, CachedTextSource, output_allocation_stream, stream_device_index

logger = logging.getLogger(__name__)


class CuTeDSLKernelAdapter(BaseKernelAdapter):
    """Runtime adapter for generated CuTeDSL Python modules."""

    pymodule = None

    def __init__(
        self,
        params: list[KernelParam],
        result_idx: list[int],
        target: str | dict[str, object] | Target,
        func_or_mod: tirx.PrimFunc | tvm.IRModule,
        host_mod: tvm.IRModule | None = None,
        device_mod: tvm.IRModule | None = None,
        host_kernel_source: str | None = None,
        device_kernel_source: str | None = None,
        verbose: bool = False,
        pass_configs: dict[str, Any] | None = None,
        compile_flags: list[str] | None = None,
    ):
        """Build a CuTeDSL adapter from freshly lowered TileLang artifacts."""
        check_cutedsl_available()

        self.params = params
        self.result_idx = self._legalize_result_idx(result_idx)
        self.host_kernel_source = host_kernel_source
        self.device_kernel_source = device_kernel_source
        self.kernel_global_source = device_kernel_source
        self.generated_module_source: str | None = None

        if isinstance(func_or_mod, tirx.PrimFunc):
            gsym = func_or_mod.attrs.get("global_symbol")
            if gsym is None:
                raise ValueError("PrimFunc is missing required attr 'global_symbol'")
            self.ir_module = tvm.IRModule({gsym: func_or_mod})
        else:
            self.ir_module = func_or_mod

        # Cache parameter information during initialization
        self.param_dtypes = [param.torch_dtype() for param in params]
        self.param_shapes = []
        for param in params:
            native_shape = []
            for dim in param.shape:
                if isinstance(dim, tirx.IntImm):
                    native_shape.append(int(dim))
                elif isinstance(dim, tirx.Var):
                    # Keep tirx.Var for dynamic dimensions
                    native_shape.append(dim)
                else:
                    native_shape.append(dim)
            self.param_shapes.append(native_shape)

        self.dynamic_symbolic_map, self.dynamic_symbolic_order = self._process_dynamic_symbolic()

        self.target = Target(determine_target(target))
        self.verbose = verbose
        self.wrapper = TLPyWrapper(self.target)
        self.wrapper.assign_optimized_module(self.ir_module)
        self.wrapper.assign_pass_configs(pass_configs)
        self.wrapper.assign_host_module(host_mod)
        self.wrapper.assign_device_module(device_mod)
        wrapper_result = self.wrapper.wrap(device_kernel_source)
        self.host_func = wrapper_result["host_func"]
        self.host_kernel_source = self.host_func
        self.function_names = wrapper_result["function_names"]
        self.launcher_cpp_code = wrapper_result.get("launcher_cpp_code", None)
        self.launcher_lib_name = wrapper_result.get("launcher_lib_name", None)

        self.lib_generator = CuTeDSLLibraryGenerator(self.target, self.verbose)
        self.lib_generator.update_lib_code(self.device_kernel_source)
        self.lib_generator.update_host_func(self.host_func)
        self.lib_generator.update_launcher_cpp_code(self.launcher_cpp_code)
        self.lib_generator.update_launcher_lib_name(self.launcher_lib_name)
        self.lib_generator.assign_compile_flags(compile_flags)
        self.lib_generator.compile_lib()
        self.lib_generator.load_lib()
        self.libpath = self.lib_generator.libpath
        with open(self.libpath) as f:
            self.generated_module_source = f.read()
        if self.kernel_global_source is None:
            self.kernel_global_source = self.device_kernel_source
        self.pymodule = self.lib_generator.pymodule

        self._post_init()

    @classmethod
    def from_database(
        cls,
        params: list[KernelParam],
        result_idx: list[int],
        target: str | dict[str, object] | Target,
        func_or_mod: tirx.PrimFunc | tvm.IRModule,
        host_kernel_source: CachedTextSource,
        device_kernel_source: CachedTextSource,
        kernel_lib_path: str,
        verbose: bool = False,
        pass_configs: dict[str, Any] | None = None,
        compile_flags: list[str] | None = None,
    ):
        """Rebuild a CuTeDSL adapter from persisted cache artifacts."""
        adapter = cls.__new__(cls)
        adapter.params = params
        adapter.result_idx = adapter._legalize_result_idx(result_idx)
        host_kernel_source = adapter._set_cached_text_source("host_kernel_source", "_host_kernel_source_path", host_kernel_source)
        device_kernel_source = adapter._set_cached_text_source("device_kernel_source", "_device_kernel_source_path", device_kernel_source)
        adapter.host_func = host_kernel_source.text
        adapter.generated_module_source = None

        if isinstance(func_or_mod, tirx.PrimFunc):
            gsym = func_or_mod.attrs.get("global_symbol")
            if gsym is None:
                raise ValueError("PrimFunc is missing required attr 'global_symbol'")
            adapter.ir_module = tvm.IRModule({gsym: func_or_mod})
        else:
            adapter.ir_module = func_or_mod

        # Cache parameter information during initialization
        adapter.param_dtypes = [param.torch_dtype() for param in params]
        adapter.param_shapes = []
        for param in params:
            native_shape = []
            for dim in param.shape:
                if isinstance(dim, tirx.IntImm):
                    native_shape.append(int(dim))
                elif isinstance(dim, tirx.Var):
                    # Keep tirx.Var for dynamic dimensions
                    native_shape.append(dim)
                else:
                    native_shape.append(dim)
            adapter.param_shapes.append(native_shape)

        adapter.dynamic_symbolic_map, adapter.dynamic_symbolic_order = adapter._process_dynamic_symbolic()

        from tilelang.cuda.target import normalize_cutedsl_target

        adapter.target = normalize_cutedsl_target(target) or Target(determine_target(target))
        adapter.verbose = verbose
        adapter.lib_generator = CuTeDSLLibraryGenerator(adapter.target, adapter.verbose)
        adapter.lib_generator.assign_compile_flags(compile_flags)
        adapter.lib_generator.load_lib(lib_path=kernel_lib_path)
        adapter.libpath = kernel_lib_path
        adapter.kernel_global_source = device_kernel_source.text
        try:
            with open(kernel_lib_path) as f:
                adapter.generated_module_source = f.read()
        except OSError:
            adapter.generated_module_source = None
        adapter.pymodule = adapter.lib_generator.pymodule

        adapter._post_init()
        return adapter

    def _process_dynamic_symbolic(self) -> tuple[dict[tirx.Var, tuple[int, int, int]], list[tirx.Var]]:
        """Extract information about dynamic symbols from the TIR function.

        We follow the same ordering semantics as `TLCUDASourceWrapper.get_dynamic_symbolic_set()`:
        1) dynamic symbols in buffer shapes (in prim_func param order)
        2) then dynamic symbols in buffer strides

        The mapping encodes:
        - id=0: shape var -> (0, buffer_param_index, dim_index)
        - id=1: stride var -> (1, buffer_param_index, stride_index)
        - id=2: explicit scalar -> (2, scalar_param_index, -1)

        Returns:
            (dynamic_symbolic_map, dynamic_symbolic_order)
        """
        func = self.prim_func
        params = func.params
        buffer_map = func.buffer_map
        dynamic_symbolic_map: dict[tirx.Var, tuple[int, int, int]] = {}
        dynamic_symbolic_order: list[tirx.Var] = []
        self._dynamic_symbolic_candidates_map: dict[tirx.Var, list[tuple[int, int, int]]] = {}
        self._dynamic_symbolic_name_candidates_map: dict[str, list[tuple[int, int, int]]] = {}
        # Secondary index by variable name for fallback lookup when tirx.Var
        # object identity differs (e.g. params created from a different
        # PrimFunc instance than the one stored in ir_module).
        self._dynamic_symbolic_name_map: dict[str, tuple[int, int, int]] = {}

        def unique_push_back(v: tirx.Var, entry: tuple[int, int, int]):
            """Append one symbolic variable unless it has already been seen."""
            self._dynamic_symbolic_candidates_map.setdefault(v, []).append(entry)
            self._dynamic_symbolic_name_candidates_map.setdefault(v.name, []).append(entry)
            if v in dynamic_symbolic_map:
                return
            dynamic_symbolic_map[v] = entry
            if v not in params:
                dynamic_symbolic_order.append(v)
            self._dynamic_symbolic_name_map[v.name] = entry

        # Explicit scalars already occupy a primary wrapper argument. They
        # can supply a buffer's dynamic shape without being appended again.
        for i, param in enumerate(params):
            if param not in buffer_map:
                unique_push_back(param, (2, i, -1))

        # 1) Shapes
        for i, param in enumerate(params):
            if param not in buffer_map:
                continue
            buffer = buffer_map[param]
            for j, shape in enumerate(buffer.shape):
                if isinstance(shape, tirx.Var):
                    unique_push_back(shape, (0, i, j))

        # 2) Strides
        for i, param in enumerate(params):
            if param not in buffer_map:
                continue
            buffer = buffer_map[param]
            if buffer.strides is None:
                continue
            for j, stride in enumerate(buffer.strides):
                if isinstance(stride, tirx.Var):
                    unique_push_back(stride, (1, i, j))

        return dynamic_symbolic_map, dynamic_symbolic_order

    def _lookup_dynamic_symbolic(self, v: tirx.Var) -> tuple[int, int, int]:
        """Look up a tirx.Var in the dynamic symbolic map.

        Falls back to name-based lookup when object identity doesn't match
        (can happen when param_shapes and prim_func come from different
        compilation stages).
        """
        if v in self.dynamic_symbolic_map:
            return self.dynamic_symbolic_map[v]
        if v.name in self._dynamic_symbolic_name_map:
            if sum(symbol.name == v.name for symbol in self.dynamic_symbolic_map) != 1:
                raise KeyError(f"Dynamic symbolic variable '{v.name}' has ambiguous name-only candidates")
            return self._dynamic_symbolic_name_map[v.name]
        raise KeyError(f"Dynamic symbolic variable '{v.name}' not found in symbolic map")

    def _lookup_dynamic_symbolic_candidates(self, v: tirx.Var) -> list[tuple[int, int, int]]:
        """Return all shape/stride sources for a dynamic symbolic variable."""
        if v in self._dynamic_symbolic_candidates_map:
            return self._dynamic_symbolic_candidates_map[v]
        if v.name in self._dynamic_symbolic_name_candidates_map:
            if sum(symbol.name == v.name for symbol in self.dynamic_symbolic_map) != 1:
                raise KeyError(f"Dynamic symbolic variable '{v.name}' has ambiguous name-only candidates")
            return self._dynamic_symbolic_name_candidates_map[v.name]
        raise KeyError(f"Dynamic symbolic variable '{v.name}' not found in symbolic map")

    def _resolve_dynamic_symbolic_value(
        self,
        v: tirx.Var,
        param_values: list[Any],
        *,
        require_live_shape: bool = True,
    ) -> int:
        """Resolve a dynamic shape/stride variable from the first live tensor source."""
        candidates = self._lookup_dynamic_symbolic_candidates(v)
        non_tensor_values: list[tuple[int, Any]] = []
        has_shape_candidate = False
        has_stride_candidate = False
        for ref_id, buffer_idx, dim_idx in candidates:
            if ref_id == 0:
                has_shape_candidate = True
            elif ref_id == 1:
                has_stride_candidate = True
            elif ref_id == 2:
                value = param_values[buffer_idx]
                if value is not None:
                    return value
                non_tensor_values.append((buffer_idx, value))
                continue
            else:
                raise ValueError(f"Unknown dynamic symbol ref id: {ref_id}")

            ref_val = param_values[buffer_idx]
            if not isinstance(ref_val, torch.Tensor):
                non_tensor_values.append((buffer_idx, ref_val))
                continue
            if ref_id == 0:
                return ref_val.shape[dim_idx]
            if ref_id == 1:
                return ref_val.stride()[dim_idx]

        # Optional tensors can be absent from a lowered kernel variant while
        # their dynamic shape/stride remains in the host wrapper ABI. Output
        # allocation still calls this helper in the default strict mode, so a
        # live tensor remains required for any shape symbol that materializes a
        # result tensor.
        if has_stride_candidate and not has_shape_candidate:
            return 0
        if has_shape_candidate and not require_live_shape:
            return 0

        details = ", ".join(f"param {buffer_idx}: {type(ref_val).__name__}" for buffer_idx, ref_val in non_tensor_values)
        raise TypeError(f"Dynamic symbolic var {v} has no live tensor source among candidates ({details})")

    def get_host_source(self) -> str | None:
        """Get the cached host-side source code."""
        source = self._load_cached_text_source("host_kernel_source", "_host_kernel_source_path")
        if source is not None:
            return source
        return getattr(self, "host_func", None)

    def get_generated_module_source(self) -> str | None:
        """Get the importable generated CuTeDSL Python module source."""
        return self.generated_module_source

    def get_kernel_source(self, kernel_only: bool = True) -> str | None:
        """Get the CuTeDSL device source, optionally with host wrapper source.

        Returns
        -------
        str | None
            The kernel source code, or None if not available
        """
        source = self._load_cached_text_source("device_kernel_source", "_device_kernel_source_path")
        if source is not None:
            self.kernel_global_source = source
        device_source = source or self.kernel_global_source or self.device_kernel_source
        if kernel_only:
            return device_source

        sources = [source for source in (device_source, self.get_host_source()) if source]
        if sources:
            return "\n\n".join(sources)
        return self.generated_module_source

    def _forward_from_prebuild_lib(self, *args, stream: int | None = None, device_id: int = 0):
        """Low-level function to call the compiled CUDA kernel.

        Args:
            *args: Kernel arguments (tensors and scalars)
            stream: CUDA stream handle
            device_id: CUDA device ID for multi-GPU support
        """
        try:
            result = self.pymodule.call(*args, stream=stream, device_id=device_id)
        except Exception as err:
            hint = fp8_conversion_compile_hint(self.target.attrs.get("arch"), self.get_kernel_source()) if "NVVM" in str(err) else None
            if hint is not None:
                raise RuntimeError(hint) from err
            raise

        # After first call, save cubin to cache if needed
        self._save_cubin_to_cache_if_needed()

        return result

    def _save_cubin_to_cache_if_needed(self):
        """Save cubin to cache directory after first execution.

        This is called after the first kernel execution to ensure the generated
        cubin file is copied to the cache directory for future reuse.
        """
        if getattr(self, "_cubin_saved_to_cache", False):
            return
        self._cubin_saved_to_cache = True

        # Check if we have a cache path (set by kernel_cache)
        cache_path = getattr(self, "_cache_path", None)
        if cache_path is None:
            return

        import contextlib
        import os
        import shutil
        import uuid

        # Source cubin path (in temp directory)
        src_py_path = self.libpath
        src_py_stem = os.path.splitext(os.path.basename(src_py_path))[0]
        src_dir = os.path.dirname(src_py_path)
        src_cubin_path = os.path.join(src_dir, f"{src_py_stem}.cubin")

        if not os.path.exists(src_cubin_path):
            return

        # Destination cubin path (in cache directory)
        dst_cubin_path = os.path.join(cache_path, "kernel.cubin")

        if os.path.exists(dst_cubin_path):
            return

        # Copy cubin to cache through a fsynced temporary sibling: this writes
        # into an already-published cache directory, so a partial copy must
        # never become visible under the final name.
        from tilelang.cache.permissions import is_within_dir, legalize_shared_file
        from tilelang.env import env

        temp_cubin_path = os.path.join(cache_path, f".kernel.{os.getpid()}_{uuid.uuid4().hex}.tmp.cubin")
        try:
            with open(src_cubin_path, "rb") as src, open(temp_cubin_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            write_root = env.get_cache_write_dir()
            if is_within_dir(cache_path, write_root):
                legalize_shared_file(temp_cubin_path, write_root=write_root)
            os.replace(temp_cubin_path, dst_cubin_path)
            logger.debug(f"Saved CuTeDSL cubin to cache: {dst_cubin_path}")
        except Exception as e:
            logger.warning(f"Failed to save cubin to cache: {e}", exc_info=True)
        finally:
            with contextlib.suppress(OSError):
                os.remove(temp_cubin_path)

    def _wrap_forward_from_prebuild_lib(self, *ins: Any, stream: int | None = None):
        """High-level wrapper for kernel execution.

        Handles:
        1. Input validation
        2. Output tensor allocation
        3. Dynamic shape resolution
        4. CUDA stream management

        Args:
            ins: Input arguments (may include scalars and tensors)
            stream: Optional CUDA stream for asynchronous execution

        Returns:
            Single tensor or list of tensors containing the kernel results
        """
        if len(ins) + len(self.result_idx) != len(self.params):
            raise ValueError(
                f"Expected {len(self.params)} inputs, got {len(ins) + len(self.result_idx)} with {len(ins)} inputs and {len(self.result_idx)} outputs"
            )

        # Materialize args in PrimFunc param order (inputs + allocated outputs)
        ins_idx = 0
        param_values: list[Any] = [None] * len(self.params)
        for i in range(len(self.params)):
            if i in self.result_idx:
                continue
            param_values[i] = ins[ins_idx]
            ins_idx += 1

        first_tensor = next((v for v in param_values if isinstance(v, torch.Tensor)), None)
        # A caller-supplied stream runs the kernel on the device that owns it,
        # so the outputs live there too. A kernel whose only tensors are out_idx
        # outputs has no argument to infer the device from; allocate on the
        # current device, as the CUDA adapters do.
        stream_index = stream_device_index(stream) if stream is not None else None
        if stream_index is not None:
            device = torch.device("cuda", stream_index)
        elif first_tensor is not None:
            device = first_tensor.device
        elif torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            raise ValueError("Expected at least one torch.Tensor argument to infer CUDA device")

        args: list[Any] = []

        # Outputs written on a caller-supplied stream are allocated on that stream.
        alloc_stream = None
        if stream is not None and self.result_idx:
            alloc_stream = output_allocation_stream(stream, device)

        # tensor pointers
        with torch.cuda.stream(alloc_stream):
            for i in range(len(self.params)):
                if i in self.result_idx:
                    dtype = self.param_dtypes[i]
                    shape = []
                    # Now working with native Python list, no FFI calls needed
                    for s in self.param_shapes[i]:
                        if isinstance(s, tirx.Var):
                            shape.append(self._resolve_dynamic_symbolic_value(s, param_values))
                        else:  # Already converted to Python int during initialization
                            shape.append(s)
                    # Sub-byte dtypes are stored packed in torch (float4_e2m1fn_x2 holds two
                    # FP4 elements per byte), so the logical element shape has to be divided
                    # by the packing factor, exactly as the CUDA adapters do.  A final extent
                    # that does not fill whole bytes is rejected, like the CUDA host check,
                    # rather than rounded: neither floor nor ceil yields a valid packed view.
                    element_bits = self.params[i].dtype.bits * self.params[i].dtype.lanes
                    pack = 8 // element_bits if element_bits < 8 else 1
                    if pack > 1 and shape and isinstance(shape[-1], int):
                        if shape[-1] % pack != 0:
                            name = self.prim_func.params[i].name
                            raise ValueError(
                                f"packed output {name} has a final dimension that is not storage-aligned: "
                                f"{shape[-1]} elements of {self.params[i].dtype} is not a multiple of {pack}"
                            )
                        shape = [*shape[:-1], shape[-1] // pack]
                    tensor = torch.empty(*shape, dtype=dtype, device=device)
                    param_values[i] = tensor
                else:
                    tensor = param_values[i]
                args.append(tensor)

        # dynamic symbolics
        for sym in self.dynamic_symbolic_order:
            args.append(self._resolve_dynamic_symbolic_value(sym, param_values, require_live_shape=False))

        # if stream is not None, we need to pass the stream to the library
        if stream is None:
            if self.target.kind.name == "cuda" and torch.cuda.is_available():
                stream = torch.cuda.current_stream(first_tensor.device).cuda_stream
            else:
                stream = 0

        # Get device_id from the first tensor, or the current device when the
        # kernel takes no tensor input, for multi-GPU support
        if first_tensor is not None and not first_tensor.is_cuda:
            raise ValueError(f"CuTeDSL kernels require CUDA tensors, got tensor on device: {device}")
        device_id = device.index or 0

        self._forward_from_prebuild_lib(*args, stream=stream, device_id=device_id)

        if len(self.result_idx) == 1:
            return args[self.result_idx[0]]
        else:
            return [args[i] for i in self.result_idx]

    def _convert_torch_func(self) -> Callable[..., torch.Tensor | list[torch.Tensor]]:
        """Convert to a PyTorch-compatible function.

        Returns
        -------
        Callable[..., torch.Tensor | list[torch.Tensor]]
            A callable function that takes tensors and returns tensor(s)
        """
        return self._wrap_forward_from_prebuild_lib

    def _post_init(self):
        """Override base class _post_init to register cleanup via weakref.finalize."""
        super()._post_init()

        # Register cleanup for this instance using weakref.finalize
        # This will automatically call cleanup when the object is garbage collected
        if self.pymodule is not None and hasattr(self.pymodule, "cleanup_module"):
            weakref.finalize(self, self._cleanup_module, self.pymodule)

    @staticmethod
    def _cleanup_module(pymodule):
        """Cleanup a single adapter instance's CUDA module and contexts.

        This is called automatically when the adapter instance is garbage collected.
        It can also be called explicitly via the cleanup() instance method.
        """
        try:
            if hasattr(pymodule, "cleanup_module"):
                pymodule.cleanup_module()
        except Exception:
            # Suppress errors during cleanup (might be called during shutdown)
            pass

    def cleanup(self):
        """Explicitly cleanup this adapter's CUDA resources.

        This method can be called explicitly to immediately release CUDA resources
        without waiting for garbage collection. Useful in Jupyter notebooks or tests.

        Note: This is safe to call multiple times as the C++ implementation is idempotent.
        """
        self._cleanup_module(self.pymodule)

    @property
    def prim_func(self) -> tirx.PrimFunc:
        """Returns the primary TIR function from the IR module."""
        return retrieve_func_from_module(self.ir_module)
