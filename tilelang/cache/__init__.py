"""The cache utils with class and database persistence - Init file"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal
from tvm_tirx.target import Target as TVMTarget
from tvm_tirx.tirx import Function
from tilelang.jit import JITKernel
from tilelang import env
from tilelang.jit.adapter.cutedsl.kernel_cache import CuTeDSLKernelCache
from tilelang.jit.adapter.cython.kernel_cache import CythonKernelCache
from tilelang.jit.adapter.nvrtc.kernel_cache import NVRTCKernelCache
from tilelang.jit.adapter.torch.kernel_cache import TorchKernelCache
from tilelang.jit.adapter.kernel_cache import TVMFFIKernelCache
from tilelang.ascend.kernel_cache import AscendCythonKernelCache, AscendTVMFFIKernelCache, PTOTVMFFIKernelCache

if TYPE_CHECKING:
    from .kernel_cache import KernelCache

TargetLike = str | dict[str, object] | TVMTarget

# Create a map of singleton instance of KernelCaches
_dispatch_map: dict[str, KernelCache] = {
    "tvm_ffi": TVMFFIKernelCache(),
    "cython": CythonKernelCache(),
    "nvrtc": NVRTCKernelCache(),
    "cutedsl": CuTeDSLKernelCache(),
    "pto": CythonKernelCache(),
    "torch": TorchKernelCache(),
}

_ascend_dispatch_map: dict[str, KernelCache] = {
    "tvm_ffi": AscendTVMFFIKernelCache(),
    "cython": AscendCythonKernelCache(),
}

# The legacy "pto" launcher reuses the generic Cython cache layout.
_pto_dispatch_map: dict[str, KernelCache] = {
    "tvm_ffi": PTOTVMFFIKernelCache(),
    "pto": CythonKernelCache(),
}


def _resolve_cache_dispatch(
    target: TargetLike | None,
    target_host: TargetLike | None,
    execution_backend: Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"] | None,
    verbose: bool | None,
):
    if target is None:
        target = env.get_default_target()
    if execution_backend is None:
        execution_backend = env.get_default_execution_backend()
    if verbose is None:
        verbose = env.get_default_verbose()

    from tilelang.backend.module import create_backend_context

    requested_backend = execution_backend
    context = create_backend_context(target, target_host, requested_backend)
    resolved_backend = context.execution_backend.name
    if verbose:
        allowed_now = context.module.allowed_execution_backends(context.target, include_unavailable=False)
        if requested_backend in (None, "auto") or requested_backend != resolved_backend:
            logger = logging.getLogger(__name__)
            logger.setLevel(logging.INFO)
            logger.info(
                "Execution backend resolved -> '%s' (requested='%s', target='%s', allowed: %s)",
                resolved_backend,
                requested_backend,
                context.target.kind.name,
                ", ".join(sorted(allowed_now)),
            )
    # Dispatch on the resolved backend module rather than on the target kind.
    if context.module.name == "ascend":
        dispatch_map = _ascend_dispatch_map
    elif context.module.name == "pto":
        dispatch_map = _pto_dispatch_map
    else:
        dispatch_map = _dispatch_map
    if resolved_backend not in dispatch_map:
        raise ValueError(f'Cannot find support for execution backend "{resolved_backend}"')
    return dispatch_map[resolved_backend], context, verbose


def cached(
    func: Function = None,
    out_idx: list[int] = None,
    *args,
    target: TargetLike | None = None,
    target_host: TargetLike | None = None,
    execution_backend: Literal["auto", "tvm_ffi", "cython", "nvrtc", "torch", "cutedsl", "pto"] | None = None,
    verbose: bool | None = None,
    pass_configs: dict | None = None,
    compile_flags: list[str] | str | None = None,
) -> JITKernel:
    """
    Caches and reuses compiled kernels (using KernelCache class).
    """
    cache, backend_context, verbose = _resolve_cache_dispatch(target, target_host, execution_backend, verbose)
    return cache.cached(
        func,
        out_idx,
        *args,
        backend_context=backend_context,
        verbose=verbose,
        pass_configs=pass_configs,
        compile_flags=compile_flags,
    )
