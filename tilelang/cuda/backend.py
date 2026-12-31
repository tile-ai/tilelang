from __future__ import annotations

import re
from collections.abc import Mapping
from functools import cache
from pathlib import Path

from tvm import tirx

from tilelang.backend.device_codegen import DeviceCodegen
from tilelang.backend.host_codegen import STANDARD_HOST_CODEGENS
from tilelang.backend.module import BackendModule, register_backend
from tilelang.contrib import nvcc
from tilelang.env import env
from tilelang.transform import PassConfigKey

from . import codegen, execution_backend, pipeline

_CUDA_GLOBAL_KERNEL_PATTERN = re.compile(r'(?:extern\s+"C"\s+)?__global__\s+void\s+(?:__launch_bounds__\([^\)]*\)\s+)?(\w+)')


def _collect_external_cuda_kernel_names(source: str) -> list[str]:
    kernel_names: list[str] = []
    seen_names: set[str] = set()
    for match in _CUDA_GLOBAL_KERNEL_PATTERN.finditer(source):
        kernel_name = match.group(1)
        if kernel_name not in seen_names:
            kernel_names.append(kernel_name)
            seen_names.add(kernel_name)
    return kernel_names


def tilelang_callback_cuda_validate(device_mod):
    for _, base_func in device_mod.functions.items():
        if not isinstance(base_func, tirx.PrimFunc) or not base_func.attrs:
            continue

        code_block_source = base_func.attrs.get("code_block_source")
        if code_block_source is None:
            continue

        global_symbol = base_func.attrs.get("global_symbol")
        if global_symbol is None:
            raise ValueError("CodeGenTileLangCUDA expects source-kernel PrimFunc to have the global_symbol attribute")

        expected_name = str(global_symbol)
        code_block_entry_name = base_func.attrs.get("code_block_entry_name")
        if code_block_entry_name is not None and str(code_block_entry_name) != expected_name:
            raise ValueError("T.CUDASourceCodeKernel expects the lowered device global_symbol to match entry_name")

        kernel_names = _collect_external_cuda_kernel_names(str(code_block_source))
        if not kernel_names:
            raise ValueError("T.CUDASourceCodeKernel expects external CUDA source to declare at least one __global__ kernel")
        if expected_name not in kernel_names:
            raise ValueError(
                "T.CUDASourceCodeKernel expected device global_symbol "
                f"`{expected_name}` to match a __global__ kernel in the provided CUDA source. "
                f"Available entries: {', '.join(kernel_names)}"
            )


def _cuda_compiler_module(execution_backend: str = "tvm_ffi", pass_config: Mapping[str, object] | None = None):
    if execution_backend == "tvm_ffi":
        compiler = str((pass_config or {}).get(PassConfigKey.TL_CUDA_COMPILER, "nvcc"))
    else:
        compiler = "nvcc" if execution_backend == "cython" else execution_backend

    if compiler == "nvcc":
        return nvcc
    if compiler == "nvrtc":
        from tilelang.contrib import nvrtc

        return nvrtc
    raise ValueError(f"Unsupported CUDA compiler {compiler!r}; expected 'nvcc' or 'nvrtc'")


@cache
def _template_stamp(root: str) -> str:
    # Source checkouts can update templates without rebuilding libtilelang.
    # Cache metadata once per process, like the native library stamp.
    directory = Path(root) / "tl_templates" / "cuda"
    if not directory.is_dir():
        return ""
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            info = path.stat()
            entries.append(f"{path.relative_to(directory)}:{info.st_mtime_ns}:{info.st_size}")
    return "|".join(entries)


def _toolchain_stamp(compiler_module):
    stamp = dict(compiler_module.toolchain_stamp())
    if nvcc.TILELANG_TEMPLATE_PATH:
        stamp["cuda_headers"] = _template_stamp(nvcc.TILELANG_TEMPLATE_PATH)
    return stamp


def tilelang_callback_cuda_compile(code, target, pass_config=None):
    from tilelang.cache.cuda_binary_cache import CUDABinaryCache

    cfg = pass_config or {}
    compiler_module = _cuda_compiler_module(pass_config=cfg)

    target_arch, target_code = nvcc.get_target_arch_and_code(target)
    target_code_list = nvcc.get_target_code_list(target_code)
    if compiler_module is nvcc:
        gencode_code = nvcc.format_target_code_for_gencode(target_code)
        if gencode_code is None:
            arch = [f"-arch=sm_{target_arch}"]
        else:
            arch = ["-gencode", f"arch=compute_{target_arch},code={gencode_code}"]
    else:
        if target_code_list and target_code_list != [f"sm_{target_arch}"]:
            raise ValueError("NVRTC requires a single code target matching the CUDA target arch")
        arch = target_arch
    compile_format = "fatbin" if len(target_code_list) > 1 else "cubin"

    options = compiler_module.default_compile_options(cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS))
    enable_fast_math = bool(cfg.get(PassConfigKey.TL_ENABLE_FAST_MATH, False))
    ptxas_usage_level = cfg.get(PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL, None)
    if ptxas_usage_level is not None:
        ptxas_usage_level = int(ptxas_usage_level)

    verbose = env.get_default_verbose()
    if enable_fast_math:
        options.append("--use_fast_math")
    if ptxas_usage_level is not None:
        options.append(f"--ptxas-options=--register-usage-level={ptxas_usage_level}")
    if verbose:
        options.append("--ptxas-options=--verbose")
        options.append("-w")

    cache_key = CUDABinaryCache.make_key(
        code=code,
        target_kind=target.kind.name,
        target_arch=target_arch,
        target_code=target_code_list,
        compile_format=compile_format,
        options=options,
        toolchain=_toolchain_stamp(compiler_module),
    )
    cached_binary = CUDABinaryCache.load(cache_key, compile_format)
    if cached_binary is not None:
        return bytearray(cached_binary)

    binary = compiler_module.compile_cuda(code, compile_format, arch, options=options, verbose=verbose)
    CUDABinaryCache.save(cache_key, compile_format, binary)
    return binary


BACKEND = register_backend(
    BackendModule(
        name="cuda",
        target_kinds=("cuda",),
        supports_target=codegen.is_plain_cuda_target,
        pipelines={"cuda": pipeline.CUDA_PIPELINE},
        device_codegens={
            "cuda": DeviceCodegen(
                "cuda",
                build=codegen.build_cuda,
                build_without_compile=codegen.build_cuda_without_compile,
            )
        },
        execution_backends=execution_backend.CUDA_EXECUTION_BACKENDS,
        toolchain_stamp=lambda backend, cfg: _toolchain_stamp(_cuda_compiler_module(backend, cfg)),
        host_codegens=STANDARD_HOST_CODEGENS,
        callbacks={
            "tilelang_callback_cuda_validate": tilelang_callback_cuda_validate,
            "tilelang_callback_cuda_compile": tilelang_callback_cuda_compile,
        },
    )
)
