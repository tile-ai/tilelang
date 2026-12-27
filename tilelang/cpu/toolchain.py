"""C compile flags for CPU kernels (``target="c"``).

On Unix, serial and OpenMP builds share the same optimization
defaults. Kernel and autotuning caches use the same compiler fingerprint.
Explicit Cython compile flags follow the defaults and take precedence.

The kernel shared library must link the *same* libomp copy the host process
already loaded, otherwise macOS dyld raises ``OMP: Error #15`` (multiple
OpenMP runtimes). Detection order (mirrors torch inductor's cpp_builder):

1. ``OMP_PREFIX`` environment variable (a prefix with ``include/`` and
   ``lib/``);
2. an already-imported (or importable) torch's bundled ``libomp.dylib``;
3. the conda prefix of the current interpreter;
4. Homebrew's ``libomp``.

On Linux ``-fopenmp`` is passed as is, without looking for a runtime: GCC
links its own libgomp, whereas clang asks the linker for a libomp that it
does not bring along, so without one a ``tl.cpu_parallel`` kernel fails to
link. Where no runtime can be found (macOS, Windows) the OpenMP flags are
dropped with a warning: unknown pragmas are ignored by the compiler, so the
kernel stays correct, just serial.
"""

from __future__ import annotations

import functools
import os
import shlex
import subprocess
import sys
import warnings
from collections.abc import Mapping

from tvm.target import Target

from tilelang import env
from tilelang.transform.pass_config import PassConfigKey

# Driver-only compiler probe (``--version``). A compiler that
# cannot answer it in time is treated as unknown instead of stalling every
# kernel compile.
_PROBE_TIMEOUT_SECONDS = 30.0
_OPT_LEVELS = ("0", "1", "2", "3")


def _cpu_parallel(pass_configs: Mapping[str, object] | None) -> bool:
    return bool(pass_configs and pass_configs.get(PassConfigKey.TL_CPU_PARALLEL, False))


def _opt_level() -> str:
    level = str(env.TILELANG_CPU_OPT_LEVEL).strip()
    if level not in _OPT_LEVELS:
        raise ValueError(f"TILELANG_CPU_OPT_LEVEL must be one of {', '.join(_OPT_LEVELS)}, got {level!r}")
    return level


def _compiler(execution_backend: str) -> str:
    if execution_backend == "tvm_ffi":
        # TVM's create_shared resolves its own compiler for JIT and disk export.
        from tvm.contrib.cc import get_cc

        return get_cc() or ""

    from tilelang.contrib.cc import get_cplus_compiler

    return get_cplus_compiler() or ""


def get_compile_flags(target: Target, pass_configs: Mapping[str, object] | None, *, execution_backend: str) -> list[str]:
    """C compiler flags for ``target``, as consumed by the selected execution backend.

    Only the ``c`` target compiles kernel bodies with the host C++ compiler; the
    LLVM target takes its codegen parameters from its Target instead.
    """
    if target.kind.name != "c":
        return []
    parallel = _cpu_parallel(pass_configs)
    if sys.platform == "win32":
        if not parallel:
            return []
        # Keep the historical Cython optimization level on Windows.
        return (["-O2"] if execution_backend == "cython" else []) + get_openmp_compile_flags()
    return _resolve_flags(execution_backend, parallel)[0]


def toolchain_stamp(execution_backend: str, pass_configs: Mapping[str, object] | None, target: Target) -> dict[str, str] | None:
    """Identity of the C++ toolchain behind ``target``, for kernel cache keys."""
    if target.kind.name != "c" or sys.platform == "win32":
        return None
    flags, version = _resolve_flags(execution_backend, _cpu_parallel(pass_configs))
    return {"cxx": version, "flags": shlex.join(flags)}


def _resolve_flags(execution_backend: str, parallel: bool) -> tuple[list[str], str]:
    """Resolve the compiler options and cache identity together."""
    compiler = _compiler(execution_backend)
    family, version = _compiler_info(compiler)
    # T.view can access the same storage through pointers of different types.
    flags = [f"-O{_opt_level()}", "-fno-strict-aliasing"]
    if family in ("gcc", "clang") and sys.platform.startswith("linux"):
        flags.append("-fno-semantic-interposition")
    if parallel:
        flags += get_openmp_compile_flags()
    return flags, version


@functools.cache
def _compiler_info(compiler: str) -> tuple[str, str]:
    """Identify GCC even when invoked via the c++ driver alias."""
    output = _probe(compiler, ["--version"]).strip()
    version = output.partition("\n")[0]
    lowered = version.lower()
    if "clang" in lowered:
        return "clang", version
    if "gcc" in lowered or "g++" in lowered or "Free Software Foundation" in output:
        return "gcc", version
    return "unknown", version


def _probe(compiler: str, args: list[str]) -> str:
    """An unavailable compiler or unsupported option yields no probe data."""
    if not compiler:
        return ""
    try:
        result = subprocess.run([compiler, *args], capture_output=True, text=True, errors="replace", timeout=_PROBE_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 else ""


class _LibompLocation:
    """A detected libomp location: `prefix` is an install prefix with lib/
    and include/ subdirectories; `torch_lib` is torch's own lib directory
    holding the dylib the host process already loaded (no omp headers)."""

    def __init__(self, kind: str, path: str):
        self.kind = kind
        self.path = path

    @property
    def lib_dir(self) -> str:
        return self.path if self.kind == "torch_lib" else os.path.join(self.path, "lib")

    @property
    def include_dir(self) -> str | None:
        if self.kind == "torch_lib":
            # Torch bundles the dylib but not the headers; pragma-only code
            # does not need <omp.h>, so no -I is added.
            return None
        include = os.path.join(self.path, "include")
        return include if os.path.isdir(include) else None


def _warn_invalid_prefix(prefix: str) -> None:
    warnings.warn(
        f"tl.cpu_parallel: OMP_PREFIX={prefix} has no lib/libomp.dylib; falling back to the next candidate.",
        stacklevel=3,
    )


def _find_libomp() -> _LibompLocation | None:
    """Locate a libomp installation to link against (macOS)."""
    env_prefix = os.environ.get("OMP_PREFIX")
    if env_prefix:
        if os.path.exists(os.path.join(env_prefix, "lib", "libomp.dylib")):
            return _LibompLocation("prefix", env_prefix)
        _warn_invalid_prefix(env_prefix)

    torch_module = sys.modules.get("torch")
    if torch_module is None:
        try:
            import torch as torch_module  # noqa: PLC0415
        except ImportError:
            torch_module = None
    if torch_module is not None:
        torch_lib = os.path.join(os.path.dirname(torch_module.__file__), "lib")
        if os.path.exists(os.path.join(torch_lib, "libomp.dylib")):
            # Link the very copy the host process already loaded, keeping the
            # OpenMP runtime unique.
            return _LibompLocation("torch_lib", torch_lib)

    candidates = [sys.prefix, "/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"]
    for cand in candidates:
        if cand and os.path.exists(os.path.join(cand, "lib", "libomp.dylib")):
            return _LibompLocation("prefix", cand)
    return None


def get_openmp_compile_flags() -> list[str]:
    """OpenMP flags for CPU kernels; empty when no runtime can be linked."""
    if sys.platform == "darwin":
        loc = _find_libomp()
        if loc is None:
            warnings.warn(
                "tl.cpu_parallel: no libomp runtime found (tried OMP_PREFIX, "
                "torch, conda prefix, Homebrew); compiling serially. Install "
                "libomp (e.g. `brew install libomp`) to enable OpenMP.",
                stacklevel=3,
            )
            return []
        flags = ["-Xclang", "-fopenmp", f"-L{loc.lib_dir}", "-lomp", f"-Wl,-rpath,{loc.lib_dir}"]
        if loc.include_dir is not None:
            flags.append(f"-I{loc.include_dir}")
        return flags

    if sys.platform == "win32":
        warnings.warn(
            "tl.cpu_parallel: OpenMP flag injection is not supported on Windows yet; compiling serially.",
            stacklevel=3,
        )
        return []

    # Linux / other Unix: not probed. GCC links its bundled libgomp; clang
    # needs a separately installed libomp and fails to link without it.
    return ["-fopenmp"]
