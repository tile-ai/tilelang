import sys
import inspect
import contextlib
import importlib.util
import pytest
import random
import torch
import numpy as np
from tilelang.contrib import nvcc
from tilelang.backend.target import determine_target
from tilelang.cuda.target import target_is_cuda
from tilelang.env import CacheState
from tilelang.rocm.target import target_is_cdna, target_is_gfx950
from tvm_tirx.testing import env as _tvm_testing_env

from tilelang.utils.tensor import torch_assert_close as torch_assert_close
from .perf_regression import process_func, regression


def _compose(args, decs):
    """Apply a list of pytest decorators/marks to a function or return a composite decorator."""

    def _apply(func):
        for dec in reversed(decs):
            func = dec(func)
        return func

    if args:
        return _apply(args[0])
    return _apply


class Feature:
    """Pytest marker and availability check helper backed by ``tvm_tirx.testing.env``."""

    _all_features: dict[str, "Feature"] = {}

    def __init__(
        self,
        name: str,
        long_name: str,
        cmake_flag: str | None = None,
        target_kind_enabled: str | None = None,
        compile_time_check=None,
        target_kind_hardware: str | None = None,
        run_time_check=None,
        parent_features=None,
    ):
        self.name = name
        self.long_name = long_name
        self.cmake_flag = cmake_flag
        self.target_kind_enabled = target_kind_enabled
        self.compile_time_check = compile_time_check
        self.target_kind_hardware = target_kind_hardware
        self.run_time_check = run_time_check
        if parent_features is None:
            self.parent_features: list[str] = []
        elif isinstance(parent_features, str):
            self.parent_features = [parent_features]
        else:
            self.parent_features = list(parent_features)
        self._all_features[self.name] = self

    def _check_compile_time(self) -> tuple[bool, str | None]:
        if self.target_kind_enabled is not None and not _tvm_testing_env._runtime_enabled(self.target_kind_enabled):
            return False, f"{self.long_name} support is not enabled in this build"
        if self.compile_time_check is not None:
            res = self.compile_time_check()
            if isinstance(res, str):
                return False, res
            if not res:
                return False, f"{self.long_name} compile-time support is not available"
        return True, None

    def _check_run_time(self) -> tuple[bool, str | None]:
        if self.target_kind_hardware is not None and not _tvm_testing_env._device_exists(self.target_kind_hardware):
            return False, f"{self.long_name} hardware is not available"
        if self.run_time_check is not None:
            res = self.run_time_check()
            if isinstance(res, str):
                return False, res
            if not res:
                return False, f"{self.long_name} runtime support is not available"
        return True, None

    def marks(self, support_required: str = "compile-and-run") -> list:
        marks = []
        for parent_name in self.parent_features:
            parent = self._all_features.get(parent_name)
            if parent is not None:
                marks.extend(parent.marks(support_required=support_required))
        marks.append(getattr(pytest.mark, self.name))
        ok, reason = self._check_compile_time()
        if not ok:
            marks.append(pytest.mark.skipif(True, reason=reason or f"Requires {self.long_name}"))
        elif support_required == "compile-and-run":
            ok_rt, reason_rt = self._check_run_time()
            if not ok_rt:
                marks.append(pytest.mark.skipif(True, reason=reason_rt or f"Requires {self.long_name}"))
        return marks

    def __call__(self, *args, support_required: str = "compile-and-run"):
        return _compose(args, self.marks(support_required=support_required))

    def enabled(self) -> bool:
        for parent_name in self.parent_features:
            parent = self._all_features.get(parent_name)
            if parent is not None and not parent.enabled():
                return False
        ok_ct, _ = self._check_compile_time()
        ok_rt, _ = self._check_run_time()
        return ok_ct and ok_rt


def requires_package(*packages: str):
    """Skip test if any required Python package is unavailable."""
    missing = [pkg for pkg in packages if importlib.util.find_spec(pkg) is None]
    return pytest.mark.skipif(bool(missing), reason=f"Requires package(s): {', '.join(missing)}")


def rocm_backend_compiled() -> bool:
    """Whether this build includes the ROCm/HIP backend (USE_ROCM)."""
    import tvm_ffi

    return tvm_ffi.get_global_func("target.build.tilelang_hip_without_compile", allow_missing=True) is not None


requires_cuda = Feature(
    "cuda",
    "CUDA",
    compile_time_check=lambda: _tvm_testing_env._runtime_enabled("cuda"),
    run_time_check=_tvm_testing_env.has_cuda,
)
requires_rocm = Feature(
    "rocm",
    "ROCm",
    compile_time_check=rocm_backend_compiled,
    run_time_check=_tvm_testing_env.has_rocm,
)
requires_metal = Feature(
    "metal",
    "Metal",
    compile_time_check=lambda: _tvm_testing_env._runtime_enabled("metal"),
    run_time_check=_tvm_testing_env.has_metal,
)
requires_llvm = Feature(
    "llvm",
    "LLVM",
    compile_time_check=_tvm_testing_env.has_llvm,
)

__all__ = [
    "requires_package",
    "requires_cuda",
    "requires_metal",
    "requires_rocm",
    "requires_llvm",
    "requires_cdna",
    "requires_cuda_or_cdna",
    "requires_gfx950",
    "main",
    "rocm_backend_compiled",
    "ascend_backend_compiled",
    "requires_ascend",
    "requires_cutedsl",
    "requires_cuda_compute_version",
    "without_kernel_cache",
    "default_target_is_cutedsl",
    "process_func",
    "regression",
] + [f"requires_cuda_compute_version_{op}" for op in ("ge", "gt", "le", "lt", "eq")]


@contextlib.contextmanager
def without_kernel_cache():
    """Disable the `CacheState` kernel cache for the enclosed block.

    Use it when a test calls `tilelang.compile()` (or `JITImpl.compile()`) and
    asserts on work that only the compile path performs: the lowered artifact
    (`Kernel.artifact`) or compile-time diagnostics. A kernel served from the
    cache carries neither, so such a test passes only on a cold cache unless it
    opts out.

    The `@tilelang.jit` wrapper keeps its own kernel cache and consults it
    before `JITImpl.compile()` runs, so repeated jit calls are not covered
    here. A cache state the caller had already disabled is restored on exit.
    """
    enabled = CacheState.is_enabled()
    CacheState.disable()
    try:
        yield
    finally:
        if enabled:
            CacheState.enable()
        else:
            CacheState.disable()


def _check_is_gfx950() -> bool:
    try:
        target = determine_target("auto", return_object=True)
        return target_is_gfx950(target)
    except (ValueError, RuntimeError):
        return False


def _check_is_cdna() -> bool:
    try:
        target = determine_target("auto", return_object=True)
        return target_is_cdna(target)
    except (ValueError, RuntimeError):
        return False


def _check_is_cuda_or_cdna() -> bool:
    try:
        target = determine_target("auto", return_object=True)
        return target_is_cuda(target) or target_is_cdna(target)
    except (ValueError, RuntimeError):
        return False


def default_target_is_cutedsl() -> bool:
    """Whether TILELANG_DEFAULT_TARGET selects the CuTeDSL backend for unqualified compiles."""
    from tilelang.env import env

    target = env.get_default_target()
    kind = target.get("kind") if isinstance(target, dict) else target
    return str(kind).strip().lower() == "cutedsl"


def ascend_backend_compiled() -> bool:
    """Whether this build includes the Ascend backend (USE_ASCEND).

    The Ascend sources are gated behind USE_ASCEND, so a CUDA-only build has no
    Ascend tile ops and no Ascend pass-config options. The pass-config key is the
    cheapest reliable probe: it is registered from src/ascend.
    """
    try:
        import tvm_tirx as tvm

        from tilelang.transform import PassConfigKey

        with tvm.transform.PassContext(config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
            pass
        return True
    except Exception:
        return False


def _ascend_device_available() -> bool:
    """Whether an Ascend NPU is usable on this machine."""
    try:
        from tilelang.ascend.target import check_ascend_availability

        return check_ascend_availability()
    except Exception:
        return False


# Registered on the same open registry as requires_cuda/requires_rocm: the
# Feature constructor publishes itself into Feature._all_features, which is what
# gives the `ascend` pytest marker, the compile/run split, and `-m ascend`.
#
# target_kind_enabled is deliberately unset. For CUDA/Metal/ROCm it gates on
# TVM_TEST_TARGETS, whose default list has no ascend entry, so setting it would
# skip every Ascend test unless that variable named ascend. target_kind_hardware
# is unset too: it would call tvm.device("ascend").exist, and ascend is a
# TileLang target kind, not a registered TVM runtime ("Unknown optional runtime
# ascend"). Device availability is checked through torch_npu instead.
requires_ascend = Feature(
    "ascend",
    "Ascend",
    compile_time_check=ascend_backend_compiled,
    run_time_check=_ascend_device_available,
)


def _cutedsl_compile_available() -> bool | str:
    """Whether this build and Python environment can lower/compile CuTeDSL targets."""
    import tvm_ffi

    if tvm_ffi.get_global_func("target.build.tilelang_cutedsl_without_compile", allow_missing=True) is None:
        return "TileLang CuTeDSL backend is not enabled in this build"
    try:
        from tilelang.jit.adapter.cutedsl.checks import check_cutedsl_available

        check_cutedsl_available()
        return True
    except (ImportError, ModuleNotFoundError, RuntimeError, AssertionError) as err:
        return f"CuTeDSL is not available: {err}"


requires_cutedsl = Feature(
    "cutedsl",
    "CuTeDSL",
    compile_time_check=_cutedsl_compile_available,
    parent_features="cuda",
)


def requires_cdna(func):
    """Skip the test unless the ROCm device is a CDNA GPU."""
    is_cdna = _check_is_cdna()
    marks = [
        pytest.mark.skipif(
            not is_cdna,
            reason="Requires CDNA ROCm target",
        ),
        *requires_rocm.marks(),
    ]
    return _compose([func], marks)


def requires_cuda_or_cdna(func):
    """Skip the test unless the device is CUDA or CDNA ROCm."""
    is_cuda_or_cdna = _check_is_cuda_or_cdna()
    marks = [
        pytest.mark.skipif(
            not is_cuda_or_cdna,
            reason="Requires CUDA or CDNA ROCm target",
        ),
    ]
    return _compose([func], marks)


def requires_gfx950(func):
    """Skip the test unless the ROCm device is gfx950 (CDNA4 / MI350)."""
    is_gfx950 = _check_is_gfx950()
    marks = [
        pytest.mark.skipif(
            not is_gfx950,
            reason="Requires gfx950 (CDNA4/MI350)",
        ),
        *requires_rocm.marks(),
    ]
    return _compose([func], marks)


# pytest.main() wrapper to allow running single test file
def main():
    test_file = inspect.getsourcefile(sys._getframe(1))
    sys.exit(pytest.main([test_file] + sys.argv[1:]))


def set_random_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def requires_cuda_compute_version(major_version, minor_version=0, mode="ge"):
    """Mark a test as requiring at least a compute architecture

    Unit test marked with this decorator will run only if the CUDA
    compute architecture of the GPU is at least `(major_version,
    minor_version)`.

    This also marks the test as requiring a cuda support.

    Parameters
    ----------
    major_version: int

        The major version of the (major,minor) version tuple.

    minor_version: int

        The minor version of the (major,minor) version tuple.

    mode: str

        The mode of the comparison.
        - "ge": greater than or equal to
        - "gt": greater than
        - "le": less than or equal to
        - "lt": less than
    """
    min_version = (major_version, minor_version)
    try:
        arch = nvcc.get_target_compute_version()
        compute_version = nvcc.parse_compute_version(arch)
    except ValueError:
        # No GPU present.  This test will be skipped from the
        # requires_cuda() marks as well.
        compute_version = (0, 0)

    min_version_str = ".".join(str(v) for v in min_version)
    compute_version_str = ".".join(str(v) for v in compute_version)

    def compare(compute_version, min_version, mode) -> bool:
        if mode == "ge":
            return compute_version >= min_version
        elif mode == "gt":
            return compute_version > min_version
        elif mode == "le":
            return compute_version <= min_version
        elif mode == "lt":
            return compute_version < min_version
        elif mode == "eq":
            return compute_version == min_version
        else:
            raise ValueError(f"Invalid mode: {mode}")

    requires = [
        pytest.mark.skipif(
            not compare(compute_version, min_version, mode),
            reason=f"Requires CUDA compute {mode} {min_version_str}, but have {compute_version_str}",
        ),
        *requires_cuda.marks(),
    ]

    def inner(func):
        return _compose([func], requires)

    return inner


def requires_cuda_compute_version_ge(major_version, minor_version=0):
    return requires_cuda_compute_version(major_version, minor_version, mode="ge")


def requires_cuda_compute_version_gt(major_version, minor_version=0):
    return requires_cuda_compute_version(major_version, minor_version, mode="gt")


def requires_cuda_compute_version_eq(major_version, minor_version=0):
    return requires_cuda_compute_version(major_version, minor_version, mode="eq")


def requires_cuda_compute_version_lt(major_version, minor_version=0):
    return requires_cuda_compute_version(major_version, minor_version, mode="lt")


def requires_cuda_compute_version_le(major_version, minor_version=0):
    return requires_cuda_compute_version(major_version, minor_version, mode="le")
