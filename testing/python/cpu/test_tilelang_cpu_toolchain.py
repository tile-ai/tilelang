"""CPU compile-flag policy consumed by the shared execution adapters."""

import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tilelang.cpu import toolchain
from tilelang import env, tvm

GCC = "g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
FAKE_COMPILER = "cc-under-test"
LINUX_GCC_FLAGS = ["-O3", "-fno-strict-aliasing", "-fno-semantic-interposition"]


class _FakeCompiler:
    def __init__(self, version=GCC):
        self.version = version

    def __call__(self, compiler, args):
        assert args == ["--version"]
        return f"{self.version}\nCopyright (C) 2026\n"


def _clear_probe_caches():
    """Compiler probes are cached per process; drop them to model a fresh process."""
    toolchain._compiler_info.cache_clear()


@pytest.fixture(autouse=True)
def _isolated_probes(monkeypatch):
    monkeypatch.delenv("TILELANG_CPU_OPT_LEVEL", raising=False)
    _clear_probe_caches()
    yield
    _clear_probe_caches()


def _use_compiler(monkeypatch, fake, *, host="linux"):
    monkeypatch.setattr(toolchain, "_compiler", lambda backend: FAKE_COMPILER)
    monkeypatch.setattr(toolchain, "_probe", fake)
    monkeypatch.setattr(toolchain.sys, "platform", host)


def _c_flags(pass_configs=None, *, execution_backend="cython"):
    return toolchain.get_compile_flags(tvm.target.Target("c"), pass_configs, execution_backend=execution_backend)


@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
@pytest.mark.parametrize(
    "pass_configs,expected",
    [
        (None, LINUX_GCC_FLAGS),
        ({}, LINUX_GCC_FLAGS),
        ({"tl.disable_vectorize_256": True}, LINUX_GCC_FLAGS),
        ({"tl.cpu_parallel": False}, LINUX_GCC_FLAGS),
        ({"tl.cpu_parallel": True}, [*LINUX_GCC_FLAGS, "-fopenmp"]),
    ],
)
def test_cpu_compile_flag_policy(monkeypatch, backend, pass_configs, expected):
    _use_compiler(monkeypatch, _FakeCompiler())
    assert toolchain.get_compile_flags(tvm.target.Target("c"), pass_configs, execution_backend=backend) == expected


@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
@pytest.mark.parametrize("target", ["llvm", {"kind": "cuda", "arch": "sm_80"}])
@pytest.mark.parametrize("parallel", [False, True])
def test_only_c_target_gets_cpu_compile_flags(monkeypatch, backend, target, parallel):
    _use_compiler(monkeypatch, _FakeCompiler())
    flags = toolchain.get_compile_flags(tvm.target.Target(target), {"tl.cpu_parallel": parallel}, execution_backend=backend)
    assert flags == []


def test_cpu_openmp_runtime_flags():
    """Uses the real compiler and libomp lookup of the host."""
    flags = _c_flags({"tl.cpu_parallel": True})
    if sys.platform == "win32":
        assert flags == ["-O2"]
        return
    assert flags[0] == "-O3"
    if sys.platform != "darwin" or toolchain._find_libomp() is not None:
        assert "-fopenmp" in flags


def test_cpu_missing_compiler_still_yields_buildable_flags(monkeypatch):
    monkeypatch.setattr(toolchain, "_compiler", lambda backend: "")
    monkeypatch.setattr(toolchain.sys, "platform", "linux")
    assert _c_flags() == ["-O3", "-fno-strict-aliasing"]
    assert toolchain.toolchain_stamp("cython", None, tvm.target.Target("c")) == {
        "cxx": "",
        "flags": "-O3 -fno-strict-aliasing",
    }


@pytest.mark.parametrize("level", ["0", "1", "2", "3"])
def test_cpu_opt_level_setting(monkeypatch, level):
    _use_compiler(monkeypatch, _FakeCompiler())
    monkeypatch.setenv("TILELANG_CPU_OPT_LEVEL", level)
    assert _c_flags()[0] == f"-O{level}"


def test_cpu_opt_level_rejects_unknown_levels(monkeypatch):
    _use_compiler(monkeypatch, _FakeCompiler())
    monkeypatch.setenv("TILELANG_CPU_OPT_LEVEL", "fast")
    with pytest.raises(ValueError, match="TILELANG_CPU_OPT_LEVEL"):
        _c_flags()


def test_cpu_toolchain_uses_execution_backend_compiler(monkeypatch):
    from tilelang.contrib import cc as tilelang_cc
    from tvm.contrib import cc as tvm_cc

    monkeypatch.setattr(toolchain.sys, "platform", "linux")
    monkeypatch.setattr(tilelang_cc, "get_cplus_compiler", lambda: "cxx")
    monkeypatch.setattr(tvm_cc, "get_cc", lambda: "gcc")
    versions = {"cxx": "other compiler", "gcc": GCC}
    monkeypatch.setattr(toolchain, "_probe", lambda compiler, args: versions[compiler])
    target = tvm.target.Target("c")
    assert toolchain.toolchain_stamp("cython", {}, target)["cxx"] == versions["cxx"]
    assert toolchain.toolchain_stamp("tvm_ffi", {}, target)["cxx"] == GCC
    assert "-fno-semantic-interposition" not in _c_flags(execution_backend="cython")
    assert "-fno-semantic-interposition" in _c_flags(execution_backend="tvm_ffi")


def test_cpu_toolchain_stamp_covers_only_c_targets(monkeypatch):
    _use_compiler(monkeypatch, _FakeCompiler())
    stamp = toolchain.toolchain_stamp("cython", None, tvm.target.Target("c"))
    assert stamp["cxx"] == GCC
    assert stamp["flags"] == " ".join(LINUX_GCC_FLAGS)
    assert toolchain.toolchain_stamp("cython", None, tvm.target.Target("llvm")) is None


@pytest.mark.parametrize("backend", ["cython", "tvm_ffi"])
def test_full_kernel_cache_tracks_cpu_toolchain(monkeypatch, tmp_path, backend):
    """Compiler and optimization level changes must invalidate cached libraries."""
    from tilelang.cache import _resolve_cache_dispatch
    from tvm import tirx

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(cache_dir))
    cache, context, _ = _resolve_cache_dispatch("c", None, backend, False)
    func = tirx.PrimFunc([], tirx.Evaluate(0))

    def lookup_key():
        key, _ = cache.lookup(func=func, out_idx=None, backend_context=context, pass_configs={}, compile_flags=None)
        return key

    fake = _FakeCompiler()
    _use_compiler(monkeypatch, fake)
    first = lookup_key()
    assert lookup_key() == first

    # Compiled with another compiler.
    fake.version = "g++ (GCC) 14.2.0"
    _clear_probe_caches()
    other_compiler = lookup_key()
    assert other_compiler != first

    monkeypatch.setenv("TILELANG_CPU_OPT_LEVEL", "0")
    assert lookup_key() != other_compiler


def test_full_kernel_cache_ignores_cpu_toolchain_for_llvm(monkeypatch, tmp_path):
    from tilelang.cache import _resolve_cache_dispatch
    from tvm import tirx

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(cache_dir))
    cache, context, _ = _resolve_cache_dispatch("llvm", None, "tvm_ffi", False)
    func = tirx.PrimFunc([], tirx.Evaluate(0))

    def lookup_key():
        key, _ = cache.lookup(func=func, out_idx=None, backend_context=context, pass_configs={}, compile_flags=None)
        return key

    fake = _FakeCompiler()
    _use_compiler(monkeypatch, fake)
    first = lookup_key()
    fake.version = "g++ (GCC) 14.2.0"
    monkeypatch.setenv("TILELANG_CPU_OPT_LEVEL", "0")
    assert lookup_key() == first


@pytest.mark.parametrize("backend,expected", [("cython", ["-O2"]), ("tvm_ffi", [])])
def test_cpu_windows_serial_fallback(monkeypatch, backend, expected):
    _use_compiler(monkeypatch, _FakeCompiler(), host="win32")
    monkeypatch.setenv("TILELANG_CPU_OPT_LEVEL", "0")
    with pytest.warns(UserWarning, match="compiling serially"):
        assert _c_flags({"tl.cpu_parallel": True}, execution_backend=backend) == expected
    assert _c_flags(execution_backend=backend) == []


@pytest.mark.parametrize("host_kind,parallel", [("c", True), ("llvm", False)])
def test_tvm_ffi_uses_cpu_toolchain_flags(monkeypatch, tmp_path, host_kind, parallel):
    from tilelang.autotuner.param import AutotuneResult
    from tilelang.cache.kernel_cache import KernelCache
    from tilelang.jit.adapter import tvm_ffi
    from tilelang.jit.adapter.kernel_cache import TVMFFIKernelCache

    seen = {}
    exports = []

    class Executable:
        def __init__(self, mod):
            assert mod is adapter.rt_mod

        def jit(self, **kwargs):
            seen.update(kwargs)

        def export_library(self, path, **kwargs):
            exports.append(kwargs)
            Path(path).write_bytes(b"fake-so")

    _use_compiler(monkeypatch, _FakeCompiler())
    adapter = tvm_ffi.TVMFFIKernelAdapter.__new__(tvm_ffi.TVMFFIKernelAdapter)
    adapter.rt_mod = object()
    adapter.target = tvm.target.Target("c")
    adapter.pass_configs = {"tl.cpu_parallel": parallel}
    monkeypatch.setattr(tvm_ffi.runtime, "Executable", Executable)
    source_args = {"options": ["-existing"]}
    monkeypatch.setattr(tvm_ffi, "COMPILE_ARGS", source_args)
    monkeypatch.setattr(KernelCache, "_get_source_compile_args", staticmethod(lambda: source_args))
    monkeypatch.setattr(KernelCache, "_get_export_link_args", staticmethod(lambda: {}))
    adapter.executable = adapter._make_executable()
    flags = LINUX_GCC_FLAGS + (["-fopenmp"] if parallel else [])
    assert seen["options"] == ["-existing", *flags]

    kernel = SimpleNamespace(
        execution_backend="tvm_ffi",
        adapter=adapter,
        target=adapter.target,
        pass_configs=adapter.pass_configs,
        artifact=SimpleNamespace(target_host=tvm.target.Target(host_kind)),
        kernel_source="",
        params=[],
    )
    monkeypatch.setattr(adapter, "get_host_source", lambda: "")
    TVMFFIKernelCache()._save_so_cubin_to_disk(kernel, str(tmp_path))
    AutotuneResult()._save_kernel_to_disk(tmp_path / "autotune", kernel)
    expected = {"options": ["-existing", *flags] if host_kind == "c" else flags}
    assert exports == [expected, expected]
    assert source_args == {"options": ["-existing"]}


@pytest.mark.skipif(sys.platform == "win32", reason="Windows uses the serial fallback tested separately")
def test_cpu_kernel_is_compiled_with_toolchain_flags(monkeypatch):
    """The flags reach the real compile command of a cython kernel, which stays correct."""
    import tilelang
    import tilelang.cpu.language as T

    compile_commands = []
    run = subprocess.run

    def recording_run(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and "-shared" in command:
            compile_commands.append(list(command))
        return run(command, *args, **kwargs)

    monkeypatch.setattr(toolchain.subprocess, "run", recording_run)
    monkeypatch.setattr(env, "is_cache_enabled", lambda: False)
    N = 128

    @T.prim_func
    def add(
        A: T.Tensor((N,), "float32"),
        B: T.Tensor((N,), "float32"),
        C: T.Tensor((N,), "float32"),
    ):
        T.annotate_compile_flags(["-O0"])
        for i in T.Parallel(N):
            C[i] = A[i] + B[i]

    kernel = tilelang.compile(add, target="c", out_idx=-1, execution_backend="cython", compile_flags=["-O3"])

    a, b = torch.randn(N), torch.randn(N)
    torch.testing.assert_close(kernel(a, b), a + b)

    [command] = compile_commands
    flags = _c_flags()
    assert flags[0] == "-O3"
    start = command.index(flags[0])
    assert command[start : start + len(flags)] == flags
    assert [arg for arg in command if arg.startswith("-O")] == ["-O3", "-O0", "-O3"]


def test_cpu_view_write_visible_after_optimization():
    import tilelang
    import tilelang.cpu.language as T

    @T.prim_func
    def update(idx: T.Tensor((1,), T.int32), buf: T.Tensor((4,), T.float32), out: T.Tensor((1,), T.float32)):
        with T.Kernel(1):
            buf[0] = 1.0
            # 2.0 in IEEE float32. The runtime index may alias the previous store.
            T.view(buf, dtype=T.int32)[idx[0] % 4] = 0x40000000
            out[0] = buf[0]

    kernel = tilelang.compile(update, target="c", execution_backend="cython", out_idx=-1)
    for index, expected in ((0, 2.0), (1, 1.0)):
        buf = torch.zeros(4, dtype=torch.float32)
        out = kernel(torch.tensor([index], dtype=torch.int32), buf)
        assert out.item() == buf[0].item() == expected


def test_autotuner_cache_tracks_cpu_toolchain(monkeypatch):
    from tilelang.autotuner import AutoTuner

    def kernel(n=4):
        return n

    fake = _FakeCompiler()
    tuner = AutoTuner(kernel, configs=[{"n": 4}]).set_compile_args(target="c", execution_backend="cython")
    _use_compiler(monkeypatch, fake)

    def key():
        return tuner.generate_cache_key(inspect.signature(kernel).parameters, {})

    first = key()
    assert first is not None and key() == first
    monkeypatch.setenv("TILELANG_CPU_OPT_LEVEL", "0")
    assert first != key()


@pytest.mark.parametrize("parallel", [True, False])
def test_autotuner_cache_tracks_candidate_openmp_runtime(monkeypatch, parallel):
    from tilelang.autotuner import AutoTuner

    def kernel(n=4):
        return n

    configs = [{"n": n, "pass_configs": {"tl.cpu_parallel": parallel}} for n in (4, 8)]
    if parallel:
        # The first candidate inherits the serial default. Only later candidates need libomp.
        configs.insert(0, {"n": 2})
    tuner = AutoTuner(kernel, configs=configs).set_compile_args(
        target="c", execution_backend="cython", pass_configs={"tl.cpu_parallel": not parallel}
    )
    _use_compiler(monkeypatch, _FakeCompiler(), host="darwin")

    def key(prefix):
        find_libomp = Mock(return_value=toolchain._LibompLocation("prefix", prefix))
        monkeypatch.setattr(toolchain, "_find_libomp", find_libomp)
        result = tuner.generate_cache_key(inspect.signature(kernel).parameters, {})
        assert find_libomp.call_count == (1 if parallel else 0)
        return result

    first = key("/omp-a")
    assert first is not None and first == key("/omp-a")
    assert (first != key("/omp-b")) == parallel
