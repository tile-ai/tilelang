import logging
import subprocess

import pytest

from tilelang.contrib import cc, msvc, nvcc


def test_cross_compiler_does_not_persist_per_call_options():
    calls = []

    def compile_func(outputs, objects, options):
        calls.append((outputs, objects, options))

    fcompile = cc.cross_compiler(compile_func, options=["-base"])
    fcompile("first.so", ["first.o"], options=["-first"])
    fcompile("second.so", ["second.o"], options=["-second"])

    assert calls[0][2] == ["-base", "-first"]
    assert calls[1][2] == ["-base", "-second"]


def test_windows_arch_prefers_native_architecture(monkeypatch):
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "AMD64")
    monkeypatch.setenv("PROCESSOR_ARCHITEW6432", "ARM64")

    assert msvc._windows_arch() == "arm64"


def test_vsdevcmd_supports_different_target_and_host_architectures(monkeypatch):
    command_lines = []

    class CompletedProcess:
        returncode = 0
        stdout = "PATH=C:\\tools\n"

    def run(command_line, **_kwargs):
        command_lines.append(command_line)
        return CompletedProcess()

    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "AMD64")
    monkeypatch.setenv("PROCESSOR_ARCHITEW6432", "ARM64")
    monkeypatch.setattr(msvc.subprocess, "run", run)

    compiler_env = msvc._import_vsdevcmd_environment("C:\\VS\\VsDevCmd.bat")

    assert compiler_env is not None
    assert "-arch=arm64 -host_arch=x64" in command_lines[0]


def test_compiler_cxx_std_support_probes_the_flag(monkeypatch):
    seen = []

    class CompletedProcess:
        def __init__(self, returncode):
            self.returncode = returncode

    def run(cmd, **_kwargs):
        seen.append(cmd)
        # Accept anything but -std=c++20, mimicking an old host compiler.
        return CompletedProcess(0 if "-std=c++20" not in cmd else 1)

    monkeypatch.setattr(cc.subprocess, "run", run)
    cc.get_compiler_cxx_std_support.cache_clear()

    assert cc.get_compiler_cxx_std_support("/usr/bin/g++", "c++17") is True
    assert cc.get_compiler_cxx_std_support("/usr/bin/g++", "c++20") is False
    assert seen[0] == ["/usr/bin/g++", "-std=c++17", "-fsyntax-only", "-x", "c++", "-"]


def test_compiler_cxx_std_support_without_compiler():
    cc.get_compiler_cxx_std_support.cache_clear()
    assert cc.get_compiler_cxx_std_support(None, "c++17") is False
    assert cc.get_compiler_cxx_std_support("", "c++17") is False


def test_compiler_cxx_std_support_survives_probe_failure(monkeypatch):
    def run(cmd, **_kwargs):
        raise OSError("exec format error")

    monkeypatch.setattr(cc.subprocess, "run", run)
    cc.get_compiler_cxx_std_support.cache_clear()
    assert cc.get_compiler_cxx_std_support("/nonexistent/cc", "c++17") is False


def test_compiler_cxx_std_support_survives_probe_timeout(monkeypatch):
    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 0))

    monkeypatch.setattr(cc.subprocess, "run", run)
    cc.get_compiler_cxx_std_support.cache_clear()
    assert cc.get_compiler_cxx_std_support("/usr/bin/g++", "c++17") is False


def test_host_cxx_standard_falls_back_when_host_rejects_cxx20(monkeypatch, caplog):
    monkeypatch.setattr(nvcc.os, "name", "posix")
    monkeypatch.setattr(nvcc, "get_cplus_compiler", lambda: "/usr/bin/g++")
    monkeypatch.setattr(nvcc, "get_compiler_cxx_std_support", lambda compiler, std: std != "c++20")
    nvcc.get_host_cxx_standard.cache_clear()

    with caplog.at_level(logging.WARNING, logger="tilelang"):
        assert nvcc.get_host_cxx_standard() == "c++17"

    # The fallback must be explained: the old behaviour was a silent host
    # default that surfaced later as unrelated CUTLASS template errors.
    assert "does not support -std=c++20" in caplog.text


def test_host_cxx_standard_keeps_cxx20_when_supported(monkeypatch):
    monkeypatch.setattr(nvcc.os, "name", "posix")
    monkeypatch.setattr(nvcc, "get_cplus_compiler", lambda: "/usr/bin/g++-10")
    monkeypatch.setattr(nvcc, "get_compiler_cxx_std_support", lambda compiler, std: True)
    nvcc.get_host_cxx_standard.cache_clear()

    assert nvcc.get_host_cxx_standard() == "c++20"


def test_host_cxx_standard_on_windows_never_probes(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("Windows must not probe the host compiler")

    monkeypatch.setattr(nvcc.os, "name", "nt")
    monkeypatch.setattr(nvcc, "get_compiler_cxx_std_support", boom)
    nvcc.get_host_cxx_standard.cache_clear()

    assert nvcc.get_host_cxx_standard() == "c++20"


def test_default_compile_options_uses_host_standard(monkeypatch):
    monkeypatch.setattr(nvcc, "get_host_cxx_standard", lambda: "c++17")
    assert nvcc.default_compile_options()[0] == "-std=c++17"


def test_default_compile_options_accepts_explicit_standard(monkeypatch):
    def boom():
        raise AssertionError("an explicit cxx_std must not probe the host compiler")

    monkeypatch.setattr(nvcc, "get_host_cxx_standard", boom)
    assert nvcc.default_compile_options(cxx_std="c++17")[0] == "-std=c++17"


def test_nvrtc_standard_is_independent_of_host_compiler(monkeypatch):
    """NVRTC never invokes the host compiler, so it must not be downgraded."""
    # Imported lazily: tilelang.contrib.nvrtc imports the CUDA python bindings at
    # module scope, so a top-level import would break collection on the
    # ROCm/Metal/Ascend runs of this portable directory.
    nvrtc_mod = pytest.importorskip("tilelang.contrib.nvrtc")

    def boom(*_args, **_kwargs):
        raise AssertionError("the NVRTC path must not probe the host compiler")

    monkeypatch.setattr(nvcc, "get_host_cxx_standard", boom)
    monkeypatch.setattr(nvrtc_mod, "discover_cuda_include_paths", lambda _home: [])
    monkeypatch.setattr(nvrtc_mod, "get_nvrtc_version", lambda: (12, 0))

    assert nvrtc_mod.default_compile_options()[0] == f"-std={nvrtc_mod._NVRTC_CXX_STANDARD}"
