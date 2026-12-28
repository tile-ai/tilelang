from unittest.mock import Mock

import pytest

from tilelang.contrib import cc, msvc


def test_cross_compiler_does_not_persist_per_call_options():
    calls = []

    def compile_func(outputs, objects, options):
        calls.append((outputs, objects, options))

    fcompile = cc.cross_compiler(compile_func, options=["-base"])
    fcompile("first.so", ["first.o"], options=["-first"])
    fcompile("second.so", ["second.o"], options=["-second"])

    assert calls[0][2] == ["-base", "-first"]
    assert calls[1][2] == ["-base", "-second"]


@pytest.mark.parametrize("compile_func, output", [(cc.create_shared, "lib.dll"), (cc.create_executable, "app.exe")])
def test_windows_compiler_selection(monkeypatch, compile_func, output):
    monkeypatch.setattr(cc, "_is_linux_like", lambda: False)
    monkeypatch.setattr(cc, "_is_windows_like", lambda: True)
    monkeypatch.setattr(cc, "get_cc", lambda: "cl.exe")
    popen = Mock()
    popen.return_value.communicate.return_value = (b"", None)
    popen.return_value.returncode = 0
    monkeypatch.setattr(cc.subprocess, "Popen", popen)

    compile_func(output, ["input.obj"])
    assert popen.call_args.args[0][0] == "clang"

    compiler = r"C:\Program Files\LLVM\bin\clang.exe"
    compile_func(output, ["input.obj"], cc=compiler)
    assert popen.call_args.args[0][0] == compiler


def test_windows_cross_compiler_uses_explicit_driver_for_target(monkeypatch):
    monkeypatch.setattr(cc, "_is_windows_like", lambda: True)
    monkeypatch.setattr(cc.create_shared, "get_target_triple", lambda: None)
    compiler = r"C:\Program Files\LLVM\bin\clang.exe"
    popen = Mock()
    popen.return_value.communicate.return_value = (b"x86_64-w64-windows-gnu", None)
    popen.return_value.returncode = 0
    monkeypatch.setattr(cc.subprocess, "Popen", popen)

    fcompile = cc.cross_compiler(compiler)
    assert fcompile.get_target_triple() == "x86_64-w64-windows-gnu"
    assert popen.call_args.args[0] == [compiler, "-dumpmachine"]

    override = cc.cross_compiler(compiler, get_target_triple=lambda: "custom-target")
    assert override.get_target_triple() == "custom-target"
    popen.assert_called_once()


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
