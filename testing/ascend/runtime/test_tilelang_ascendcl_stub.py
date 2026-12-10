"""The common Ascend stub must not require AI CPU APIs for AI Core calls."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_aicpu_symbols_are_checked_only_when_used(tmp_path):
    root = Path(__file__).resolve().parents[3]
    stub_dir = root / "build" / "lib"
    compiler = shutil.which("c++")
    if compiler is None or not (stub_dir / "libstub_ascendcl.so").is_file():
        pytest.skip("requires a C++ compiler and a development build with Ascend stubs")
    fake = tmp_path / "fake.cc"
    fake.write_text(
        '#include <cstddef>\n#include <cstdint>\nextern "C" {\n'
        "int32_t aclrtGetDevice(int32_t* d) { *d = 7; return 0; }\n"
        "int32_t aclrtBinaryLoadFromData(const void*, size_t, const void*, void**) { return 0; }\n"
        "int32_t aclrtBinaryGetFunction(void*, const char*, void**) { return 0; }\n"
        "int32_t aclrtBinaryUnLoad(void*) { return 0; }\n"
        "int32_t aclrtLaunchKernelWithHostArgs(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) { return 0; }\n"
        "}\n"
    )
    subprocess.run([compiler, "-shared", "-fPIC", str(fake), "-o", str(tmp_path / "libascendcl.so")], check=True)
    source = tmp_path / "check.cc"
    source.write_text(
        '#include "ascend/stubs/ascendcl.h"\n#include <stdexcept>\n#include <string>\n'
        "int main() {\n"
        "  int32_t device = -1;\n"
        "  if (aclrtGetDevice(&device) != 0 || device != 7) return 1;\n"
        "  if (aclrtBinaryLoadFromData(nullptr, 0, nullptr, nullptr) != 0) return 2;\n"
        '  try { aclrtRegisterCpuFunc(nullptr, "entry", "kind", nullptr); }\n'
        "  catch (const std::runtime_error& error) {\n"
        '    return std::string(error.what()).find("aclrtRegisterCpuFunc") == std::string::npos ? 3 : 0;\n'
        "  }\n"
        "  return 4;\n"
        "}\n"
    )
    executable = tmp_path / "check"
    subprocess.run(
        [
            compiler,
            str(source),
            "-I" + str(root / "src"),
            "-L" + str(stub_dir),
            "-Wl,-rpath," + str(stub_dir),
            "-lstub_ascendcl",
            "-o",
            str(executable),
        ],
        check=True,
    )
    environment = dict(os.environ, LD_LIBRARY_PATH=str(tmp_path))
    subprocess.run([str(executable)], env=environment, check=True, timeout=20)
