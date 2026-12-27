"""Tests for gating half.hpp behind TL_ENABLE_FP16 in CPU C codegen."""

import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

import tilelang
import tilelang.cpu.language as T
from tilelang import tvm
from tilelang.contrib.cc import get_cplus_compiler
from tilelang.env import TILELANG_TEMPLATE_PATH

COMMON_HEADER = "#include <tl_templates/cpu/common.h>"
HALF_DEFINE = "#define TL_ENABLE_FP16"
HALF_LIBRARY = "tl_templates/cpu/half.hpp"

_HALF_HELPER = 'extern "C" float op(float v) { return (float)(half)v; }'


def _kernel(dtype=T.float32, local_dtype=None, prelude=None):
    """Copy ``A`` to ``B`` through a local buffer, which defaults to ``dtype``."""
    local_dtype = local_dtype or dtype

    @T.prim_func
    def main(A: T.Tensor((8,), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, prelude=prelude):
            local = T.alloc_local((8,), local_dtype)
            for i in T.serial(8):
                local[i] = A[i]
            for i in T.serial(8):
                B[i] = local[i]

    return main


def _call_helper_kernel(prelude):
    @T.prim_func
    def main(A: T.Tensor((8,), T.float32), B: T.Tensor((8,), T.float32)):
        with T.Kernel(1, prelude=prelude):
            for i in T.serial(8):
                B[i] = T.call_extern("float", "op", A[i])

    return main


def _compile(func, **kwargs):
    with tvm.target.Target("c"):
        return tilelang.compile(func, out_idx=[1], target="c", target_host="c", execution_backend="cython", **kwargs)


def _source(func) -> str:
    with tvm.target.Target("c"):
        return tilelang.lower(func, target="c").kernel_source


def _run_compiler(source: str, *flags: str) -> subprocess.CompletedProcess:
    compiler = get_cplus_compiler()
    if compiler is None or TILELANG_TEMPLATE_PATH is None:
        pytest.skip("needs a C++ compiler and the tl_templates headers")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.cpp"
        path.write_text(source, encoding="utf-8")
        return subprocess.run(
            [*shlex.split(compiler), "-std=c++17", *flags, f"-I{TILELANG_TEMPLATE_PATH}", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.mark.skipif(sys.platform == "win32", reason="-H is a gcc/clang compiler option")
@pytest.mark.parametrize(
    "kwargs, needs_half",
    [
        pytest.param({}, False, id="float32"),
        pytest.param({"dtype": T.float16}, True, id="float16"),
        pytest.param({"local_dtype": T.float16}, True, id="float16-local-buffer"),
        pytest.param({"prelude": ""}, False, id="empty-prelude"),
        pytest.param({"prelude": "#include <stddef.h>\n"}, True, id="prelude-include"),
    ],
)
def test_half_support_is_enabled_only_when_needed(kwargs, needs_half):
    source = _source(_kernel(**kwargs))
    define_at = source.find(HALF_DEFINE)
    assert (define_at != -1) == needs_half, source
    assert define_at < source.index(COMMON_HEADER), source

    # -H lists every header the preprocessor reaches, so it follows includes.
    preprocessed = _run_compiler(source, "-E", "-H")
    assert preprocessed.returncode == 0, preprocessed.stderr
    assert (HALF_LIBRARY in preprocessed.stderr) == needs_half, preprocessed.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="-Wundef is a gcc/clang compiler option")
def test_kernel_without_half_compiles_with_wundef_as_error():
    # half.hpp itself is not -Wundef clean, so this covers the kernels that skip it.
    result = _run_compiler(_source(_kernel()), "-fsyntax-only", "-Wundef", "-Werror")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("prelude", [f"{_HALF_HELPER}\n", '#include "ops.hpp"\n'], ids=["inline", "header"])
def test_imported_half_still_compiles(prelude):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "ops.hpp").write_text(f"{_HALF_HELPER}\n", encoding="utf-8")
        kernel = _compile(_call_helper_kernel(prelude), compile_flags=[f"-I{tmp}"])

    a = torch.randn(8, dtype=torch.float32)
    torch.testing.assert_close(kernel(a), a.to(torch.float16).float())


def test_unused_float16_param_wrapper_still_compiles():
    @T.prim_func
    def main(A: T.Tensor((8,), T.float16), B: T.Tensor((8,), T.float32)):
        with T.Kernel(1):
            for i in T.Parallel(8):
                B[i] = 1.0

    kernel = _compile(main)
    wrapped_source = kernel.get_kernel_source(kernel_only=False)
    assert wrapped_source.count(HALF_DEFINE) == 1, wrapped_source

    a = torch.randn(8, dtype=torch.float16)
    torch.testing.assert_close(kernel(a), torch.ones(8, dtype=torch.float32))


if __name__ == "__main__":
    tilelang.testing.main()
