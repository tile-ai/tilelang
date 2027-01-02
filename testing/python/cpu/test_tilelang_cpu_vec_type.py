"""CPU regression test for vectorized ``vec_type`` arithmetic.

The CPU C codegen vectorizes ``T.Parallel`` loops into expressions such as
``*(float4*)(...) - *(float4*)(...)``. Before the ``vec_type`` arithmetic
operators were merged into ``common.h`` (#2768), the generated C++ failed to
compile on arm64 macOS with errors like::

    error: no match for 'operator-' (operand types are 'float4' and 'float4')

This test pins the fix: the generated source must reach a vector type, and
all four operators must compile, execute, and produce numerically correct
results.
"""

import re
import shlex
import subprocess
import sys

import pytest
import torch

import tilelang
import tilelang.cpu.language as T
from tilelang import tvm
from tilelang.contrib.cc import get_cplus_compiler
from tilelang.env import TILELANG_TEMPLATE_PATH

N = 256


@T.prim_func
def vec_arith(
    A: T.Tensor((N,), "float32"),
    B: T.Tensor((N,), "float32"),
    Add: T.Tensor((N,), "float32"),
    Sub: T.Tensor((N,), "float32"),
    Mul: T.Tensor((N,), "float32"),
    Div: T.Tensor((N,), "float32"),
):
    for i in T.Parallel(N):
        Add[i] = A[i] + B[i]
    for i in T.Parallel(N):
        Sub[i] = A[i] - B[i]
    for i in T.Parallel(N):
        Mul[i] = A[i] * B[i]
    for i in T.Parallel(N):
        Div[i] = A[i] / B[i]


def _lowered_source() -> str:
    with tvm.target.Target("c"):
        artifact = tilelang.lower(vec_arith)
    source = artifact.kernel_source
    assert source is not None, "CPU C codegen produced no kernel source"
    return source


def test_cpu_c_codegen_vectorizes_parallel_arith():
    source = _lowered_source()
    # The loop must have been vectorized to a float4 kernel expression.
    assert "float4" in source, source
    # All four binary operators must appear between vector operands.
    binary_ops = set(re.findall(r"= \(\*\(float4\*\)\([^)]*\)\) ([+\-*/]) \*\(float4\*\)", source))
    assert binary_ops == {"+", "-", "*", "/"}, (binary_ops, source)


def test_vec_type_arith_compiles_and_executes_on_cpu():
    source = _lowered_source()
    assert "float4" in source, source

    kernel = tilelang.compile(
        vec_arith,
        target="c",
        target_host="c",
        execution_backend="cython",
    )

    # Pin the input contract explicitly instead of relying on PyTorch's
    # process-wide default dtype/device, which other tests may change.
    a = torch.randn(N, dtype=torch.float32, device="cpu")
    # Keep divisors away from zero.
    b = torch.rand(N, dtype=torch.float32, device="cpu") + 1.0
    add = torch.empty(N, dtype=torch.float32, device="cpu")
    sub = torch.empty(N, dtype=torch.float32, device="cpu")
    mul = torch.empty(N, dtype=torch.float32, device="cpu")
    div = torch.empty(N, dtype=torch.float32, device="cpu")
    kernel(a, b, add, sub, mul, div)

    torch.testing.assert_close(add, a + b)
    torch.testing.assert_close(sub, a - b)
    torch.testing.assert_close(mul, a * b)
    torch.testing.assert_close(div, a / b)


@T.prim_func
def vec_bitwise(
    A: T.Tensor((N,), "int32"),
    B: T.Tensor((N,), "int32"),
    AndOut: T.Tensor((N,), "int32"),
    OrOut: T.Tensor((N,), "int32"),
    XorOut: T.Tensor((N,), "int32"),
    NotOut: T.Tensor((N,), "int32"),
    ShlOut: T.Tensor((N,), "int32"),
    ShrOut: T.Tensor((N,), "int32"),
):
    for i in T.Parallel(N):
        AndOut[i] = A[i] & B[i]
    for i in T.Parallel(N):
        OrOut[i] = A[i] | B[i]
    for i in T.Parallel(N):
        XorOut[i] = A[i] ^ B[i]
    for i in T.Parallel(N):
        NotOut[i] = ~A[i]
    for i in T.Parallel(N):
        ShlOut[i] = A[i] << 2
    for i in T.Parallel(N):
        ShrOut[i] = A[i] >> 1


def test_vec_type_bitwise_compiles_and_executes_on_cpu():
    source = _lowered_source.__globals__["tilelang"].lower(vec_bitwise, target="c", target_host="c").kernel_source
    assert "int32_t4" in source, source

    kernel = tilelang.compile(vec_bitwise, target="c", target_host="c", execution_backend="cython")
    a = torch.randint(-1000, 1000, (N,), dtype=torch.int32, device="cpu")
    b = torch.randint(-1000, 1000, (N,), dtype=torch.int32, device="cpu")
    and_o = torch.empty(N, dtype=torch.int32, device="cpu")
    or_o = torch.empty(N, dtype=torch.int32, device="cpu")
    xor_o = torch.empty(N, dtype=torch.int32, device="cpu")
    not_o = torch.empty(N, dtype=torch.int32, device="cpu")
    shl_o = torch.empty(N, dtype=torch.int32, device="cpu")
    shr_o = torch.empty(N, dtype=torch.int32, device="cpu")
    kernel(a, b, and_o, or_o, xor_o, not_o, shl_o, shr_o)

    assert torch.equal(and_o, a & b)
    assert torch.equal(or_o, a | b)
    assert torch.equal(xor_o, a ^ b)
    assert torch.equal(not_o, ~a)
    assert torch.equal(shl_o, a << 2)
    assert torch.equal(shr_o, a >> 1)


@T.prim_func
def vec_minmax_f32(
    A: T.Tensor((N,), "float32"),
    B: T.Tensor((N,), "float32"),
    MinOut: T.Tensor((N,), "float32"),
    MaxOut: T.Tensor((N,), "float32"),
):
    for i in T.Parallel(N):
        MinOut[i] = T.min(A[i], B[i])
    for i in T.Parallel(N):
        MaxOut[i] = T.max(A[i], B[i])


@T.prim_func
def vec_minmax_i32(
    A: T.Tensor((N,), "int32"),
    B: T.Tensor((N,), "int32"),
    MinOut: T.Tensor((N,), "int32"),
    MaxOut: T.Tensor((N,), "int32"),
):
    for i in T.Parallel(N):
        MinOut[i] = T.min(A[i], B[i])
    for i in T.Parallel(N):
        MaxOut[i] = T.max(A[i], B[i])


def test_vec_type_minmax_compiles_and_executes_on_cpu():
    k_f32 = tilelang.compile(vec_minmax_f32, target="c", target_host="c", execution_backend="cython")
    a = torch.randn(N, dtype=torch.float32, device="cpu")
    b = torch.randn(N, dtype=torch.float32, device="cpu")
    min_o = torch.empty(N, dtype=torch.float32, device="cpu")
    max_o = torch.empty(N, dtype=torch.float32, device="cpu")
    k_f32(a, b, min_o, max_o)
    torch.testing.assert_close(min_o, torch.minimum(a, b))
    torch.testing.assert_close(max_o, torch.maximum(a, b))

    k_i32 = tilelang.compile(vec_minmax_i32, target="c", target_host="c", execution_backend="cython")
    ai = torch.randint(-500, 500, (N,), dtype=torch.int32, device="cpu")
    bi = torch.randint(-500, 500, (N,), dtype=torch.int32, device="cpu")
    mini = torch.empty(N, dtype=torch.int32, device="cpu")
    maxi = torch.empty(N, dtype=torch.int32, device="cpu")
    k_i32(ai, bi, mini, maxi)
    assert torch.equal(mini, torch.minimum(ai, bi))
    assert torch.equal(maxi, torch.maximum(ai, bi))


@T.prim_func
def vec_casts(
    F32: T.Tensor((N,), "float32"),
    F64: T.Tensor((N,), "float64"),
    F32ToF64: T.Tensor((N,), "float64"),
    F64ToF32: T.Tensor((N,), "float32"),
    F32ToI32: T.Tensor((N,), "int32"),
    I32ToF32: T.Tensor((N,), "float32"),
    F32ToF16: T.Tensor((N,), "float16"),
    F16ToF32: T.Tensor((N,), "float32"),
):
    for i in T.Parallel(N):
        F32ToF64[i] = T.cast(F32[i], "float64")
    for i in T.Parallel(N):
        F64ToF32[i] = T.cast(F64[i], "float32")
    for i in T.Parallel(N):
        F32ToI32[i] = T.cast(F32[i], "int32")
    for i in T.Parallel(N):
        I32ToF32[i] = T.cast(F32ToI32[i], "float32")
    for i in T.Parallel(N):
        F32ToF16[i] = T.cast(F32[i], "float16")
    for i in T.Parallel(N):
        F16ToF32[i] = T.cast(F32ToF16[i], "float32")


def test_vec_type_casts_compile_and_execute_on_cpu():
    kernel = tilelang.compile(vec_casts, target="c", target_host="c", execution_backend="cython")
    f32 = torch.randn(N, dtype=torch.float32, device="cpu") * 10.0
    f64 = f32.to(torch.float64)
    f32_to_f64 = torch.empty(N, dtype=torch.float64, device="cpu")
    f64_to_f32 = torch.empty(N, dtype=torch.float32, device="cpu")
    f32_to_i32 = torch.empty(N, dtype=torch.int32, device="cpu")
    i32_to_f32 = torch.empty(N, dtype=torch.float32, device="cpu")
    f32_to_f16 = torch.empty(N, dtype=torch.float16, device="cpu")
    f16_to_f32 = torch.empty(N, dtype=torch.float32, device="cpu")
    kernel(f32, f64, f32_to_f64, f64_to_f32, f32_to_i32, i32_to_f32, f32_to_f16, f16_to_f32)

    torch.testing.assert_close(f32_to_f64, f32.to(torch.float64))
    torch.testing.assert_close(f64_to_f32, f64.to(torch.float32))
    assert torch.equal(f32_to_i32, f32.to(torch.int32))
    torch.testing.assert_close(i32_to_f32, f32_to_i32.to(torch.float32))
    torch.testing.assert_close(f32_to_f16, f32.to(torch.float16))
    torch.testing.assert_close(f16_to_f32, f32.to(torch.float16).to(torch.float32))


@T.prim_func
def vec_unaligned_copy(A: T.Tensor((N + 8,), "float32"), B: T.Tensor((N + 8,), "float32")):
    for i in T.Parallel(N):
        B[i + 1] = A[i + 1] * T.float32(2.0)


def test_vec_type_unaligned_access_compiles_and_executes_on_cpu():
    kernel = tilelang.compile(vec_unaligned_copy, target="c", target_host="c", execution_backend="cython")
    a = torch.randn(N + 8, dtype=torch.float32, device="cpu")
    b = torch.zeros(N + 8, dtype=torch.float32, device="cpu")
    kernel(a, b)
    torch.testing.assert_close(b[1 : N + 1], a[1 : N + 1] * 2.0)
    assert b[0].item() == 0.0


@T.prim_func
def vec_fp16_minmax(
    A: T.Tensor((N,), "float16"),
    B: T.Tensor((N,), "float16"),
    MinOut: T.Tensor((N,), "float16"),
    MaxOut: T.Tensor((N,), "float16"),
):
    for i in T.Parallel(N):
        MinOut[i] = T.min(A[i], B[i])
    for i in T.Parallel(N):
        MaxOut[i] = T.max(A[i], B[i])


def test_vec_type_fp16_minmax_compiles_and_executes_on_cpu():
    kernel = tilelang.compile(vec_fp16_minmax, target="c", target_host="c", execution_backend="cython")
    a = torch.randn(N, dtype=torch.float16, device="cpu")
    b = torch.randn(N, dtype=torch.float16, device="cpu")
    min_o = torch.empty(N, dtype=torch.float16, device="cpu")
    max_o = torch.empty(N, dtype=torch.float16, device="cpu")
    kernel(a, b, min_o, max_o)
    torch.testing.assert_close(min_o, torch.minimum(a, b))
    torch.testing.assert_close(max_o, torch.maximum(a, b))


@pytest.mark.skipif(sys.platform == "win32", reason="-Wundef is a gcc/clang compiler option")
@pytest.mark.parametrize("enable_fp16", [False, True], ids=["no-fp16", "fp16"])
def test_common_header_compiles_strict_without_warnings(enable_fp16):
    compiler = get_cplus_compiler()
    if compiler is None or TILELANG_TEMPLATE_PATH is None:
        pytest.skip("needs a C++ compiler and the tl_templates headers")
    define = "-DTL_ENABLE_FP16=1" if enable_fp16 else ""
    flags = ["-Wall", "-Wextra", "-Werror"]
    if not enable_fp16:
        # Third-party half.hpp is not -Wundef clean; check -Wundef without fp16.
        flags.append("-Wundef")
    cmd = [
        *shlex.split(compiler),
        "-std=c++17",
        *([define] if define else []),
        f"-I{TILELANG_TEMPLATE_PATH}",
        "-fsyntax-only",
        *flags,
        "-x",
        "c++",
        "-",
    ]
    result = subprocess.run(cmd, input="#include <tl_templates/cpu/common.h>\n", text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
