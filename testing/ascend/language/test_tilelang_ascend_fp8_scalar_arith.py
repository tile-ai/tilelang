"""Scalar FP8 arithmetic on UB buffers must compile and match PyTorch.

Unlike the packed-carrier path exercised by ``simtvf/test_simtvf_arithmetic.py``,
elementwise FP8 arithmetic written directly against shared buffers lowers to a
scalar expression whose result is stored through its ``.data`` byte.  That only
works when the scalar UB store converts the expression to FP8 before writing it.
"""

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.ascend.language as T

THREADS = 64
N = 64

OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
}


@tilelang.jit(target="ascend")
def fp8_scalar_kernel(n: int, dtype, op):
    body = OPS[op]

    @T.prim_func
    def main(A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype), C: T.Tensor((n,), dtype)):
        with T.Kernel(1):
            a_ub = T.alloc_shared((n,), dtype)
            b_ub = T.alloc_shared((n,), dtype)
            c_ub = T.alloc_shared((n,), dtype)

            T.copy(A, a_ub)
            T.copy(B, b_ub)
            with T.SimtVF(threads=THREADS):
                for i in T.Parallel(n):
                    c_ub[i] = body(a_ub[i], b_ub[i])
            T.copy(c_ub, C)

    return main


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("op", list(OPS))
def test_fp8_scalar_arith(dtype, op):
    td = getattr(torch, dtype)
    a = (torch.rand(N) * 4 - 2).to(td).npu()
    b = (torch.rand(N) * 2 + 0.5).to(td).npu()

    kernel = fp8_scalar_kernel(N, dtype, op)
    c = torch.zeros(N, dtype=td, device="npu")
    kernel(a, b, c)
    torch.npu.synchronize()

    expected = OPS[op](a.float(), b.float()).to(td)
    assert torch.equal(c.float().cpu(), expected.float().cpu()), (
        f"{dtype} {op}: got {c.float().cpu()[:8].tolist()} expected {expected.float().cpu()[:8].tolist()}"
    )
