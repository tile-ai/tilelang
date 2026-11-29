"""Ascend bitwise reductions: reduce_bitand / reduce_bitor / reduce_bitxor.

These lower to tl::AscendAllReduce<tl::BitAndOp|BitOrOp|BitXorOp, ...>, so they
regression-test that the Ascend reduce template defines the bitwise reducer tags
(the CUDA and HIP templates already do).
"""

import numpy as np
import pytest
import torch
import tilelang
import tilelang.ascend.language as T
import tilelang.testing

OPS = {
    "reduce_bitand": np.bitwise_and,
    "reduce_bitor": np.bitwise_or,
    "reduce_bitxor": np.bitwise_xor,
}
ROWS, COLS = 8, 64


def make_reduce_kernel(op, rows=ROWS, cols=COLS):
    @T.prim_func
    def kernel(
        A: T.Tensor((rows, cols), "int32"),
        B: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(1) as _:
            A_ub = T.alloc_shared((rows, cols), "int32")
            B_ub = T.alloc_shared((rows,), "int32")
            T.copy(A, A_ub)
            with T.SimtVF(threads=64):
                getattr(T, op)(A_ub, B_ub, dim=1)
            T.copy(B_ub, B)

    return kernel


@pytest.mark.parametrize("op", list(OPS))
def test_ascend_bitwise_reduce(op):
    kernel = tilelang.compile(make_reduce_kernel(op), target="ascend")
    a = torch.randint(-100, 100, (ROWS, COLS), dtype=torch.int32)
    b = torch.zeros(ROWS, dtype=torch.int32, device="npu")
    kernel(a.npu(), b)
    torch.npu.synchronize()
    expected = OPS[op].reduce(a.numpy(), axis=1)
    torch.testing.assert_close(b.cpu(), torch.from_numpy(expected))


if __name__ == "__main__":
    tilelang.testing.main()
