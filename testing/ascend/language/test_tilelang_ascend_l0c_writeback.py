"""FP32 L0C writeback to FP16 and BF16 in GM and UB."""

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang.ascend import language as T


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
@pytest.mark.parametrize("writeback", ["gm", "ub"])
@pytest.mark.parametrize("out_dtype", ["float16", "bfloat16"])
def test_l0c_writeback_cast(target, writeback, out_dtype):
    shape = (16, 16)

    @T.prim_func
    def main(A: T.Tensor(shape, T.float16), B: T.Tensor(shape, T.float16), C: T.Tensor(shape, out_dtype)):
        with T.MixedKernel(1, sids=1):
            a_l1 = T.alloc_l1(shape, T.float16)
            b_l1 = T.alloc_l1(shape, T.float16)
            acc = T.alloc_l0c(shape, T.float32)
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            if writeback == "ub":
                tile = T.alloc_shared(shape, out_dtype)
                T.copy(acc, tile)
                T.copy(tile, C)
            else:
                T.copy(acc, C)

    kernel = tilelang.compile(main, target=target, out_idx=-1)
    generator = torch.Generator().manual_seed(42)
    a = (torch.randint(-100, 101, shape, generator=generator) / 128).half()
    b = (torch.randint(-100, 101, shape, generator=generator) / 128).half()
    expected = (a.float() @ b.float().T).to(getattr(torch, out_dtype))
    torch.testing.assert_close(kernel(a.npu(), b.npu()).cpu(), expected, rtol=0, atol=0)
