import pytest
import torch
import tilelang
import tilelang.ascend.language as T
import tilelang.testing

N = 128


@tilelang.jit(target="ascend", out_idx=[1])
def abs_f16_kernel(n: int, threads: int):
    @T.prim_func
    def main(
        X: T.Tensor((n,), "float16"),
        Y: T.Tensor((n,), "float16"),
    ):
        with T.Kernel(1):
            x_ub = T.alloc_shared((n,), "float16")
            y_ub = T.alloc_shared((n,), "float16")

            T.copy(X, x_ub)

            with T.SimtVF(threads=threads):
                for i in T.Parallel(n):
                    y_ub[i] = T.abs(x_ub[i])

            T.copy(y_ub, Y)

    return main


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("threads", [64, 128])
def test_abs_float16(threads):
    kernel = abs_f16_kernel(N, threads=threads)
    x = (torch.rand(N, dtype=torch.float32) * 2.0 - 1.0).to(torch.float16)
    x[:2] = torch.tensor([-0.0, 0.0], dtype=torch.float16)
    y = kernel(x.npu())
    torch.npu.synchronize()
    actual = y.float().cpu()
    torch.testing.assert_close(actual, x.float().abs(), rtol=1e-3, atol=1e-3)
    assert not torch.signbit(actual[:2]).any()


if __name__ == "__main__":
    tilelang.testing.main()
