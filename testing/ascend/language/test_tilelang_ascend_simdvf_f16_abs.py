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


@pytest.mark.parametrize("threads", [64, 128])
def test_abs_float16(threads):
    kernel = abs_f16_kernel(N, threads=threads)
    x = (torch.rand(N, dtype=torch.float32) * 2.0 - 1.0).to(torch.float16).npu()
    y = kernel(x)
    torch.npu.synchronize()
    torch.testing.assert_close(y.float().cpu(), x.float().cpu().abs(), rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    tilelang.testing.main()
