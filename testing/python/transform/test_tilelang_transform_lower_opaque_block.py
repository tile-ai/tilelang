import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


@pytest.mark.parametrize("loop", [T.serial, T.unroll, T.Parallel])
@pytest.mark.parametrize("kind", ["continue", "break"])
def test_loop_exit_in_unit_extent_loop_stays_in_that_loop(loop, kind):
    """The inner loop runs once, but its exit must not reach the outer loop."""

    @T.prim_func
    def main(A: T.Tensor((4, 1), T.int32), B: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=1):
            n = T.alloc_var(T.int32, 0)
            for k in T.serial(4):
                for j in loop(1):
                    if A[k, j] < 0:
                        if kind == "continue":
                            continue
                        else:
                            break
                    n += 1
                n += 100
            B[0] = n

    kernel = tilelang.compile(main, out_idx=[-1], target="c", target_host="c", execution_backend="cython")
    A = torch.ones((4, 1), dtype=torch.int32)
    A[1] = -1
    assert kernel(A).item() == 4 * 100 + 3


if __name__ == "__main__":
    tilelang.testing.main()
