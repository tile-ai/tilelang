"""PTO compilation and execution of multiple launches in one PrimFunc."""

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang.ascend import language as T


pytestmark = pytest.mark.pto

TILE = 32


@T.macro
def vector_add(a, b, out):
    with T.Kernel(1), T.SimtVF(threads=TILE):
        for i, j in T.Parallel(TILE, TILE):
            out[i, j] = a[i, j] + b[i, j]


@T.macro
def mixed_matmul(a, b, out):
    with T.Kernel(1):
        a_l1 = T.alloc_l1((TILE, TILE), T.bfloat16)
        b_l1 = T.alloc_l1((TILE, TILE), T.bfloat16)
        acc = T.alloc_l0c((TILE, TILE), T.float32)
        ub = T.alloc_shared((TILE // 2, TILE), T.float32)
        with T.Cube():
            T.copy(a, a_l1)
            T.copy(b, b_l1)
            T.ascend_set_flag("MTE2_MTE1", 0)
            T.ascend_wait_flag("MTE2_MTE1", 0)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            T.ascend_set_flag("M_FIX", 0)
            T.ascend_wait_flag("M_FIX", 0)
            T.dual_copy(acc, ub)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 22)
        with T.Vector() as sid:
            T.ascend_cross_core_wait_flag(4, "PIPE_V", 6)
            with T.SimtVF(threads=TILE):
                for i, j in T.Parallel(TILE // 2, TILE):
                    out[sid * (TILE // 2) + i, j] = T.cast(ub[i, j], T.bfloat16)


def reference(launch, a, b):
    if launch == "mixed":
        return (a.float() @ b.float().T).bfloat16()
    return a + b


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param("vector", "vector", id="vector-vector"),
        pytest.param("vector", "mixed", id="vector-mixed"),
        pytest.param("mixed", "mixed", id="mixed-mixed"),
    ],
)
def test_pto_multi_kernel(first, second):
    launches = {"vector": vector_add, "mixed": mixed_matmul}
    first_launch, second_launch = launches[first], launches[second]

    @T.prim_func
    def main(
        a: T.Tensor((TILE, TILE), T.bfloat16),
        b: T.Tensor((TILE, TILE), T.bfloat16),
        tmp: T.Tensor((TILE, TILE), T.bfloat16),
        out: T.Tensor((TILE, TILE), T.bfloat16),
    ):
        first_launch(a, b, tmp)
        second_launch(tmp, b, out)

    kernel = tilelang.compile(
        main,
        target="pto",
        out_idx=[2, 3],
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    a, b = torch.randint(-2, 3, (2, TILE, TILE)).bfloat16()
    tmp, out = kernel(a.npu(), b.npu())
    torch.npu.synchronize()

    expected_tmp = reference(first, a, b)
    torch.testing.assert_close(tmp.cpu(), expected_tmp, rtol=0, atol=0)
    torch.testing.assert_close(out.cpu(), reference(second, expected_tmp, b), rtol=0, atol=0)
