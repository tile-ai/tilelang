"""Broadcast an independently reduced fragment into a GEMM accumulator (#4056)."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _make_kernel(shape, axis, keepdim, bridge):
    rank = len(shape)
    reduced_shape = list(shape)
    if keepdim:
        reduced_shape[axis] = 1
    else:
        reduced_shape.pop(axis)
    stat_shape = tuple(reduced_shape) or (1,)

    @T.prim_func
    def main(
        A: T.Tensor((64, 64), "float16"),
        B: T.Tensor((64, 64), "float16"),
        H: T.Tensor(shape, "float16"),
        Out: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((64, 64), "float16")
            b_shared = T.alloc_shared((64, 64), "float16")
            acc = T.alloc_fragment((64, 64), "float32")
            wide = T.alloc_fragment(shape, "float32")
            stat = T.alloc_fragment(stat_shape, "float32")
            out = T.alloc_fragment((64, 64), "float32")

            T.copy(A, a_shared)
            T.copy(B, b_shared)
            T.clear(acc)
            T.gemm(a_shared, b_shared, acc)

            if rank == 1:
                for i in T.Parallel(shape[0]):
                    wide[i] = T.cast(H[i], "float32")
            else:
                for i, j in T.Parallel(*shape):
                    wide[i, j] = T.cast(H[i, j], "float32")
            T.reduce_sum(wide, stat, dim=axis, clear=True)

            if bridge:
                tmp = T.alloc_fragment((64,), "float32")
                for i in T.Parallel(64):
                    tmp[i] = 2 * stat[i] + 1
                for i, j in T.Parallel(64, 64):
                    out[i, j] = acc[i, j] + tmp[i]
            else:
                for i, j in T.Parallel(64, 64):
                    if rank == 1:
                        out[i, j] = acc[i, j] + stat[0]
                    elif keepdim:
                        out[i, j] = acc[i, j] + stat[i, 0]
                    elif axis == 0:
                        out[i, j] = acc[i, j] + stat[j]
                    else:
                        out[i, j] = acc[i, j] + stat[i]
            T.copy(out, Out)

    return main


@pytest.mark.parametrize(
    "shape, axis, keepdim, bridge",
    [
        pytest.param((64, 64), 1, False, False, id="row"),
        pytest.param((64, 64), 1, True, False, id="row_keep"),
        pytest.param((64, 64), 0, False, False, id="col"),
        pytest.param((64, 64), 1, False, True, id="bridge"),
        *(pytest.param((n,), 0, False, False, id=f"vec{n}") for n in (64, 128, 256)),
        *(pytest.param((64, w), 1, False, False, id=f"width{w}") for w in (16, 24, 48, 96)),
    ],
)
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_reduce_into_gemm_layout(shape, axis, keepdim, bridge):
    kernel = tilelang.compile(_make_kernel(shape, axis, keepdim, bridge), out_idx=[3], target="cuda")
    rng = torch.Generator(device="cuda").manual_seed(4056)
    a, b, h = (torch.randint(-2, 3, dims, generator=rng, device="cuda").half() for dims in ((64, 64), (64, 64), shape))
    stat = h.float().sum(axis)
    if bridge:
        stat = 2 * stat + 1
    if len(shape) == 2 and axis == 1:
        stat = stat[:, None]
    torch.testing.assert_close(kernel(a, b, h), a.float() @ b.float() + stat, rtol=0, atol=0)


@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_two_reductions_into_gemm_layout():
    @T.prim_func
    def main(
        A: T.Tensor((64, 64), "float16"),
        B: T.Tensor((64, 64), "float16"),
        Out: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((64, 64), "float16")
            b_shared = T.alloc_shared((64, 64), "float16")
            acc = T.alloc_fragment((64, 64), "float32")
            lhs = T.alloc_fragment((64, 64), "float32")
            rhs = T.alloc_fragment((64, 64), "float32")
            lhs_sum = T.alloc_fragment((64,), "float32")
            rhs_sum = T.alloc_fragment((64,), "float32")

            T.copy(A, a_shared)
            T.copy(B, b_shared)
            T.clear(acc)
            T.gemm(a_shared, b_shared, acc)
            for i, j in T.Parallel(64, 64):
                lhs[i, j] = T.cast(A[i, j], "float32")
            T.reduce_sum(lhs, lhs_sum, dim=1, clear=True)
            for i, j in T.Parallel(64, 64):
                rhs[i, j] = T.cast(B[i, j], "float32")
            T.reduce_sum(rhs, rhs_sum, dim=1, clear=True)
            for i, j in T.Parallel(64, 64):
                Out[i, j] = acc[i, j] + lhs_sum[i] + rhs_sum[i]

    kernel = tilelang.compile(main, out_idx=[2], target="cuda")
    rng = torch.Generator(device="cuda").manual_seed(4056)
    a, b = (torch.randint(-2, 3, (64, 64), generator=rng, device="cuda").half() for _ in range(2))
    expected = a.float() @ b.float() + a.float().sum(1)[:, None] + b.float().sum(1)[:, None]
    torch.testing.assert_close(kernel(a, b), expected, rtol=0, atol=0)
