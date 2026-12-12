"""Regression tests for issue #3669.

A fragment->fragment ``T.copy`` whose endpoints are pinned to incompatible
fragment layouts (e.g. a GEMM accumulator feeding the A operand of the next
GEMM) used to fail layout inference with an ``InternalError``.
``CopyNode::InferSIMTLayout`` now defers fragment->fragment constraints until
anchored layouts settle, and ``LowerNormalCopy`` falls back to bouncing the
copy through a dynamic shared-memory (``shared.dyn``) staging buffer when the
two fragment layouts cannot share a single SIMT loop.
"""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm

BT, BS, BV, K = 128, 64, 64, 64
BK = (K + 15) // 16 * 16


def _make_issue_3669_kernel(b_p_in_shared: bool):
    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        }
    )
    def build(K: int, BK: int):
        B, Tq, H = 1, 256, 4

        @T.prim_func
        def kernel(
            q: T.Tensor((B, Tq, H, K), "float32"),
            k: T.Tensor((B, Tq, H, K), "float32"),
            v: T.Tensor((B, Tq, H, BV), "float32"),
            o: T.Tensor((B, Tq, H, BV), "float32"),
        ):
            with T.Kernel(H, T.ceildiv(Tq, BT), B, threads=128) as (i_h, i_t, i_b):
                s_q = T.alloc_shared((BT, BK), "float32")
                s_k = T.alloc_shared((BS, BK), "float32")
                s_v = T.alloc_shared((BS, BV), "float32")
                b_s = T.alloc_fragment((BT, BS), "float32")
                if b_p_in_shared:
                    b_p = T.alloc_shared((BT, BS), "float32")
                else:
                    b_p = T.alloc_fragment((BT, BS), "float32")
                b_o = T.alloc_fragment((BT, BV), "float32")

                T.copy(q[i_b, i_t * BT : i_t * BT + BT, i_h, :], s_q)
                T.copy(k[i_b, i_t * BT : i_t * BT + BS, i_h, :], s_k)
                T.copy(v[i_b, i_t * BT : i_t * BT + BS, i_h, :], s_v)

                T.clear(b_s)
                T.gemm(s_q, s_k, b_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(BT, BS):
                    b_s[i, j] = T.if_then_else(i >= j, b_s[i, j] * 0.125, -T.infinity("float32"))
                T.copy(b_s, b_p)
                T.clear(b_o)
                T.gemm(b_p, s_v, b_o, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(BT, BV):
                    o[i_b, i_t * BT + i, i_h, d] = b_o[i, d] / BS

        return kernel

    return build(K=K, BK=BK)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_fragment_copy_between_conflicting_gemm_layouts():
    torch.manual_seed(0)
    q = torch.randn(1, 256, 4, K, device="cuda")
    k = torch.randn(1, 256, 4, K, device="cuda")
    v = torch.randn(1, 256, 4, BV, device="cuda")

    o_staged = torch.zeros(1, 256, 4, BV, device="cuda")
    _make_issue_3669_kernel(b_p_in_shared=False)(q, k, v, o_staged)

    o_ref = torch.zeros(1, 256, 4, BV, device="cuda")
    _make_issue_3669_kernel(b_p_in_shared=True)(q, k, v, o_ref)

    assert torch.equal(torch.isnan(o_staged), torch.isnan(o_ref))
    assert torch.equal(torch.isinf(o_staged) & (torch.sign(o_staged) > 0), torch.isinf(o_ref) & (torch.sign(o_ref) > 0))
    assert torch.equal(torch.isinf(o_staged) & (torch.sign(o_staged) < 0), torch.isinf(o_ref) & (torch.sign(o_ref) < 0))
    finite = torch.isfinite(o_ref)
    torch.testing.assert_close(o_staged[finite], o_ref[finite], rtol=0, atol=0)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_multiple_conflicting_fragment_copies_in_same_block():
    """Multiple T.copy(b_s, b_p) in one block must each allocate and lower cleanly."""

    def make_kernel(b_p_in_shared: bool):
        @T.prim_func
        def kernel(
            q: T.Tensor((BT, K), "float32"),
            k: T.Tensor((BS, K), "float32"),
            v: T.Tensor((BS, BV), "float32"),
            o: T.Tensor((BT, BV), "float32"),
        ):
            with T.Kernel(1, threads=128):
                s_q = T.alloc_shared((BT, K), "float32")
                s_k = T.alloc_shared((BS, K), "float32")
                s_v = T.alloc_shared((BS, BV), "float32")
                b_s = T.alloc_fragment((BT, BS), "float32")
                b_p = T.alloc_shared((BT, BS), "float32") if b_p_in_shared else T.alloc_fragment((BT, BS), "float32")
                b_o = T.alloc_fragment((BT, BV), "float32")

                T.copy(q, s_q)
                T.copy(k, s_k)
                T.copy(v, s_v)
                T.clear(b_o)

                # First conflicting copy
                T.clear(b_s)
                T.gemm(s_q, s_k, b_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(b_s, b_p)
                T.gemm(b_p, s_v, b_o, policy=T.GemmWarpPolicy.FullRow)

                # Second conflicting copy of the same buffer pair in the same block
                for i, j in T.Parallel(BT, BS):
                    b_s[i, j] = b_s[i, j] * 0.5
                T.copy(b_s, b_p)
                T.gemm(b_p, s_v, b_o, policy=T.GemmWarpPolicy.FullRow)

                T.copy(b_o, o)

        return tilelang.compile(
            kernel,
            pass_configs={
                tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
                tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            },
        )

    torch.manual_seed(1)
    q = torch.randn(BT, K, device="cuda")
    k = torch.randn(BS, K, device="cuda")
    v = torch.randn(BS, BV, device="cuda")

    o_staged = torch.zeros(BT, BV, device="cuda")
    o_ref = torch.zeros(BT, BV, device="cuda")
    make_kernel(b_p_in_shared=False)(q, k, v, o_staged)
    make_kernel(b_p_in_shared=True)(q, k, v, o_ref)
    torch.testing.assert_close(o_staged, o_ref, rtol=0, atol=0)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_indirect_fragment_copy_followed_by_parallel():
    """gemm1(b_s) -> T.copy(b_s, b_p) -> T.Parallel(b_p -> b_q) -> gemm2(b_q).

    Deferring fragment->fragment copy propagation in kCommon lets T.Parallel
    anchor b_p to gemm2's layout regardless of BFS visit order.
    """

    def make_kernel(b_p_in_shared: bool):
        seq_len = T.dynamic("seq_len")

        @T.prim_func
        def kernel(
            q: T.Tensor((BT, K), "float32"),
            k: T.Tensor((seq_len, K), "float32"),
            v: T.Tensor((seq_len, BV), "float32"),
            o: T.Tensor((BT, BV), "float32"),
        ):
            with T.Kernel(1, threads=128):
                s_q = T.alloc_shared((BT, K), "float32")
                s_k = T.alloc_shared((BS, K), "float32")
                s_v = T.alloc_shared((BS, BV), "float32")
                b_s = T.alloc_fragment((BT, BS), "float32")
                b_p = T.alloc_shared((BT, BS), "float32") if b_p_in_shared else T.alloc_fragment((BT, BS), "float32")
                b_q = T.alloc_fragment((BT, BS), "float32")
                b_o = T.alloc_fragment((BT, BV), "float32")

                T.copy(q, s_q)
                T.clear(b_o)
                for tile in T.Pipelined(T.ceildiv(seq_len, BS), num_stages=1):
                    T.copy(k[tile * BS : (tile + 1) * BS, :], s_k)
                    T.copy(v[tile * BS : (tile + 1) * BS, :], s_v)

                    T.clear(b_s)
                    T.gemm(s_q, s_k, b_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(b_s, b_p)
                    for i, j in T.Parallel(BT, BS):
                        b_q[i, j] = T.max(b_p[i, j], 0.0)
                    T.gemm(b_q, s_v, b_o, policy=T.GemmWarpPolicy.FullRow)
                T.copy(b_o, o)

        return tilelang.compile(
            kernel,
            pass_configs={
                tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
                tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            },
        )

    torch.manual_seed(2)
    q = torch.randn(BT, K, device="cuda")
    k = torch.randn(2 * BS, K, device="cuda")
    v = torch.randn(2 * BS, BV, device="cuda")

    o_staged = torch.zeros(BT, BV, device="cuda")
    o_ref = torch.zeros(BT, BV, device="cuda")
    make_kernel(b_p_in_shared=False)(q, k, v, o_staged)
    make_kernel(b_p_in_shared=True)(q, k, v, o_ref)
    torch.testing.assert_close(o_staged, o_ref, rtol=0, atol=0)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_large_tile_uses_dynamic_shared_memory():
    """A 128x128 fp32 staging tile (64 KB > 48 KB static smem cap) must compile and run."""
    M, N, K_dim = 128, 128, 16

    def make_kernel(b_p_in_shared: bool):
        @T.prim_func
        def kernel(
            q: T.Tensor((M, K_dim), "float32"),
            k: T.Tensor((N, K_dim), "float32"),
            v: T.Tensor((N, K_dim), "float32"),
            o: T.Tensor((M, K_dim), "float32"),
        ):
            with T.Kernel(1, threads=128):
                s_q = T.alloc_shared((M, K_dim), "float32")
                s_k = T.alloc_shared((N, K_dim), "float32")
                s_v = T.alloc_shared((N, K_dim), "float32")
                b_s = T.alloc_fragment((M, N), "float32")
                b_p = T.alloc_shared((M, N), "float32") if b_p_in_shared else T.alloc_fragment((M, N), "float32")
                b_o = T.alloc_fragment((M, K_dim), "float32")

                T.copy(q, s_q)
                T.copy(k, s_k)
                T.copy(v, s_v)
                T.clear(b_s)
                T.gemm(s_q, s_k, b_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(b_s, b_p)
                T.clear(b_o)
                T.gemm(b_p, s_v, b_o, policy=T.GemmWarpPolicy.FullRow)
                T.copy(b_o, o)

        return tilelang.compile(
            kernel,
            pass_configs={
                tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
                tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            },
        )

    torch.manual_seed(3)
    q = torch.randn(M, K_dim, device="cuda")
    k = torch.randn(N, K_dim, device="cuda")
    v = torch.randn(N, K_dim, device="cuda")
    o_staged = torch.zeros(M, K_dim, device="cuda")
    o_ref = torch.zeros(M, K_dim, device="cuda")
    make_kernel(b_p_in_shared=False)(q, k, v, o_staged)
    make_kernel(b_p_in_shared=True)(q, k, v, o_ref)
    torch.testing.assert_close(o_staged, o_ref, rtol=0, atol=0)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_sliced_fragment_copy_preserves_prefix_and_tail():
    """Copy source rows 16–79 into destination rows 32–95, preserving both ends."""

    def make_kernel(b_p_in_shared: bool):
        @T.prim_func
        def kernel(
            q: T.Tensor((BT, K), "float32"),
            k: T.Tensor((BS, K), "float32"),
            v: T.Tensor((BS, BV), "float32"),
            o: T.Tensor((BT, BV), "float32"),
        ):
            with T.Kernel(1, threads=128):
                s_q = T.alloc_shared((BT, K), "float32")
                s_k = T.alloc_shared((BS, K), "float32")
                s_v = T.alloc_shared((BS, BV), "float32")
                b_s = T.alloc_fragment((BT, BS), "float32")
                b_p = T.alloc_shared((BT, BS), "float32") if b_p_in_shared else T.alloc_fragment((BT, BS), "float32")
                b_o = T.alloc_fragment((BT, BV), "float32")

                T.copy(q, s_q)
                T.copy(k, s_k)
                T.copy(v, s_v)
                T.clear(b_s)
                # Distribute warps across columns so the offset row slice spans all warps.
                T.gemm(s_q, s_k, b_s, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                T.fill(b_p, 1.0)
                T.copy(b_s[16:80, :], b_p[32:BT, :])
                T.clear(b_o)
                T.gemm(b_p, s_v, b_o, policy=T.GemmWarpPolicy.FullRow)
                T.copy(b_o, o)

        return tilelang.compile(
            kernel,
            pass_configs={
                tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
                tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            },
        )

    torch.manual_seed(4)
    q = torch.randn(BT, K, device="cuda")
    k = torch.randn(BS, K, device="cuda")
    v = torch.randn(BS, BV, device="cuda")
    o_staged = torch.zeros(BT, BV, device="cuda")
    o_ref = torch.zeros(BT, BV, device="cuda")
    make_kernel(b_p_in_shared=False)(q, k, v, o_staged)
    make_kernel(b_p_in_shared=True)(q, k, v, o_ref)
    torch.testing.assert_close(o_staged, o_ref, rtol=0, atol=0)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("operation", ["parallel", "divergent_copy", "divergent_break", "mixed_dtype_copy"])
def test_unsupported_layout_conflict_still_fails(operation):
    dst_dtype = "bool" if operation == "mixed_dtype_copy" else "float32"

    @T.prim_func
    def kernel(
        x: T.Tensor((64,), "float32"),
        o: T.Tensor((64,), dst_dtype),
    ):
        with T.Kernel(1, threads=64):
            b_s = T.alloc_fragment((64,), "float32")
            b_p = T.alloc_fragment((64,), dst_dtype)
            T.annotate_layout(
                {
                    b_s: T.Fragment((64,), forward_thread_fn=lambda i: i, forward_index_fn=lambda i: 0),
                    b_p: T.Fragment((64,), forward_thread_fn=lambda i: i // 2, forward_index_fn=lambda i: i % 2),
                }
            )
            T.copy(x, b_s)
            if operation == "parallel":
                for i in T.Parallel(64):
                    b_p[i] = b_s[i] * 0.5
            elif operation == "divergent_copy":
                if T.get_thread_binding() % 2 == 0:
                    T.copy(b_s, b_p)
            elif operation == "divergent_break":
                for step in T.serial(3):
                    if T.get_thread_binding() % 2 == step:
                        T.loop_break()
                    T.copy(b_s, b_p)
            else:
                T.copy(b_s, b_p)
            T.copy(b_p, o)

    with pytest.raises(tvm.error.InternalError, match="Layout infer conflict"):
        tilelang.compile(kernel)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("thread_varying", [True, False])
def test_fragment_copy_with_bound_slice_offset(thread_varying):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), o: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=64):
            src = T.alloc_fragment((64,), "float32")
            dst = T.alloc_fragment((32,), "float32")
            T.annotate_layout(
                {
                    src: T.Fragment((64,), forward_thread_fn=lambda i: i, forward_index_fn=lambda i: 0),
                    dst: T.Fragment((32,), forward_thread_fn=lambda i: i // 2, forward_index_fn=lambda i: i % 2),
                }
            )
            T.copy(x, src)
            offset = T.get_thread_binding() % 2 if thread_varying else T.int32(0)
            T.copy(src[offset : offset + 32], dst)
            T.copy(dst, o)

    config = {tilelang.PassConfigKey.TL_SIMPLIFY: {tilelang.PassConfigKey.TL_SIMPLIFY_ENABLE_LET_INLINE: False}}
    if thread_varying:
        with pytest.raises(tvm.error.InternalError, match="Layout infer conflict"):
            tilelang.compile(kernel, pass_configs=config)
    else:
        x = torch.arange(64, dtype=torch.float32, device="cuda")
        o = torch.empty(32, dtype=torch.float32, device="cuda")
        tilelang.compile(kernel, pass_configs=config)(x, o)
        torch.testing.assert_close(o, x[:32], rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
