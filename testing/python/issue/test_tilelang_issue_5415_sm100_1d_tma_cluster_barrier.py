import tilelang
import tilelang.testing
import tilelang.language as T

PAIRS, L = 64, 16384  # int32 elements per CTA load (64 KB)
SM100 = {"kind": "cuda", "arch": "sm_100a"}


def _make_kernel(dynamic_rows):
    N = T.dynamic("N") if dynamic_rows else 2 * PAIRS

    @T.prim_func
    def kernel(
        X: T.Tensor((N, L), T.int32),
        Out: T.Tensor((2 * PAIRS, L), T.int32),
    ):
        with T.ClusterKernel(2 * PAIRS, threads=32, cluster_dims=(2, 1, 1)) as bid:
            S = T.alloc_shared((L,), T.int32)
            loaded = T.alloc_cluster_barrier([32 * 2])
            tx = T.get_thread_binding()
            T.cluster_sync()
            T.tma_copy(X[bid, 0:L], S[0:L], barrier=loaded[0])
            T.mbarrier_arrive(loaded[0], 0)
            T.mbarrier_wait_parity(loaded[0], 0)
            for i in T.serial(L // 32):
                Out[bid, i * 32 + tx] = S[i * 32 + tx]

    return kernel


def _make_cta_barrier_kernel():
    @T.prim_func
    def kernel(
        X: T.Tensor((2 * PAIRS, L), T.int32),
        Out: T.Tensor((2 * PAIRS, L), T.int32),
    ):
        with T.Kernel(2 * PAIRS, threads=32) as bid:
            S = T.alloc_shared((L,), T.int32)
            loaded = T.alloc_barrier([32])
            tx = T.get_thread_binding()
            T.tma_copy(X[bid, 0:L], S[0:L], barrier=loaded[0])
            T.mbarrier_arrive(loaded[0])
            T.mbarrier_wait_parity(loaded[0], 0)
            for i in T.serial(L // 32):
                Out[bid, i * 32 + tx] = S[i * 32 + tx]

    return kernel


def _lower_source(func):
    with tilelang.testing.without_kernel_cache():
        artifact = tilelang.lower(func, target=SM100)
    return artifact.kernel_source


def _load_lines(src):
    return [line.strip() for line in src.splitlines() if "tma_load" in line or "expect_transaction" in line]


@tilelang.testing.requires_cuda
def test_sm100_constant_shape_cluster_barrier_uses_2sm_load():
    """A provably in-bounds load must not drop to the 1D bulk path when it
    signals a cluster barrier: the 1D path completes only the issuing CTA's
    own barrier, so CTA 0 could stop waiting before CTA 1's data arrives."""
    src = _lower_source(_make_kernel(dynamic_rows=False))
    lines = _load_lines(src)
    assert "tl::tma_load_2sm(" in src, lines
    assert "tl::tma_load(" not in src, lines
    # CTA 0 expects the bytes of both CTAs (2 * 64 KB).
    assert any("expect_transaction(131072)" in line for line in lines), lines


@tilelang.testing.requires_cuda
def test_sm100_dynamic_shape_cluster_barrier_still_uses_2sm_load():
    src = _lower_source(_make_kernel(dynamic_rows=True))
    lines = _load_lines(src)
    assert "tl::tma_load_2sm(" in src, lines
    assert "tl::tma_load(" not in src, lines
    assert any("expect_transaction(131072)" in line for line in lines), lines


@tilelang.testing.requires_cuda
def test_sm100_constant_shape_cta_barrier_keeps_1d_load():
    """Without a cluster barrier the 1D bulk load stays eligible."""
    src = _lower_source(_make_cta_barrier_kernel())
    lines = _load_lines(src)
    assert "tl::tma_load(" in src, lines
    assert "tl::tma_load_2sm(" not in src, lines
    assert any("expect_transaction(65536)" in line for line in lines), lines


if __name__ == "__main__":
    tilelang.testing.main()
