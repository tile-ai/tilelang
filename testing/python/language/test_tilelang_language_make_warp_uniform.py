import re
import torch
import tilelang
import tilelang.language as T
import tilelang.testing


@tilelang.testing.requires_cuda
def test_make_warp_uniform_basic_and_hoist():
    @tilelang.jit(out_idx=[1])
    def kernel_fn(N: int):
        @T.prim_func
        def main(
            A: T.Tensor((N,), T.int32),
            B: T.Tensor((N,), T.int32),
        ):
            with T.Kernel(1, threads=256) as _:
                tx = T.get_thread_binding(0)
                acc = T.alloc_local((1,), T.int32)
                acc[0] = 0
                for k in T.serial(8):
                    wg = T.make_warp_uniform(tx // 128)
                    acc[0] = acc[0] + A[k] + wg
                B[tx] = acc[0] + T.make_warp_uniform(0)

        return main

    k = kernel_fn(256)
    src = k.get_kernel_source()
    # Constant make_warp_uniform(0) must be folded away; loop-invariant call hoisted once.
    assert src.count("tl::make_warp_uniform(") == 1, src
    assert src.index("tl::make_warp_uniform(") < src.index("for (int k = 0;"), src

    a = torch.arange(256, device="cuda", dtype=torch.int32)
    b = k(a)
    expected_base = a[:8].sum().item()
    expected = torch.tensor(
        [expected_base + 8 * (i // 128) for i in range(256)],
        device="cuda",
        dtype=torch.int32,
    )
    torch.testing.assert_close(b, expected)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_wgmma_gemm_hoists_warp_uniform_no_r2ur():
    M = N = K = 512
    block_M, block_N, block_K = 128, 256, 64

    @tilelang.jit(out_idx=[2])
    def gemm():
        @T.prim_func
        def main(
            A: T.Tensor((M, K), T.float16),
            B: T.Tensor((K, N), T.float16),
            C: T.Tensor((M, N), T.float16),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), T.float16)
                B_shared = T.alloc_shared((block_K, block_N), T.float16)
                C_local = T.alloc_fragment((block_M, block_N), T.float32)
                C_shared = T.alloc_shared((block_M, block_N), T.float16)

                T.clear(C_local)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)

                T.copy(C_local, C_shared)
                T.copy(C_shared, C[by * block_M, bx * block_N])

        return main

    k = gemm()
    src = k.get_kernel_source()
    assert "tl::make_warp_uniform(" in src, src

    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    c = k(a, b)
    torch.testing.assert_close(c, a @ b, rtol=1e-2, atol=1e-2)

    sass = tilelang.contrib.nvcc.get_sass_from_source(src)
    lines = sass.splitlines()
    hgmma_indices = [i for i, ln in enumerate(lines) if "HGMMA" in ln]
    assert len(hgmma_indices) >= 2, "Expected multiple HGMMA instructions"
    wgmma_span = lines[hgmma_indices[0] : hgmma_indices[-1] + 1]
    r2ur_between_hgmma = [ln for ln in wgmma_span if re.search(r"\bR2UR\b", ln)]
    assert len(r2ur_between_hgmma) == 0, "Unexpected R2UR between HGMMA instructions:\n" + "\n".join(wgmma_span)


if __name__ == "__main__":
    tilelang.testing.main()
