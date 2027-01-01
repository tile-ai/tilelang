import torch
import tilelang.testing

import example_tilelang_gemm_splitk
import example_tilelang_gemm_splitk_vectorize_atomicadd


def test_example_tilelang_gemm_splitk():
    example_tilelang_gemm_splitk.main()


def test_example_tilelang_gemm_splitk_vectorize_atomicadd():
    example_tilelang_gemm_splitk_vectorize_atomicadd.main()


def test_example_tilelang_gemm_splitk_unaligned_k():
    """Verify split-K tile partitioning for K indivisible by split_k and/or block_K."""
    cases = [
        # (M, N, K, block_M, block_N, block_K, split_k)
        (256, 256, 200, 128, 128, 32, 4),  # K divisible by split_k, not by block_K
        (256, 256, 203, 128, 128, 32, 4),  # K indivisible by both split_k and block_K
        (256, 256, 256, 128, 128, 32, 3),  # K divisible by block_K, not by split_k
        (256, 256, 40, 128, 128, 32, 4),  # trailing splits completely empty
        (256, 256, 256, 128, 128, 32, 4),  # aligned configuration
    ]
    for mod in (example_tilelang_gemm_splitk, example_tilelang_gemm_splitk_vectorize_atomicadd):
        for m, n, k, block_m, block_n, block_k, split_k in cases:
            a = torch.ones((m, k), dtype=torch.float16, device="cuda")
            b = torch.ones((k, n), dtype=torch.float16, device="cuda")
            c = torch.zeros((m, n), dtype=torch.float32, device="cuda")
            mod.matmul(a, b, c, block_m, block_n, block_k, split_k)
            ref = torch.full((m, n), float(k), dtype=torch.float32, device="cuda")
            torch.testing.assert_close(c, ref, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    tilelang.testing.main()
