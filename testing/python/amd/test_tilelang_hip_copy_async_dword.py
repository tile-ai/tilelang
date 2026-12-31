"""Regression tests for 4-byte HIP async copy templates (cp_async_gs<4> / cp_async_gs_conditional<4>)."""

import pytest
import torch

import tilelang
import tilelang.rocm.language as T
import tilelang.testing
from tilelang import tvm


def _async_gemm_dword(trans_A: bool, trans_B: bool):
    M, N, K = 32, 32, 128
    block_M, block_N, block_K = 32, 32, 16
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, T.float16),
        B: T.Tensor(B_shape, T.float16),
        C: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(1, 1, threads=256) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, T.float16)
            B_shared = T.alloc_shared(B_shared_shape, T.float16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(C_local)
            for ko in T.Pipelined(K // block_K, num_stages=0):
                if trans_A:
                    T.async_copy(A[ko * block_K : (ko + 1) * block_K, 0:block_M], A_shared, coalesced_width=2)
                else:
                    T.async_copy(A[0:block_M, ko * block_K : (ko + 1) * block_K], A_shared, coalesced_width=2)
                if trans_B:
                    T.async_copy(B[0:block_N, ko * block_K : (ko + 1) * block_K], B_shared, coalesced_width=2)
                else:
                    T.async_copy(B[ko * block_K : (ko + 1) * block_K, 0:block_N], B_shared, coalesced_width=2)
                T.ptx_wait_group(0)
                T.gemm(A_shared, B_shared, C_local, trans_A, trans_B)
            T.copy(C_local, C)

    return main


def _strided_global_linear_lds_dword():
    @T.prim_func
    def main(
        X: T.Tensor((64, 16), T.float32),
        Y: T.Tensor((64, 1), T.float32),
    ):
        with T.Kernel(1, threads=64):
            S = T.alloc_shared((64, 1), T.float32)
            T.async_copy(X[0:64, 0:1], S, coalesced_width=1)
            T.ptx_wait_group(0)
            T.copy(S, Y)

    return main


def _predicated_boundary_async_copy_dword():
    @T.prim_func
    def main(
        X: T.Tensor((50, 16), T.float32),
        Y: T.Tensor((64, 1), T.float32),
    ):
        with T.Kernel(2, threads=32) as bx:
            S = T.alloc_shared((32, 1), T.float32)
            T.async_copy(X[bx * 32 : (bx + 1) * 32, 0:1], S, coalesced_width=1)
            T.ptx_wait_group(0)
            T.copy(S, Y[bx * 32 : (bx + 1) * 32, 0:1])

    return main


def _predicated_ptx_cp_async_dword_with_guard(threads: int):
    @T.prim_func
    def main(
        X: T.Tensor((threads,), T.float32),
        Mask: T.Tensor((threads,), T.int32),
        Y: T.Tensor((threads + 4,), T.float32),
    ):
        with T.Kernel(1, threads=threads):
            # Allocate 4 trailing sentinel elements in LDS to detect any OOB
            # write past `S[threads - 1]` when lane 0 of a wavefront is masked.
            S = T.alloc_shared((threads + 4,), T.float32)
            tx = T.get_thread_binding()
            S[tx] = T.float32(-1.0)
            if tx < 4:
                S[threads + tx] = T.float32(-77.0)
            T.sync_threads()
            T.ptx_cp_async(
                T.access_ptr(S[tx], "w", 1),
                T.access_ptr(X[tx], "r", 1),
                1,
                Mask[tx] != 0,
            )
            T.ptx_commit_group()
            T.ptx_wait_group(0)
            T.sync_threads()
            Y[tx] = S[tx]
            if tx < 4:
                Y[threads + tx] = S[threads + tx]

    return main


@pytest.mark.parametrize("mcpu", ["gfx942", "gfx950"])
def test_hip_cp_async_dword_lowering(mcpu):
    if tvm.ffi.get_global_func("target.build.tilelang_hip_without_compile", allow_missing=True) is None:
        pytest.skip("TileLang HIP codegen is not enabled")
    target = {"kind": "hip", "mcpu": mcpu}
    with tvm.transform.PassContext(opt_level=3), tvm.target.Target(target):
        gemm_src = tilelang.lower(_async_gemm_dword(False, False), target=target).kernel_source
        strided_src = tilelang.lower(_strided_global_linear_lds_dword(), target=target).kernel_source
        pred_src = tilelang.lower(_predicated_boundary_async_copy_dword(), target=target).kernel_source
    assert "tl::cp_async_gs<4>(" in gemm_src
    assert "tl::cp_async_gs<4>(" in strided_src
    assert "tl::cp_async_gs_conditional<4>(" in pred_src


@tilelang.testing.requires_cdna
@pytest.mark.parametrize(
    "trans_A, trans_B",
    [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ],
)
def test_hip_async_copy_dword_swizzled_gemm(trans_A, trans_B):
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not arch.startswith(("gfx94", "gfx95")):
        pytest.skip(f"ROCm async_copy requires gfx94x/gfx950, got {arch}")

    kernel = tilelang.compile(_async_gemm_dword(trans_A, trans_B), out_idx=[2])
    A_shape = (128, 32) if trans_A else (32, 128)
    B_shape = (32, 128) if trans_B else (128, 32)
    A = torch.randn(A_shape, device="cuda", dtype=torch.float16)
    B = torch.randn(B_shape, device="cuda", dtype=torch.float16)
    C = kernel(A, B)

    a_ref = A.T.float() if trans_A else A.float()
    b_ref = B.T.float() if trans_B else B.float()
    torch.testing.assert_close(C, a_ref @ b_ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cdna
def test_hip_async_copy_dword_strided_global_and_boundary_zero_fill():
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not arch.startswith(("gfx94", "gfx95")):
        pytest.skip(f"ROCm async_copy requires gfx94x/gfx950, got {arch}")

    strided_kernel = tilelang.compile(_strided_global_linear_lds_dword(), out_idx=[1])
    X = torch.arange(1, 64 * 16 + 1, device="cuda", dtype=torch.float32).reshape(64, 16)
    Y = strided_kernel(X)
    torch.testing.assert_close(Y, X[:, 0:1].contiguous(), rtol=0, atol=0)

    boundary_kernel = tilelang.compile(_predicated_boundary_async_copy_dword(), out_idx=[1])
    X_tail = torch.arange(1, 50 * 16 + 1, device="cuda", dtype=torch.float32).reshape(50, 16)
    Y_tail = boundary_kernel(X_tail)
    expected = torch.zeros((64, 1), device="cuda", dtype=torch.float32)
    expected[:50] = X_tail[:, 0:1]
    torch.testing.assert_close(Y_tail, expected, rtol=0, atol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("threads", [64, 256])
def test_hip_cp_async_gs_conditional_dword_lane_masks(threads):
    kernel = tilelang.compile(_predicated_ptx_cp_async_dword_with_guard(threads), out_idx=[2])
    X = torch.arange(1, threads + 1, device="cuda", dtype=torch.float32)

    masks = [
        # Lane 0 of wave 0 masked off, remaining lanes active.
        torch.tensor([0] + [1] * (threads - 1), device="cuda", dtype=torch.int32),
        # Lane 0 of every 64-lane wavefront masked off.
        torch.tensor([0 if (i % 64 == 0) else 1 for i in range(threads)], device="cuda", dtype=torch.int32),
        # Alternating odd active lanes (lane 0 inactive).
        torch.tensor([i % 2 for i in range(threads)], device="cuda", dtype=torch.int32),
        # Alternating even active lanes (lane 0 active).
        torch.tensor([(i + 1) % 2 for i in range(threads)], device="cuda", dtype=torch.int32),
    ]

    for mask in masks:
        Y = kernel(X, mask)
        expected = torch.where(mask != 0, X, torch.zeros_like(X))
        sentinel = torch.full((4,), -77.0, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(Y[:threads], expected, rtol=0, atol=0)
        torch.testing.assert_close(Y[threads:], sentinel, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
