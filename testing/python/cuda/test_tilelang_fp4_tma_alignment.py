"""Regression tests for sub-byte (FP4) TMA 16-byte alignment checks.

TMABytesFromElements rounds up with (elements * bits + 7) // 8. For 4-bit
dtypes, odd element counts like 31 (124 bits = 15.5 bytes) or 127 (508 bits =
63.5 bytes) round up to 16 or 64 bytes and would falsely satisfy byte-level
mod-16 alignment checks. TMA alignment must therefore be verified in bits
(128-bit multiples) rather than ceiling-rounded bytes.
"""

import pytest

import tilelang as tl
import tilelang.language as T
import tilelang.testing
from tilelang import tvm as tvm

SM90 = tvm.target.Target({"kind": "cuda", "arch": "sm_90a"})
SM100 = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})


def test_fp4_tma_rejects_misaligned_global_stride_and_accepts_aligned():
    """Global row stride of 127 FP4 elements (63.5 bytes) must be rejected by TMA."""

    @T.prim_func
    def misaligned_stride(A_raw: T.Tensor((4064,), T.uint8), B: T.Tensor((64, 64), T.float4_e2m1fn)):
        with T.Kernel(1, threads=128) as bx:
            A = T.view(A_raw, shape=(64, 127), dtype=T.float4_e2m1fn)
            A_shared = T.alloc_shared((64, 64), T.float4_e2m1fn)
            mbar = T.alloc_barrier(128)
            T.tma_copy(A[0:64, 0:64], A_shared, barrier=mbar)
            T.barrier_arrive(mbar)
            T.barrier_wait(mbar, 0)
            T.copy(A_shared, B[0:64, 0:64])

    with pytest.raises(Exception, match="TMA is not available|global stride"):
        tl.lower(misaligned_stride, target=SM100)

    @T.prim_func
    def aligned_stride(A_raw: T.Tensor((4096,), T.uint8), B: T.Tensor((64, 64), T.float4_e2m1fn)):
        with T.Kernel(1, threads=128) as bx:
            A = T.view(A_raw, shape=(64, 128), dtype=T.float4_e2m1fn)
            A_shared = T.alloc_shared((64, 64), T.float4_e2m1fn)
            mbar = T.alloc_barrier(128)
            T.tma_copy(A[0:64, 0:64], A_shared, barrier=mbar)
            T.barrier_arrive(mbar)
            T.barrier_wait(mbar, 0)
            T.copy(A_shared, B[0:64, 0:64])

    art = tl.lower(aligned_stride, target=SM100)
    assert "tma_load" in art.kernel_source


def test_fp4_cluster_copy_contiguous_31_elems_falls_back_and_32_uses_tma():
    """Contiguous 31 FP4 elements (15.5 bytes) must not emit tma_store_cluster."""

    @T.prim_func
    def cluster_copy_31(Out: T.Tensor((32,), T.float4_e2m1fn)):
        with T.Kernel(2, threads=128, cluster_dims=(2, 1, 1)) as bx:
            src = T.alloc_shared((31,), T.float4_e2m1fn)
            dst = T.alloc_shared((31,), T.float4_e2m1fn)
            mbar = T.alloc_barrier(1)
            T.copy_cluster(src, dst, dst_block=1, remote_barrier=mbar[0])
            T.copy(dst[0:31], Out[0:31])

    art_31 = tl.lower(cluster_copy_31, target=SM90)
    assert "tma_store_cluster" not in art_31.kernel_source

    @T.prim_func
    def cluster_copy_32(Out: T.Tensor((32,), T.float4_e2m1fn)):
        with T.Kernel(2, threads=128, cluster_dims=(2, 1, 1)) as bx:
            src = T.alloc_shared((32,), T.float4_e2m1fn)
            dst = T.alloc_shared((32,), T.float4_e2m1fn)
            mbar = T.alloc_barrier(1)
            T.copy_cluster(src, dst, dst_block=1, remote_barrier=mbar[0])
            T.copy(dst[0:32], Out[0:32])

    art_32 = tl.lower(cluster_copy_32, target=SM90)
    assert "tma_store_cluster" in art_32.kernel_source


def test_fp4_cluster_copy_noncontiguous_rows_31_elems_falls_back_and_32_uses_tma():
    """Non-contiguous 2D rows of 31 FP4 elements (MakeTMARows) must not emit tma_store_cluster."""

    @T.prim_func
    def cluster_rows_31(Out: T.Tensor((4, 32), T.float4_e2m1fn)):
        with T.Kernel(2, threads=128, cluster_dims=(2, 1, 1)) as bx:
            src = T.alloc_shared((4, 64), T.float4_e2m1fn)
            dst = T.alloc_shared((4, 64), T.float4_e2m1fn)
            mbar = T.alloc_barrier(1)
            T.copy_cluster(src[0:4, 0:31], dst[0:4, 0:31], dst_block=1, remote_barrier=mbar[0])
            T.copy(dst[0:4, 0:31], Out[0:4, 0:31])

    art_31 = tl.lower(cluster_rows_31, target=SM90)
    assert "tma_store_cluster" not in art_31.kernel_source

    @T.prim_func
    def cluster_rows_32(Out: T.Tensor((4, 32), T.float4_e2m1fn)):
        with T.Kernel(2, threads=128, cluster_dims=(2, 1, 1)) as bx:
            src = T.alloc_shared((4, 64), T.float4_e2m1fn)
            dst = T.alloc_shared((4, 64), T.float4_e2m1fn)
            mbar = T.alloc_barrier(1)
            T.copy_cluster(src[0:4, 0:32], dst[0:4, 0:32], dst_block=1, remote_barrier=mbar[0])
            T.copy(dst[0:4, 0:32], Out[0:4, 0:32])

    art_32 = tl.lower(cluster_rows_32, target=SM90)
    assert "tma_store_cluster" in art_32.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()
