"""LayoutInference must compare a fragment's thread mapping when it checks a new
proposal against a layout the buffer already has (for example one given by
T.annotate_layout).

An annotation for a T.gemm accumulator with the same register index as T.gemm's
layout but a different thread mapping used to be accepted: T.gemm kept writing
the registers in its own thread mapping while T.copy read them in the
annotated one, so the kernel stored the result to permuted addresses.
"""

import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
import tvm_ffi
from tilelang import tvm
from tilelang.layout import Fragment

M = N = K = 256
BM, BN, BK, THREADS = 64, 64, 32, 128

# The tests lower for a CUDA target and generate CUDA source, which needs the
# CUDA codegen of a USE_CUDA=ON build; a GPU is not needed.
pytestmark = pytest.mark.skipif(
    tvm.get_global_func("target.build.tilelang_cuda_without_compile", allow_missing=True) is None,
    reason="CUDA codegen is not enabled",
)


def _make_kernel(annotation=None):
    @T.prim_func
    def main(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=THREADS) as (bx, by):
            A_s = T.alloc_shared((BM, BK), T.float16)
            B_s = T.alloc_shared((BK, BN), T.float16)
            C_l = T.alloc_fragment((BM, BN), T.float32)
            if annotation is not None:
                T.annotate_layout({C_l: annotation})
            T.clear(C_l)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(A[by * BM, k * BK], A_s)
                T.copy(B[k * BK, bx * BN], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * BM, bx * BN])

    return main


def _index_mma(i, j):
    # The register index T.gemm uses for C_l in this configuration (sm_80, 4 warps).
    return tvm_ffi.Array([i % 32 // 16 * 16 + j % 32 // 8 * 4 + i % 16 // 8 * 2 + j % 2])


def _thread_mma(i, j):
    return j // 32 * 64 + i // 32 * 32 + i % 8 * 4 + j % 8 // 2


def _thread_lane_permuted(i, j):
    # Same warp as _thread_mma; the lanes inside the warp are permuted.
    return j // 32 * 64 + i // 32 * 32 + j % 8 // 2 * 8 + i % 8


def _lower(annotation=None):
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    with target:
        return tilelang.lower(_make_kernel(annotation), target=target, enable_device_compile=False).kernel_source


def test_reject_accumulator_annotation_differing_only_in_thread_mapping():
    annotation = Fragment([BM, BN], forward_thread_fn=_thread_lane_permuted, forward_index_fn=_index_mma)
    with pytest.raises(Exception, match="Get different layout for C_l"):
        _lower(annotation)


def test_accept_accumulator_annotation_equal_to_gemm_layout():
    annotation = Fragment([BM, BN], forward_thread_fn=_thread_mma, forward_index_fn=_index_mma)
    assert _lower(annotation) == _lower()


if __name__ == "__main__":
    tilelang.testing.main()
