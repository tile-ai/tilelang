import pytest

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.cuda.intrinsics.macro.mma_sm90_macro_generator import TensorCoreIntrinEmitterSM90
from tilelang.cuda.op.gemm.gemm_mma import GemmMMA
from tilelang.cuda.op.gemm.gemm_mma_sm90 import GemmMMASm90
from tilelang.tileop.gemm.registry import resolve_gemm_impl


def test_sm90_uses_sm90_mma_gemm_impl():
    Target = tvm.target.Target

    assert resolve_gemm_impl("cuda.mma", Target({"kind": "cuda", "arch": "sm_90"})) is GemmMMASm90
    assert resolve_gemm_impl("cuda.mma", Target({"kind": "cuda", "arch": "sm_90a"})) is GemmMMASm90
    assert resolve_gemm_impl("cuda.mma", Target({"kind": "cuda", "arch": "sm_80"})) is GemmMMA
    assert resolve_gemm_impl("cuda.mma", Target({"kind": "cuda", "arch": "sm_89"})) is GemmMMA


def test_sm90_fp64_emitter_uses_m16n8k8_shape():
    emitter = TensorCoreIntrinEmitterSM90(
        a_dtype=T.float64,
        b_dtype=T.float64,
        accum_dtype=T.float64,
        a_transposed=False,
        b_transposed=False,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=16,
    )

    assert emitter.mma_prefix == "m16n8k8"
    assert emitter.micro_size_x == 16
    assert emitter.micro_size_y == 16
    assert emitter.micro_size_k == 8
    assert emitter.local_size_a == 4
    assert emitter.local_size_b == 4
    assert emitter.local_size_out == 8
    assert emitter.warp_rows == 2
    assert emitter.warp_cols == 2
    assert not emitter._use_fp64_store_index_map()


def test_sm90_fp64_emitter_falls_back_to_m16n8k4_and_n8():
    emitter = TensorCoreIntrinEmitterSM90(
        a_dtype=T.float64,
        b_dtype=T.float64,
        accum_dtype=T.float64,
        a_transposed=False,
        b_transposed=False,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=8,
        chunk=12,
    )

    assert emitter.mma_prefix == "m16n8k4"
    assert emitter.micro_size_x == 16
    assert emitter.micro_size_y == 8
    assert emitter.micro_size_k == 4
    assert emitter.local_size_a == 2
    assert emitter.local_size_b == 1
    assert emitter.local_size_out == 4
    assert emitter.warp_rows == 2
    assert emitter.warp_cols == 1
    assert not emitter._use_fp64_store_index_map()


def test_sm90_non_fp64_emitter_keeps_standard_shapes():
    emitter = TensorCoreIntrinEmitterSM90(
        a_dtype=T.float16,
        b_dtype=T.float16,
        accum_dtype=T.float32,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=2,
        block_col_warps=2,
        warp_row_tiles=32,
        warp_col_tiles=32,
        chunk=32,
    )

    assert emitter.mma_prefix == "m16n8k16"
    assert emitter.micro_size_x == 16
    assert emitter.micro_size_y == 16
    assert emitter.micro_size_k == 16


def _make_fp64_gemm_kernel(M, N, K, block_M, block_N, block_K, trans_A=False, trans_B=False, threads=128, reg_a=False, reg_b=False):
    shape_A = (K, M) if trans_A else (M, K)
    shape_B = (N, K) if trans_B else (K, N)

    @T.prim_func
    def main(A: T.Tensor(shape_A, "float64"), B: T.Tensor(shape_B, "float64"), C: T.Tensor((M, N), "float64")):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_K, block_M) if trans_A else (block_M, block_K), "float64")
            B_shared = T.alloc_shared((block_N, block_K) if trans_B else (block_K, block_N), "float64")
            C_local = T.alloc_fragment((block_M, block_N), "float64")
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                if trans_A:
                    T.copy(A[ko * block_K, by * block_M], A_shared)
                else:
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                if trans_B:
                    T.copy(B[bx * block_N, ko * block_K], B_shared)
                else:
                    T.copy(B[ko * block_K, bx * block_N], B_shared)
                if reg_a and reg_b:
                    A_frag = T.alloc_fragment(A_shared.shape, "float64")
                    B_frag = T.alloc_fragment(B_shared.shape, "float64")
                    T.copy(A_shared, A_frag)
                    T.copy(B_shared, B_frag)
                    T.gemm(A_frag, B_frag, C_local, transpose_A=trans_A, transpose_B=trans_B)
                elif reg_a:
                    A_frag = T.alloc_fragment(A_shared.shape, "float64")
                    T.copy(A_shared, A_frag)
                    T.gemm(A_frag, B_shared, C_local, transpose_A=trans_A, transpose_B=trans_B)
                elif reg_b:
                    B_frag = T.alloc_fragment(B_shared.shape, "float64")
                    T.copy(B_shared, B_frag)
                    T.gemm(A_shared, B_frag, C_local, transpose_A=trans_A, transpose_B=trans_B)
                else:
                    T.gemm(A_shared, B_shared, C_local, transpose_A=trans_A, transpose_B=trans_B)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    "arch,block_k,expected_mnk",
    [
        ("sm_90", 16, "16, 8, 8"),
        ("sm_90", 4, "16, 8, 4"),
        ("sm_80", 16, "8, 8, 4"),
    ],
)
def test_sm90_fp64_codegen_selects_expected_dmma_atom(arch, block_k, expected_mnk):
    target = tvm.target.Target({"kind": "cuda", "arch": arch})
    func = _make_fp64_gemm_kernel(64, 64, block_k * 2, 64, 64, block_k)
    with target, tvm.transform.PassContext(config={"tl.disable_warp_specialized": True}):
        lowered = tilelang.lower(func, target=target)
    expected = f"tl::mma_sync<tl::DataType::kFloat64, tl::DataType::kFloat64, tl::DataType::kFloat64, {expected_mnk}"
    assert expected in lowered.kernel_source


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
@pytest.mark.parametrize(
    "block_M,block_N,block_K,trans_A,trans_B,reg_a,reg_b",
    [
        (64, 64, 16, False, False, False, False),
        (64, 64, 16, False, True, False, False),
        (64, 64, 16, True, False, False, False),
        (64, 64, 16, True, True, False, False),
        (64, 16, 16, False, False, False, False),
        (64, 64, 4, False, False, False, False),
        (64, 64, 16, False, False, True, False),
        (64, 64, 16, False, False, False, True),
        (64, 64, 16, False, False, True, True),
    ],
)
def test_sm90_fp64_gemm_runs_correctly(block_M, block_N, block_K, trans_A, trans_B, reg_a, reg_b):
    import torch

    M, N, K = 128, max(64, block_N * 2), max(block_K * 3, 12)
    func = _make_fp64_gemm_kernel(M, N, K, block_M, block_N, block_K, trans_A=trans_A, trans_B=trans_B, reg_a=reg_a, reg_b=reg_b)
    kernel = tilelang.compile(func, out_idx=[-1], target="cuda", pass_configs={"tl.disable_warp_specialized": True})

    shape_A = (K, M) if trans_A else (M, K)
    shape_B = (N, K) if trans_B else (K, N)
    torch.manual_seed(0)
    a = torch.randn(*shape_A, device="cuda", dtype=torch.float64)
    b = torch.randn(*shape_B, device="cuda", dtype=torch.float64)
    out = kernel(a, b)
    ref = (a.T if trans_A else a) @ (b.T if trans_B else b)
    torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    tilelang.testing.main()
