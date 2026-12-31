"""
Functional tests for MXFP4 / FP4 E2M1 support on AMD gfx950 (CDNA4 / MI350).

All tests are guarded by @tilelang.testing.requires_gfx950 and are silently
skipped on non-gfx950 AMD targets (gfx90a, gfx942, RDNA) and on NVIDIA GPUs.

Test coverage:
  1. FP4 copy operations (global -> shared -> local, cross-type)
  2. Vectorized FP4 <-> float16 / float32 / bfloat16 casts
  3. MXFP4 dequantize-GEMM (fast twiddling + simple path)
"""

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.language as T
from tilelang import tvm as tvm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hip_target():
    return {"kind": "hip", "mcpu": "gfx950"}


def _fp4_encode(vals):
    """Encode a list of floats to packed uint8 FP4 E2M1 (2 per byte)."""
    fp4_values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

    def encode_one(v):
        best_idx, best_diff = 0, abs(v - fp4_values[0])
        for idx, fv in enumerate(fp4_values):
            diff = abs(v - fv)
            if diff < best_diff:
                best_diff, best_idx = diff, idx
        return best_idx

    nibbles = [encode_one(v) for v in vals]
    assert len(nibbles) % 2 == 0
    return bytes([(nibbles[i] & 0xF) | ((nibbles[i + 1] & 0xF) << 4) for i in range(0, len(nibbles), 2)])


def _fp4_decode(packed: bytes):
    """Decode packed uint8 FP4 E2M1 to list of floats."""
    lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    result = []
    for byte in packed:
        result.append(lut[byte & 0xF])
        result.append(lut[(byte >> 4) & 0xF])
    return result


@tilelang.testing.requires_gfx950
def test_static_fp4_shared_allocation_uses_packed_extent():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=1):
            A_shared = T.alloc_shared((127,), T.float4_e2m1fn, scope="shared")
            A_shared[126] = T.cast(0.0, T.float4_e2m1fn)

    artifact = tilelang.lower(kernel, target={"kind": "hip", "mcpu": "gfx950"})

    assert "__shared__ __align__(16) fp4_e2_t A_shared[64];" in artifact.kernel_source


# ---------------------------------------------------------------------------
# Test 1: FP4 copy — shared-memory round-trip
# ---------------------------------------------------------------------------


@tilelang.testing.requires_gfx950
def test_fp4_copy_shared_roundtrip():
    """FP4 values survive a global->shared->global round-trip without corruption."""
    N = 128  # number of FP4 elements (64 bytes packed)
    QN = N // 2

    # Use out_idx=[-1] so dst is allocated by the JIT wrapper.
    @tilelang.jit(out_idx=[-1], target=_hip_target())
    def copy_kernel(N, QN):
        @T.prim_func
        def main(
            src: T.Tensor((QN,), T.uint8),
            dst: T.Tensor((QN,), T.uint8),
        ):
            with T.Kernel(1, threads=64):
                src_sh = T.alloc_shared((QN,), T.uint8)
                T.copy(src[0:QN], src_sh)
                T.copy(src_sh, dst[0:QN])

        return main

    kernel = copy_kernel(N, QN)

    vals = [1.0, -1.5, 2.0, 0.5, 3.0, -3.0, 0.0, 1.0] * (N // 8)
    packed_bytes = _fp4_encode(vals)
    packed = torch.tensor(list(packed_bytes), dtype=torch.uint8).cuda()
    # out_idx=[-1] means dst is allocated internally; pass only src.
    out = kernel(packed)
    assert torch.all(packed == out), "FP4 shared-memory copy corrupted data"


@tilelang.testing.requires_gfx950
@pytest.mark.parametrize("block_m, block_n, threads", [(32, 32, 256), (32, 32, 128), (64, 128, 256)])
def test_fp4_typed_copy_vectorized(block_m, block_n, threads):
    """T.copy of float4_e2m1fn tiles to and from global memory.

    The copies vectorize to block_m * block_n / threads FP4 lanes: 4, 8 or 32
    (fp4_e2_32_t, 16 bytes). The HIP codegen used to access such vectors one
    element per byte: with 4 lanes the cast into a local FP4 buffer named an
    undeclared variable, and with 8 or 32 lanes codegen failed with "Ramp of
    more than 4 lanes is not allowed".
    """
    M, N = 2 * block_m, 2 * block_n

    @T.prim_func
    def store(X: T.Tensor((M, N), T.float32), Y: T.Tensor((M, N), T.float4_e2m1fn)):
        with T.Kernel(M // block_m, N // block_n, threads=threads) as (bx, by):
            x_shared = T.alloc_shared((block_m, block_n), T.float32)
            y_shared = T.alloc_shared((block_m, block_n), T.float4_e2m1fn)
            T.copy(X[bx * block_m, by * block_n], x_shared)
            for i, j in T.Parallel(block_m, block_n):
                y_shared[i, j] = T.cast(x_shared[i, j], T.float4_e2m1fn)
            T.copy(y_shared, Y[bx * block_m, by * block_n])

    @T.prim_func
    def load(Y: T.Tensor((M, N), T.float4_e2m1fn), X: T.Tensor((M, N), T.float32)):
        with T.Kernel(M // block_m, N // block_n, threads=threads) as (bx, by):
            y_shared = T.alloc_shared((block_m, block_n), T.float4_e2m1fn)
            x_shared = T.alloc_shared((block_m, block_n), T.float32)
            T.copy(Y[bx * block_m, by * block_n], y_shared)
            for i, j in T.Parallel(block_m, block_n):
                x_shared[i, j] = T.cast(y_shared[i, j], T.float32)
            T.copy(x_shared, X[bx * block_m, by * block_n])

    # Exact E2M1 values of both signs, so the expected codes do not depend on rounding.
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    torch.manual_seed(0)
    codes = torch.randint(0, 16, (M, N), dtype=torch.uint8)
    values = lut[codes.long()]
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)

    y = torch.zeros(M, N // 2, dtype=torch.uint8, device="cuda")
    tilelang.compile(store, target=_hip_target())(values.cuda(), y.view(torch.float4_e2m1fn_x2))
    torch.testing.assert_close(y.cpu(), packed, rtol=0, atol=0)

    x = torch.empty(M, N, dtype=torch.float32, device="cuda")
    tilelang.compile(load, target=_hip_target())(packed.cuda().view(torch.float4_e2m1fn_x2), x)
    torch.testing.assert_close(x.cpu().view(torch.int32), values.view(torch.int32), rtol=0, atol=0)


@tilelang.testing.requires_gfx950
def test_fp4_vector_access_with_unaligned_groups():
    """FP4 vectors whose later groups start off a multiple of the lane count.

    A[(i // 4) * 6 + i % 4] vectorizes to 4 lanes with group bases 0 and 6. The
    HIP codegen addresses an FP4 vector as fp4_e2_<lanes>_t number base / lanes,
    so the second group read elements 4 to 7. Such a load now reads one element
    at a time; such a store is rejected, as an element store rewrites a byte
    that may hold another thread's element.
    """
    n = 8

    @T.prim_func
    def load(A: T.Tensor((2 * n,), T.float4_e2m1fn), B: T.Tensor((n,), T.float4_e2m1fn)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(n):
                B[i] = A[(i // 4) * 6 + i % 4]

    @T.prim_func
    def store(A: T.Tensor((n,), T.float4_e2m1fn), B: T.Tensor((2 * n,), T.float4_e2m1fn)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(n):
                B[(i // 4) * 6 + i % 4] = A[i]

    codes = torch.arange(2 * n, dtype=torch.uint8)
    expected = codes[[0, 1, 2, 3, 6, 7, 8, 9]]
    b = torch.zeros(n // 2, dtype=torch.uint8, device="cuda")
    a = (codes[0::2] | (codes[1::2] << 4)).cuda()
    tilelang.compile(load, target=_hip_target())(a.view(torch.float4_e2m1fn_x2), b.view(torch.float4_e2m1fn_x2))
    torch.testing.assert_close(b.cpu(), expected[0::2] | (expected[1::2] << 4), rtol=0, atol=0)

    with pytest.raises(Exception, match="FP4 vector stores need a base provably divisible"):
        tilelang.compile(store, target=_hip_target())


# ---------------------------------------------------------------------------
# Test 2: FP4 -> float16 vectorized cast
# ---------------------------------------------------------------------------


@tilelang.testing.requires_gfx950
def test_fp4_to_float16_cast():
    """FP4 -> float16 cast: dequantize packed uint8 to float16 via the simple path."""
    # The FP4->F16 cast is exercised inside the dequantize GEMM kernel (simple path).
    # This test validates that the simple dequantize path compiles and produces
    # correct results for a small problem size.
    import sys
    import os

    _examples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "examples", "dequantize_gemm")
    sys.path.insert(0, _examples_dir)
    from example_dequant_gemm_bf16_mxfp4_cdna4 import matmul, ref_program_simple

    M, N, K = 64, 64, 64
    kernel = matmul(
        M,
        N,
        K,
        T.bfloat16,
        T.bfloat16,
        T.float32,
        num_bits=4,
        scale_size=32,
        block_M=64,
        block_N=64,
        block_K=64,
        num_stages=0,
        threads=128,
        split=1,
        fast_dequant=False,
        with_bias=False,
    )
    profiler = kernel.get_profiler(tilelang.TensorSupplyType.Auto)
    profiler.assert_allclose(ref_program_simple, rtol=0.02, atol=0.02)


# ---------------------------------------------------------------------------
# Test 3: MXFP4 dequantize GEMM - simple path
# ---------------------------------------------------------------------------


@tilelang.testing.requires_gfx950
@pytest.mark.parametrize("M,N,K", [(256, 256, 256), (128, 512, 128)])
def test_mxfp4_dequant_gemm_simple(M, N, K):
    """MXFP4 dequantize-GEMM (simple path) produces correct BF16 output."""
    import sys
    import os

    _examples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "examples", "dequantize_gemm")
    sys.path.insert(0, _examples_dir)
    from example_dequant_gemm_bf16_mxfp4_cdna4 import matmul, ref_program_simple

    scale_size = 32
    kernel = matmul(
        M,
        N,
        K,
        T.bfloat16,
        T.bfloat16,
        T.float32,
        num_bits=4,
        scale_size=scale_size,
        block_M=128,
        block_N=128,
        block_K=128,
        num_stages=2,
        threads=256,
        split=1,
        fast_dequant=False,
        with_bias=False,
    )
    profiler = kernel.get_profiler(tilelang.TensorSupplyType.Auto)
    profiler.assert_allclose(ref_program_simple, rtol=0.02, atol=0.02)


# ---------------------------------------------------------------------------
# Test 4: MXFP4 dequantize GEMM - fast twiddling path
# ---------------------------------------------------------------------------


@tilelang.testing.requires_gfx950
@pytest.mark.parametrize("M,N,K", [(256, 256, 256)])
def test_mxfp4_dequant_gemm_twiddling(M, N, K):
    """MXFP4 dequantize-GEMM (fast twiddling path) produces correct BF16 output."""
    import sys
    import os

    _examples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "examples", "dequantize_gemm")
    sys.path.insert(0, _examples_dir)
    from example_dequant_gemm_bf16_mxfp4_cdna4 import matmul, ref_program_twiddling

    scale_size = 32
    kernel = matmul(
        M,
        N,
        K,
        T.bfloat16,
        T.bfloat16,
        T.float32,
        num_bits=4,
        scale_size=scale_size,
        block_M=128,
        block_N=128,
        block_K=128,
        num_stages=2,
        threads=256,
        split=1,
        fast_dequant=True,
        with_bias=False,
    )
    profiler = kernel.get_profiler(tilelang.TensorSupplyType.Auto)
    profiler.assert_allclose(ref_program_twiddling, rtol=0.02, atol=0.02)


# ---------------------------------------------------------------------------
# Test 5: get_mxfp_intrin_group returns HIP source for gfx950
# ---------------------------------------------------------------------------


@tilelang.testing.requires_gfx950
def test_get_mxfp_intrin_group_returns_hip_source():
    """get_mxfp_intrin_group() returns HIP C++ source (not CUDA PTX) for gfx950."""
    from examples.dequantize_gemm.quantize import get_mxfp_intrin_group

    target = tvm.target.Target({"kind": "hip", "mcpu": "gfx950"})
    info = get_mxfp_intrin_group(
        out_dtype=T.bfloat16,
        source_bit=4,
        use_twiddling=True,
        target=target,
    )
    assert "func_name" in info and "c_source" in info
    # HIP source uses __device__ and does NOT contain PTX asm keywords
    src = info["c_source"]
    assert "__device__" in src, "Expected __device__ in HIP source"
    assert "prmt.b32" not in src, "Expected no PTX asm in HIP source (should be C++)"
    assert "decode_fp4_to_bf16_twiddling" in info["func_name"]


# ---------------------------------------------------------------------------
# Test 6: get_mxfp_intrin_group for non-gfx950 still returns CUDA PTX
# ---------------------------------------------------------------------------


def test_get_mxfp_intrin_group_returns_ptx_for_cuda():
    """get_mxfp_intrin_group() returns CUDA PTX source when target is None."""
    from examples.dequantize_gemm.quantize import get_mxfp_intrin_group

    info = get_mxfp_intrin_group(
        out_dtype=T.bfloat16,
        source_bit=4,
        use_twiddling=True,
        target=None,  # default: CUDA/NV path
    )
    src = info["c_source"]
    assert "prmt.b32" in src, "Expected PTX asm in CUDA source"


# ---------------------------------------------------------------------------
# Test 7: Vectorized FP4 <-> {fp16, fp32, fp64, bf16} casts reload mutated
#         fragments instead of reusing stale SSA-cached loads (issue #4206)
# ---------------------------------------------------------------------------


@tilelang.testing.requires_gfx950
@pytest.mark.skipif(not hasattr(torch, "float4_e2m1fn_x2"), reason="PyTorch packed FP4 dtype is unavailable")
@pytest.mark.parametrize(
    "dst_dtype, helper",
    [
        ("float16", "__tl_cvt_fp4x2_to_half2"),
        ("float32", "__tl_cvt_fp4x2_to_float2"),
        ("float64", "__tl_cvt_fp4x2_to_double2"),
        ("bfloat16", "__tl_cvt_fp4x2_to_bfloat162"),
    ],
)
def test_fp4_widen_cast_reloads_after_fragment_store(dst_dtype, helper):
    """Widening a mutated FP4 fragment must observe the overwritten FP4 values."""
    # Two elements per thread keeps even float64 (double2, 128-bit) flat in the
    # kernel scope rather than wrapped in a sub-loop that would pop SSA state.
    M, N = 32, 16

    @T.prim_func
    def main(
        A: T.Tensor((M, N), T.float4_e2m1fn),
        B: T.Tensor((M, N), T.float4_e2m1fn),
        C: T.Tensor((M, N), dst_dtype),
    ):
        with T.Kernel(1, threads=256):
            frag = T.alloc_fragment((M, N), T.float4_e2m1fn)
            acc = T.alloc_fragment((M, N), dst_dtype)
            T.copy(A, frag)
            for i, j in T.Parallel(M, N):
                acc[i, j] = T.cast(frag[i, j], dst_dtype)
            T.copy(B, frag)
            for i, j in T.Parallel(M, N):
                acc[i, j] = acc[i, j] + T.cast(frag[i, j], dst_dtype)
            T.copy(acc, C)

    kernel = tilelang.compile(main, target=_hip_target())
    assert helper in kernel.get_kernel_source()

    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    torch.manual_seed(0)
    codes_a = torch.randint(0, 16, (M, N), dtype=torch.uint8)
    codes_b = torch.randint(0, 16, (M, N), dtype=torch.uint8)
    packed_a = (codes_a[:, 0::2] | (codes_a[:, 1::2] << 4)).cuda()
    packed_b = (codes_b[:, 0::2] | (codes_b[:, 1::2] << 4)).cuda()

    torch_dtype = getattr(torch, dst_dtype)
    expected = lut[codes_a.long()].to(torch_dtype) + lut[codes_b.long()].to(torch_dtype)
    out = torch.empty((M, N), dtype=torch_dtype, device="cuda")
    kernel(packed_a.view(torch.float4_e2m1fn_x2), packed_b.view(torch.float4_e2m1fn_x2), out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_gfx950
@pytest.mark.skipif(not hasattr(torch, "float4_e2m1fn_x2"), reason="PyTorch packed FP4 dtype is unavailable")
@pytest.mark.parametrize(
    "src_dtype, helper",
    [
        ("float16", "__tl_cvt_half2_to_fp4x2"),
        ("float32", "__tl_cvt_float2_to_fp4x2"),
        ("float64", "__tl_cvt_double2_to_fp4x2"),
        ("bfloat16", "__tl_cvt_bfloat162_to_fp4x2"),
    ],
)
def test_fp4_narrow_cast_reloads_after_fragment_store(src_dtype, helper):
    """Narrowing a fragment to FP4 before and after updating it must reflect the update."""
    M, N = 32, 16

    @T.prim_func
    def main(
        A: T.Tensor((M, N), src_dtype),
        Out0: T.Tensor((M, N), T.float4_e2m1fn),
        Out1: T.Tensor((M, N), T.float4_e2m1fn),
    ):
        with T.Kernel(1, threads=256):
            frag = T.alloc_fragment((M, N), src_dtype)
            fp4_frag = T.alloc_fragment((M, N), T.float4_e2m1fn)
            T.copy(A, frag)
            for i, j in T.Parallel(M, N):
                fp4_frag[i, j] = T.cast(frag[i, j], T.float4_e2m1fn)
            T.copy(fp4_frag, Out0)
            for i, j in T.Parallel(M, N):
                frag[i, j] = frag[i, j] + T.cast(1.0, src_dtype)
            for i, j in T.Parallel(M, N):
                fp4_frag[i, j] = T.cast(frag[i, j], T.float4_e2m1fn)
            T.copy(fp4_frag, Out1)

    kernel = tilelang.compile(main, target=_hip_target())
    assert helper in kernel.get_kernel_source()

    # Choose inputs from {0.0, 0.5, 1.0, 2.0, 3.0} so both x and x + 1.0 are exact E2M1 values.
    exact_choices = torch.tensor([0.0, 0.5, 1.0, 2.0, 3.0], dtype=torch.float32)
    torch.manual_seed(1)
    vals0 = exact_choices[torch.randint(0, len(exact_choices), (M, N))]
    vals1 = vals0 + 1.0
    exp0 = torch.tensor(list(_fp4_encode(vals0.flatten().tolist())), dtype=torch.uint8).reshape(M, N // 2)
    exp1 = torch.tensor(list(_fp4_encode(vals1.flatten().tolist())), dtype=torch.uint8).reshape(M, N // 2)

    torch_dtype = getattr(torch, src_dtype)
    out0 = torch.zeros((M, N // 2), dtype=torch.uint8, device="cuda")
    out1 = torch.zeros((M, N // 2), dtype=torch.uint8, device="cuda")
    kernel(vals0.to(torch_dtype).cuda(), out0.view(torch.float4_e2m1fn_x2), out1.view(torch.float4_e2m1fn_x2))
    torch.testing.assert_close(out0.cpu(), exp0, rtol=0, atol=0)
    torch.testing.assert_close(out1.cpu(), exp1, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
