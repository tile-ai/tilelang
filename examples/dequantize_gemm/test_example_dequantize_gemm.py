import pytest
import torch

import tilelang.testing
from tilelang import language as T

import example_dequant_gemv_fp16xint4
import example_dequant_gemm_fp4_hopper
import example_dequant_gemm_bf16_mxfp4_hopper
import example_dequant_gemm_w4a8
from quantize import interleave_weight

_IS_CUTEDSL = tilelang.testing.default_target_is_cutedsl()


@tilelang.testing.requires_cuda
def test_example_dequant_gemv_fp16xint4():
    example_dequant_gemv_fp16xint4.main()


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("source_format", ["uint", "int"])
@pytest.mark.parametrize(
    "in_dtype, storage_dtype, num_bits",
    [
        (T.float16, T.int8, 4),
        (T.float16, T.uint8, 4),
        pytest.param(T.int8, T.int8, 4, marks=pytest.mark.skipif(_IS_CUTEDSL, reason="CuTeDSL does not support DP4A")),
        pytest.param(T.float16, T.int8, 1, marks=pytest.mark.skipif(_IS_CUTEDSL, reason="CuTeDSL lacks 1-bit to FP16 decoding")),
    ],
)
def test_dequant_gemv_source_format(source_format, in_dtype, storage_dtype, num_bits):
    # Select each field separately so all 256 byte patterns have exact results.
    M, N, K = 8 // num_bits, 256, 512
    A = torch.eye(M, K, device="cuda", dtype=getattr(torch, in_dtype))
    values = torch.arange(N, device="cuda")
    packed = torch.zeros((N, K * num_bits // 8), device="cuda", dtype=getattr(torch, storage_dtype))
    packed[:, 0] = values
    expected = torch.stack([(values >> shift) & ((1 << num_bits) - 1) for shift in range(0, 8, num_bits)])
    if source_format == "int":
        expected -= 1 << (num_bits - 1)

    out_dtype = T.int32 if in_dtype == T.int8 else T.float16
    for fast_decoding in (False, True):
        kernel = example_dequant_gemv_fp16xint4.dequantize_gemv(
            M,
            N,
            K,
            in_dtype,
            out_dtype,
            out_dtype,
            num_bits=num_bits,
            storage_dtype=storage_dtype,
            source_format=source_format,
            fast_decoding=fast_decoding,
        )
        B = interleave_weight(packed, num_bits, in_dtype).view(packed.dtype) if fast_decoding else packed
        C = torch.empty((M, N), device="cuda", dtype=getattr(torch, out_dtype))
        kernel(A, B, C)
        torch.testing.assert_close(C.float(), expected.float(), rtol=0, atol=0)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("fast_decoding", [False, True])
def test_dequant_gemv_invalid_source_format(fast_decoding):
    with pytest.raises(ValueError, match="source_format"):
        example_dequant_gemv_fp16xint4.dequantize_gemv(
            1, 4, 256, T.float16, T.float16, T.float16, source_format="invalid", fast_decoding=fast_decoding
        )


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_dequant_gemm_fp4_hopper():
    example_dequant_gemm_fp4_hopper.main()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_dequant_gemm_bf16_mxfp4_hopper():
    example_dequant_gemm_bf16_mxfp4_hopper.main()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_dequant_gemm_w4a8():
    example_dequant_gemm_w4a8.main()


if __name__ == "__main__":
    tilelang.testing.main()
