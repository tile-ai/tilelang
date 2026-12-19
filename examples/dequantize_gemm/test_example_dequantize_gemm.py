import pytest
import tilelang.testing
import torch

import example_dequant_gemv_fp16xint4
import example_dequant_gemm_fp4_hopper
import example_dequant_gemm_bf16_mxfp4_hopper
import example_dequant_gemm_w4a8


@tilelang.testing.requires_cuda
def test_example_dequant_gemv_fp16xint4():
    example_dequant_gemv_fp16xint4.main()


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("source_format, expected", [("uint", [2048, 3840, 1024, 2816]), ("int", [-2048, -256, -1024, 768])])
def test_dequant_gemv_scalar_decode(source_format, expected):
    m, n, k = 1, 4, 256
    activations = torch.ones((m, k), device="cuda", dtype=torch.float16)
    # Bytes 0x88, 0xff, 0x08, and 0x7f exercise the sign bit in both positions.
    packed = torch.tensor([-120, -1, 8, 127], device="cuda", dtype=torch.int8).unsqueeze(1).repeat(1, k // 2)
    output = torch.empty((m, n), device="cuda", dtype=torch.float16)
    kernel = example_dequant_gemv_fp16xint4.dequantize_gemv(
        m, n, k, "float16", "float16", "float32", source_format=source_format, fast_decoding=False
    )

    kernel(activations, packed, output)

    torch.testing.assert_close(output, torch.tensor([expected], device=output.device, dtype=output.dtype), rtol=0, atol=0)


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
