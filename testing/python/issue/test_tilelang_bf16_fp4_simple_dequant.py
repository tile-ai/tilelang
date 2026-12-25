import os
import sys

import torch

import tilelang
import tilelang.language as T
import tilelang.testing

_EXAMPLES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "examples",
    "dequantize_gemm",
)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from dequantize_utils import torch_convert
from example_dequant_gemm_bf16_fp4_hopper import matmul, ref_program_simple, tir_u8_to_f4_to_bf16

# Independent OCP FP4 (E2M1) -> bfloat16 bit-pattern lookup table for codes 0x0..0xF.
# Codes 0x0 and 0x8 must decode to +0.0 (0x0000) and -0.0 (0x8000) respectively, and
# subnormals 0x1 and 0x9 must decode to +0.5 (0x3F00) and -0.5 (0xBF00).
_EXPECTED_FP4_E2M1_BF16_BITS = (
    0x0000,  # 0b0000: +0.0
    0x3F00,  # 0b0001: +0.5
    0x3F80,  # 0b0010: +1.0
    0x3FC0,  # 0b0011: +1.5
    0x4000,  # 0b0100: +2.0
    0x4040,  # 0b0101: +3.0
    0x4080,  # 0b0110: +4.0
    0x40C0,  # 0b0111: +6.0
    0x8000,  # 0b1000: -0.0
    0xBF00,  # 0b1001: -0.5
    0xBF80,  # 0b1010: -1.0
    0xBFC0,  # 0b1011: -1.5
    0xC000,  # 0b1100: -2.0
    0xC040,  # 0b1101: -3.0
    0xC080,  # 0b1110: -4.0
    0xC0C0,  # 0b1111: -6.0
)


def _pack_nibbles(codes: list[int]) -> list[int]:
    assert len(codes) % 2 == 0
    return [(codes[i] & 0xF) | ((codes[i + 1] & 0xF) << 4) for i in range(0, len(codes), 2)]


def _expected_scaled_bf16_bits(code: int, scale: int) -> int:
    sign = (code >> 3) & 1
    if (code & 0x7) == 0:
        return sign << 15
    base_bits = _EXPECTED_FP4_E2M1_BF16_BITS[code]
    base_exp = (base_bits >> 7) & 0xFF
    mant = base_bits & 0x7F
    clamped_exp = min(base_exp + scale, 0xFF)
    return (sign << 15) | (clamped_exp << 7) | mant


def test_torch_convert_decodes_all_fp4_e2m1_codes():
    """Verify torch_convert decodes all 16 FP4 E2M1 nibbles including signed zeros."""
    forward_codes = list(range(16))
    swapped_codes = list(reversed(range(16)))
    packed = torch.tensor(
        [_pack_nibbles(forward_codes), _pack_nibbles(swapped_codes)],
        dtype=torch.uint8,
    )

    decoded = torch_convert(packed)
    actual_bits = decoded.view(torch.uint16).tolist()

    expected_forward = [_EXPECTED_FP4_E2M1_BF16_BITS[c] for c in forward_codes]
    expected_swapped = [_EXPECTED_FP4_E2M1_BF16_BITS[c] for c in swapped_codes]
    assert actual_bits[0] == expected_forward
    assert actual_bits[1] == expected_swapped


@tilelang.testing.requires_cuda
def test_tir_u8_to_f4_to_bf16_decodes_all_codes_and_clamps_scale():
    """Verify simple BF16 FP4 decoder produces exact bit patterns across all 16 codes."""
    num_codes = 16
    num_bytes = num_codes // 2

    @T.prim_func
    def decode_kernel(
        packed: T.Tensor((2, num_bytes), T.uint8),
        scale: T.int32,
        out: T.Tensor((2, num_codes), T.bfloat16),
    ):
        with T.Kernel(1, threads=1) as _:
            for r in T.serial(2):
                for j in T.serial(num_codes):
                    out[r, j] = tir_u8_to_f4_to_bf16(
                        4,
                        packed[r, j // 2],
                        j % 2,
                        scale,
                        dtype=T.bfloat16,
                    )

    kernel = tilelang.compile(decode_kernel, target="cuda")
    forward_codes = list(range(16))
    swapped_codes = list(reversed(range(16)))
    packed = torch.tensor(
        [_pack_nibbles(forward_codes), _pack_nibbles(swapped_codes)],
        dtype=torch.uint8,
        device="cuda",
    )
    out = torch.empty((2, num_codes), dtype=torch.bfloat16, device="cuda")

    # Scale=0 (used by simple_dequant_bf16_fp4): bit-exact against independent LUT
    kernel(packed, 0, out)
    actual_bits = out.view(torch.uint16).cpu().tolist()
    assert actual_bits[0] == [_EXPECTED_FP4_E2M1_BF16_BITS[c] for c in forward_codes]
    assert actual_bits[1] == [_EXPECTED_FP4_E2M1_BF16_BITS[c] for c in swapped_codes]

    # Non-zero and saturating scales: signed zeros stay +/-0.0, normal exponents clamp to 0xFF
    for scale in (1, 200):
        kernel(packed, scale, out)
        actual_bits = out.view(torch.uint16).cpu().tolist()
        assert actual_bits[0] == [_expected_scaled_bf16_bits(c, scale) for c in forward_codes]
        assert actual_bits[1] == [_expected_scaled_bf16_bits(c, scale) for c in swapped_codes]


@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_example_bf16_fp4_hopper_simple_dequant_matmul():
    """Exercise simple_dequant_bf16_fp4 end-to-end via matmul(..., fast_dequant=False)."""
    M, N, K = 256, 128, 128
    kernel = matmul(
        M,
        N,
        K,
        T.bfloat16,
        T.bfloat16,
        T.float32,
        num_bits=4,
        fast_dequant=False,
        block_M=256,
        block_N=128,
        block_K=128,
        num_stages=2,
        threads=256,
        split=1,
    )

    codes_row = [i % 16 for i in range(K)]
    packed_row = torch.tensor(_pack_nibbles(codes_row), dtype=torch.uint8, device="cuda")
    qB = packed_row.unsqueeze(0).expand(N, K // 2).contiguous()

    # Identity in the first 128 rows so C[:128, :] = B_dequantized^T
    A = torch.zeros((M, K), dtype=torch.bfloat16, device="cuda")
    A[:K, :K] = torch.eye(K, dtype=torch.bfloat16, device="cuda")

    out = kernel(A, qB)
    expected_row_bf16 = torch.tensor(
        [_EXPECTED_FP4_E2M1_BF16_BITS[c] for c in codes_row],
        dtype=torch.uint16,
        device="cuda",
    ).view(torch.bfloat16)
    expected_B = expected_row_bf16.unsqueeze(0).expand(N, K)
    torch.testing.assert_close(out[:K, :], expected_B.T, rtol=0, atol=0)
    torch.testing.assert_close(out, ref_program_simple(A, qB), rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
