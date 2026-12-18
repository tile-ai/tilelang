"""Regression tests for CUDA 64-bit integer to float16/bfloat16 casts (issue #3936)."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing

_INT64_VALUES = [
    0,
    1,
    -1,
    42,
    -42,
    # float16 ties and overflow boundary
    2048,
    2049,
    2050,
    2051,
    -2049,
    -2051,
    65504,
    65519,
    65520,
    -65519,
    -65520,
    65536,
    -65536,
    # bfloat16 ties and double-rounding witnesses (beyond float32 24-bit significand)
    (1 << 30) + (1 << 22) - 1,
    (1 << 30) + (1 << 22),
    (1 << 30) + (1 << 22) + 1,
    (1 << 30) + 3 * (1 << 22) - 1,
    (1 << 30) + 3 * (1 << 22),
    (1 << 30) + 3 * (1 << 22) + 1,
    -((1 << 30) + (1 << 22) - 1),
    -((1 << 30) + (1 << 22)),
    -((1 << 30) + (1 << 22) + 1),
    # bfloat16 double-rounding witnesses beyond float64 53-bit significand
    (1 << 62) + (1 << 54) + 1,
    (1 << 62) + 3 * (1 << 54) - 1,
    -((1 << 62) + (1 << 54) + 1),
    # signed 64-bit extremes
    (1 << 63) - 1,
    -(1 << 63) + 1,
    -(1 << 63),
]

_UINT64_VALUES = [
    0,
    1,
    42,
    # float16 ties and overflow boundary
    2048,
    2049,
    2051,
    65504,
    65519,
    65520,
    65536,
    # bfloat16 ties and double-rounding witnesses
    (1 << 30) + (1 << 22) - 1,
    (1 << 30) + (1 << 22),
    (1 << 30) + (1 << 22) + 1,
    (1 << 30) + 3 * (1 << 22) - 1,
    (1 << 62) + (1 << 54) + 1,
    (1 << 63),
    (1 << 63) + (1 << 55),
    (1 << 63) + (1 << 55) + 1,
    (1 << 63) + 3 * (1 << 55) - 1,
    (1 << 64) - 1,
]


def _int_to_ieee754_rn_bits(val: int, exp_bits: int, frac_bits: int) -> int:
    """Return exact IEEE-754 round-to-nearest-even encoding bits for a Python int."""
    if val == 0:
        return 0
    sign = 1 if val < 0 else 0
    mag = -val if sign else val
    msb = mag.bit_length() - 1
    sig_bits = frac_bits + 1
    if msb >= sig_bits:
        shift = msb - frac_bits
        quot, rem = divmod(mag, 1 << shift)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (quot & 1)):
            quot += 1
            if quot == (1 << sig_bits):
                quot >>= 1
                msb += 1
        mant = quot - (1 << frac_bits)
    else:
        mant = (mag << (frac_bits - msb)) - (1 << frac_bits)
    bias = (1 << (exp_bits - 1)) - 1
    max_exp = (1 << exp_bits) - 1
    exp = msb + bias
    if exp >= max_exp:
        return (sign << (exp_bits + frac_bits)) | (max_exp << frac_bits)
    return (sign << (exp_bits + frac_bits)) | (exp << frac_bits) | mant


def _expected_bits(values: list[int], dst_dtype: str) -> list[int]:
    exp_bits, frac_bits = (5, 10) if dst_dtype == "float16" else (8, 7)
    return [_int_to_ieee754_rn_bits(v, exp_bits, frac_bits) for v in values]


def _make_scalar_cast_kernel(src_dtype: str, dst_dtype: str, n: int):
    @T.prim_func
    def main(X: T.Tensor((n,), src_dtype), O: T.Tensor((n,), dst_dtype)):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(n):
                O[i] = T.cast(X[i], dst_dtype)

    return tilelang.compile(main, target="cuda")


def _make_copy_cast_kernel(src_dtype: str, dst_dtype: str, n: int):
    @T.prim_func
    def main(X: T.Tensor((n,), src_dtype), O: T.Tensor((n,), dst_dtype)):
        with T.Kernel(1, threads=128):
            T.copy(X, O)

    return tilelang.compile(main, target="cuda")


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("src_dtype", ["int64", "uint64"])
@pytest.mark.parametrize("dst_dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("vectorized", [False, True])
def test_int64_to_f16_bf16_cast(src_dtype: str, dst_dtype: str, vectorized: bool):
    if src_dtype == "uint64" and not hasattr(torch, "uint64"):
        pytest.skip("torch.uint64 is unavailable")

    values = _INT64_VALUES if src_dtype == "int64" else _UINT64_VALUES
    n = 256 if vectorized else 128
    padded = values + [0] * (n - len(values))

    torch_src = getattr(torch, src_dtype)
    torch_dst = getattr(torch, dst_dtype)
    x = torch.tensor(padded, dtype=torch_src, device="cuda")
    out = torch.empty(n, dtype=torch_dst, device="cuda")

    kernel = _make_copy_cast_kernel(src_dtype, dst_dtype, n) if vectorized else _make_scalar_cast_kernel(src_dtype, dst_dtype, n)
    kernel(x, out)

    got = [b & 0xFFFF for b in out.view(torch.int16).cpu().tolist()[: len(values)]]
    expected = _expected_bits(values, dst_dtype)
    assert got == expected


if __name__ == "__main__":
    tilelang.testing.main()
