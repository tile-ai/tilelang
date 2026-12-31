"""NPU regressions for PTO Parallel bit operations."""

import pytest
import torch
import torch_npu  # noqa: F401

import tilelang
import tilelang.ascend.language as T

from test_pto_parallel_pack import (
    reinterpret_kernel,
    right_shift_kernel,
    scale_bits_kernel,
    scale_pack_kernel,
    uint32_bitwise_kernel,
    uniform_bits,
    varying_shift_kernel,
)
from test_simtvf_local_integer_storage_run import npu as _npu

npu = _npu


def _run(name, func, args, expected, device, *, compare_bits=False):
    kernel = tilelang.compile(func, target="pto")
    device_args = [arg.to(device) for arg in args]
    kernel(*device_args)
    torch.npu.synchronize()
    actual = device_args[-1].cpu()
    if compare_bits:
        actual, expected = actual.view(torch.int32), expected.view(torch.int32)
    assert torch.equal(actual, expected), name


@pytest.mark.pto
@pytest.mark.parametrize("extent", [256, 150])
def test_unsigned_exponent_decodes_each_fp32_bit_pattern(extent, npu):
    encodings = torch.arange(256, dtype=torch.int32)
    output = torch.full((256,), -23.0, dtype=torch.float32)
    expected = output.clone()
    expected.view(torch.int32)[:extent] = encodings[:extent] << 23
    _run(f"pack_exponent_{extent}", scale_bits_kernel(extent), [encodings.to(torch.uint8), output], expected, npu, compare_bits=True)


@pytest.mark.pto
@pytest.mark.parametrize("bits", [16, 32])
def test_signed_and_unsigned_right_shift_high_bit(bits, npu):
    lanes = 2048 // bits
    values = torch.arange(lanes, dtype=torch.int64) - lanes // 2
    dtype = torch.int16 if bits == 16 else torch.int32
    output = torch.empty((2, lanes), dtype=dtype)
    expected = torch.stack((values >> 3, (values % (1 << bits)) >> 3)).to(dtype)
    _run(f"pack_right_shift_{bits}", right_shift_kernel(bits), [values.to(dtype), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("accumulate_invalid", [True, False], ids=["invalid_bits", "pack_exponents"])
def test_scale_pack_accumulates_two_rows_and_preserves_tail(accumulate_invalid, npu):
    col = torch.arange(128, dtype=torch.int64)
    exponents = torch.stack(((37 + col) % 256, (189 + col * 3) % 256))
    words = exponents << 23
    words[0, 1::2] |= 0x80000000
    words[1] |= col % 17
    output = torch.full((128,), 0x58, dtype=torch.uint32 if accumulate_invalid else torch.uint16)
    expected = output.to(torch.int64)
    if accumulate_invalid:
        expected[:65] |= (words[0, :65] | words[1, :65]) & 0x807FFFFF
    else:
        expected[:65] |= (words[0, :65] >> 23) | ((words[1, :65] >> 23) << 8)
    args = [words.to(torch.uint32), output]
    _run(f"scale_pack_{accumulate_invalid}", scale_pack_kernel(accumulate_invalid), args, expected.to(output.dtype), npu)


@pytest.mark.pto
@pytest.mark.parametrize("dtype,right", [(torch.uint8, False), (torch.int8, True), (torch.uint16, True), (torch.int32, False)])
def test_varying_shift_preserves_tail(dtype, right, npu):
    values = torch.arange(128, dtype=torch.int64) | 0x80
    values = values.to(dtype)
    if dtype == torch.uint16:
        values = (values.to(torch.int64) | 0x8000).to(dtype)
    counts = torch.arange(128, dtype=torch.int64) % 7
    output = torch.full((128,), 43, dtype=dtype)
    expected = output.clone()
    wide = values[:65].to(torch.int64)
    expected[:65] = (wide >> counts[:65] if right else wide << counts[:65]).to(dtype)
    args = [values, counts.to(dtype), output]
    kernel = varying_shift_kernel(str(dtype).removeprefix("torch."), right=right)
    _run(f"pack_varying_shift_{dtype}_{right}", kernel, args, expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("bits", [8, 16, 32])
def test_constant_shift_discards_high_bit_before_right_shift(bits, npu):
    dtype = f"uint{bits}"
    high_bit = 1 << (bits - 1)

    @T.prim_func
    def main(C: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            c = T.alloc_shared((64,), dtype)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    c[i] = (T.cast(high_bit | 3, dtype) << 1) >> 1
            T.copy(c, C)

    output = torch.zeros(64, dtype=getattr(torch, dtype))
    _run("constant_shift", main, [output], torch.full_like(output, 3), npu)


@pytest.mark.pto
def test_reinterpret_constant_bitwise_expression(npu):
    @T.prim_func
    def main(C: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            c = T.alloc_shared((64,), "float32")
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    c[i] = T.reinterpret(~T.uint32(42), "float32")
            T.copy(c, C)

    # The result is a NaN. Check its payload as well as the sign bit.
    expected = torch.full((64,), ~42, dtype=torch.int32).view(torch.float32)
    _run("constant_bitcast", main, [torch.zeros_like(expected)], expected, npu, compare_bits=True)


@pytest.mark.pto
def test_uniform_runtime_shift(npu):
    values = torch.zeros(64, dtype=torch.int32)
    values[:3] = torch.tensor([-40, 3, 0x100], dtype=values.dtype)
    output = torch.empty_like(values)
    expected = torch.full_like(values, ((-40 >> 3) & 15) | 0x100)
    _run("pack_uniform_runtime_shift", uniform_bits, [values, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("src_dtype,dst_dtype,bits", [("uint32", "float32", -0x80000000), ("float32", "uint32", 0x7FC12345)])
def test_uniform_reinterpret_preserves_runtime_bits(src_dtype, dst_dtype, bits, npu):
    lanes = 64
    source = torch.zeros(lanes, dtype=torch.int32)
    source[0] = bits
    source = source.view(getattr(torch, src_dtype))
    output = torch.empty(lanes, dtype=getattr(torch, dst_dtype))
    expected = torch.full((lanes,), bits, dtype=torch.int32).view(output.dtype)
    kernel = reinterpret_kernel(src_dtype, dst_dtype, lanes, uniform=True)
    _run(f"pack_uniform_bitcast_{src_dtype}", kernel, [source, output], expected, npu, compare_bits=dst_dtype == "float32")


@pytest.mark.pto
@pytest.mark.parametrize("uniform", [False, True], ids=["varying", "uniform"])
def test_uint32_bitwise_xor_and_not_preserve_bits_and_tail(uniform, npu):
    values = (torch.arange(128, dtype=torch.int64) * 0x9E3779B9) & 0xFFFFFFFF
    values[:4] = torch.tensor([0x80000000, 0, 0xFFFFFFFF, 0xAAAAAAAA])
    output = torch.full((2, 128), 43, dtype=torch.uint32)
    expected = output.to(torch.int64)
    x = values[:1] if uniform else values[:65]
    expected[0, :65] = (x >> 23) ^ x
    expected[1, :65] = x ^ 0xFFFFFFFF
    _run(f"uint32_bitwise_{uniform}", uint32_bitwise_kernel(uniform), [values.to(output.dtype), output], expected.to(output.dtype), npu)
