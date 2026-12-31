"""NPU regressions for PTO Parallel integer floor operations."""

import pytest
import torch

import tilelang

from test_pto_parallel_floor import floor_divmod_kernel, nested_block_floor_divmod_kernel
from test_pto_parallel_pack_run import _run, npu as _npu

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize(
    "dtype,divisor,lanes,extent",
    [(dtype, None, 64, 128) for dtype in ("int8", "int16", "int32", "uint8", "uint16", "uint32")]
    + [(dtype, None, 256, 512) for dtype in ("uint8", "uint16", "uint32")]
    + [("int8", None, 256, 480), ("int32", 16, 64, 128), ("int32", 3, 64, 128)],
)
def test_floor_divmod_numerics(dtype, divisor, lanes, extent, npu):
    torch_dtype = getattr(torch, dtype)
    limits = torch.iinfo(torch_dtype)
    if limits.min < 0:
        values = [limits.min, limits.min + 1, -17, -16, -15, -1, 0, 1, 15, 16, 17, limits.max]
        divisors = [1, -1, 3, -3, 16, -16, limits.min, limits.max]
    else:
        high_bit = (limits.max + 1) // 2
        values = [0, 1, 3, high_bit - 1, high_bit, high_bit + 1, limits.max]
        divisors = [1, 2, 3, 17, high_bit - 1, high_bit, high_bit + 1, limits.max]
    if limits.bits == 32:
        values += [-(2**24) - 1, 2**24 + 1] if limits.min < 0 else [2**24 + 1]
    pairs = [(a, b) for a in values for b in divisors if (a, b) != (limits.min, -1)]
    source, rhs = torch.tensor(pairs, dtype=torch.int64).repeat((extent + len(pairs) - 1) // len(pairs), 1)[:extent].T
    if divisor is not None:
        rhs = torch.full_like(rhs, divisor)
    expected = torch.stack((torch.div(source, rhs, rounding_mode="floor"), torch.remainder(source, rhs))).to(torch_dtype)
    output = torch.empty_like(expected)
    tail_padding = -extent % lanes
    if tail_padding:
        source = torch.nn.functional.pad(source, (0, tail_padding), value=0)
        rhs = torch.nn.functional.pad(rhs, (0, tail_padding), value=1)
    args = [source.to(torch_dtype).contiguous(), rhs.to(torch_dtype).contiguous(), output]
    _run(
        f"simd_parallel_floor_divmod_{dtype}_{divisor}_{lanes}",
        floor_divmod_kernel(dtype, divisor, lanes, extent=extent),
        args,
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize(
    "dtype,dividends,divisors,remainders",
    [
        ("int32", [-8, 0, 8, -8, 8, -8, 8, -9], [0, 0, 0, 3, -3, -3, 3, 3], [-1, -1, -1, 1, -1, -2, 2, 0]),
        ("uint32", [0, 8, 8, 9], [0, 0, 3, 3], [2**32 - 1, 2**32 - 1, 2, 0]),
    ],
)
def test_floor_mod_zero_divisor_numerics(dtype, dividends, divisors, remainders, npu):
    # The asc-devkit SIMD FloorMod example returns the all-ones value for a zero divisor.
    torch_dtype = getattr(torch, dtype)
    repeats = 128 // len(dividends)
    source = torch.tensor(dividends, dtype=torch_dtype).repeat(repeats)
    rhs = torch.tensor(divisors, dtype=torch_dtype).repeat(repeats)
    expected = torch.tensor([remainders], dtype=torch_dtype).repeat(1, repeats)
    kernel = floor_divmod_kernel(dtype, None, 64, "remainder_only")
    _run(f"simd_parallel_floor_mod_zero_divisor_{dtype}", kernel, [source, rhs, torch.empty_like(expected)], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("dtype,nonzero_divisor", [("int32", -5), ("uint32", 3)])
def test_uniform_floor_mod_zero_divisor(dtype, nonzero_divisor, npu):
    lanes = 64
    torch_dtype = getattr(torch, dtype)
    source = torch.full((lanes,), 8, dtype=torch_dtype).to(npu)
    output = torch.empty((2, lanes), dtype=torch_dtype, device=npu)
    kernel = tilelang.compile(floor_divmod_kernel(dtype, None, lanes, "uniform", extent=lanes), target="pto")

    kernel(source, torch.zeros((lanes,), dtype=torch_dtype).to(npu), output)
    torch.npu.synchronize()
    all_ones = -1 if dtype == "int32" else torch.iinfo(torch_dtype).max
    # Only the remainder has a defined result for a zero divisor.
    assert torch.equal(output.cpu()[1], torch.full((lanes,), all_ones, dtype=torch_dtype))

    rhs = torch.full((lanes,), nonzero_divisor, dtype=torch_dtype).to(npu)
    kernel(source, rhs, output)
    torch.npu.synchronize()
    quotient, remainder = divmod(8, nonzero_divisor)
    expected = torch.tensor([[quotient], [remainder]], dtype=torch_dtype).expand_as(output)
    assert torch.equal(output.cpu(), expected)


@pytest.mark.pto
def test_floor_divmod_nested_block_numerics(npu):
    source = torch.arange(-32, 32, dtype=torch.int32)
    rhs = torch.where(source % 2 == 0, 3, -5).to(torch.int32)
    value = source + 1
    expected = torch.stack((value // rhs, value % rhs))
    _run(
        "simd_parallel_floor_divmod_nested_block",
        nested_block_floor_divmod_kernel(),
        [source, rhs, torch.full_like(expected, -77)],
        expected,
        npu,
    )


@pytest.mark.pto
def test_floor_divmod_reloads_an_operand_written_through_a_view(npu):
    lanes = 64
    source = torch.arange(-lanes, lanes, dtype=torch.int32)
    rhs = torch.where(source % 2 == 0, 3, -5).to(torch.int32)
    expected = torch.stack((source // rhs, (source + 1) % rhs))
    _run(
        "simd_parallel_floor_divmod_overwritten",
        floor_divmod_kernel("int32", None, lanes, "overwritten"),
        [source, rhs, torch.empty_like(expected)],
        expected,
        npu,
    )
