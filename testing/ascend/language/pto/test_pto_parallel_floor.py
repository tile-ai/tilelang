"""Lowering tests for PTO Parallel integer floor operations."""

import pytest

import tilelang.ascend.language as T

from test_pto_parallel_pack import calls, vectorized


def floor_divmod_kernel(dtype, divisor, lanes, operand_mode="repeated", *, extent=None):
    extent = 2 * lanes if extent is None else extent
    # Continuous loads read a full chunk even when the tail store is masked.
    backing_extent = ((extent + lanes - 1) // lanes) * lanes
    outputs = 1 if operand_mode == "remainder_only" else 2

    @T.prim_func
    def main(A: T.Tensor((backing_extent,), dtype), B: T.Tensor((backing_extent,), dtype), C: T.Tensor((outputs, extent), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((backing_extent,), dtype)
            d = T.alloc_shared((backing_extent,), dtype)
            y = T.alloc_shared((outputs, extent), dtype)
            x_view = T.view(x)
            T.copy(A, x)
            if divisor is None:
                T.copy(B, d)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    if divisor is not None:
                        y[0, i] = x[i] // T.cast(divisor, dtype)
                        y[1, i] = x[i] % T.cast(divisor, dtype)
                    elif operand_mode == "remainder_only":
                        y[0, i] = x[i] % d[i]
                    elif operand_mode == "uniform":
                        y[0, i] = x[0] // d[0]
                        y[1, i] = x[0] % d[0]
                    elif operand_mode == "bound":
                        lhs = x[i]
                        rhs = d[i]
                        y[0, i] = lhs // rhs
                        y[1, i] = lhs % rhs
                    else:
                        y[0, i] = x[i] // d[i]
                        if operand_mode == "overwritten":
                            x_view[i] = x[i] + 1
                        y[1, i] = x[i] % d[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("operand_mode", ["repeated", "bound", "overwritten"])
def test_floor_divmod_shares_division_for_unchanged_operands(operand_mode):
    mod = vectorized(floor_divmod_kernel("int32", None, 64, operand_mode))
    if operand_mode == "overwritten":
        assert not calls(mod, "tl.vmi.vfloordivmod")
        assert len(calls(mod, "tl.vmi.vfloordiv")) == 1
        assert len(calls(mod, "tl.vmi.vfloormod")) == 1
    else:
        assert len(calls(mod, "tl.vmi.vfloordivmod")) == 1
        assert len(calls(mod, "tl.vmi.pair_get")) == 2
        assert not calls(mod, "tl.vmi.vfloordiv")
        assert not calls(mod, "tl.vmi.vfloormod")


@pytest.mark.pto
def test_floor_divmod_by_positive_power_of_two_uses_shift_and_mask():
    mod = vectorized(floor_divmod_kernel("int32", 16, 64))
    assert len(calls(mod, "tl.vmi.vshrs")) == 1
    assert len(calls(mod, "tl.vmi.vand")) == 1
