"""Lowering tests for PTO Parallel integer floor operations."""

import pytest
import tvm

import tilelang.ascend.language as T
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_pto_target

from test_pto_parallel_pack import binding_values, calls, vectorized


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
@pytest.mark.parametrize("keep_quotient", [False, True])
def test_dead_bitwise_uses_do_not_keep_floor_results(keep_quotient):
    # Run the passes directly so earlier simplifications cannot remove the unused bind.
    layout = T.Fragment((64,), forward_fn=lambda i: (i, 0))

    @T.prim_func
    def main():
        with T.sblock("root"):
            x = T.alloc_shared((64,), "int32")
            d = T.alloc_shared((64,), "int32")
            y = T.alloc_shared((64,), "int32")
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64, annotations={"pto_parallel_loop_layout": layout}):
                    q = x[i] // d[i]
                    unused = (q & 7) | (~(x[i] % d[i]) >> 1)  # noqa: F841
                    if keep_quotient:
                        y[i] = q ^ 3
                    else:
                        y[i] = x[i] ^ 3

    mod = tvm.IRModule({"main": main.with_attr("target", normalize_pto_target("pto"))})
    mod = ascend_transform.VectorizeParallelToPTO()(ascend_transform.VerifyParallelToPTO()(mod))
    for op in ("vfloordivmod", "vfloormod", "vand", "vor", "vnot", "vshrs"):
        assert not calls(mod, f"tl.vmi.{op}")
    assert len(calls(mod, "tl.vmi.vfloordiv")) == int(keep_quotient)
    assert len(calls(mod, "tl.vmi.vxor")) == 1
    assert len(calls(mod, "tl.vmi.vload")) == (2 if keep_quotient else 1)


def nested_block_floor_divmod_kernel():
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), B: T.Tensor((64,), "int32"), C: T.Tensor((2, 64), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "int32")
            d = T.alloc_shared((64,), "int32")
            y = T.alloc_shared((2, 64), "int32")
            T.copy(A, a)
            T.copy(B, d)
            # AutoSchedule skips SBlockRealize children when collecting VF dependencies.
            with T.SimdVF(lanes=64), T.sblock("inner", no_realize=True):
                x = T.alloc_shared((64,), "int32")
                for i in T.Parallel(64):
                    x[i] = a[i] + 1
                    y[0, i] = x[i] // d[i]
                    y[1, i] = x[i] % d[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
def test_floor_divmod_shares_nested_block_operand():
    mod = vectorized(nested_block_floor_divmod_kernel())
    assert len(calls(mod, "tl.vmi.vfloordivmod")) == 1
    assert len(calls(mod, "tl.vmi.pair_get")) == 2


@pytest.mark.pto
def test_floor_divmod_matches_interleaved_divisors():
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), C: T.Tensor((3, 64), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((64,), "int32")
            y = T.alloc_shared((3, 64), "int32")
            T.copy(A, x)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    value = x[i]
                    y[0, i] = value // 3
                    y[1, i] = value // 5
                    y[2, i] = value % 3
            T.copy(y, C)

    mod = vectorized(main)
    definitions = binding_values(mod)
    (pair,) = calls(mod, "tl.vmi.vfloordivmod")
    (quotient,) = calls(mod, "tl.vmi.vfloordiv")
    assert int(definitions[pair.args[1]].args[0]) == 3
    assert int(definitions[quotient.args[1]].args[0]) == 5
    assert len(calls(mod, "tl.vmi.pair_get")) == 2


@pytest.mark.pto
def test_floor_divmod_by_positive_power_of_two_uses_shift_and_mask():
    mod = vectorized(floor_divmod_kernel("int32", 16, 64))
    assert len(calls(mod, "tl.vmi.vshrs")) == 1
    assert len(calls(mod, "tl.vmi.vand")) == 1
