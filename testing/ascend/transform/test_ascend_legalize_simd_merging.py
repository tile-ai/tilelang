import pytest
import tvm_ffi
import tvm_tirx
from tvm_tirx import ir

import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang.ascend import transform
from testing.ascend._ir import calls


@T.prim_func
def merging_assignment(
    A: T.Tensor((64,), "float32"),
    B: T.Tensor((64,), "float32"),
    C: T.Tensor((64,), "float32"),
):
    with T.Kernel(1):
        a_ub = T.alloc_shared((64,), "float32")
        b_ub = T.alloc_shared((64,), "float32")
        T.copy(A, a_ub)
        T.copy(B, b_ub)

        with T.SimdVF():
            mask = T.simd.pset(32, "PAT_VL8")
            full = T.simd.pset(32)
            src = T.simd.vld(a_ub[0])
            dst = T.simd.alloc_local((1,), "float32")
            dst[0] = T.simd.vld(b_ub[0])
            dst[0] = T.simd.vadds(
                src,
                T.float32(1),
                mask,
                mode="MODE_MERGING",
            )
            T.simd.vsts(b_ub[0], dst[0], full)

        T.copy(b_ub, C)


@T.prim_func
def merging_without_mutable_destination(
    A: T.Tensor((64,), "float32"),
    C: T.Tensor((64,), "float32"),
):
    with T.Kernel(1):
        a_ub = T.alloc_shared((64,), "float32")
        c_ub = T.alloc_shared((64,), "float32")
        T.copy(A, a_ub)

        with T.SimdVF():
            mask = T.simd.pset(32, "PAT_VL8")
            full = T.simd.pset(32)
            src = T.simd.vld(a_ub[0])
            merged = T.simd.vadds(
                src,
                T.float32(1),
                mask,
                mode="MODE_MERGING",
            )
            T.simd.vsts(c_ub[0], merged, full)

        T.copy(c_ub, C)


def _as_module(func):
    return tvm_tirx.IRModule.from_expr(func.with_attr("global_symbol", "main"))


def test_legalize_simd_merging_marks_destination_read_write():
    after = transform.LegalizeSimdMerging()(_as_module(merging_assignment))["main"]
    merging_calls = []

    def collect(node):
        if (
            isinstance(node, ir.Call)
            and isinstance(node.op, ir.Op)
            and node.op.name == "tl.simd.vadds"
            and isinstance(node.args[-1], ir.StringImm)
            and node.args[-1].value == "MODE_MERGING"
        ):
            merging_calls.append(node)

    tvm_ffi.structural_walk(after.body, (ir.Call, collect), order="post")

    assert len(merging_calls) == 1
    call = merging_calls[0]
    assert call.ty == ir.PrimType("void")
    assert len(call.args) == 5
    destination = call.args[0]
    assert isinstance(destination, ir.Call)
    assert destination.op.name == "tl.access_ptr"
    assert destination.args[1].value == 1
    assert destination.args[2].value == 3
    destination_load = destination.args[0]
    assert isinstance(destination_load, ir.TensorLoad)
    assert destination_load.source.name == "dst"


def _inplace_vadds(dtype, mode):
    bits = ir.PrimType(dtype).dtype.bits
    lanes = 2048 // bits

    @T.prim_func
    def kernel(A: T.Tensor((lanes,), dtype)):
        with T.Kernel(1):
            a_ub = T.alloc_shared((lanes,), dtype)
            T.copy(A, a_ub)
            with T.SimdVF():
                mask = T.simd.pset(bits, "PAT_VL8")
                full = T.simd.pset(bits)
                acc = T.simd.alloc_local((1,), dtype)
                acc[0] = T.simd.vld(a_ub[0])
                acc[0] = T.simd.vadds(acc[0], T.cast(1, dtype), mask, mode=mode)
                T.simd.vsts(a_ub[0], acc[0], full)
            T.copy(a_ub, A)

    return kernel


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int8", "uint8", "int16", "uint16", "int32", "uint32"])
@pytest.mark.parametrize("mode", ["MODE_MERGING", "MODE_ZEROING"])
def test_simd_vadds_inplace_destination(dtype, mode):
    before = _as_module(_inplace_vadds(dtype, mode))
    after = transform.LegalizeSimdMerging()(before)
    if mode == "MODE_ZEROING":
        ir.assert_structural_equal(after, before)
        return

    (call,) = calls(after, "tl.simd.vadds")
    destination, source = call.args[:2]
    assert destination.op.name == "tl.access_ptr"
    assert int(destination.args[2]) == 3
    ir.assert_structural_equal(destination.args[0], source)


def test_simd_merging_requires_mutable_destination():
    with pytest.raises(RuntimeError, match="read-modify-write"):
        transform.LegalizeSimdMerging()(_as_module(merging_without_mutable_destination))


if __name__ == "__main__":
    tilelang.testing.main()
