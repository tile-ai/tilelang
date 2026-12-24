"""Lowering tests for PTO Parallel bit operations."""

import pytest
import tvm

import tilelang.ascend.language as T

from test_pto_parallel_vectorize_structure import _collect, _lower_capture


def vectorized(func):
    mod, _ = _lower_capture(func)
    return mod


def calls(mod, op_name):
    return _collect(mod, lambda node: isinstance(node, tvm.tirx.Call) and getattr(node.op, "name", None) == op_name)


def binding_values(mod):
    return {bind.var: bind.value for bind in _collect(mod, lambda node: isinstance(node, tvm.tirx.Bind))}


def scale_bits_kernel(extent):
    @T.prim_func
    def main(E: T.Tensor((256,), "uint8"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            e = T.alloc_shared((256,), "uint8")
            c = T.alloc_shared((256,), "float32")
            T.copy(E, e)
            if extent < 256:
                T.copy(C, c)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(extent):
                    c[i] = T.reinterpret(T.Cast("uint32", e[i]) << T.uint32(23), "float32")
            T.copy(c, C)

    return main


def reinterpret_kernel(src_dtype, dst_dtype, lanes, *, uniform=False):
    @T.prim_func
    def main(A: T.Tensor((lanes,), src_dtype), C: T.Tensor((lanes,), dst_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((lanes,), src_dtype)
            c = T.alloc_shared((lanes,), dst_dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(lanes):
                    c[i] = T.reinterpret(a[0 if uniform else i], dst_dtype)
            T.copy(c, C)

    return main


@T.prim_func
def uniform_bits(A: T.Tensor((64,), "int32"), C: T.Tensor((64,), "int32")):
    with T.Kernel(1):
        a = T.alloc_shared((64,), "int32")
        c = T.alloc_shared((64,), "int32")
        T.copy(A, a)
        with T.SimdVF(lanes=64):
            for i in T.Parallel(64):
                c[i] = ((a[0] >> (a[1] & 7)) & 15) | a[2]
        T.copy(c, C)


def right_shift_kernel(bits):
    lanes = 2048 // bits
    signed = f"int{bits}"
    unsigned = f"uint{bits}"

    @T.prim_func
    def main(A: T.Tensor((lanes,), signed), C: T.Tensor((2, lanes), signed)):
        with T.Kernel(1):
            a = T.alloc_shared((lanes,), signed)
            c = T.alloc_shared((2, lanes), signed)
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(lanes):
                    raw = a[i]
                    logical = T.reinterpret(raw, unsigned) >> T.Cast(unsigned, 3)
                    c[0, i] = raw >> T.Cast(signed, 3)
                    c[1, i] = T.reinterpret(logical, signed)
            T.copy(c, C)

    return main


def scale_pack_kernel(accumulate_invalid):
    output_dtype = "uint32" if accumulate_invalid else "uint16"

    @T.prim_func
    def main(A: T.Tensor((2, 128), "uint32"), C: T.Tensor((128,), output_dtype)):
        with T.Kernel(1):
            words = T.alloc_shared((2, 128), "uint32")
            out = T.alloc_shared((128,), output_dtype)
            T.copy(A, words)
            T.copy(C, out)
            with T.SimdVF(lanes=64):
                for j in T.serial(2):
                    for i in T.Parallel(65):
                        sf_bits = words[j, i]
                        if accumulate_invalid:
                            out[i] = out[i] | (sf_bits & T.uint32(0x807FFFFF))
                        else:
                            sf_exp = T.cast(sf_bits >> 23, T.uint16, sat=False)
                            out[i] = T.Cast("uint16", out[i] | (sf_exp << (j * 8)))
            T.copy(out, C)

    return main


def varying_shift_kernel(dtype, *, right):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((128,), dtype)
            b = T.alloc_shared((128,), dtype)
            out = T.alloc_shared((128,), dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(C, out)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(65):
                    if right:
                        out[i] = a[i] >> b[i]
                    else:
                        out[i] = a[i] << b[i]
            T.copy(out, C)

    return main


def uint32_bitwise_kernel(uniform):
    @T.prim_func
    def main(A: T.Tensor((128,), "uint32"), C: T.Tensor((2, 128), "uint32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "uint32")
            c = T.alloc_shared((2, 128), "uint32")
            T.copy(A, a)
            T.copy(C, c)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(65):
                    x = a[0 if uniform else i]
                    c[0, i] = (x >> 23) ^ x
                    c[1, i] = T.bitwise_not(x)
            T.copy(c, C)

    return main


@pytest.mark.pto
def test_unsigned_exponent_uses_value_preserving_widen_shift_and_reinterpret():
    mod = vectorized(scale_bits_kernel(256))
    definitions = binding_values(mod)
    (widen,) = calls(mod, "tl.vmi.vcvt")
    (shift,) = calls(mod, "tl.vmi.vshls")
    (reinterpret,) = calls(mod, "tl.vmi.vinterpret_cast")
    (store,) = calls(mod, "tl.vmi.vstore")
    assert str(widen.args[0].dtype) == "uint8x64"
    assert str(widen.dtype) == "uint32x64"
    assert definitions[shift.args[0]].same_as(widen)
    assert (int(shift.args[1]), str(shift.args[1].dtype)) == (23, "int16")
    assert definitions[reinterpret.args[0]].same_as(shift)
    assert str(reinterpret.dtype) == "float32x64"
    assert definitions[store.args[0]].same_as(reinterpret)


@pytest.mark.pto
@pytest.mark.parametrize(
    "src_dtype,dst_dtype,lanes",
    [("int8", "uint8", 256), ("uint16", "int16", 128), ("int32", "uint32", 64), ("float32", "uint32", 64)],
)
def test_reinterpret_preserves_element_width_and_lanes(src_dtype, dst_dtype, lanes):
    mod = vectorized(reinterpret_kernel(src_dtype, dst_dtype, lanes))
    (reinterpret,) = calls(mod, "tl.vmi.vinterpret_cast")
    assert str(reinterpret.args[0].dtype) == f"{src_dtype}x{lanes}"
    assert str(reinterpret.dtype) == f"{dst_dtype}x{lanes}"
    assert not calls(mod, "tl.vmi.vcvt")


@pytest.mark.pto
def test_uniform_integer_bit_ops_can_compute_before_broadcast():
    mod = vectorized(uniform_bits)
    (shift,) = calls(mod, "tirx.shift_right")
    (or_,) = calls(mod, "tirx.bitwise_or")
    assert str(shift.dtype) == str(or_.dtype) == "int32"
    assert shift.args[1].op.name == "tirx.bitwise_and"
    assert len(calls(mod, "tl.vmi.vbrc")) == 1
    assert not calls(mod, "tl.vmi.vshrs")
    assert not calls(mod, "tl.vmi.vand")
    assert not calls(mod, "tl.vmi.vor")


@pytest.mark.pto
@pytest.mark.parametrize("dtype,right", [("uint8", False), ("int8", True), ("uint16", True), ("int32", False)])
def test_varying_shift_keeps_dtype_and_tail_mask(dtype, right):
    mod = vectorized(varying_shift_kernel(dtype, right=right))
    (shift,) = calls(mod, "tl.vmi.vshr" if right else "tl.vmi.vshl")
    (store,) = calls(mod, "tl.vmi.vstore")
    assert str(shift.dtype) == str(shift.args[0].dtype) == str(shift.args[1].dtype) == f"{dtype}x64"
    assert shift.args[2].same_as(store.args[3])


@pytest.mark.pto
def test_uint32_bitwise_xor_and_not_keep_dtype_and_tail_mask():
    mod = vectorized(uint32_bitwise_kernel(uniform=False))
    (xor,) = calls(mod, "tl.vmi.vxor")
    (complement,) = calls(mod, "tl.vmi.vnot")
    xor_store, not_store = calls(mod, "tl.vmi.vstore")
    assert str(xor.dtype) == str(xor.args[0].dtype) == str(xor.args[1].dtype) == "uint32x64"
    assert str(complement.dtype) == str(complement.args[0].dtype) == "uint32x64"
    assert xor.args[2].same_as(xor_store.args[3])
    assert complement.args[1].same_as(not_store.args[3])
