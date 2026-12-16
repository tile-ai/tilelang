"""Frontend type validation for VMI vector shift intrinsics (vshl/vshr)."""

import pytest
from tilelang.ascend import language as T
from testing.ascend._ir import calls


@pytest.mark.parametrize("op_name", ["vshl", "vshr"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "bool"])
def test_vshl_vshr_reject_non_integer_vectors(op_name, dtype):
    op = getattr(T.vmi, op_name)
    with pytest.raises(TypeError, match="requires an integer VMI vector"):
        if dtype == "bool":

            @T.prim_func
            def main():
                with T.Kernel(1), T.SimdVF():
                    lhs = T.vmi.create_mask(64, size=64)
                    rhs = T.vmi.create_mask(64, size=64)
                    T.evaluate(op(lhs, rhs))

        else:

            @T.prim_func
            def main():
                with T.Kernel(1):
                    ub_a = T.alloc_shared((64,), dtype)
                    ub_b = T.alloc_shared((64,), dtype)
                    with T.SimdVF():
                        lhs = T.vmi.vload(ub_a[0], size=64)
                        rhs = T.vmi.vload(ub_b[0], size=64)
                        T.evaluate(op(lhs, rhs))


@pytest.mark.parametrize("op_name", ["vshl", "vshr"])
def test_vshl_vshr_reject_mismatched_vector_dtypes(op_name):
    op = getattr(T.vmi, op_name)
    with pytest.raises(TypeError, match="requires identical VMI vector types"):

        @T.prim_func
        def main():
            with T.Kernel(1):
                ub_a = T.alloc_shared((64,), "int32")
                ub_b = T.alloc_shared((64,), "float32")
                with T.SimdVF():
                    lhs = T.vmi.vload(ub_a[0], size=64)
                    rhs = T.vmi.vload(ub_b[0], size=64)
                    T.evaluate(op(lhs, rhs))


@pytest.mark.parametrize("op_name", ["vshl", "vshr"])
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"])
def test_vshl_vshr_accept_integer_vectors(op_name, dtype):
    op = getattr(T.vmi, op_name)

    @T.prim_func
    def main():
        with T.Kernel(1):
            ub_a = T.alloc_shared((64,), dtype)
            ub_b = T.alloc_shared((64,), dtype)
            with T.SimdVF():
                lhs = T.vmi.vload(ub_a[0], size=64)
                rhs = T.vmi.vload(ub_b[0], size=64)
                mask = T.vmi.create_mask(64, size=64)
                T.evaluate(op(lhs, rhs))
                T.evaluate(op(lhs, rhs, mask))

    emitted = calls(main, f"tl.vmi.{op_name}")
    assert len(emitted) == 2
    assert all(str(call.dtype) == f"{dtype}x64" for call in emitted)
    assert len(emitted[0].args) == 2
    assert len(emitted[1].args) == 3
