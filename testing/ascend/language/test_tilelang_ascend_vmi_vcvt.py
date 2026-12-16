"""Frontend to_dtype annotation preservation for T.vmi.vcvt."""

import pytest
from tilelang.ascend import language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower as _lower
from tvm import tirx
from testing.ascend._ir import calls


@pytest.mark.parametrize(
    ("to_dtype", "expected_elem"),
    [
        ("si8", "int8"),
        ("si16", "int16"),
        ("si32", "int32"),
        ("si64", "int64"),
    ],
)
def test_vcvt_preserves_pto_signed_to_dtype_annotation(to_dtype, expected_elem):
    @T.prim_func
    def main():
        with T.Kernel(1):
            ub = T.alloc_shared((64,), "float32")
            with T.SimdVF():
                src = T.vmi.vload(ub[0], size=64)
                T.evaluate(T.vmi.vcvt(src, to_dtype=to_dtype))

    emitted = calls(main, "tl.vmi.vcvt")
    assert len(emitted) == 1
    assert str(emitted[0].dtype) == f"{expected_elem}x64"
    annotation = emitted[0].annotations["to_dtype"]
    assert isinstance(annotation, tirx.StringImm)
    assert annotation.value == to_dtype


@pytest.mark.pto
@pytest.mark.parametrize(
    ("to_dtype", "expected_elem"),
    [
        ("si8", "int8"),
        ("si16", "int16"),
        ("si32", "int32"),
        ("si64", "int64"),
    ],
)
def test_vcvt_pto_signed_to_dtype_lowers_to_pto_signed_type(to_dtype, expected_elem):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), expected_elem)):
        with T.Kernel(1):
            ub_a = T.alloc_shared((64,), "float32")
            ub_b = T.alloc_shared((64,), expected_elem)
            T.copy(A, ub_a)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                src = T.vmi.vload(ub_a[0], size=64)
                dst = T.vmi.vcvt(src, to_dtype=to_dtype)
                T.vmi.vstore(dst, ub_b[0], mask)
            T.copy(ub_b, B)

    target = normalize_pto_target("pto")
    with target:
        source = _lower(main, target=target).kernel_source
    assert f"to_dtype=pto.{to_dtype}" in source


@pytest.mark.parametrize(
    ("src_dtype", "to_dtype", "expected_elem", "expected_annotation"),
    [
        ("float32", "int8", "int8", "int8"),
        ("float32", T.int16, "int16", "int16"),
        ("float16", "float32", "float32", "float32"),
        ("float32", "bfloat16", "bfloat16", "bfloat16"),
        ("bfloat16", "float4_e2m1fn", "float4_e2m1fn", "float4_e2m1fn"),
    ],
)
def test_vcvt_preserves_canonical_to_dtype_annotations(src_dtype, to_dtype, expected_elem, expected_annotation):
    @T.prim_func
    def main():
        with T.Kernel(1):
            ub = T.alloc_shared((64,), src_dtype)
            with T.SimdVF():
                src = T.vmi.vload(ub[0], size=64)
                T.evaluate(T.vmi.vcvt(src, to_dtype=to_dtype))

    emitted = calls(main, "tl.vmi.vcvt")
    assert len(emitted) == 1
    assert str(emitted[0].dtype) == f"{expected_elem}x64"
    annotation = emitted[0].annotations["to_dtype"]
    assert isinstance(annotation, tirx.StringImm)
    assert annotation.value == expected_annotation
