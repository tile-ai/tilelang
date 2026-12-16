"""Frontend dtype validation for T.vmi.vinterpret_cast."""

import pytest
from tilelang.ascend import language as T
from testing.ascend._ir import calls


@pytest.mark.parametrize(
    ("src_dtype", "src_lanes", "target_dtype"),
    [
        ("int32", 64, "bool"),
        ("int8", 64, "bool"),
        ("int32", 2, "bool"),
        ("int32", 64, T.bool),
        ("int32", 2, "handle"),
    ],
)
def test_vinterpret_cast_rejects_non_numeric_target(src_dtype, src_lanes, target_dtype):
    with pytest.raises(TypeError, match="requires a numeric non-bool target element type"):

        @T.prim_func
        def main():
            with T.Kernel(1):
                ub = T.alloc_shared((src_lanes,), src_dtype)
                with T.SimdVF():
                    src = T.vmi.vload(ub[0], size=src_lanes)
                    T.evaluate(T.vmi.vinterpret_cast(src, to_dtype=target_dtype))


def test_vinterpret_cast_rejects_bool_source():
    with pytest.raises(TypeError, match="requires a numeric non-bool source element type"):

        @T.prim_func
        def main():
            with T.Kernel(1), T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                T.evaluate(T.vmi.vinterpret_cast(mask, to_dtype="int8"))


@pytest.mark.parametrize(
    ("src_dtype", "src_lanes", "target_dtype", "expected_dtype", "expected_annotation"),
    [
        ("int32", 64, "float32", "float32x64", "float32"),
        ("bfloat16", 128, "float32", "float32x64", "float32"),
        ("int8", 64, "si8", "int8x64", "si8"),
        ("uint32", 64, "int32", "int32x64", "int32"),
        ("int32", 2, "int8", "int8x8", "int8"),
    ],
)
def test_vinterpret_cast_accepts_numeric_reinterprets(src_dtype, src_lanes, target_dtype, expected_dtype, expected_annotation):
    @T.prim_func
    def main():
        with T.Kernel(1):
            ub = T.alloc_shared((src_lanes,), src_dtype)
            with T.SimdVF():
                src = T.vmi.vload(ub[0], size=src_lanes)
                T.evaluate(T.vmi.vinterpret_cast(src, to_dtype=target_dtype))

    emitted = calls(main, "tl.vmi.vinterpret_cast")
    assert len(emitted) == 1
    assert str(emitted[0].dtype) == expected_dtype
    assert emitted[0].annotations["to_dtype"].value == expected_annotation
