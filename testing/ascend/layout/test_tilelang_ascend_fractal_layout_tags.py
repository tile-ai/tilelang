import pytest

import tilelang
import tilelang.testing
from tvm_tirx import tirx
from tilelang.layout import (
    make_ascend_l0c_layout,
    make_ascend_major_k_layout,
    make_ascend_major_mn_layout,
    make_ascend_sf_layout,
    try_extract_fractal_layout,
)


@pytest.mark.parametrize(
    "factory,shape,dtype,expected",
    [
        (make_ascend_major_k_layout, (16, 32), "float8_e4m3fn", (0, 1, 0)),
        (make_ascend_major_mn_layout, (32, 16), "float8_e4m3fn", (3, 0, 1)),
        (make_ascend_l0c_layout, (16, 16), "float32", (1, 1, 0)),
        (make_ascend_sf_layout, (16, 1), "uint16", (2, 1, 0)),
        (make_ascend_sf_layout, (32, 1), "uint16", (2, 1, 0)),
        # The same small shape has different semantics despite identical indices.
        (make_ascend_major_k_layout, (16, 1), "uint16", (0, 1, 0)),
    ],
)
def test_canonical_layout_tags(factory, shape, dtype, expected):
    buf = tirx.Var("A", tirx.TensorType(shape, dtype, "shared"))
    info = try_extract_fractal_layout(factory(buf), buf)

    assert (info.kind, info.c0_axis, info.row16_axis) == expected


def test_expand_preserves_sf_tag():
    base_buf = tirx.Var("SF2", tirx.TensorType((16, 1), "uint16", "shared"))
    expanded_buf = tirx.Var("SF3", tirx.TensorType((2, 16, 1), "uint16", "shared"))

    layout = make_ascend_sf_layout(base_buf).expand([2])
    info = try_extract_fractal_layout(layout, expanded_buf)

    assert info.kind == 2
    assert list(layout.get_input_shape()) == [2, 16, 1]


if __name__ == "__main__":
    tilelang.testing.main()
