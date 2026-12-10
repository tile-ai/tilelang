"""Strided slices preserve the physical buffer's base and row pitch."""

import pytest

import tvm_tirx as tvm
from tvm_tirx import ir, tirx
from tilelang.language import proxy
from tilelang.layout import Layout, make_strided_slice


@pytest.mark.parametrize(
    "strides,symbolic,first_offset,second_offset",
    [(None, False, 10, 19), ((16, 1), False, 18, 35), ((16, 1), True, 18, 35)],
    ids=["compact", "explicit-strides", "symbolic-base"],
)
def test_strided_slice_accumulates_base_offsets(strides, symbolic, first_offset, second_offset):
    base = tirx.Var("base", "int64") if symbolic else 128
    layout_in = proxy._make_tile_layout((4, 8), strides or (8, 1), base)
    physical = tirx.Var("physical", tirx.TensorType((4, 8), "int32", "shared.dyn", layout=layout_in))
    # Logical (2, 1) maps to physical (1, 2).
    layout = Layout((8, 4), lambda i, j: (j, i))
    region = [ir.Range.from_min_extent(2, 4), ir.Range.from_min_extent(1, 2)]
    view = make_strided_slice(physical, layout, region)
    nested = make_strided_slice(
        view,
        Layout((2, 4), lambda i, j: (i, j)),
        [ir.Range.from_min_extent(1, 1), ir.Range.from_min_extent(1, 2)],
    )

    analyzer = tvm.sym.Analyzer()
    for result, shape, relative_offset in [(view, (2, 4), first_offset), (nested, (1, 2), second_offset)]:
        assert result.dtype == physical.dtype
        assert result.scope() == physical.scope()
        assert list(result.shape) == list(shape)
        assert [int(it.stride) for it in result.ty.layout.shard] == list(strides or (8, 1))
        assert analyzer.can_prove_equal(result.ty.layout.offset[tirx.layout.Axis.m], base + relative_offset)
