"""Explicit unrolling expands host-side loops and preserves vector-function loops."""

import pytest
import tvm_tirx as tvm
from tvm_tirx import ir, tirx

from tilelang.ascend import transform
from testing.ascend._ir import nodes


def _loop(body, *, kind=ir.ForKind.UNROLLED, explicit=True, extent=2, step=None):
    var = tirx.Var("i", "int32")
    annotations = {} if explicit is None else {"pragma_unroll_explicit": explicit}
    b = body(var)
    body_seq = b if isinstance(b, ir.SeqStmt) else ir.SeqStmt([b])
    return ir.For(var, 0, extent, 1 if step is None else step, kind, body_seq, annotations=annotations)


def _apply(body, output):
    body_seq = body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body])
    before = tvm.IRModule({"main": tirx.Function([output], body_seq)})
    return transform.UnrollLoopSkipVF()(before)


@pytest.mark.parametrize(
    "kind,explicit,block,expanded",
    [
        (ir.ForKind.UNROLLED, True, None, True),
        (ir.ForKind.UNROLLED, False, None, False),
        (ir.ForKind.UNROLLED, None, None, False),
        (ir.ForKind.DEFAULT, True, None, False),
        (ir.ForKind.UNROLLED, True, "ordinary", True),
        (ir.ForKind.UNROLLED, True, "SIMD_VF", False),
        (ir.ForKind.UNROLLED, True, "SIMT_VF", False),
    ],
)
def test_only_explicit_unrolled_loops_outside_vf_expand(kind, explicit, block, expanded):
    out = tirx.Var("out", tirx.TensorType((2,), "int32"))
    loop = _loop(lambda i: ir.TensorStore(out, [i], i), kind=kind, explicit=explicit)
    before = (
        ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.block_name": block}),
            ir.SeqStmt([loop]),
            [],
        )
        if block
        else loop
    )
    after = _apply(before, out)
    if expanded:
        assert not nodes(after, ir.For)
        assert [int(store.value) for store in nodes(after, ir.TensorStore)] == [0, 1]
    else:
        (retained,) = nodes(after, ir.For)
        ir.assert_structural_equal(retained, loop)


def test_explicit_inner_loop_expands_inside_a_retained_loop():
    out = tirx.Var("out", tirx.TensorType((2,), "int32"))
    inner = _loop(lambda i: ir.TensorStore(out, [i], i))
    outer = _loop(lambda _: inner, explicit=False)
    after = _apply(outer, out)
    (retained,) = nodes(after, ir.For)
    assert retained.var.same_as(outer.var)
    assert [int(store.value) for store in nodes(after, ir.TensorStore)] == [0, 1]


def test_non_unit_step_values_are_preserved():
    out = tirx.Var("out", tirx.TensorType((8,), "int32"))
    before = _loop(lambda i: ir.TensorStore(out, [i], i), extent=8, step=ir.IntImm("int32", 2))
    after = _apply(before, out)
    stores = nodes(after, ir.TensorStore)
    assert [int(store.value) for store in stores] == [0, 2, 4, 6]
    assert [int(store.indices[0]) for store in stores] == [0, 2, 4, 6]


def test_expansion_around_vf_preserves_its_inner_loop():
    out = tirx.Var("out", tirx.TensorType((2,), "int32"))
    inner = _loop(lambda i: ir.TensorStore(out, [i], i))
    vf = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "SIMD_VF"}),
        ir.SeqStmt([inner]),
        [],
    )
    after = _apply(_loop(lambda _: vf), out)
    blocks = [b for b in nodes(after, ir.RegionStmt) if b.attrs.get("tl.block_name") == "SIMD_VF"]
    assert len(blocks) == 2
    for block in blocks:
        ir.assert_structural_equal(block.body.seq[0], inner, map_free_vars=True)
    assert len(nodes(after, ir.For)) == 2
