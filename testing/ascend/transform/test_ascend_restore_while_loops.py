import tvm_tirx as tvm
from tvm_tirx import ir, prim, tirx

from tilelang.ascend import transform


def _restore(body, loop_var, output=None):
    if output is None:
        output = body.dest
    body_seq = body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body])
    synthetic_loop = ir.For(
        loop_var,
        3,
        11,
        1,
        ir.ForKind.DEFAULT,
        body_seq,
        annotations={"synthetic_while": 1},
    )
    func = tirx.Function(
        [output],
        ir.SeqStmt([synthetic_loop]),
        None,
        ir.DictAttrs({"global_symbol": "main"}),
    )
    restored = transform.RestoreWhileLoops()(tvm.IRModule({"main": func}))["main"].body
    return restored.seq[0] if len(restored.seq) == 1 else restored


def test_restore_while_loops_preserves_residual_loop_var_with_counter():
    output = tirx.Var("output", tirx.TensorType((16,), "int32"))
    loop_var = tirx.Var("synthetic", "int32")
    body = _restore(
        ir.TensorStore(output, [loop_var], loop_var),
        loop_var,
    )

    assert isinstance(body, ir.SeqStmt)
    allocation, initialize, loop = body.seq
    assert isinstance(allocation, ir.Bind)
    assert isinstance(allocation.value, ir.Call) and allocation.value.op.name == "tirx.alloc_tensor"
    assert isinstance(initialize, ir.TensorStore)
    assert initialize.value.value == 3
    assert isinstance(loop, ir.While)

    restored_store, increment = loop.body.seq
    assert isinstance(restored_store.value, ir.TensorLoad)
    assert restored_store.value.source.same_as(allocation.var)
    assert isinstance(restored_store.indices[0], ir.TensorLoad)
    assert restored_store.indices[0].source.same_as(allocation.var)
    assert isinstance(increment, ir.TensorStore)
    assert increment.dest.same_as(allocation.var)


def test_restore_while_loops_avoids_counter_when_loop_var_is_dead():
    output = tirx.Var("output", tirx.TensorType((1,), "int32"))
    loop_var = tirx.Var("synthetic", "int32")
    body = _restore(
        ir.TensorStore(output, [0], 7),
        loop_var,
    )

    assert isinstance(body, ir.While)
    assert isinstance(body.body, ir.SeqStmt) and len(body.body.seq) == 1
    assert isinstance(body.body.seq[0], ir.TensorStore)


def test_restore_while_loops_avoids_counter_after_version_index_simplification():
    output = tirx.Var("output", tirx.TensorType((2,), "int32"))
    loop_var = tirx.Var("synthetic", "int32")
    inner_var = tirx.Var("inner", "int32")
    version_index = prim.indexmod(loop_var * 4 + inner_var, 2)
    scheduled_body = ir.For(
        inner_var,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt([ir.TensorStore(output, [version_index], 7)]),
    )

    body = _restore(scheduled_body, loop_var, output)

    assert isinstance(body, ir.While)
    assert isinstance(body.body, ir.SeqStmt) and len(body.body.seq) == 1
    assert isinstance(body.body.seq[0], ir.For)
    restored_store = body.body.seq[0].body.seq[0]
    assert isinstance(restored_store, ir.TensorStore)
    ir.assert_structural_equal(restored_store.indices[0], prim.indexmod(inner_var, 2))


if __name__ == "__main__":
    test_restore_while_loops_preserves_residual_loop_var_with_counter()
    test_restore_while_loops_avoids_counter_when_loop_var_is_dead()
    test_restore_while_loops_avoids_counter_after_version_index_simplification()
