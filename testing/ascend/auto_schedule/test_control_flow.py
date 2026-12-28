"""Control normalization snapshots mutable memory before scheduling splits tasks."""

import pytest
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import kernel, nodes


@pytest.mark.parametrize("control", ["condition", "loop-bound"])
def test_control_read_is_snapshotted_before_body_mutates_it(control):
    pred = tirx.decl_buffer((1,), "int32", name="pred", scope="shared.dyn")
    write = tirx.BufferStore(pred, 0, [0])
    if control == "condition":
        body = tirx.IfThenElse(pred[0] > 0, write, tirx.BufferStore(pred, 1, [0]))
    else:
        body = tirx.For(tirx.Var("i", "int32"), 0, pred[0], tirx.ForKind.SERIAL, write)
    before = kernel(body, buffers=[pred])
    after = transform.NormalizeControlFlowForSchedule()(before)
    (snapshot,) = nodes(after, tirx.Bind)
    (load,) = nodes(snapshot.value, tirx.BufferLoad)
    assert load.buffer.same_as(pred)
    if control == "condition":
        (branch,) = nodes(after, tirx.IfThenElse)
        assert branch.condition.same_as(snapshot.var)
        assert isinstance(branch.then_case, tirx.BufferStore) and isinstance(branch.else_case, tirx.BufferStore)
    else:
        (loop,) = nodes(after, tirx.For)
        assert loop.extent.same_as(snapshot.var)
    before_snapshot, after_snapshot = after["main"].body.block.body.seq
    assert before_snapshot.same_as(snapshot)
    tvm.ir.assert_structural_equal(nodes(after_snapshot, tirx.BufferStore)[0], write)


def test_control_flow_normalizer_preserves_while_inside_opaque_task():
    import tilelang
    import tilelang.ascend.language as T

    @T.prim_func
    def while_inside_task(A: T.Tensor((4, 64), "float32"), C: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((64,), "float32")
            idx = T.alloc_var("int32", init=0)
            with T.Task():
                while idx < 4:
                    T.copy(A[idx, :], ub)
                    idx = idx + 1
            T.copy(ub, C)

    mod = tvm.IRModule({"main": while_inside_task})
    mod = transform.NormalizeControlFlowForSchedule()(mod)
    assert len(nodes(mod, tirx.While)) == 1
    mod = transform.MaterializeScheduleUnits()(mod)
    source = tilelang.lower(while_inside_task, target="ascend").kernel_source
    assert "while (" in source
