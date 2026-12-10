"""Control normalization snapshots mutable memory before scheduling splits tasks."""

import pytest
import tvm_tirx as tvm
from tilelang.ascend import transform
from tvm_tirx import ir, tirx
from testing.ascend._ir import kernel, nodes


@pytest.mark.parametrize("control", ["condition", "loop-bound"])
def test_control_read_is_snapshotted_before_body_mutates_it(control):
    pred = tirx.Var("pred", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    write = ir.TensorStore(pred, [0], 0)
    if control == "condition":
        body = ir.If(pred[0] > 0, write, ir.TensorStore(pred, [0], 1))
    else:
        body = ir.For(tirx.Var("i", "int32"), 0, pred[0], 1, ir.ForKind.DEFAULT, write)
    before = kernel(body, buffers=[pred])
    after = transform.NormalizeControlFlowForSchedule()(before)
    (snapshot,) = [b for b in nodes(after, ir.Bind) if not tirx.is_tensor_var(b.var)]
    (load,) = nodes(snapshot.value, ir.TensorLoad)
    assert load.source.same_as(pred)
    if control == "condition":
        (branch,) = nodes(after, ir.If)
        assert branch.condition.same_as(snapshot.var)
        assert isinstance(branch.then_case.seq[0], ir.TensorStore) and isinstance(branch.else_case.seq[0], ir.TensorStore)
    else:
        (loop,) = nodes(after, ir.For)
        assert loop.end.same_as(snapshot.var)
    root = next(r for r in nodes(after, ir.RegionStmt) if r.op.name == "tl.kernel_root")
    _, before_snapshot, after_snapshot = root.body.seq
    assert before_snapshot.same_as(snapshot)
    tvm.ir.assert_structural_equal(nodes(after_snapshot, ir.TensorStore)[0], write)
