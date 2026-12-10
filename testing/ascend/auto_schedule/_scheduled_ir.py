"""Explicit pass inputs: these builders do not run any compiler passes.

A unit carries a stage and one atomic task; a loop is a unit without a task.
Core masks are Vector0=1, Cube=2, Vector1=4, Vector=5, All=7. core=0 creates
an unassigned task without a core_mask key; core=None omits the task wrapper.
Tests choose the order, stages, version counts and guards independently of
AutoSchedule's solution.
"""

from testing.ascend._ir import copy, kernel, seq
from tvm_tirx import ir, tirx


def _as_seq(stmt):
    return stmt if isinstance(stmt, ir.SeqStmt) else ir.SeqStmt([stmt])


def unit(body, *, core=5, stage=0, guard=None, cost=None):
    if core is not None:
        metadata = {"core_mask": ir.IntImm("int64", core)} if core else {}
        if cost is not None:
            metadata.update({"latency": ir.IntImm("int64", cost[0]), "ii": ir.IntImm("int64", cost[1])})
        body = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.ascend_task": metadata}),
            _as_seq(body),
            [],
        )
    if guard is not None:
        body = ir.If(guard, _as_seq(body), None)
    return ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.schedule_unit": {"stage": ir.IntImm("int64", stage)}}),
        _as_seq(body),
        [],
    )


def copy_ring(*, mode="counter", versions=2, owners=1, guarded=False, prepared=False, core=5):
    """A GM->UB->GM ring, either before Prepare or before Sync/Materialize.

    Prepared inputs explicitly carry the shared counter and epoch guards. This
    lets the three passes be tested separately, without deriving one fixture
    from the output of another pass.
    """
    a = tirx.Var("A", tirx.TensorType((owners * 4, 64), "float32", scope="global"))
    c = tirx.Var("C", tirx.TensorType((owners * 4, 64), "float32", scope="global"))
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    counter = tirx.Var("epoch", tirx.TensorType((1,), "int32", scope="local.var")) if prepared and mode == "counter" else None
    bodies = []
    if counter is not None:
        bodies.append(unit(ir.TensorStore(counter, [0], 0), core=core))
    for owner in range(owners):
        i = tirx.Var(f"i{owner}", "int32")
        guard = i % 2 == 0 if guarded else None
        tasks = [
            unit(copy(a, ub, src_indices=[owner * 4 + i, 0], src_shape=[1, 64]), guard=guard),
            unit(copy(ub, c, dst_indices=[owner * 4 + i, 0], dst_shape=[1, 64]), guard=guard),
        ]
        annotations = {"multi_buffer_eligible": [ub]}
        if prepared:
            annotations["tl.storage_epoch_guard_map"] = {ub: guard if guarded else ir.const(True, "bool")}
            if counter is not None:
                annotations["tl.multi_buffer_counter_map"] = {ub: counter}
                tasks.append(unit(ir.TensorStore(counter, [0], counter[0] + 1), core=core, guard=guard))
        bodies.append(unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, ir.SeqStmt(tasks), annotations=annotations), core=None))
    annotations = {"tl.buffer_versions_map": {ub: versions}}
    if not prepared:
        annotations["tl.buffer_version_mode"] = {ub: mode}
    return kernel(seq(*bodies), buffers=[ub] + ([counter] if counter is not None else []), params=[a, c], annotations=annotations)
