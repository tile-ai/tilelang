"""Schedule units contracts."""

import pytest
import tvm_tirx as tvm
import tilelang.ascend.transform as ascend_transform
import tilelang.ascend.transform.z3_scheduler as z3_scheduler
import tilelang.ascend.language as T
from tvm_tirx import ir, tirx
from testing.ascend._ir import copy, kernel, nodes, seq
from testing.ascend.auto_schedule._scheduled_ir import unit
from testing.ascend.auto_schedule._task_utils import (
    _bind_target,
    _collect_schedule_units,
    _collect_task_metadata,
    _make_program,
    _materialize_schedule_units,
)


def _tensor(shape, dtype, name, scope="global"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope=scope))


def _as_seq(stmt):
    return stmt if isinstance(stmt, ir.SeqStmt) else ir.SeqStmt([stmt])


def _make_guarded_program():
    @T.prim_func
    def main(A: T.Tensor((16,), "float32"), B: T.Tensor((16,), "float32")):
        with T.Kernel(2) as bx:
            temp = T.alloc_shared((16,), "float32")
            if bx == 0:
                T.copy(A, temp)
            else:
                T.copy(temp, B)

    return main


def _make_partially_staged_program():
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            temp = T.alloc_shared((16,), "float32")
            for i in T.Pipelined(4, annotations={"enable_offset": True}):
                # Source order intentionally opposes logical stage order.
                with T.Stage(1), T.Task(latency=1, ii=1):
                    T.copy(temp, B[i * 16 : (i + 1) * 16])
                with T.Task(latency=1, ii=1):
                    T.copy(A[i * 16 : (i + 1) * 16], temp)

    return main


def _direct_schedule_unit_stages(stmt):
    statements = stmt.seq if isinstance(stmt, ir.SeqStmt) else [stmt]
    return [
        int(statement.attrs["tl.schedule_unit"]["stage"])
        for statement in statements
        if isinstance(statement, ir.RegionStmt) and "tl.schedule_unit" in statement.attrs
    ]


def test_materialize_schedule_units_builds_trivial_guarded_schedule():
    mod = _materialize_schedule_units(_bind_target(_make_guarded_program()))
    schedule_units = _collect_schedule_units(mod)
    task_metadata = _collect_task_metadata(mod)

    assert schedule_units
    assert all(int(u.attrs["tl.schedule_unit"]["stage"]) == -1 for u in schedule_units)
    assert all(len(u.attrs["tl.schedule_unit"]) == 1 for u in schedule_units)
    assert sum(isinstance(u.body.seq[0], ir.If) for u in schedule_units) >= 2
    assert task_metadata["latency"] == []
    assert task_metadata["ii"] == []


def test_materialize_schedule_units_normalizes_partial_manual_stages():
    mod = _materialize_schedule_units(_bind_target(_make_partially_staged_program()))
    loop_units = [u for u in _collect_schedule_units(mod) if isinstance(u.body.seq[0], ir.For)]

    assert len(loop_units) == 1
    assert _direct_schedule_unit_stages(loop_units[0].body.seq[0].body) == [1, 0]


def _scheduled_copies(*, cost=(1, 1), malformed=False, staged=False):
    a = _tensor((4, 64), "float32", "A")
    c = _tensor((4, 64), "float32", "C")
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    i = tirx.Var("i", "int32")
    producer = unit(copy(a, ub, src_indices=[i, 0], src_shape=[1, 64]), core=0, cost=cost)
    consumer = unit(copy(ub, c, dst_indices=[i, 0], dst_shape=[1, 64]), core=0, stage=1 if staged else 0, cost=cost)
    if malformed:
        body = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.schedule_unit": {"stage": ir.IntImm("int64", 0)}}),
            ir.SeqStmt([producer.body.seq[0], consumer.body.seq[0]]),
            [],
        )
    else:
        body = seq(consumer, producer) if staged else seq(producer, consumer)
    loop = ir.For(
        i, 0, 4, 1, ir.ForKind.DEFAULT, _as_seq(body), annotations={"enable_offset": staged, "num_stages": 2, "multi_buffer_eligible": [ub]}
    )
    return kernel(unit(loop, core=None), buffers=[ub], params=[a, c])


def test_auto_schedule_preserves_explicit_stage_dependencies():
    before = _scheduled_copies(staged=True)
    after = ascend_transform.AutoSchedule()(before)
    (loop_unit,) = [node for node in _collect_schedule_units(after) if isinstance(node.body.seq[0], ir.For)]
    # Stage order is explicitly requested by this input. Other scheduling
    # choices are deliberately left unasserted.
    assert _direct_schedule_unit_stages(loop_unit.body.seq[0].body) == [0, 1]


@pytest.mark.parametrize("block", [4, 8, 16])
@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint-tiles", "overlapping-tiles"])
def test_dynamic_tail_regions_preserve_only_required_recurrences(monkeypatch, block, overlap):
    batch, length, core, iteration = [tirx.Var(name, "int32") for name in ("batch", "length", "core", "iteration")]
    gm = _tensor((batch, length, 64), "float32", "gm")
    ub = _tensor((block, 64), "float32", "ub", scope="shared.dyn")
    # The group_size=1 persistent traversal used by in-place tiled kernels.
    # Both the batch and sequence dimensions remain dynamic during analysis.
    linear = iteration * 64 + core
    batch_index = tirx.truncmod(linear, batch)
    tile_index = tirx.truncdiv(linear, batch)
    start = 0 if overlap else tile_index * block
    rows = tirx.min(block, length - start)
    guard = tile_index < tirx.ceildiv(length, block)
    body = seq(
        unit(
            copy(gm, ub, src_indices=[batch_index, start, 0], src_shape=[1, rows, 64], dst_shape=[rows, 64]),
            core=0,
            stage=-1,
            guard=guard,
            cost=(1, 1),
        ),
        unit(
            copy(ub, gm, src_shape=[rows, 64], dst_indices=[batch_index, start, 0], dst_shape=[1, rows, 64]),
            core=0,
            stage=-1,
            guard=guard,
            cost=(1, 1),
        ),
    )
    loop = ir.For(
        iteration,
        0,
        tirx.ceildiv(tirx.ceildiv(length, block) * batch, 64),
        1,
        ir.ForKind.DEFAULT,
        body,
        annotations={"num_stages": 3, "multi_buffer_eligible": [ub]},
    )
    assume = ir.Evaluate(
        ir.Call(
            ir.Op.get("tirx.assume_always"),
            [tirx.all(batch > 0, length > 0, core >= 0, core < 64)],
            attrs=ir.DictAttrs({"message": "valid dimensions and core"}),
            ty="void",
        )
    )
    guarded_loop = ir.SeqStmt([assume, loop])
    before = kernel(unit(guarded_loop, core=None, stage=-1), buffers=[ub], params=[gm, core])
    dependencies = []
    solve = z3_scheduler.z3_schedule_loop_python

    def capture(*args, **kwargs):
        dependencies.extend(args[4])  # (producer, consumer, distance, latency)
        return solve(*args, **kwargs)

    monkeypatch.setattr(z3_scheduler, "z3_schedule_loop_python", capture)
    ascend_transform.AutoSchedule()(before)
    edges = {(src, dst, distance) for src, dst, distance, _ in dependencies}
    # Keep the load-to-store dependency and the versioned UB reuse edge.
    assert (0, 1, 0) in edges
    assert any(src == 1 and dst == 0 and distance < 0 for src, dst, distance in edges)
    # Disjoint GM tiles must not serialize a store against the next load/store.
    assert ((1, 0, 1) in edges) == overlap
    assert ((1, 1, 1) in edges) == overlap


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing-cost", "EstimateLatency"),
        ("missing-units", "MaterializeScheduleUnits"),
        ("multiple-tasks", "exactly one outer T.Task/T.PerCoreTask"),
    ],
)
def test_auto_schedule_requires_its_input_contract(case, message):
    if case == "missing-units":
        before = _bind_target(_make_program())
    else:
        before = _scheduled_copies(cost=None if case == "missing-cost" else (1, 1), malformed=case == "multiple-tasks")
    with pytest.raises(RuntimeError, match=message):
        ascend_transform.AutoSchedule()(before)


@pytest.mark.parametrize("eligible", [False, True], ids=["ordinary-dependency", "owner-exclusion"])
@pytest.mark.parametrize("second_stage", [0, 1], ids=["same-stage", "offset-stage"])
def test_single_version_sibling_owners_preserve_dependency_kind(eligible, second_stage):
    a = _tensor((1,), "int32", "A")
    ub = _tensor((1,), "int32", "ub", scope="shared.dyn")
    owners = []
    for index in range(2):
        i = tirx.Var(f"owner{index}", "int32")
        write = ir.TensorStore(ub, [0], index + 1)
        if index == 0:
            write = ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.block_name": "SIMD_VF"}), ir.SeqStmt([write]), [])
        # The shared MTE2 pipe fixes physical owner order. Without it, the
        # ordinary dependency can be satisfied by reversing modulo phases.
        body = seq(unit(copy(a, ub), core=0, stage=-1, cost=(1, 1)), unit(write, core=0, stage=-1, cost=(1, 1)))
        owner = ir.For(i, 0, 1, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [ub]} if eligible else {})
        owners.append(unit(owner, core=None, stage=second_stage if index else 0))
    outer = ir.For(
        tirx.Var("outer", "int32"), 0, 4, 1, ir.ForKind.DEFAULT, seq(*owners), annotations={"num_stages": 2, "enable_offset": True}
    )
    before = kernel(unit(outer, core=None, stage=-1), buffers=[ub], params=[a], annotations={"tl.buffer_versions_map": {ub: 1}})
    if not eligible and second_stage:
        with pytest.raises(RuntimeError, match="Manual schedule constraints are infeasible"):
            ascend_transform.AutoSchedule()(before)
        return
    after = ascend_transform.AutoSchedule()(before)
    (scheduled_outer,) = [loop for loop in nodes(after, ir.For) if loop.var.same_as(outer.var)]
    assert _direct_schedule_unit_stages(scheduled_outer.body) == [0, second_stage]
    root = next(reg for reg in nodes(after, ir.RegionStmt) if reg.op.name == "tl.kernel_root")
    versions = root.attrs.get("tl.buffer_versions_map", {})
    assert (ub in versions) == eligible
    if eligible:
        assert int(versions[ub]) == 1


@pytest.mark.parametrize(
    "fixed,size", [(False, 96), (True, 96), (False, 100)], ids=["inferred-fits", "fixed-fits", "inferred-exceeds-pool"]
)
def test_ss_versions_share_capacity_across_aivs(fixed, size):
    buffers = [_tensor((size,), "uint64", f"ss{sid}", scope="shared.ss") for sid in range(2)]
    out = _tensor((4, 2), "uint64", "out")
    i = tirx.Var("i", "int32")
    tasks = []
    for sid, (buffer, core) in enumerate(zip(buffers, (1, 4))):
        tasks.append(unit(ir.TensorStore(buffer, [0], tirx.Cast("uint64", i)), core=core, cost=(1, 1)))
        tasks.append(unit(ir.TensorStore(out, [i, sid], buffer[0]), core=2, stage=2, cost=(1, 1)))
    loop = ir.For(
        i,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        seq(*tasks),
        annotations={"num_stages": 3, "enable_offset": True, "multi_buffer_eligible": list(buffers)},
    )
    annotations = {"tl.split_subcores": True}
    if fixed:
        annotations["tl.buffer_versions_map"] = {buffer: 2 for buffer in buffers}
    before = kernel(unit(loop, core=None), buffers=buffers, params=[out], annotations=annotations)
    if size == 100:
        with pytest.raises(RuntimeError, match="shared.ss|Manual schedule constraints are infeasible"):
            ascend_transform.AutoSchedule()(before)
        return
    after = ascend_transform.AutoSchedule()(before)
    root = next(reg for reg in nodes(after, ir.RegionStmt) if reg.op.name == "tl.kernel_root")
    versions = root.attrs["tl.buffer_versions_map"]
    # Both AIVs consume the same 3 KiB pool. Two versions of each fit exactly.
    assert all(int(versions[buffer]) == 2 for buffer in buffers)


def test_sf_hazard_uses_the_data_ring_variable_in_the_solver():
    # The consumer is two stages later. A one-version SF recurrence cannot
    # satisfy this manual schedule; it must use the group's requested ring.
    data = _tensor((32, 128), "float8_e4m3fn", "data", scope="shared.l0a")
    sf = _tensor((32, 2), "uint16", "sf", scope="shared.l0a.sf")
    source = _tensor((32, 128), data.dtype, "source", scope="shared.l1")
    scale_source = _tensor((32, 2), sf.dtype, "scale_source", scope="shared.l1")
    out = _tensor((4,), "uint16", "out")
    i = tirx.Var("i", "int32")
    tasks = seq(
        unit(copy(source, data), core=2, cost=(1, 1)),
        unit(copy(scale_source, sf), core=2, cost=(1, 1)),
        unit(ir.TensorStore(out, [i], sf[0, 0]), core=2, stage=2, cost=(1, 1)),
    )
    loop = ir.For(
        i,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        tasks,
        annotations={"num_stages": 3, "enable_offset": True, "multi_buffer_eligible": [data, sf]},
    )
    before = kernel(
        unit(loop, core=None),
        buffers=[data, sf, source, scale_source],
        params=[out],
        annotations={
            "tl.l0_sf_bindings": {sf: data},
            "tl.buffer_versions_map": {sf: 3},
        },
    )
    after = ascend_transform.AutoSchedule()(before)
    root = next(reg for reg in nodes(after, ir.RegionStmt) if reg.op.name == "tl.kernel_root")
    versions = root.attrs["tl.buffer_versions_map"]
    assert int(versions[data]) == int(versions[sf]) == 3
