"""Schedule units contracts."""

import pytest
import tvm_ffi
import tilelang.ascend.transform as ascend_transform
import tilelang.ascend.transform.z3_scheduler as z3_scheduler
import tilelang.ascend.language as T
from tilelang import tvm
from tvm import tirx
from testing.ascend._ir import copy, kernel, nodes, seq
from testing.ascend.auto_schedule._scheduled_ir import unit
from testing.ascend.auto_schedule._task_utils import (
    _bind_target,
    _collect_schedule_units,
    _collect_task_metadata,
    _make_program,
    _materialize_schedule_units,
)


@pytest.mark.parametrize("arity", [2, 3, 4])
@pytest.mark.parametrize("container", [list, tuple, tvm_ffi.Array])
def test_scheduler_dependency_conversion_accepts_sequences(arity, container):
    values = [0, 1, 2, 3][:arity]
    assert z3_scheduler._convert_int_tuples([container(values)], arity) == [tuple(values)]


@pytest.mark.parametrize("values", [None, []])
def test_scheduler_dependency_conversion_accepts_empty(values):
    assert z3_scheduler._convert_int_tuples(values, 3) == []


@pytest.mark.parametrize(
    "value, message",
    [
        ({"u": 0, "v": 1, "lat": 5}, "got dict"),
        ({0: 0, 1: 1, 2: 5}, "got dict"),
        ({0, 1, 5}, "got set"),
        ("015", "got str"),
        (b"015", "got bytes"),
        (bytearray(b"015"), "got bytearray"),
        (5, "got int"),
        ((0, 1), "got 2"),
        ((0, 1, 5, 7), "got 4"),
    ],
)
def test_scheduler_dependency_conversion_rejects_invalid_records(value, message):
    with pytest.raises(ValueError, match=f"Expected .*3 integers at entry 1, {message}"):
        z3_scheduler._convert_int_tuples([(0, 1, 5), value], 3)


@pytest.mark.parametrize("loop", [False, True], ids=["straight-line", "loop"])
def test_scheduler_dependency_conversion_through_ffi(monkeypatch, loop):
    calls = []

    def solve(*args, **kwargs):
        calls.append(args[4 if loop else 3])
        return ([0, 5], [], 5) if loop else ([0, 5], [0, 1])

    name = "z3_schedule_loop_python" if loop else "z3_schedule_python"
    monkeypatch.setattr(z3_scheduler, name, solve)
    schedule = tvm_ffi.get_global_func(f"tl.transform.{name}")

    def invoke(dependencies):
        if loop:
            return schedule(2, [5, 1], [1, 1], [1, 2], dependencies, [], [], [], [], [])
        return schedule([5, 1], [1, 1], [1, 2], dependencies, [])

    invalid_dependency = {"u": 0, "v": 1, "lat": 5}
    if loop:
        invalid_dependency["distance"] = 0
    with pytest.raises(ValueError, match="Expected a sequence of .* integers at entry 0"):
        invoke([invalid_dependency])
    assert calls == []

    dependency = (0, 1, 0, 5) if loop else (0, 1, 5)
    result = invoke(tvm_ffi.Array([tvm_ffi.Array(dependency)]))
    assert calls == [[dependency]]
    assert list(result[0] if loop else result) == [0, 5]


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
    statements = stmt.seq if isinstance(stmt, tirx.SeqStmt) else [stmt]
    return [
        int(statement.node["stage"])
        for statement in statements
        if isinstance(statement, tirx.AttrStmt) and statement.attr_key == "tl.schedule_unit"
    ]


def test_materialize_schedule_units_builds_trivial_guarded_schedule():
    mod = _materialize_schedule_units(_bind_target(_make_guarded_program()))
    schedule_units = _collect_schedule_units(mod)
    task_metadata = _collect_task_metadata(mod)

    assert schedule_units
    assert all(int(unit.node["stage"]) == -1 for unit in schedule_units)
    assert all(len(unit.node) == 1 for unit in schedule_units)
    assert sum(isinstance(unit.body, tirx.IfThenElse) for unit in schedule_units) >= 2
    assert task_metadata["latency"] == []
    assert task_metadata["ii"] == []


def test_materialize_schedule_units_normalizes_partial_manual_stages():
    mod = _materialize_schedule_units(_bind_target(_make_partially_staged_program()))
    loop_units = [unit for unit in _collect_schedule_units(mod) if isinstance(unit.body, tirx.For)]

    assert len(loop_units) == 1
    assert _direct_schedule_unit_stages(loop_units[0].body.body) == [1, 0]


def _scheduled_copies(*, cost=(1, 1), malformed=False, staged=False):
    a = tirx.decl_buffer((4, 64), "float32", name="A")
    c = tirx.decl_buffer((4, 64), "float32", name="C")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    i = tirx.Var("i", "int32")
    producer = unit(copy(a, ub, src_indices=[i, 0], src_shape=[1, 64]), core=0, cost=cost)
    consumer = unit(copy(ub, c, dst_indices=[i, 0], dst_shape=[1, 64]), core=0, stage=1 if staged else 0, cost=cost)
    if malformed:
        body = tirx.AttrStmt({"stage": 0}, "tl.schedule_unit", 1, seq(producer.body, consumer.body))
    else:
        body = seq(consumer, producer) if staged else seq(producer, consumer)
    loop = tirx.For(
        i, 0, 4, tirx.ForKind.SERIAL, body, annotations={"enable_offset": staged, "num_stages": 2, "multi_buffer_eligible": [ub.data]}
    )
    return kernel(unit(loop, core=None), buffers=[ub], params=[a, c])


def test_auto_schedule_preserves_explicit_stage_dependencies():
    before = _scheduled_copies(staged=True)
    after = ascend_transform.AutoSchedule()(before)
    (loop_unit,) = [node for node in _collect_schedule_units(after) if isinstance(node.body, tirx.For)]
    # Stage order is explicitly requested by this input. Other scheduling
    # choices are deliberately left unasserted.
    assert _direct_schedule_unit_stages(loop_unit.body.body) == [0, 1]


@pytest.mark.parametrize("block", [4, 8, 16])
@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint-tiles", "overlapping-tiles"])
def test_dynamic_tail_regions_preserve_only_required_recurrences(monkeypatch, block, overlap):
    batch, length, core, iteration = [tirx.Var(name, "int32") for name in ("batch", "length", "core", "iteration")]
    gm = tirx.decl_buffer((batch, length, 64), "float32", name="gm")
    ub = tirx.decl_buffer((block, 64), "float32", name="ub", scope="shared.dyn")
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
    loop = tirx.For(
        iteration,
        0,
        tirx.ceildiv(tirx.ceildiv(length, block) * batch, 64),
        tirx.ForKind.SERIAL,
        body,
        annotations={"num_stages": 3, "multi_buffer_eligible": [ub.data]},
    )
    guarded_loop = tirx.AttrStmt(tirx.all(batch > 0, length > 0, core >= 0, core < 64), "tl.assume", "valid dimensions and core", loop)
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
    with pytest.raises(tvm.error.InternalError, match=message):
        ascend_transform.AutoSchedule()(before)


@pytest.mark.parametrize("eligible", [False, True], ids=["ordinary-dependency", "owner-exclusion"])
@pytest.mark.parametrize("second_stage", [0, 1], ids=["same-stage", "offset-stage"])
def test_single_version_sibling_owners_preserve_dependency_kind(eligible, second_stage):
    a = tirx.decl_buffer((1,), "int32", name="A")
    ub = tirx.decl_buffer((1,), "int32", name="ub", scope="shared.dyn")
    owners = []
    for index in range(2):
        i = tirx.Var(f"owner{index}", "int32")
        write = tirx.BufferStore(ub, index + 1, [0])
        if index == 0:
            write = tirx.SBlock([], [], [], "SIMD_VF", write)
        # The shared MTE2 pipe fixes physical owner order. Without it, the
        # ordinary dependency can be satisfied by reversing modulo phases.
        body = seq(unit(copy(a, ub), core=0, stage=-1, cost=(1, 1)), unit(write, core=0, stage=-1, cost=(1, 1)))
        owner = tirx.For(i, 0, 1, tirx.ForKind.SERIAL, body, annotations={"multi_buffer_eligible": [ub.data]} if eligible else {})
        owners.append(unit(owner, core=None, stage=second_stage if index else 0))
    outer = tirx.For(
        tirx.Var("outer", "int32"), 0, 4, tirx.ForKind.SERIAL, seq(*owners), annotations={"num_stages": 2, "enable_offset": True}
    )
    before = kernel(unit(outer, core=None, stage=-1), buffers=[ub], params=[a], annotations={"tl.buffer_versions_map": {ub.data: 1}})
    if not eligible and second_stage:
        with pytest.raises(RuntimeError, match="Manual schedule constraints are infeasible"):
            ascend_transform.AutoSchedule()(before)
        return
    after = ascend_transform.AutoSchedule()(before)
    (scheduled_outer,) = [loop for loop in nodes(after, tirx.For) if loop.loop_var.same_as(outer.loop_var)]
    assert _direct_schedule_unit_stages(scheduled_outer.body) == [0, second_stage]
    root = next(block for block in nodes(after, tirx.SBlock) if block.name_hint == "tilelang_root")
    versions = root.annotations.get("tl.buffer_versions_map", {})
    assert (ub.data in versions) == eligible
    if eligible:
        assert int(versions[ub.data]) == 1


@pytest.mark.parametrize(
    "fixed,size", [(False, 96), (True, 96), (False, 100)], ids=["inferred-fits", "fixed-fits", "inferred-exceeds-pool"]
)
def test_ss_versions_share_capacity_across_aivs(fixed, size):
    buffers = [tirx.decl_buffer((size,), "uint64", name=f"ss{sid}", scope="shared.ss") for sid in range(2)]
    out = tirx.decl_buffer((4, 2), "uint64", name="out")
    i = tirx.Var("i", "int32")
    tasks = []
    for sid, (buffer, core) in enumerate(zip(buffers, (1, 4))):
        tasks.append(unit(tirx.BufferStore(buffer, tirx.Cast("uint64", i), [0]), core=core, cost=(1, 1)))
        tasks.append(unit(tirx.BufferStore(out, buffer[0], [i, sid]), core=2, stage=2, cost=(1, 1)))
    loop = tirx.For(
        i,
        0,
        4,
        tirx.ForKind.SERIAL,
        seq(*tasks),
        annotations={"num_stages": 3, "enable_offset": True, "multi_buffer_eligible": [buffer.data for buffer in buffers]},
    )
    annotations = {"tl.split_subcores": True}
    if fixed:
        annotations["tl.buffer_versions_map"] = {buffer.data: 2 for buffer in buffers}
    before = kernel(unit(loop, core=None), buffers=buffers, params=[out], annotations=annotations)
    if size == 100:
        with pytest.raises(RuntimeError, match="shared.ss|Manual schedule constraints are infeasible"):
            ascend_transform.AutoSchedule()(before)
        return
    after = ascend_transform.AutoSchedule()(before)
    root = next(block for block in nodes(after, tirx.SBlock) if block.name_hint == "tilelang_root")
    versions = root.annotations["tl.buffer_versions_map"]
    # Both AIVs consume the same 3 KiB pool. Two versions of each fit exactly.
    assert all(int(versions[buffer.data]) == 2 for buffer in buffers)


def test_sf_hazard_uses_the_data_ring_variable_in_the_solver():
    # The consumer is two stages later. A one-version SF recurrence cannot
    # satisfy this manual schedule; it must use the group's requested ring.
    data = tirx.decl_buffer((32, 128), "float8_e4m3fn", name="data", scope="shared.l0a")
    sf = tirx.decl_buffer((32, 2), "uint16", name="sf", scope="shared.l0a.sf")
    source = tirx.decl_buffer((32, 128), data.dtype, name="source", scope="shared.l1")
    scale_source = tirx.decl_buffer((32, 2), sf.dtype, name="scale_source", scope="shared.l1")
    out = tirx.decl_buffer((4,), "uint16", name="out")
    i = tirx.Var("i", "int32")
    tasks = seq(
        unit(copy(source, data), core=2, cost=(1, 1)),
        unit(copy(scale_source, sf), core=2, cost=(1, 1)),
        unit(tirx.BufferStore(out, sf[0, 0], [i]), core=2, stage=2, cost=(1, 1)),
    )
    loop = tirx.For(
        i,
        0,
        4,
        tirx.ForKind.SERIAL,
        tasks,
        annotations={"num_stages": 3, "enable_offset": True, "multi_buffer_eligible": [data.data, sf.data]},
    )
    before = kernel(
        unit(loop, core=None),
        buffers=[data, sf, source, scale_source],
        params=[out],
        annotations={
            "tl.l0_sf_bindings": {sf.data: data.data},
            "tl.buffer_versions_map": {sf.data: 3},
        },
    )
    after = ascend_transform.AutoSchedule()(before)
    root = next(block for block in nodes(after, tirx.SBlock) if block.name_hint == "tilelang_root")
    versions = root.annotations["tl.buffer_versions_map"]
    assert int(versions[data.data]) == int(versions[sf.data]) == 3
