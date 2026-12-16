"""Atomic task boundaries and per-core candidate synchronization."""

import pytest
import tvm_ffi
import tvm_tirx
import tilelang.ascend.language as T
from tilelang.ascend import transform
from tvm_tirx import ir, tirx
from testing.ascend._ir import calls, copy, kernel, nodes, region, seq, statements
from testing.ascend.auto_schedule._scheduled_ir import unit


def _tensor(shape, dtype, name, scope="global"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope=scope))


@pytest.mark.parametrize(
    "case, message",
    [
        ("cross-pipe", "exactly one Ascend hardware pipe"),
        ("cross-core", "both AIC and AIV HBM paths"),
        ("scalar-fill", "exactly one Ascend hardware pipe"),
        ("vector-copy", "exactly one Ascend hardware pipe"),
        ("two-syncs", "must be the task's only statement"),
        ("nested-per-core", "cannot be nested inside"),
    ],
)
def test_invalid_atomic_task(case, message):
    @T.prim_func
    def before(A: T.Tensor((16, 16), "float32")):
        with T.Kernel(1):
            l1 = T.alloc_l1((16, 16), "float32")
            l0 = T.alloc_l0a((16, 16), "float32")
            ub = T.alloc_shared((16, 16), "float32")
            other = T.alloc_shared((16, 16), "float32")
            with T.Task():
                if case == "cross-pipe":
                    T.copy(A, l1)
                    T.copy(l1, l0)
                elif case == "cross-core":
                    T.copy(A, l1)
                    T.copy(A, ub)
                elif case == "scalar-fill":
                    T.copy(A, ub)
                    T.fill(ub, 0)
                elif case == "vector-copy":
                    T.copy(A, ub)
                    T.copy(ub, other)
                elif case == "two-syncs":
                    T.ascend_sync_inter_arrive("PIPE_V", 3)
                    T.ascend_sync_inter_wait("PIPE_V", 3)
                else:
                    with T.PerCoreTask():
                        T.copy(A, ub)

    with pytest.raises(RuntimeError, match=message):
        transform.MaterializeScheduleUnits()(tvm_tirx.IRModule({"main": before}))


@pytest.mark.parametrize("explicit, mixed", [(True, False), (False, False), (True, True)], ids=["explicit", "inferred", "mixed"])
def test_per_core_candidates_preserve_conditions(explicit, mixed):
    @T.prim_func
    def before(A: T.Tensor((16, 16), "float32"), B: T.Tensor((16, 16), "float32"), enabled: T.bool):
        with T.Kernel(1):
            l1 = T.alloc_l1((16, 16), "float32")
            with T.PerCoreTask():
                if enabled:
                    if explicit:
                        with T.Task():
                            T.copy(A, l1)
                    else:
                        T.copy(A, l1)
                if not enabled:
                    if explicit and not mixed:
                        with T.Task():
                            T.copy(B, l1)
                    else:
                        T.copy(B, l1)

    after = transform.MaterializeScheduleUnits()(tvm_tirx.IRModule({"main": before}))
    groups = [node for node in nodes(after, ir.RegionStmt) if "tl.ascend_per_core_task" in node.attrs]
    assert len(groups) == 1
    candidates = [node for node in nodes(groups[0].body, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
    assert len(candidates) == 2
    assert len(nodes(groups[0].body, ir.If)) == 2


@pytest.mark.parametrize("copy_first", [True, False], ids=["copy-then-conditional-fill", "fill-or-copy"])
def test_per_core_candidate_preserves_internal_condition(copy_first):
    @T.prim_func
    def before(A: T.Tensor((16, 16), "float32"), needs_padding: T.bool):
        with T.Kernel(1):
            l1 = T.alloc_l1((16, 16), "float32")
            with T.PerCoreTask(), T.Task():
                if copy_first:
                    T.copy(A, l1)
                if needs_padding:
                    T.fill(l1, 0)
                elif not copy_first:
                    T.copy(A, l1)

    (original,) = [node for node in nodes(before, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
    after = transform.MaterializeScheduleUnits()(tvm_tirx.IRModule({"main": before}))
    (group,) = [node for node in nodes(after, ir.RegionStmt) if "tl.ascend_per_core_task" in node.attrs]
    (candidate,) = [node for node in nodes(group.body, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
    assert len(group.body.seq) == 1 and group.body.seq[0].same_as(candidate)
    tvm_tirx.ir.assert_structural_equal(candidate.body, original.body)


@pytest.mark.parametrize(
    "case, message",
    [
        ("cross-pipe", "exactly one inferred hardware pipe"),
        ("cross-core", "both AIC and AIV HBM paths"),
        ("nested-task", "Nested T.Task"),
        ("inter-core-sync", "must be the task's only statement"),
    ],
)
def test_per_core_candidate_validates_internal_branches(case, message):
    @T.prim_func
    def before(A: T.Tensor((16, 16), "float32"), needs_padding: T.bool):
        with T.Kernel(1):
            l1 = T.alloc_l1((16, 16), "float32")
            l0 = T.alloc_l0a((16, 16), "float32")
            ub = T.alloc_shared((16, 16), "float32")
            with T.PerCoreTask(), T.Task():
                T.copy(A, l1)
                if needs_padding:
                    T.fill(l1, 0)
                elif case == "cross-pipe":
                    T.copy(l1, l0)
                elif case == "cross-core":
                    T.copy(A, ub)
                elif case == "nested-task":
                    with T.Task():
                        T.fill(l1, 0)
                else:
                    T.ascend_sync_inter_arrive("PIPE_MTE2", 3)

    with pytest.raises(RuntimeError, match=message):
        transform.MaterializeScheduleUnits()(tvm_tirx.IRModule({"main": before}))


@pytest.mark.parametrize("routing", ["constant", "parameter", "local"])
@pytest.mark.parametrize("bound_guard", [False, True])
@pytest.mark.parametrize("enclosing_loop", [False, True])
@pytest.mark.parametrize("side_effect", [False, True])
def test_per_core_fixpipe_candidates_keep_separate_routes(routing, bound_guard, enclosing_loop, side_effect):
    accum = _tensor((16, 16), "float32", "accum", scope="shared.l0c")
    ub = _tensor((16, 16), "float32", "ub", scope="shared.dyn")
    counter = _tensor((4,), "int32", "counter")
    sid, block = tirx.Var("sid", "int32"), tirx.Var("block", "int32")
    selected = block % 2 == 0
    prefix, candidates = [], []
    if bound_guard:
        condition = tirx.Var("condition", "bool")
        prefix.append(unit(ir.Bind(condition, selected), core=0).body.seq[0])
        selected = condition
    for index in range(2):
        target = ir.IntImm("int32", index) if routing == "constant" else (block // 2 + index) % 2
        body = []
        if routing == "local":
            route = tirx.Var(f"route{index}", "int32")
            body.append(ir.Bind(route, target))
            target = route
        if side_effect:
            body.append(ir.TensorStore(counter, [block], counter[block] + 1))
        body.append(copy(accum, ub, annotations={"sub_blockid": target}))
        candidates.append(ir.If(selected if index == 0 else tirx.Not(selected), unit(seq(*body), core=0).body, None))
    body = unit(
        ir.RegionStmt(
            ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.ascend_per_core_task": {}}), ir.SeqStmt([*prefix, *candidates]), []
        ),
        core=None,
    )
    if enclosing_loop:
        body = unit(ir.For(tirx.Var("i", "int32"), 0, sid + 2, 1, ir.ForKind.DEFAULT, ir.SeqStmt([body])), core=None)
    before = kernel(body, buffers=[accum, ub], params=[block, counter])
    launch = ir.RegionStmt(
        ir.Op.get("tirx.launch_thread"),
        [ir.StringImm("cthread"), ir.IntImm("int32", 2)],
        [sid],
        ir.DictAttrs({}),
        before["main"].body,
        [],
    )
    before = tvm_tirx.IRModule({"main": before["main"].with_body(ir.SeqStmt([launch]))})
    if side_effect and routing == "local":
        with pytest.raises(RuntimeError, match="Fixpipe routing.*external side effects"):
            transform.AssignCore()(before)
        return
    after = transform.AssignCore()(before)
    assert not tirx.analysis.undefined_vars(after["main"].body, after["main"].params)
    groups = [
        (stmt, parents)
        for stmt, parents in statements(after)
        if isinstance(stmt, ir.RegionStmt) and "tl.ascend_per_core_task" in stmt.attrs
    ]
    assert len(groups) == 2
    analyzer = tvm_tirx.sym.Analyzer()
    for group, parents in groups:
        projected_sid = int(group.attrs["tl.ascend_per_core_task"]["subcore"])
        assert int(group.attrs["tl.ascend_per_core_task"]["core_mask"]) == 2
        copies = calls(group, "tl.tileop.ascend_copy")
        assert len(copies) == (1 if routing == "constant" else 2)
        assert {int(call.attrs["sub_blockid"]) for call in copies} == {projected_sid}
        for statement, ancestors in statements(group.body):
            if isinstance(statement, (ir.Evaluate, ir.Bind, ir.TensorStore)):
                assert any(isinstance(parent, ir.RegionStmt) and "tl.ascend_task" in parent.attrs for parent in ancestors)
        active = ir.const(True, "bool")
        for parent in parents:
            if isinstance(parent, ir.If):
                active = tirx.And(active, parent.condition)
        for block_id in range(4):
            route = block_id % 2 if routing == "constant" else (block_id // 2 + block_id % 2) % 2
            expected = routing == "local" or route == projected_sid
            actual = analyzer.simplify(
                tvm_ffi.structural_map(active, (ir.Var, lambda v, bid=block_id: ir.IntImm("int32", bid) if v.same_as(block) else v))
            )
            assert isinstance(actual, ir.IntImm) and bool(actual.value) == expected


@pytest.mark.parametrize("direction", ["load", "store"])
def test_per_core_vector_candidates_project_to_distinct_aivs(direction):
    gm = _tensor((256,), "float32", "gm")
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    sid, block = tirx.Var("sid", "int32"), tirx.Var("block", "int32")
    selected = (block + sid) % 2 == 0
    candidates = []
    for index in range(2):
        offset = index * 128 + sid * 64
        operation = (
            copy(gm, ub, src_indices=[offset], src_shape=[64])
            if direction == "load"
            else copy(ub, gm, dst_indices=[offset], dst_shape=[64])
        )
        candidates.append(ir.If(selected if index == 0 else tirx.Not(selected), unit(operation, core=0).body, None))
    group = ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.ascend_per_core_task": {}}), ir.SeqStmt(candidates), [])
    before = kernel(unit(group, core=None), buffers=[ub], params=[gm, block])
    launch = ir.RegionStmt(
        ir.Op.get("tirx.launch_thread"),
        [ir.StringImm("cthread"), ir.IntImm("int32", 2)],
        [sid],
        ir.DictAttrs({}),
        before["main"].body,
        [],
    )
    before = tvm_tirx.IRModule({"main": before["main"].with_body(ir.SeqStmt([launch]))})
    after = transform.AssignCore()(before)
    groups = [node for node in nodes(after, ir.RegionStmt) if "tl.ascend_per_core_task" in node.attrs]
    assert len(groups) == 2
    storages = []
    for group in groups:
        projected_sid = int(group.attrs["tl.ascend_per_core_task"]["subcore"])
        assert int(group.attrs["tl.ascend_per_core_task"]["core_mask"]) == (1 if projected_sid == 0 else 4)
        operations = calls(group, "tl.tileop.ascend_copy")
        assert len(operations) == 2
        for index, operation in enumerate(operations):
            source, destination = [operand.args[0] for operand in operation.args]
            global_access, local_access = (source, destination) if direction == "load" else (destination, source)
            assert global_access.source.same_as(gm)
            assert int(tvm_tirx.sym.Analyzer().simplify(global_access.indices[0])) == index * 128 + projected_sid * 64
            if index == 0:
                storages.append(local_access.source)
            else:
                assert local_access.source.same_as(storages[-1])
    assert not storages[0].same_as(storages[1])


@pytest.mark.parametrize(
    "routing, sync_inside, sids, enclosing_loop",
    [
        ("mixed", True, 2, False),
        ("implicit", True, 2, False),
        ("local", True, 2, False),
        ("sid", True, 2, False),
        ("sid-expression", True, 2, False),
        ("mixed", True, 2, True),
        ("explicit", True, 2, False),
        ("parameter", True, 2, False),
        ("mixed", False, 2, False),
        ("sid", False, 2, False),
        ("implicit", True, 1, False),
    ],
)
def test_per_core_fixpipe_sync_requires_single_execution(routing, sync_inside, sids, enclosing_loop):
    accum = _tensor((16, 16), "float32", "accum", scope="shared.l0c")
    ub = _tensor((16, 16), "float32", "ub", scope="shared.dyn")
    sid, block = tirx.Var("sid", "int32"), tirx.Var("block", "int32")
    sync = [
        unit(ir.Evaluate(tirx.call_intrin(op, 0, "PIPE_FIX", 15, ty="handle")), core=0)
        for op in ("tl.ascend_cross_core_set_flag", "tl.ascend_cross_core_wait_flag")
    ]
    candidates = []
    for index in range(2):
        target = (block // 2 + index) % 2 if routing == "parameter" else ir.IntImm("int32", index)
        annotations, prefix = {}, []
        if routing == "sid":
            target = sid
        elif routing == "sid-expression":
            target = tirx.if_then_else(block // 2 % 2 == 0, sid, 1 - sid)
        elif routing == "local":
            route = tirx.Var(f"route{index}", "int32")
            prefix.append(ir.Bind(route, (block // 2 + index) % 2))
            target = route
        if routing != "implicit" and (routing != "mixed" or index == 1):
            annotations["sub_blockid"] = target
        candidate = unit(seq(*prefix, copy(accum, ub, annotations=annotations)), core=0).body
        candidates.append(ir.If(block % 2 == index, candidate, None))
    body = seq(candidates[0], *(event.body.seq[0] for event in sync), candidates[1]) if sync_inside else seq(*candidates)
    group = unit(ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.ascend_per_core_task": {}}), body, []), core=None)
    body = group if sync_inside else seq(group, *sync)
    if enclosing_loop:
        body = unit(ir.For(tirx.Var("i", "int32"), 0, sid + 2, 1, ir.ForKind.DEFAULT, ir.SeqStmt([body])), core=None)
    before = kernel(body, buffers=[accum, ub], params=[block], annotations={"vector_count": ir.IntImm("int32", sids)})
    launch = ir.RegionStmt(
        ir.Op.get("tirx.launch_thread"),
        [ir.StringImm("cthread"), ir.IntImm("int32", sids)],
        [sid],
        ir.DictAttrs({}),
        before["main"].body,
        [],
    )
    before = tvm_tirx.IRModule({"main": before["main"].with_body(ir.SeqStmt([launch]))})
    if sync_inside and sids == 2 and routing in ("mixed", "implicit", "local", "sid", "sid-expression"):
        with pytest.raises(RuntimeError, match="PerCoreTask.*explicit synchronization.*Fixpipe.*outside"):
            transform.AssignCore()(before)
        return
    after = transform.AssignCore()(before)
    events = {
        operation: [
            (statement.value, parents)
            for statement, parents in statements(after)
            if isinstance(statement, ir.Evaluate) and calls(statement, "tl.ascend_cross_core_" + operation + "_flag")
        ]
        for operation in ("set", "wait")
    }
    assert events["set"] and events["wait"]
    analyzer = tvm_tirx.sym.Analyzer()
    for block_id in range(4):
        selected = {}
        for operation, candidates in events.items():
            active_events = []
            for event, parents in candidates:
                active = ir.const(True, "bool")
                for parent in parents:
                    if isinstance(parent, ir.If):
                        active = tirx.And(active, parent.condition)
                active = analyzer.simplify(
                    tvm_ffi.structural_map(active, (ir.Var, lambda v, bid=block_id: ir.IntImm("int32", bid) if v.same_as(block) else v))
                )
                assert isinstance(active, ir.IntImm)
                if int(active):
                    active_events.append(event)
            (selected[operation],) = active_events
        tvm_tirx.ir.assert_structural_equal(selected["set"].args, selected["wait"].args)


@pytest.mark.parametrize("conditional_padding", [False, True], ids=["copy", "copy-then-conditional-fill"])
def test_sync_set_is_migrated_into_each_per_core_candidate(conditional_padding):
    a = _tensor((16, 16), "float32", "A")
    b = _tensor((16, 16), "float32", "B")
    l1 = _tensor((16, 16), "float32", "l1", scope="shared.l1")
    l0 = _tensor((16, 16), "float32", "l0", scope="shared.l0a")
    enabled = tirx.Var("enabled", "bool")
    needs_padding = tirx.Var("needs_padding", "bool")
    padding = ir.If(
        needs_padding,
        ir.SeqStmt([ir.Evaluate(ir.Call(ir.Op.get("tl.tileop.fill"), [region(l1, 2), ir.const(0, "float32")], ty="handle"))]),
        None,
    )
    candidates = seq(
        *[
            ir.If(guard, unit(seq(copy(source, l1), padding) if conditional_padding else copy(source, l1), core=2).body, None)
            for source, guard in ((a, enabled), (b, tirx.Not(enabled)))
        ]
    )
    group = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.ascend_per_core_task": {"core_mask": ir.IntImm("int64", 2)}}),
        candidates,
        [],
    )
    before = kernel(seq(unit(group, core=None), unit(copy(l1, l0), core=2)), buffers=[l1, l0], params=[a, b, enabled, needs_padding])
    after = transform.InsertSync()(before)
    sets = [
        stmt.value
        for stmt, _ in statements(after)
        if isinstance(stmt, ir.Evaluate)
        and isinstance(stmt.value, ir.Call)
        and isinstance(stmt.value.op, ir.Op)
        and stmt.value.op.name == "tl.ascend_set_flag"
        and stmt.value.args[0].value == "MTE2_MTE1"
    ]
    waits = [call for call in calls(after, "tl.ascend_wait_flag") if call.args[0].value == "MTE2_MTE1"]
    assert len(sets) == 2 and len(waits) == 1
    guards = []
    for stmt, parents in statements(after):
        if isinstance(stmt, ir.Evaluate) and any(stmt.value.same_as(event) for event in sets):
            (guard,) = [parent.condition for parent in parents if isinstance(parent, ir.If)]
            guards.append(guard)
            sequence = next(parent.then_case for parent in reversed(parents) if isinstance(parent, ir.If))
            (candidate,) = [child for child in sequence.seq if calls(child, "tl.tileop.ascend_copy")]
            assert sequence.seq[0].same_as(candidate)
            assert len(calls(candidate, "tl.tileop.fill")) == int(conditional_padding)
    assert len(guards) == 2
    assert tvm_tirx.sym.Analyzer().can_prove(tirx.Or(*guards))
    assert all(tvm_tirx.sym.Analyzer().can_prove_equal(event.args[1], waits[0].args[1]) for event in sets)


def test_guarded_per_core_task_keeps_wider_sync_outside_candidates():
    a = _tensor((16, 16), "float32", "A")
    l1 = _tensor((16, 16), "float32", "l1", scope="shared.l1")
    l0 = _tensor((16, 16), "float32", "l0", scope="shared.l0a")
    enabled = tirx.Var("enabled", "bool")
    group = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.ascend_per_core_task": {"core_mask": ir.IntImm("int64", 2)}}),
        unit(copy(a, l1), core=2).body,
        [],
    )
    before = kernel(
        seq(unit(copy(a, l1), core=2), unit(group, core=None, guard=enabled), unit(copy(l1, l0), core=2)),
        buffers=[l1, l0],
        params=[a, enabled],
    )
    after = transform.InsertSync()(before)
    sets = []
    for stmt, parents in statements(after):
        if isinstance(stmt, ir.Evaluate) and calls(stmt, "tl.ascend_set_flag"):
            assert not any(isinstance(parent, ir.RegionStmt) and "tl.ascend_per_core_task" in parent.attrs for parent in parents)
            assert not any(isinstance(parent, ir.If) for parent in parents)
            sets.append(stmt.value)
    assert sets and calls(after, "tl.ascend_wait_flag")


@pytest.mark.parametrize("dynamic", [False, True], ids=["static-fill", "dynamic-fill"])
def test_fill_outside_vf_synchronizes_on_scalar_pipe(dynamic):
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    out = _tensor((64,), "float32", "out")
    extent = tirx.Var("extent", "int32")
    fill = ir.Evaluate(
        ir.Call(ir.Op.get("tl.tileop.fill"), [region(ub, 2, shape=[extent if dynamic else 64]), ir.const(0, "float32")], ty="handle")
    )
    before = kernel(seq(unit(fill), unit(copy(ub, out))), buffers=[ub], params=[out, extent])
    after = transform.InsertSync()(before)
    for op in ("set", "wait"):
        assert len([call for call in calls(after, "tl.ascend_" + op + "_flag") if call.args[0].value == "S_MTE3"]) == 1
