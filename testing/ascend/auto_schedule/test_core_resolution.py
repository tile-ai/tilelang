"""Core assignment follows storage access and scalar availability."""

import pytest
import tvm_ffi
import tvm_tirx as tvm
import tilelang.ascend.language as T
from tilelang.ascend import transform
from tilelang.language import proxy
from tvm_tirx import ir, prim, tirx
from testing.ascend._ir import allocated_buffer, calls, copy, kernel, nodes, seq
from testing.ascend.auto_schedule._scheduled_ir import copy_ring, unit


def _tasks(mod):
    return [node for node in nodes(mod, ir.RegionStmt) if "tl.ascend_task" in node.attrs]


def _launch_cthread(func, sid):
    launched = ir.RegionStmt(ir.Op.get("tirx.launch_thread"), [ir.StringImm("cthread"), 2], [sid], ir.DictAttrs({}), func.body, [])
    return tvm.IRModule({"main": func.with_body(launched)})


@pytest.mark.parametrize("scope, expected", [("shared.dyn", 5), ("shared.l1", 2)])
@pytest.mark.parametrize("sids", [1, 2])
def test_copy_destination_selects_core(scope, expected, sids):
    a = tirx.Var("A", tirx.TensorType((16, 16), "float32"))
    local = tirx.Var("local", tirx.TensorType((16, 16), "float32", scope=scope))
    before = kernel(unit(copy(a, local), core=0), buffers=[local], params=[a], annotations={"vector_count": ir.IntImm("int32", sids)})
    after = transform.AssignCore()(before)
    (task,) = _tasks(after)
    assert int(task.attrs["tl.ascend_task"]["core_mask"]) == (expected & (3 if sids == 1 else 7))


def test_scalar_cannot_mix_cube_and_vector_local_memory():
    ub = tirx.Var("ub", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    l1 = tirx.Var("l1", tirx.TensorType((1,), "int32", scope="shared.l1"))
    value = tirx.Var("value", "int32")
    before = kernel(unit(ir.Bind(value, ub[0] + l1[0]), core=0), buffers=[ub, l1])
    with pytest.raises(RuntimeError, match="incompatible core-local memories"):
        transform.AssignCore()(before)


@pytest.mark.parametrize(
    "producer_scope, consumer_scope", [("shared.dyn", "shared.l1"), ("shared.l1", "shared.dyn")], ids=["vector-to-cube", "cube-to-vector"]
)
def test_core_local_condition_cannot_control_other_core(producer_scope, consumer_scope):
    pred = tirx.Var("pred", tirx.TensorType((1,), "int32", scope=producer_scope))
    a = tirx.Var("A", tirx.TensorType((16, 16), "float32"))
    dst = tirx.Var("dst", tirx.TensorType((16, 16), "float32", scope=consumer_scope))
    condition = tirx.Var("condition", "bool")
    before = kernel(
        seq(unit(ir.Bind(condition, pred[0] > 0), core=0), unit(copy(a, dst), core=0, guard=condition)), buffers=[pred, dst], params=[a]
    )
    with pytest.raises(RuntimeError, match="unavailable on every legal execution core"):
        transform.AssignCore()(before)


@pytest.mark.parametrize("mixed", [False, True], ids=["vector-only", "shared-with-cube"])
def test_counter_updates_cover_all_protocol_cores(mixed):
    before = copy_ring(prepared=True, owners=2, core=7)
    counter = allocated_buffer(before, "epoch")
    if mixed:
        # The first owner consumes L0C on Cube and shares the UB epoch with
        # Vector. Only this copy changes; the counter producer remains flexible.
        accum = tirx.Var("accum", tirx.TensorType((1, 64), "float32", scope="shared.l0c"))
        ub = allocated_buffer(before, "ub")
        changed = False

        def add_cube_reader(node):
            nonlocal changed
            if (
                not changed
                and isinstance(node, ir.RegionStmt)
                and "tl.ascend_task" in node.attrs
                and any(call.op.name == "tl.tileop.ascend_copy" for call in nodes(node.body, ir.Call))
            ):
                changed = True
                return unit(copy(accum, ub), core=2).body
            return node

        func = before["main"]
        body = tvm_ffi.structural_map(func.body, (ir.RegionStmt, add_cube_reader))
        # The pass reasons about the L0C source scope; the allocation belongs
        # to the kernel even though no producer is needed in this pass input.
        alloc_accum = ir.Bind(accum, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[accum.ty], ty=accum.ty))

        def add_accum_alloc(node):
            if node.attrs.get("tl.block_name") == "tilelang_root":
                return ir.RegionStmt(
                    node.op,
                    node.args,
                    node.body_params,
                    node.attrs,
                    ir.SeqStmt([alloc_accum, *node.body.seq]),
                    node.result_vars,
                    loc=node.loc,
                )
            return node

        body = tvm_ffi.structural_map(body, (ir.RegionStmt, add_accum_alloc))
        before = tvm.IRModule({"main": func.with_body(body)})
    after = transform.ResolveCore()(before)
    writes = [task for task in _tasks(after) if any(store.dest.same_as(counter) for store in nodes(task.body, ir.TensorStore))]
    assert len(writes) == 3
    assert {int(task.attrs["tl.ascend_task"]["core_mask"]) for task in writes} == ({7} if mixed else {5})


def test_control_extent_restricts_flexible_scalar_task():
    ub = tirx.Var("ub", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((4,), "int32"))
    i = tirx.Var("i", "int32")
    loop = ir.For(i, 0, ub[0], 1, ir.ForKind.DEFAULT, unit(ir.TensorStore(out, [i], i), core=7))
    before = kernel(unit(loop, core=None), buffers=[ub], params=[out])
    after = transform.ResolveCore()(before)
    assert {int(task.attrs["tl.ascend_task"]["core_mask"]) for task in _tasks(after)} == {5}


@pytest.mark.parametrize("control", ["bound", "assume"])
def test_control_reads_must_be_available_on_child_core(control):
    ub = tirx.Var("ub", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    a = tirx.Var("A", tirx.TensorType((16, 16), "float32"))
    l1 = tirx.Var("l1", tirx.TensorType((16, 16), "float32", scope="shared.l1"))
    i = tirx.Var("i", "int32")
    loop = ir.For(i, 0, ub[0] if control == "bound" else 1, 1, ir.ForKind.DEFAULT, unit(copy(a, l1), core=2))
    if control == "assume":
        loop = ir.SeqStmt([ir.Evaluate(ir.Call(ir.Op.get("tirx.assume_always"), [ub[0] >= 0], ty="void")), loop])
    before = kernel(unit(loop, core=None), buffers=[ub, l1], params=[a])
    with pytest.raises(RuntimeError, match="Cannot evaluate a loop bound or control guard"):
        transform.ResolveCore()(before)


@pytest.mark.parametrize("source", ["global", "shared.dyn"])
def test_epoch_guard_producer_must_cover_all_protocol_cores(source):
    pred = tirx.Var("pred", tirx.TensorType((1,), "int32", scope=source))
    ub = tirx.Var("ub", tirx.TensorType((16, 16), "float32", scope="shared.dyn"))
    accum = tirx.Var("accum", tirx.TensorType((16, 16), "float32", scope="shared.l0c"))
    out = tirx.Var("out", tirx.TensorType((16, 16), "float32"))
    epoch = tirx.Var("epoch", tirx.TensorType((1,), "int32", scope="local.var"))
    guard, i = tirx.Var("guard", "bool"), tirx.Var("i", "int32")
    loop = ir.For(
        i,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        seq(
            unit(copy(accum, ub), core=2),
            unit(copy(ub, out), guard=guard),
            unit(ir.TensorStore(epoch, [0], epoch[0] + 1), core=7, guard=guard),
        ),
        annotations={
            "multi_buffer_eligible": [ub],
            "tl.multi_buffer_counter_map": {ub: epoch},
            "tl.storage_epoch_guard_map": {ub: guard},
        },
    )
    before = kernel(
        seq(
            unit(ir.Bind(guard, pred[0] > 0), core=7 if source == "global" else 5),
            unit(ir.TensorStore(epoch, [0], 0), core=7),
            unit(loop, core=None),
        ),
        buffers=[ub, accum, epoch] + ([pred] if source != "global" else []),
        params=[out] + ([pred] if source == "global" else []),
        annotations={"tl.buffer_versions_map": {ub: 2}},
    )
    if source != "global":
        with pytest.raises(RuntimeError, match="storage-epoch guard .* is unavailable"):
            transform.ResolveCore()(before)
    else:
        after = transform.ResolveCore()(before)
        (producer,) = [
            task
            for task in _tasks(after)
            if isinstance(task.body, ir.SeqStmt)
            and len(task.body.seq) == 1
            and isinstance(task.body.seq[0], ir.Bind)
            and task.body.seq[0].var.same_as(guard)
        ]
        assert int(producer.attrs["tl.ascend_task"]["core_mask"]) == 7


@pytest.mark.parametrize("context", ["task-guard", "ancestor", "pure-kernel"])
def test_ambiguous_cross_core_pipe_uses_available_context(context):
    pred = tirx.Var("pred", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    a = tirx.Var("A", tirx.TensorType((16, 16), "float32"))
    l1 = tirx.Var("l1", tirx.TensorType((16, 16), "float32", scope="shared.l1"))
    flag = ir.Evaluate(ir.Call(ir.Op.get("tl.ascend_cross_core_set_flag"), [4, "PIPE_S", 3], ty="void"))
    flag_unit = unit(flag, core=0, guard=pred[0] > 0 if context == "task-guard" else None)
    if context == "ancestor":
        i = tirx.Var("i", "int32")
        flag_unit = unit(ir.For(i, 0, pred[0], 1, ir.ForKind.DEFAULT, flag_unit), core=None)
    # A Cube copy supplies an opposing kernel context. Local scalar inputs
    # must take precedence; without those inputs the pure kernel selects Cube.
    before = kernel(seq(unit(copy(a, l1), core=0), flag_unit), buffers=[pred, l1], params=[a])
    after = transform.AssignCore()(before)
    (placed,) = [
        task
        for task in _tasks(after)
        if isinstance(task.body, ir.SeqStmt)
        and len(task.body.seq) == 1
        and isinstance(task.body.seq[0], ir.Evaluate)
        and task.body.seq[0].value.same_as(flag.value)
    ]
    assert int(placed.attrs["tl.ascend_task"]["core_mask"]) == (2 if context == "pure-kernel" else 5)


@pytest.mark.parametrize("scope, core", [("shared.dyn", 1), ("shared.l1", 2)])
@pytest.mark.parametrize("assumption", [False, True])
def test_subblock_guard_is_specialized_before_core_assignment(scope, core, assumption):
    a = tirx.Var("A", tirx.TensorType((16, 16), "float32"))
    dst = tirx.Var("dst", tirx.TensorType((16, 16), "float32", scope=scope))
    sid = tirx.Var("sid", "int32")
    scheduled = unit(copy(a, dst), core=0, guard=sid == 0)
    if assumption:
        scheduled = ir.RegionStmt(
            scheduled.op,
            scheduled.args,
            scheduled.body_params,
            scheduled.attrs,
            ir.SeqStmt([ir.Evaluate(ir.Call(ir.Op.get("tirx.assume_always"), [sid >= 0], ty="void")), *scheduled.body.seq]),
            scheduled.result_vars,
            loc=scheduled.loc,
        )
    before = _launch_cthread(kernel(scheduled, buffers=[dst], params=[a])["main"], sid)
    after = transform.AssignCore()(before)
    assert {int(task.attrs["tl.ascend_task"]["core_mask"]) for task in _tasks(after)} == {core}
    assert len(_tasks(after)) == 1
    assert all(not any(var.same_as(sid) for var in tirx.analysis.undefined_vars(task.body, [])) for task in _tasks(after))


def test_scalar_global_store_uses_the_existing_vector_core():
    src = tirx.Var("src", tirx.TensorType((16,), "float32"))
    out = tirx.Var("out", tirx.TensorType((16,), "float32"))
    ub = tirx.Var("ub", tirx.TensorType((16,), "float32", scope="shared.dyn"))
    before = kernel(seq(unit(copy(src, ub), core=5), unit(ir.TensorStore(out, [0], src[0] + 1), core=7)), buffers=[ub], params=[src, out])
    after = transform.ResolveCore()(before)
    assert {int(task.attrs["tl.ascend_task"]["core_mask"]) for task in _tasks(after)} == {5}


@pytest.mark.parametrize("field", ["shape", "strides", "elem_offset"])
@pytest.mark.parametrize("view", [False, True], ids=["allocation", "view"])
def test_subcore_buffer_expressions_preserve_definitions_and_views(field, view):
    sid = tirx.Var("sid", "int32")
    storage = tirx.Var("storage", tirx.TensorType((16, 64), "float32", scope="shared.dyn"))
    shape = (16, (sid + 1) * 16 if field == "shape" else 16)
    strides = [(sid + 1) * 16 if field == "strides" else 32, 1]
    elem_offset = sid * 16 if field == "elem_offset" else 0
    layout = proxy._make_tile_layout(shape, strides, elem_offset)
    buffer = tirx.Var("view" if view else "ub", tirx.TensorType(shape, "float32", scope="shared.dyn", layout=layout))
    accum = tirx.Var("accum", tirx.TensorType((16, 16), "float32", scope="shared.l0c"))
    # The L0C producer is outside AssignCore's contract. Both accesses must
    # reuse the projected view, while allocation ownership follows its data.
    if view:
        decl_bind = ir.Bind(buffer, ir.Call(ir.Op.get("tirx.decl_tensor"), [storage.data], ty_args=[buffer.ty], ty=buffer.ty))
        task = unit(seq(decl_bind, copy(accum, buffer, dst_shape=[16, 16])), core=0)
    else:
        task = unit(copy(accum, buffer, dst_shape=[16, 16]), core=0)
    before = kernel(
        seq(task, unit(copy(accum, buffer, dst_shape=[16, 16]), core=0)),
        buffers=[accum, storage if view else buffer],
        annotations={"test.buffer_metadata": {buffer: buffer}},
    )
    before = _launch_cthread(before["main"], sid)
    after = transform.AssignCore()(before)
    root = next(block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "tilelang_root")
    allocs = [
        b.var
        for b in nodes(root, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor"
    ]
    metadata = root.attrs["test.buffer_metadata"]
    tasks = _tasks(after)
    assert sorted(int(task.attrs["tl.ascend_task"]["subcore"]) for task in tasks) == [0, 0, 1, 1]
    projected, projected_roots, declared = {}, {}, []
    for task in tasks:
        owner = int(task.attrs["tl.ascend_task"]["subcore"])
        (operation,) = calls(task, "tl.tileop.ascend_copy")
        result = operation.args[1].args[0].source
        assert [int(value) for value in result.shape] == [16, (owner + 1) * 16 if field == "shape" else 16]
        assert [int(it.stride) for it in result.ty.layout.shard] == [(owner + 1) * 16 if field == "strides" else 32, 1]
        assert int(result.ty.layout.offset.get(tirx.layout.Axis.m, 0)) == (owner * 16 if field == "elem_offset" else 0)
        if owner in projected:
            assert result.same_as(projected[owner])
        projected[owner] = result
        for definition in [
            b
            for b in nodes(task, ir.Bind)
            if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.decl_tensor"
        ]:
            assert definition.var.same_as(result)
            declared.append(owner)
            root_var = definition.value.args[0].args[0]
            assert any(allocated.same_as(root_var) for allocated in allocs)
            projected_roots[owner] = root_var
        assert metadata[result].same_as(result)
        if not view:
            (allocation,) = [allocated for allocated in allocs if allocated.same_as(result)]
            assert allocation.same_as(result)
            projected_roots[owner] = allocation
    assert set(projected) == {0, 1}
    if view:
        assert sorted(declared) == [0, 1]
    assert not projected_roots[0].same_as(projected_roots[1])


@pytest.mark.parametrize("field", ["shape", "strides", "elem_offset"])
def test_nested_subcore_projection_reuses_binders_and_views(field):
    sid, outer, middle = (tirx.Var(name, "int32") for name in ("sid", "outer", "middle"))
    # A source name may already have this suffix; projection must use identity.
    i, value = tirx.Var("i_aiv0", "int32"), tirx.Var("value", "int32")
    storage = tirx.Var("storage", tirx.TensorType((64,), "int32", scope="shared.dyn"))
    view_shape = (i + 1 if field == "shape" else 1,)
    view_strides = [i + 1 if field == "strides" else 1]
    view_offset = i if field == "elem_offset" else 0
    view_layout = proxy._make_tile_layout(view_shape, view_strides, view_offset)
    view = tirx.Var("view", tirx.TensorType(view_shape, "int32", scope="shared.dyn", layout=view_layout))
    decl_view = ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [storage.data], ty_args=[view.ty], ty=view.ty))
    body = seq(ir.Bind(value, i + outer + middle + sid), decl_view, ir.TensorStore(view, [0], value))
    inner = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"test.buffer_metadata": {view: view}})
    nested = unit(ir.For(middle, 0, 2, 1, ir.ForKind.DEFAULT, unit(inner, core=0)), core=None)
    before = kernel(unit(ir.For(outer, 0, sid + 1, 1, ir.ForKind.DEFAULT, nested), core=None), buffers=[storage])
    before = _launch_cthread(before["main"], sid)

    after = transform.AssignCore()(before)
    assert not tirx.analysis.undefined_vars(after["main"].body, after["main"].params)
    loops = nodes(after, ir.For)
    assert len(loops) == 6
    assert {loop.var.name for loop in loops} == {f"{var.name}_aiv{p}" for var in (outer, middle, i) for p in range(2)}
    tasks = _tasks(after)
    assert sorted(int(task.attrs["tl.ascend_task"]["subcore"]) for task in tasks) == [0, 1]
    for task in tasks:
        owner = int(task.attrs["tl.ascend_task"]["subcore"])
        (loop,) = nodes(task.body, ir.For)
        (binding,) = [b for b in nodes(task.body, ir.Bind) if not tirx.is_tensor_var(b.var)]
        (definition,) = [b for b in nodes(task.body, ir.Bind) if tirx.is_tensor_var(b.var)]
        (store,) = nodes(task.body, ir.TensorStore)
        result = definition.var
        assert binding.var.name == f"value_aiv{owner}"
        assert store.value.same_as(binding.var)
        assert result.name == f"view_aiv{owner}"
        assert store.dest.same_as(result)
        assert loop.annotations["test.buffer_metadata"][result].same_as(result)
        assert definition.value.args[0].args[0].same_as(allocated_buffer(after, f"storage_aiv{owner}"))
        if field == "elem_offset":
            expression = result.ty.layout.offset.get(tirx.layout.Axis.m, 0)
        elif field == "shape":
            expression = result.shape[0]
        else:
            expression = result.ty.layout.shard[0].stride
        tvm.ir.assert_structural_equal(expression, loop.var if field == "elem_offset" else loop.var + 1)


@pytest.mark.parametrize("field", ["shape", "strides", "elem_offset"])
@pytest.mark.parametrize("scope", ["global", "shared.l1"])
def test_subcore_view_metadata_projects_without_cloning_common_storage(field, scope):
    from tilelang.layout import Layout

    sid = tirx.Var("sid", "int32")
    storage = tirx.Var("storage", tirx.TensorType((16, 64), "float32", scope=scope))
    shape = (16, (sid + 1) * 16 if field == "shape" else 16)
    strides = [(sid + 1) * 16 if field == "strides" else 32, 1]
    elem_offset = sid * 16 if field == "elem_offset" else 0
    view_layout = proxy._make_tile_layout(shape, strides, elem_offset)
    view = tirx.Var("view", tirx.TensorType(shape, "float32", scope=scope, layout=view_layout))
    decl_view = ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [storage.data], ty_args=[view.ty], ty=view.ty))
    destination = tirx.Var("destination", tirx.TensorType((16, 16), "float32", scope="shared.l1" if scope == "global" else "shared.l0a"))
    annotations = {"test.buffer_metadata": {view: view}}
    layout = Layout((16, 16), lambda i, j: (i, j))
    if field != "shape":
        annotations["layout_map"] = {view: layout}
    # No address or control expression mentions sid: the view's metadata is
    # the only reason these Cube copies require subcore projection.
    before = kernel(
        seq(decl_view, unit(copy(view, destination, src_shape=[16, 16]), core=0)),
        buffers=[destination] + ([storage] if scope != "global" else []),
        params=[storage] if scope == "global" else [],
        annotations=annotations,
    )
    before = _launch_cthread(before["main"], sid)
    after = transform.AssignCore()(before)
    root = next(block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "tilelang_root")
    tasks = _tasks(after)
    assert sorted(int(task.attrs["tl.ascend_task"]["subcore"]) for task in tasks) == [0, 1]
    metadata = root.attrs["test.buffer_metadata"]
    decl_binds = [
        b
        for b in nodes(root, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.decl_tensor"
    ]
    allocs = [
        b.var
        for b in nodes(root, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor"
    ]
    for task in tasks:
        owner = int(task.attrs["tl.ascend_task"]["subcore"])
        (operation,) = calls(task, "tl.tileop.ascend_copy")
        result = operation.args[0].args[0].source
        decl_bind = next(b for b in decl_binds if b.var.same_as(result))
        assert decl_bind.value.args[0].args[0].same_as(storage)
        assert operation.args[1].args[0].source.same_as(destination)
        assert [int(value) for value in result.shape] == [16, (owner + 1) * 16 if field == "shape" else 16]
        assert [int(it.stride) for it in result.ty.layout.shard] == [(owner + 1) * 16 if field == "strides" else 32, 1]
        assert int(result.ty.layout.offset.get(tirx.layout.Axis.m, 0)) == (owner * 16 if field == "elem_offset" else 0)
        assert metadata[result].same_as(result)
        if field != "shape":
            assert root.attrs["layout_map"][result].same_as(layout)
    if scope == "global":
        assert after["main"].params[0].same_as(storage)
    else:
        assert any(allocated.same_as(storage) for allocated in allocs)


@pytest.mark.parametrize(
    "targets", [(0, 0), (1, 1), (0, 1), (None, 0)], ids=["aiv0", "aiv1", "different-subcores", "implicit-and-explicit"]
)
@pytest.mark.parametrize("per_core", [False, True])
def test_grouped_fixpipe_copies_require_matching_subcore_targets(targets, per_core):
    accum = tirx.Var("accum", tirx.TensorType((16, 16), "float32", scope="shared.l0c"))
    ub = tirx.Var("ub", tirx.TensorType((16, 16), "float32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((16, 16), "float32"))
    sid = tirx.Var("sid", "int32")
    copies = [
        copy(
            accum,
            ub,
            annotations={"unit_flag_ctrl": ir.IntImm("int32", flag)}
            | ({} if target is None else {"sub_blockid": ir.IntImm("int32", target)}),
        )
        for target, flag in zip(targets, (2, 3))
    ]
    # AssignCore only needs the copy destinations; the L0C producer is outside
    # this pass's contract.
    producer = unit(seq(*copies), core=0)
    if per_core:
        producer = unit(
            ir.RegionStmt(
                ir.Op.get("tl.code_block"),
                [],
                [],
                ir.DictAttrs({"tl.ascend_per_core_task": {}}),
                producer.body,
                [],
            ),
            core=None,
        )
    before = kernel(seq(producer, unit(copy(ub, out), core=0)), buffers=[accum, ub], params=[out])
    before = _launch_cthread(before["main"], sid)
    if targets[0] != targets[1]:
        with pytest.raises(RuntimeError, match="same sub_blockid.*separate T.Task"):
            transform.AssignCore()(before)
    else:
        after = transform.AssignCore()(before)
        key = "tl.ascend_per_core_task" if per_core else "tl.ascend_task"
        (task,) = [
            task
            for task in nodes(after, ir.RegionStmt)
            if key in task.attrs and any(call.args[0].args[0].source.same_as(accum) for call in calls(task, "tl.tileop.ascend_copy"))
        ]
        projected = calls(task, "tl.tileop.ascend_copy")
        assert len(projected) == len(copies)
        assert int(task.attrs[key]["core_mask"]) == 2
        assert {int(call.attrs["sub_blockid"]) for call in projected} == {targets[0]}
        assert [int(call.attrs["unit_flag_ctrl"]) for call in projected] == [2, 3]


@pytest.mark.parametrize("route_kind", ["bind", "load", "loop-var"])
def test_fixpipe_route_keeps_its_task_local_scope(route_kind):
    accum = tirx.Var("accum", tirx.TensorType((16, 16), "float32", scope="shared.l0c"))
    ub = tirx.Var("ub", tirx.TensorType((16, 16), "float32", scope="shared.dyn"))
    routes = tirx.Var("routes", tirx.TensorType((1,), "int32"))
    sid, route = tirx.Var("sid", "int32"), tirx.Var("route", "int32")
    state = tirx.Var("state", tirx.TensorType((1,), "int32", scope="local.var"))
    target = state[0] if route_kind == "load" else route
    body = copy(accum, ub, annotations={"sub_blockid": target})
    if route_kind == "bind":
        body = seq(ir.Bind(route, routes[0] % 2), body)
    elif route_kind == "load":
        body = seq(ir.TensorStore(state, [0], routes[0] % 2), body)
    elif route_kind == "loop-var":
        body = ir.For(route, 0, 2, 1, ir.ForKind.DEFAULT, body)
    before = kernel(unit(body, core=0), buffers=[accum, ub] + ([state] if route_kind == "load" else []), params=[routes])
    before = _launch_cthread(before["main"], sid)
    after = transform.AssignCore()(before)
    assert not tirx.analysis.undefined_vars(after["main"].body, after["main"].params)
    tasks = _tasks(after)
    assert len(tasks) == 2
    for task in tasks:
        (branch,) = nodes(task.body, ir.If)
        (operation,) = calls(branch.then_case, "tl.tileop.ascend_copy")
        if route_kind == "bind":
            expected = nodes(task.body, ir.Bind)[0].var
        elif route_kind == "loop-var":
            expected = nodes(task.body, ir.For)[0].var
        else:
            expected = nodes(task.body, ir.TensorStore)[0].dest[0]
        tvm.ir.assert_structural_equal(branch.condition, expected == int(operation.attrs["sub_blockid"]))


@pytest.mark.parametrize(
    "effect, routing, context",
    [
        (effect, routing, context)
        for effect in ("store", "extern", "route-call", "gm-copy", "pure-call")
        for routing, context in (
            ("dynamic", "task"),
            ("dynamic", "loop"),
            ("dynamic", "nested-loop"),
            ("constant", "task"),
            ("constant", "loop"),
            ("constant", "nested-loop"),
            ("single-projection", "task"),
            ("single-projection", "loop"),
            ("single-projection", "nested-loop"),
            # Only single-projection routing adds an enclosing guard; otherwise
            # guarded-loop produces exactly the same input as loop.
            ("single-projection", "guarded-loop"),
        )
    ]
    + [
        ("gm-copy", "implicit", "task"),
        ("gm-copy", "implicit", "nested-loop"),
        ("gm-copy", "implicit-single-projection", "task"),
        ("gm-copy", "implicit-single-projection", "guarded-loop"),
        ("pure-call", "implicit", "task"),
        ("gm-copy", "implicit", "separate"),
        ("gm-copy", "sid", "task"),
        ("gm-copy", "sid", "nested-loop"),
        ("gm-copy", "sid-expression", "task"),
        ("gm-copy", "sid-alias", "task"),
        ("gm-copy", "sid-single-projection", "guarded-loop"),
        ("gm-copy", "sid", "separate"),
        ("pure-call", "sid", "task"),
    ],
)
def test_projected_fixpipe_route_rejects_repeated_external_effects(effect, routing, context):
    accum = tirx.Var("accum", tirx.TensorType((16, 16), "float32", scope="shared.l0c"))
    ub = tirx.Var("ub", tirx.TensorType((16, 16), "float32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((16, 16), "float32"))
    routes = tirx.Var("routes", tirx.TensorType((1,), "int32"))
    sid, route = tirx.Var("sid", "int32"), tirx.Var("route", "int32")
    selector = tirx.Var("selector", "int32")
    sid_alias = tirx.Var("sid_alias", "int32")
    if effect == "store":
        side_effect = ir.TensorStore(routes, [0], routes[0] + 1)
    elif effect == "gm-copy":
        side_effect = copy(accum, out)
    elif effect == "pure-call":
        side_effect = ir.Evaluate(tirx.call_pure_extern("read_route", route, ty="int32"))
    elif effect == "route-call":
        side_effect = ir.Evaluate(0)
    else:
        side_effect = ir.Evaluate(tirx.call_extern("record_route", route, ty="int32"))
    implicit = routing.startswith("implicit")
    sid_routing = routing.startswith("sid")
    single_projection = "single-projection" in routing
    target = ir.IntImm("int32", 0) if routing == "constant" else route
    if sid_routing:
        target = sid
        if routing == "sid-expression":
            target = prim.if_then_else(selector % 2 == 0, sid, 1 - sid)
        elif routing == "sid-alias":
            target = sid_alias
    elif effect == "route-call" and routing != "constant":
        target = tirx.call_extern("next_route", ty="int32")
    elif effect == "pure-call" and routing != "constant":
        target = tirx.call_pure_extern("read_route", routes[0], ty="int32")
    fix = copy(accum, ub, annotations={} if implicit else {"sub_blockid": target})
    if context == "separate":
        body = seq(unit(fix, core=0), unit(side_effect, core=0))
    else:
        effects = (fix, side_effect) if implicit or sid_routing else (side_effect, fix)
        body = seq(ir.Bind(route, routes[0] % 2), *effects)
        body = unit(body, core=0, guard=sid == 0 if single_projection and context != "guarded-loop" else None)
    if routing == "sid-alias":
        body = seq(unit(ir.Bind(sid_alias, sid), core=0), body)
    if context not in ("task", "separate"):
        i = tirx.Var("i", "int32")
        if context == "nested-loop":
            body = unit(ir.For(tirx.Var("j", "int32"), 0, 2, 1, ir.ForKind.DEFAULT, body), core=None)
        body = unit(
            ir.For(i, 0, sid + 2, 1, ir.ForKind.DEFAULT, body),
            core=None,
            guard=sid == 0 if single_projection and context == "guarded-loop" else None,
        )
    before = kernel(
        body,
        buffers=[accum, ub],
        params=[routes, out] + ([selector] if routing == "sid-expression" else []),
    )
    before = _launch_cthread(before["main"], sid)
    repeated = (routing in ("dynamic", "implicit") or sid_routing) and not single_projection
    if repeated and context != "separate" and effect != "pure-call":
        with pytest.raises(RuntimeError, match="Fixpipe routing.*external side effects.*separate T.Task"):
            transform.AssignCore()(before)
    else:
        after = transform.AssignCore()(before)
        expected_tasks = 3 if context == "separate" else 2 if repeated else 1
        assert len(_tasks(after)) == expected_tasks
        if effect == "gm-copy":
            gm_copies = [call for call in calls(after, "tl.tileop.ascend_copy") if call.args[1].args[0].source.same_as(out)]
            assert len(gm_copies) == 1


@pytest.mark.parametrize(
    "cube_owners, nested, via_scalar",
    [
        # With no Cube consumer, nesting and scalar demand do not change IR.
        pytest.param((), False, False, id="vector-only"),
        pytest.param((0,), False, False, id="aiv0-direct-copy"),
        pytest.param((0,), True, False, id="aiv0-nested-copy"),
        pytest.param((0,), False, True, id="aiv0-direct-scalar"),
        pytest.param((0,), True, True, id="aiv0-nested-scalar"),
        pytest.param((1,), False, False, id="aiv1-direct-copy"),
        pytest.param((1,), True, False, id="aiv1-nested-copy"),
        pytest.param((1,), False, True, id="aiv1-direct-scalar"),
        pytest.param((1,), True, True, id="aiv1-nested-scalar"),
        pytest.param((None,), False, False, id="shared-direct-copy"),
        pytest.param((None,), True, False, id="shared-nested-copy"),
        pytest.param((None,), False, True, id="shared-direct-scalar"),
        pytest.param((None,), True, True, id="shared-nested-scalar"),
        pytest.param((0, 1), False, False, id="both-direct-copy"),
        pytest.param((0, 1), True, False, id="both-nested-copy"),
        pytest.param((0, 1), False, True, id="both-direct-scalar"),
        pytest.param((0, 1), True, True, id="both-nested-scalar"),
    ],
)
def test_projected_loop_break_follows_its_cube_branch(cube_owners, nested, via_scalar):
    src = tirx.Var("src", tirx.TensorType((16,), "float32"))
    buffers = [tirx.Var(f"ub{sid}", tirx.TensorType((16,), "float32", scope="shared.dyn")) for sid in range(2)]
    i = tirx.Var("i", "int32")
    body = []
    for sid, core in enumerate((1, 4)):
        marker = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.ascend_task": {"core_mask": ir.IntImm("int64", core | 2), "subcore": ir.IntImm("int64", sid)}}),
            ir.SeqStmt([ir.Evaluate(tirx.call_intrin(ir.Op.get("tl.loop_break"), ty="handle"))]),
            [],
        )
        body.extend((unit(marker, core=None, guard=i >= sid + 1), unit(copy(src, buffers[sid]), core=core)))
    l1 = tirx.Var("l1", tirx.TensorType((16,), "float32", scope="shared.l1"))
    prefix, suffix = [], []
    for sid in cube_owners:
        metadata = {"core_mask": ir.IntImm("int64", 2)}
        if sid is not None:
            metadata["subcore"] = ir.IntImm("int64", sid)
        cube = unit(
            ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.ascend_task": metadata}), ir.SeqStmt([copy(src, l1)]), []),
            core=None,
        )
        if via_scalar:
            value = tirx.Var(f"value_{sid}", tirx.TensorType((1,), "int32", scope="local.var"))
            buffers.append(value)
            prefix.append(unit(ir.TensorStore(value, [0], 0), core=7))
            suffix.append(unit(cube.body, core=None, guard=value[0] > 0))
            cube = unit(
                ir.RegionStmt(
                    ir.Op.get("tl.code_block"),
                    [],
                    [],
                    ir.DictAttrs({"tl.ascend_task": {**metadata, "core_mask": ir.IntImm("int64", 7)}}),
                    ir.SeqStmt([ir.TensorStore(value, [0], i)]),
                    [],
                ),
                core=None,
            )
        if nested:
            cube = unit(ir.For(tirx.Var("j", "int32"), 0, 2, 1, ir.ForKind.DEFAULT, cube), core=None)
        body.append(cube)
    # A common scalar producer may be recomputed on Cube without owning its
    # loop control. Its fallback placement must not broaden either break.
    body.append(unit(ir.Bind(tirx.Var("value", "int32"), i), core=7))
    buffers.append(l1)
    before = kernel(
        seq(*prefix, unit(ir.For(i, 0, 3, 1, ir.ForKind.DEFAULT, seq(*body)), core=None), *suffix), buffers=buffers, params=[src]
    )
    if cube_owners in ((None,), (0, 1)):
        with pytest.raises(RuntimeError, match="Independent subcore loop_break.*separate loop"):
            transform.ResolveCore()(before)
        return
    after = transform.ResolveCore()(before)
    exits = [task for task in _tasks(after) if calls(task, "tl.loop_break")]
    assert len(exits) == 2
    assert {int(task.attrs["tl.ascend_task"]["subcore"]): int(task.attrs["tl.ascend_task"]["core_mask"]) for task in exits} == {
        sid: core | (2 if sid in cube_owners else 0) for sid, core in enumerate((1, 4))
    }


@pytest.mark.parametrize("owner", [0, 1])
@pytest.mark.parametrize("consumer", ["copy", "loop-bound", "loop-break"])
@pytest.mark.parametrize("shared_consumer", [False, True])
def test_projected_loop_exit_follows_scalar_demand_from_later_consumers(owner, consumer, shared_consumer):
    src = tirx.Var("src", tirx.TensorType((4, 16), "float32"))
    l1 = tirx.Var("l1", tirx.TensorType((16,), "float32", scope="shared.l1"))
    ub = tirx.Var("ub", tirx.TensorType((16,), "float32", scope="shared.dyn"))
    count = tirx.Var("count", tirx.TensorType((1,), "int32", scope="local.var"))
    i, j, offset = (tirx.Var(name, "int32") for name in ("i", "j", "offset"))
    stop = tirx.Var("stop", "bool")

    def task(body, core, sid=None, guard=None):
        metadata = {"core_mask": ir.IntImm("int64", core)}
        if sid is not None:
            metadata["subcore"] = ir.IntImm("int64", sid)
        return unit(
            ir.RegionStmt(
                ir.Op.get("tl.code_block"),
                [],
                [],
                ir.DictAttrs({"tl.ascend_task": metadata}),
                body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body]),
                [],
            ),
            core=None,
            guard=guard,
        )

    loop_break = ir.Evaluate(tirx.call_intrin(ir.Op.get("tl.loop_break"), ty="handle"))
    loop = unit(
        ir.For(
            i,
            0,
            4,
            1,
            ir.ForKind.DEFAULT,
            seq(
                # A common predicate is required by both exits. Its Cube
                # execution must inherit the actual consumer's domain.
                task(ir.Bind(stop, i == 1), 7),
                task(loop_break, 3, 0, stop),
                task(loop_break, 6, 1, stop),
                task(ir.TensorStore(count, [0], count[0] + 1), 7, owner),
                task(copy(src, ub, src_indices=[i, 0], src_shape=[1, 16]), 4 if owner == 0 else 1, 1 - owner),
            ),
        ),
        core=None,
    )
    consumer_sid = None if shared_consumer else owner
    read = task(copy(src, l1, src_indices=[offset if consumer == "copy" else 0, 0], src_shape=[1, 16]), 2, consumer_sid)
    if consumer == "copy":
        read = seq(task(ir.Bind(offset, count[0] - 1), 7), read)
    else:
        if consumer == "loop-break":
            read = seq(task(loop_break, 7, guard=j >= count[0]), read)
        read = unit(ir.For(j, 0, count[0] if consumer == "loop-bound" else 4, 1, ir.ForKind.DEFAULT, read), core=None)
    before = kernel(seq(task(ir.TensorStore(count, [0], 0), 7, owner), loop, read), buffers=[l1, ub, count], params=[src])
    after = transform.ResolveCore()(before)
    exits = [task for task in _tasks(after) if calls(task, "tl.loop_break") and "subcore" in task.attrs["tl.ascend_task"]]
    assert {int(task.attrs["tl.ascend_task"]["subcore"]): int(task.attrs["tl.ascend_task"]["core_mask"]) for task in exits} == {
        sid: 2 if sid == owner else core for sid, core in enumerate((1, 4))
    }
    count_writes = [task for task in _tasks(after) if any(store.dest.same_as(count) for store in nodes(task, ir.TensorStore))]
    assert len(count_writes) == 2
    assert all(int(task.attrs["tl.ascend_task"]["core_mask"]) & 2 for task in count_writes)


def test_unit_flag_pairing_between_source_copies_remains_caller_managed():
    accum = tirx.Var("accum", tirx.TensorType((16, 16), "float32", scope="shared.l0c"))
    ub = tirx.Var("ub", tirx.TensorType((16, 16), "float32", scope="shared.dyn"))
    sid = tirx.Var("sid", "int32")
    fix = copy(accum, ub, annotations={"unit_flag_ctrl": ir.IntImm("int32", 3)})
    # Reusing an IR node still describes two source operations. This pass does
    # not validate their caller-managed protocol; no such kernel is executed.
    before = kernel(seq(unit(fix, core=0, guard=sid == 0), unit(fix, core=0, guard=sid == 1)), buffers=[accum, ub])
    before = _launch_cthread(before["main"], sid)
    after = transform.AssignCore()(before)
    copies = calls(after, "tl.tileop.ascend_copy")
    assert len(copies) == 2
    assert {int(call.attrs["sub_blockid"]) for call in copies} == {0, 1}
    assert all(int(call.attrs["unit_flag_ctrl"]) == 3 for call in copies)
