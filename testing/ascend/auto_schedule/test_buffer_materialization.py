"""MaterializeMultiBuffer expands storage and all its views with one clock."""

import pytest
import tvm_tirx
from tilelang.ascend import transform
from tilelang.layout import Layout
from tvm_tirx import ir, prim, tirx
from testing.ascend._ir import allocated_buffer, calls, kernel, nodes, region, seq
from testing.ascend.auto_schedule._scheduled_ir import copy_ring, unit


@pytest.mark.parametrize("mode, owners, guarded", [("iteration", 1, False), ("counter", 1, True), ("counter", 2, True)])
@pytest.mark.parametrize("versions", [1, 2], ids=["single-version", "ring"])
def test_physical_versions_use_the_prepared_clock(mode, owners, guarded, versions):
    before = copy_ring(mode=mode, versions=versions, owners=owners, guarded=guarded, prepared=True)
    after = transform.MaterializeMultiBuffer()(before)
    after_storage = allocated_buffer(after, "ub")
    assert tuple(int(dim) for dim in after_storage.shape) == ((versions, 64) if versions > 1 else (64,))
    accesses = [load for load in nodes(after, ir.TensorLoad) if load.source.same_as(after_storage)]
    assert accesses and all(len(load.indices) == (2 if versions > 1 else 1) for load in accesses)
    if mode == "counter":
        clock = allocated_buffer(before, "epoch")[0]
    else:
        (loop,) = nodes(before, ir.For)
        clock = loop.var
    analyzer = tvm_tirx.sym.Analyzer()
    if versions > 1:
        assert all(analyzer.can_prove_equal(load.indices[0], clock % versions) for load in accesses)
    else:
        assert all(analyzer.can_prove_equal(load.indices[0], 0) for load in accesses)
        if mode == "counter":
            counter = allocated_buffer(before, "epoch")
            assert not any(
                b.var.same_as(counter)
                for b in nodes(after, ir.Bind)
                if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor"
            )
            assert not any(
                (node.source if kind is ir.TensorLoad else node.dest).same_as(counter)
                for kind in (ir.TensorLoad, ir.TensorStore)
                for node in nodes(after, kind)
            )
    assert all(
        "tl.multi_buffer_counter_map" not in loop.annotations and "tl.storage_epoch_guard_map" not in loop.annotations
        for loop in nodes(after, ir.For)
    )
    root = next(block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "tilelang_root")
    assert "tl.buffer_versions_map" not in root.attrs
    assert int(root.attrs.get("tl.manual_multi_buffer", {}).get(after_storage, 1)) == versions


@pytest.mark.parametrize(
    "scope, base_dtype, shape, dtype, pitch, prefix",
    [
        ("shared.dyn", "float32", (4, 4), "float32", 16, 0),
        ("shared.dyn", "float32", (4,), "float32", 16, 0),
        ("shared.dyn", "float32", (32,), "float16", 32, 0),
        ("shared.ss", "uint32", (8,), "uint64", 8, 0),
        ("shared.dyn", "float32", (4, 4), "float32", 24, 8),
        ("shared.dyn", "float32", (32,), "float16", 48, 8),
        ("shared.dyn", "float16", (8,), "float32", 12, 8),
    ],
    ids=["reshape", "subview", "reinterpret", "ss-packed", "padded-reshape", "padded-narrow", "padded-widen"],
)
def test_aliases_use_allocation_pitch(scope, base_dtype, shape, dtype, pitch, prefix):
    base = tirx.Var("base", tirx.TensorType((16,), base_dtype, scope=scope))
    alias = tirx.Var("alias", tirx.TensorType(shape, dtype, scope=scope))
    decl_alias = ir.Bind(alias, ir.Call(ir.Op.get("tirx.decl_tensor"), [base.data], ty_args=[alias.ty], ty=alias.ty))
    counter = tirx.Var("epoch", tirx.TensorType((1,), "int32", scope="local.var"))
    i = tirx.Var("i", "int32")
    alias_index = [0] * len(shape)
    body = seq(
        unit(ir.TensorStore(base, [0], ir.const(1, base_dtype))),
        unit(ir.TensorStore(alias, alias_index, ir.const(2, dtype))),
    )
    loop = ir.For(
        i,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        body,
        annotations={
            "multi_buffer_eligible": [base],
            "tl.multi_buffer_counter_map": {base: counter},
            "tl.storage_epoch_guard_map": {base: ir.const(True, "bool")},
        },
    )
    annotations = {"tl.buffer_versions_map": {base: 2}}
    if prefix:
        annotations["layout_map"] = {base: Layout(base.shape, lambda i: i + prefix)}
    before = kernel(seq(decl_alias, unit(loop, core=None)), buffers=[base, counter], annotations=annotations)
    after = transform.MaterializeMultiBuffer()(before)
    stores = nodes(after, ir.TensorStore)
    base_store, alias_store = stores
    assert tuple(int(dim) for dim in alias_store.dest.shape) == (2, *shape)
    assert int(base_store.dest.ty.layout.shard[0].stride) == 16 + prefix
    assert int(alias_store.dest.ty.layout.shard[0].stride) == pitch
    after_base = allocated_buffer(after, "base")
    assert tuple(int(dim) for dim in after_base.shape) == (2, 16)
    decl_binds = [b for b in nodes(after, ir.Bind) if b.var.same_as(alias_store.dest)]
    assert decl_binds and decl_binds[0].value.op.name == "tirx.decl_tensor"
    assert decl_binds[0].value.args[0].args[0].same_as(after_base)
    tvm_tirx.ir.assert_structural_equal(alias_store.indices[0], base_store.indices[0])
    if prefix:
        root = next(block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "tilelang_root")
        assert alias_store.dest not in root.attrs["layout_map"]


@pytest.mark.parametrize("partial", [False, True], ids=["whole-tile", "partial-tile"])
@pytest.mark.parametrize("versions", [1, 2], ids=["single-version", "ring"])
def test_broadcast_fill_initializes_every_version(partial, versions):
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    i = tirx.Var("i", "int32")
    fill = ir.Evaluate(
        ir.Call(ir.Op.get("tl.tileop.fill"), [region(ub, 2, shape=[32 if partial else 64]), ir.const(0, "float32")], ty="handle")
    )
    fill = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.ascend_task": {"core_mask": ir.IntImm("int64", 5), "tl.multi_buffer_broadcast_fill": [ub]}}),
        ir.SeqStmt([fill]),
        [],
    )
    owner = ir.For(
        i,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        unit(ir.TensorStore(ub, [0], ir.const(1, "float32"))),
        annotations={"multi_buffer_eligible": [ub]},
    )
    before = kernel(
        seq(unit(fill, core=None), unit(owner, core=None)), buffers=[ub], annotations={"tl.buffer_versions_map": {ub: versions}}
    )
    after = transform.MaterializeMultiBuffer()(before)
    (fill,) = calls(after, "tl.tileop.fill")
    destination = fill.args[0]
    expected_shape = (32 if partial else 64,)
    if versions > 1:
        expected_shape = (versions, *expected_shape)
    assert tuple(int(dim) for dim in destination.args[2:]) == expected_shape
    assert all(int(index) == 0 for index in destination.args[0].indices)
    tasks = [node for node in nodes(after, ir.RegionStmt) if "tl.ascend_task" in node.attrs]
    assert tasks and all("tl.multi_buffer_broadcast_fill" not in task.attrs["tl.ascend_task"] for task in tasks)


@pytest.mark.parametrize("kind", ["condition", "assume"])
def test_storage_reads_in_guards_follow_the_owner_version(kind):
    ub = tirx.Var("ub", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((4,), "int32"))
    i = tirx.Var("i", "int32")
    read = unit(ir.TensorStore(out, [i], ub[0])).body
    guard = ub[0] >= 0
    if kind == "condition":
        guarded_read = ir.If(guard, read, None)
    else:
        guarded_read = ir.SeqStmt([ir.Evaluate(ir.Call(ir.Op.get("tirx.assume_always"), [guard], ty="void")), *read.seq])
    body = seq(unit(ir.TensorStore(ub, [0], i)), unit(guarded_read, core=None))
    loop = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [ub]})
    before = kernel(unit(loop, core=None), buffers=[ub], params=[out], annotations={"tl.buffer_versions_map": {ub: 2}})
    after = transform.MaterializeMultiBuffer()(before)
    if kind == "condition":
        expressions = [node.condition for node in nodes(after, ir.If)]
    else:
        expressions = [
            node.args[0] for node in nodes(after, ir.Call) if isinstance(node.op, ir.Op) and node.op.name == "tirx.assume_always"
        ]
    assert len(expressions) == 1
    (load,) = nodes(expressions[0], ir.TensorLoad)
    assert len(load.indices) == 2
    assert tvm_tirx.sym.Analyzer().can_prove_equal(load.indices[0], i % 2)


@pytest.mark.parametrize("start, step", [(0, 1), (3, 2)])
def test_iteration_clock_counts_logical_trips_across_nested_loops(start, step):
    ub = tirx.Var("ub", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    outer, inner = tirx.Var("outer", "int32"), tirx.Var("inner", "int32")
    owner = ir.For(
        inner,
        start,
        start + 4,
        step,
        ir.ForKind.DEFAULT,
        unit(ir.TensorStore(ub, [0], inner)),
        annotations={"multi_buffer_eligible": [ub]},
    )
    before = kernel(
        unit(ir.For(outer, 0, 2, 1, ir.ForKind.DEFAULT, unit(owner, core=None)), core=None),
        buffers=[ub],
        annotations={"tl.buffer_versions_map": {ub: 3}},
    )
    after = transform.MaterializeMultiBuffer()(before)
    (store,) = nodes(after, ir.TensorStore)
    expected = (outer * (4 // step) + (inner - start) // step) % 3
    assert tvm_tirx.sym.Analyzer().can_prove_equal(store.indices[0], expected)


@pytest.mark.parametrize("versions", [(1, 1), (1, 2)], ids=["unit-only-group", "mixed-group"])
def test_counter_group_survives_only_for_physical_versions(versions):
    x = tirx.Var("x", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    y = tirx.Var("y", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    epoch = tirx.Var("epoch", tirx.TensorType((1,), "int32", scope="local.var"))
    i = tirx.Var("i", "int32")
    body = seq(unit(ir.TensorStore(x, [0], i)), unit(ir.TensorStore(y, [0], i)), unit(ir.TensorStore(epoch, [0], epoch[0] + 1)))
    owner = ir.For(
        i,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        body,
        annotations={
            "multi_buffer_eligible": [x, y],
            "tl.multi_buffer_counter_map": {x: epoch, y: epoch},
            "tl.storage_epoch_guard_map": {x: ir.const(True, "bool"), y: ir.const(True, "bool")},
        },
    )
    before = kernel(
        seq(unit(ir.TensorStore(epoch, [0], 0)), unit(owner, core=None)),
        buffers=[x, y, epoch],
        annotations={"tl.buffer_versions_map": {x: versions[0], y: versions[1]}},
    )
    after = transform.MaterializeMultiBuffer()(before)
    stores = nodes(after, ir.TensorStore)
    (x_store,) = [store for store in stores if store.dest.same_as(x)]
    (y_store,) = [store for store in stores if store.dest.name == y.name]
    assert len(x_store.indices) == 1
    counters = [
        b.var
        for b in nodes(after, ir.Bind)
        if isinstance(b.value, ir.Call)
        and isinstance(b.value.op, ir.Op)
        and b.value.op.name == "tirx.alloc_tensor"
        and b.var.same_as(epoch)
    ]
    updates = [store for store in stores if store.dest.same_as(epoch)]
    if versions[1] > 1:
        assert len(counters) == 1 and len(updates) == 2
        assert len(y_store.indices) == 2
        assert tvm_tirx.sym.Analyzer().can_prove_equal(y_store.indices[0], epoch[0] % versions[1])
    else:
        assert not counters and not updates
        assert len(y_store.indices) == 1


@pytest.mark.parametrize("use", ["read", "guard", "compound-task", "loop-bound"])
def test_single_version_counter_elision_rejects_live_uses(use):
    before = copy_ring(versions=1, prepared=True)
    root = next(block for block in nodes(before, ir.RegionStmt) if block.attrs.get("tl.block_name") == "tilelang_root")
    epoch = allocated_buffer(before, "epoch")
    ub = allocated_buffer(before, "ub")
    write = ir.TensorStore(ub, [0], ir.const(1, "float32"))
    if use == "read":
        unexpected = unit(ir.TensorStore(ub, [0], prim.Cast("float32", epoch[0])))
    elif use == "guard":
        unexpected = unit(write, guard=epoch[0] > 0)
    elif use == "compound-task":
        unexpected = unit(seq(ir.TensorStore(epoch, [0], epoch[0] + 1), write))
    else:
        unexpected = unit(ir.For(tirx.Var("i", "int32"), 0, epoch[0], 1, ir.ForKind.DEFAULT, unit(write)), core=None)
    allocs = [
        b.var
        for b in nodes(root, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor"
    ]
    body_stmts = [
        s
        for s in root.body.seq
        if not (
            isinstance(s, ir.Bind)
            and isinstance(s.value, ir.Call)
            and isinstance(s.value.op, ir.Op)
            and s.value.op.name == "tirx.alloc_tensor"
        )
    ]
    before = kernel(
        seq(*body_stmts, unexpected),
        buffers=allocs,
        params=list(before["main"].params),
        annotations=root.attrs,
    )
    with pytest.raises(RuntimeError, match="Cannot elide single-version counter epoch"):
        transform.MaterializeMultiBuffer()(before)


def test_bound_data_and_sf_preserve_user_leading_dimensions_under_one_ring():
    data = tirx.Var("data", tirx.TensorType((2, 3, 32, 128), "float8_e4m3fn", scope="shared.l0a"))
    sf = tirx.Var("sf", tirx.TensorType((2, 3, 32, 2), "uint16", scope="shared.l0a.sf"))
    i = tirx.Var("i", "int32")
    body = seq(*[unit(ir.TensorStore(buf, [1, 2, 0, 0], ir.const(1, buf.dtype)), core=2) for buf in (data, sf)])
    owner = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [data, sf]})
    before = kernel(
        unit(owner, core=None),
        buffers=[data, sf],
        annotations={
            "tl.l0_sf_bindings": {sf: data},
            "tl.buffer_versions_map": {data: 2, sf: 2},
        },
    )
    after = transform.MaterializeMultiBuffer()(before)
    for name, tail in [("data", (32, 128)), ("sf", (32, 2))]:
        assert tuple(int(x) for x in allocated_buffer(after, name).shape) == (2, 2, 3, *tail)
    stores = nodes(after, ir.TensorStore)
    assert len(stores) == 2
    for store in stores:
        assert tvm_tirx.sym.Analyzer().can_prove_equal(store.indices[0], i % 2)
        assert [int(x) for x in store.indices[1:]] == [1, 2, 0, 0]
