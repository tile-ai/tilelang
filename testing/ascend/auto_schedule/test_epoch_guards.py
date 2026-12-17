"""PrepareMultiBuffer groups equivalent clocks and respects lexical scope."""

import pytest
import tvm_ffi
import tvm_tirx
from tilelang.ascend import transform
from tvm_tirx import ir, tirx
from testing.ascend._ir import copy, kernel, nodes, seq, statements
from testing.ascend.auto_schedule._scheduled_ir import unit


def _tensor(shape, dtype, name, scope="global"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope=scope))


@pytest.mark.parametrize("relation, share_clock", [("same", True), ("equivalent", True), ("different", False), ("mutated-memory", False)])
def test_guard_equivalence_preserves_storage_epochs(relation, share_clock):
    a = _tensor((64,), "float32", "A")
    c = _tensor((64,), "float32", "C")
    pred = _tensor((1,), "int32", "pred")
    x = _tensor((64,), "float32", "x", scope="shared.dyn")
    y = _tensor((64,), "float32", "y", scope="shared.dyn")
    p, q = tirx.Var("p", "int32"), tirx.Var("q", "int32")
    i = tirx.Var("i", "int32")
    first = p > 0
    second = p > 0 if relation == "same" else (p >= 1 if relation == "equivalent" else q > 0)
    prefix, middle = [], []
    if relation == "mutated-memory":
        first, second = tirx.Var("before_write", "bool"), tirx.Var("after_write", "bool")
        prefix = [unit(ir.Bind(first, pred[0] > 0), core=7)]
        middle = [unit(ir.TensorStore(pred, [0], 1), core=7), unit(ir.Bind(second, pred[0] > 0), core=7)]
    body = seq(
        *prefix,
        unit(copy(a, x), guard=first),
        unit(copy(x, c), guard=first),
        *middle,
        unit(copy(a, y), guard=second),
        unit(copy(y, c), guard=second),
    )
    loop = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [x, y]})
    before = kernel(
        unit(loop, core=None),
        buffers=[x, y],
        params=[a, c, pred, p, q],
        annotations={"tl.buffer_versions_map": {x: 2, y: 3}, "tl.buffer_version_mode": {x: "counter", y: "counter"}},
    )
    after = transform.PrepareMultiBuffer()(before)
    (owner,) = nodes(after, ir.For)
    clocks = owner.annotations["tl.multi_buffer_counter_map"]
    assert clocks[x].same_as(clocks[y]) == share_clock
    for storage, clock in clocks.items():
        updates = [
            (stmt, parents)
            for stmt, parents in statements(after)
            if isinstance(stmt, ir.TensorStore) and stmt.dest.same_as(clock) and not isinstance(stmt.value, ir.IntImm)
        ]
        assert len(updates) == 1
        expected = owner.annotations["tl.storage_epoch_guard_map"][storage]
        assert any(
            isinstance(parent, ir.If) and tvm_tirx.sym.Analyzer().can_prove_equal(parent.condition, expected) for parent in updates[0][1]
        )


@pytest.mark.parametrize("case", ["inner-guard", "mutated-bound"])
def test_nested_condition_cannot_escape_into_outer_epoch(case):
    a = _tensor((64,), "float32", "A")
    c = _tensor((64,), "float32", "C")
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    extent = tirx.Var("extent", "int32")
    bound = _tensor((1,), "int32", "bound")
    guard = j % 2 == 0 if case == "inner-guard" else None
    tasks = [unit(copy(a, ub), guard=guard)]
    if case == "mutated-bound":
        tasks.append(unit(ir.TensorStore(bound, [0], 0)))
    tasks.append(unit(copy(ub, c), guard=guard))
    child = unit(ir.For(j, 0, extent, 1, ir.ForKind.DEFAULT, seq(*tasks)), core=None)
    body = seq(unit(ir.Bind(extent, bound[0])), child) if case == "mutated-bound" else ir.SeqStmt([child])
    owner = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [ub]})
    before = kernel(
        unit(owner, core=None),
        buffers=[ub],
        params=[a, c, bound if case == "mutated-bound" else extent],
        annotations={
            "tl.buffer_versions_map": {ub: 1 if case == "mutated-bound" else 2},
            "tl.buffer_version_mode": {ub: "counter"},
        },
    )
    after = transform.PrepareMultiBuffer()(before)
    (owner,) = [loop for loop in nodes(after, ir.For) if loop.var.same_as(i)]
    assert tvm_tirx.sym.Analyzer().can_prove(owner.annotations["tl.storage_epoch_guard_map"][ub])
    clock = owner.annotations["tl.multi_buffer_counter_map"][ub]
    advances = [
        (stmt, parents)
        for stmt, parents in statements(after)
        if isinstance(stmt, ir.TensorStore) and stmt.dest.same_as(clock) and not isinstance(stmt.value, ir.IntImm)
    ]
    assert len(advances) == 1
    assert not any(isinstance(parent, ir.For) and parent.var.same_as(j) for parent in advances[0][1])


@pytest.mark.parametrize("case", ["union", "cross-stage", "late-definition"])
def test_lexical_epoch_guard_is_available_at_first_access(case):
    a = _tensor((64,), "float32", "A")
    c = _tensor((64,), "float32", "C")
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    p, q = tirx.Var("p", "bool"), tirx.Var("q", "bool")
    late = tirx.Var("late", "bool")
    i = tirx.Var("i", "int32")
    body = [unit(copy(a, ub), guard=p)]
    if case == "late-definition":
        body.append(unit(ir.Bind(late, q), core=7))
    body.append(unit(copy(ub, c), guard=late if case == "late-definition" else q, stage=1 if case == "cross-stage" else 0))
    before = kernel(unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, seq(*body)), core=None), buffers=[ub], params=[a, c, p, q])
    after = transform.PrepareMultiBuffer()(before)
    (loop,) = nodes(after, ir.For)
    guard = loop.annotations["tl.storage_epoch_guard_map"].get(ub, ir.const(True, "bool"))
    expected = tirx.Or(p, q) if case == "union" else ir.const(True, "bool")
    assert tvm_tirx.sym.Analyzer().can_prove_equal(guard, expected)


@pytest.mark.parametrize("mode, owners", [("auto", 1), ("counter", 1), ("auto", 2)])
def test_cross_stage_storage_cannot_use_counter_clock(mode, owners):
    a = _tensor((64,), "float32", "A")
    c = _tensor((64,), "float32", "C")
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    i = tirx.Var("i", "int32")
    guard = i % 2 == 0
    body = seq(unit(copy(a, ub), guard=guard), unit(copy(ub, c), guard=guard, stage=1))
    loop = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [ub]})
    owner_loops = []
    for index in range(owners):
        iv = tirx.Var(f"owner{index}", "int32")
        owner_loops.append(
            unit(
                ir.For(
                    iv,
                    0,
                    4,
                    1,
                    ir.ForKind.DEFAULT,
                    tvm_ffi.structural_map(body, (ir.Var, lambda v, iv=iv: iv if v.same_as(i) else v)),
                    annotations=loop.annotations,
                ),
                core=None,
            )
        )
    before = kernel(
        seq(*owner_loops),
        buffers=[ub],
        params=[a, c],
        annotations={"tl.buffer_versions_map": {ub: 2}, "tl.buffer_version_mode": {ub: mode}},
    )
    if mode == "counter" or owners > 1:
        with pytest.raises(RuntimeError, match="Align their T.Stage values" if owners > 1 else "multiple schedule stages"):
            transform.PrepareMultiBuffer()(before)
    else:
        after = transform.PrepareMultiBuffer()(before)
        assert all("tl.multi_buffer_counter_map" not in loop.annotations for loop in nodes(after, ir.For))
