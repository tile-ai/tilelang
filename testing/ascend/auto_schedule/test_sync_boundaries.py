"""Synchronization across optional loops and unequal guard/epoch domains."""

import pytest
import tvm_ffi
import tvm_tirx as tvm
from tilelang.ascend import transform
from tvm_tirx import ir, tirx
from testing.ascend._ir import copy, kernel, seq, statements
from testing.ascend.auto_schedule._scheduled_ir import unit


def _tensor(shape, dtype, name, scope="global"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope=scope))


def _flag_sites(mod, operation, pipe):
    for stmt, parents in statements(mod):
        if isinstance(stmt, ir.Evaluate) and isinstance(stmt.value, ir.Call):
            call = stmt.value
            if isinstance(call.op, ir.Op) and call.op.name == "tl.ascend_" + operation + "_flag" and call.args[0].value == pipe:
                yield call, parents


@pytest.mark.parametrize("counter_mode", [False, True], ids=["iteration-clock", "counter-clock"])
def test_acquire_dominates_possibly_empty_consumer_loop(counter_mode):
    a = _tensor((4, 64), "float32", "A")
    c = _tensor((4, 64), "float32", "C")
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    epoch = _tensor((1,), "int32", "epoch", scope="local.var")
    i, j, count = (tirx.Var(name, "int32") for name in ("i", "j", "count"))
    child = ir.For(j, 0, count, 1, ir.ForKind.DEFAULT, ir.SeqStmt([unit(copy(ub, c, dst_indices=[i, 0], dst_shape=[1, 64]))]))
    tasks = [unit(copy(a, ub, src_indices=[i, 0], src_shape=[1, 64])), unit(child, core=None)]
    annotations = {"multi_buffer_eligible": [ub], "tl.storage_epoch_guard_map": {ub: ir.const(True, "bool")}}
    if counter_mode:
        annotations["tl.multi_buffer_counter_map"] = {ub: epoch}
        tasks.append(unit(ir.TensorStore(epoch, [0], epoch[0] + 1)))
    owner = unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, seq(*tasks), annotations=annotations), core=None)
    body = seq(unit(ir.TensorStore(epoch, [0], 0)), owner) if counter_mode else owner
    before = kernel(
        body, buffers=[ub] + ([epoch] if counter_mode else []), params=[a, c, count], annotations={"tl.buffer_versions_map": {ub: 2}}
    )
    after = transform.InsertSync()(before)
    waits = list(_flag_sites(after, "wait", "MTE2_MTE3"))
    assert waits
    # Even count=0 must consume the producer's token. An acquire inside j
    # would leave an unmatched notification and corrupt the next ring reuse.
    assert all(not any(isinstance(parent, ir.For) and parent.var.same_as(j) for parent in parents) for _, parents in waits)
    assert all(any(isinstance(parent, ir.For) and parent.var.same_as(i) for parent in parents) for _, parents in waits)


@pytest.mark.parametrize(
    "nested, second_stage",
    [(False, 0), (True, 0), (True, 1), (True, 2)],
    ids=["sibling-owners", "repeated-siblings", "uncovered-stage-distance", "wider-stage-distance"],
)
@pytest.mark.parametrize("versions", [1, 2], ids=["single-version", "ring"])
def test_missing_counter_channel_keeps_lexical_handshake(nested, second_stage, versions):
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    epoch = _tensor((1,), "int32", "epoch", scope="local.var")
    owners = []
    for index in range(2):
        i = tirx.Var(f"owner{index}", "int32")
        write = ir.TensorStore(ub, [0], ir.const(index + 1, "float32"))
        # SIMD work and scalar work have no common counter channel. A VF
        # marker is sufficient for pipe analysis; no SIMD lowering is needed.
        if index == 0:
            write = ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.block_name": "SIMD_VF"}), ir.SeqStmt([write]), [])
        body = seq(unit(write), unit(ir.TensorStore(epoch, [0], epoch[0] + 1)))
        annotations = {
            "multi_buffer_eligible": [ub],
            "tl.multi_buffer_counter_map": {ub: epoch},
            "tl.storage_epoch_guard_map": {ub: ir.const(True, "bool")},
        }
        owners.append(
            unit(ir.For(i, 0, 1, 1, ir.ForKind.DEFAULT, body, annotations=annotations), core=None, stage=second_stage if index else 0)
        )
    body = seq(*owners)
    if nested:
        outer = tirx.Var("outer", "int32")
        body = unit(ir.For(outer, 0, 3, 1, ir.ForKind.DEFAULT, body), core=None)
    before = kernel(
        seq(unit(ir.TensorStore(epoch, [0], 0)), body), buffers=[ub, epoch], annotations={"tl.buffer_versions_map": {ub: versions}}
    )
    if second_stage:
        with pytest.raises(RuntimeError, match="owner exclusion at logical distance") as error:
            transform.InsertSync()(before)
        message = str(error.value)
        assert f"logical distance {-second_stage} (paired distance {1 + second_stage})" in message
        return
    after = transform.InsertSync()(before)
    forward_ids = []
    for operation in ("set", "wait"):
        forward = list(_flag_sites(after, operation, "V_S"))
        forward_ids.append([int(call.args[1]) for call, _ in forward])
        assert forward and all(isinstance(call.args[1], ir.IntImm) for call, _ in forward)
        if nested:
            reverse = list(_flag_sites(after, operation, "S_V"))
            assert reverse
            assert any(not any(isinstance(parent, ir.For) for parent in parents) for _, parents in reverse)
    assert forward_ids[0] == forward_ids[1]
    if nested:
        assert sorted(int(call.args[1]) for call, _ in _flag_sites(after, "set", "S_V")) == sorted(
            int(call.args[1]) for call, _ in _flag_sites(after, "wait", "S_V")
        )


def test_narrow_child_handshake_cannot_replace_wider_parent_dependency():
    a = _tensor((4, 128), "float32", "A")
    c = _tensor((4, 128), "float32", "C")
    ub = _tensor((128,), "float32", "ub", scope="shared.dyn")
    p, q = tirx.Var("p", "bool"), tirx.Var("q", "bool")
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")

    def load(offset, guard):
        return unit(copy(a, ub, src_indices=[i, offset], src_shape=[1, 64], dst_indices=[offset], dst_shape=[64]), guard=guard)

    def store(offset, guard):
        return unit(copy(ub, c, src_indices=[offset], src_shape=[64], dst_indices=[i, offset], dst_shape=[1, 64]), guard=guard)

    child = ir.For(j, 0, 1, 1, ir.ForKind.DEFAULT, seq(load(64, p), store(64, p)), annotations={"tl.storage_epoch_guard_map": {ub: p}})
    body = seq(load(0, q), unit(child, core=None), store(0, q))
    loop = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"tl.storage_epoch_guard_map": {ub: tirx.Or(p, q)}})
    before = kernel(unit(loop, core=None), buffers=[ub], params=[a, c, p, q])
    after = transform.InsertSync()(before)
    # Evaluate the structural guards for p=False,q=True: a parent handshake
    # must still execute even though all inner work (and its handshake) skips.
    for operation in ("set", "wait"):
        covering = []
        for call, parents in _flag_sites(after, operation, "MTE2_MTE3"):
            if any(isinstance(parent, ir.For) and parent.var.same_as(j) for parent in parents):
                continue
            guards = [parent.condition for parent in parents if isinstance(parent, ir.If)]
            active = tirx.all(*guards) if guards else ir.const(True, "bool")
            active = tvm_ffi.structural_map(active, (ir.Var, lambda v: {p: ir.const(False, "bool"), q: ir.const(True, "bool")}.get(v, v)))
            if tvm.sym.Analyzer().can_prove(active):
                covering.append(call)
        assert covering, "The child-only ordering does not cover the parent access"


def test_branch_switch_acquires_previous_iteration_before_nested_overwrite():
    a = _tensor((4, 64), "float32", "A")
    c = _tensor((4, 64), "float32", "C")
    ub = _tensor((64,), "float32", "ub", scope="shared.dyn")
    out = _tensor((64,), "float32", "out", scope="shared.dyn")
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    phase = tirx.Var("phase", "bool")

    def protocol(row, guard=None):
        compute = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.block_name": "SIMD_VF"}),
            ir.SeqStmt([ir.TensorStore(out, [0], ub[0])]),
            [],
        )
        return seq(
            unit(copy(a, ub, src_indices=[row, 0], src_shape=[1, 64]), guard=guard),
            unit(compute, guard=guard),
            unit(copy(out, c, dst_indices=[row, 0], dst_shape=[1, 64]), guard=guard),
        )

    child = ir.For(j, 0, 2, 1, ir.ForKind.DEFAULT, protocol(j))
    # The later execution phase occurs first in source order. A wait placed
    # only in the else branch cannot protect the transition into the child.
    body = seq(unit(ir.Bind(phase, i >= 2)), unit(child, core=None, guard=phase), protocol(i, tirx.Not(phase)))
    before = kernel(unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body), core=None), buffers=[ub, out], params=[a, c])
    after = transform.InsertSync()(before)
    ordered = list(statements(after))
    child_position = next(index for index, (stmt, _) in enumerate(ordered) if isinstance(stmt, ir.For) and stmt.var.same_as(j))
    waits = []
    for call, parents in _flag_sites(after, "wait", "V_MTE2"):
        if any(isinstance(parent, ir.For) and parent.var.same_as(j) for parent in parents):
            continue
        position = next(index for index, (stmt, _) in enumerate(ordered) if isinstance(stmt, ir.Evaluate) and stmt.value.same_as(call))
        if position < child_position and any(isinstance(parent, ir.For) and parent.var.same_as(i) for parent in parents):
            waits.append(call)
    assert waits, "The cross-iteration acquire must dominate the nested overwrite"
    compute_position = max(
        index for index, (stmt, _) in enumerate(ordered) if isinstance(stmt, ir.RegionStmt) and stmt.attrs.get("tl.block_name") == "SIMD_VF"
    )
    releases = []
    for call, parents in _flag_sites(after, "set", "V_MTE2"):
        position = next(index for index, (stmt, _) in enumerate(ordered) if isinstance(stmt, ir.Evaluate) and stmt.value.same_as(call))
        if position > compute_position and any(isinstance(parent, ir.For) and parent.var.same_as(i) for parent in parents):
            releases.append(call)
    assert any(tvm_ffi.structural_equal(wait.args[1], release.args[1]) for wait in waits for release in releases)
