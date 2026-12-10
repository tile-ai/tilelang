"""Invalid version plans fail at PrepareMultiBuffer, before synchronization."""

import pytest
from tilelang.ascend import transform
from tilelang.language import proxy
from tvm_tirx import ir, prim, tirx
from testing.ascend._ir import copy, kernel, nodes, region, seq
from testing.ascend.auto_schedule._scheduled_ir import unit


@pytest.mark.parametrize(
    "case, message",
    [
        ("nested-owner", "nested owner loops"),
        ("external-read", "outside its annotated owner loops"),
        ("self-reading-fill", "only T.fill accesses"),
        ("l1-fill", "Broadcast fill for L1 storage"),
        ("storage-bound", "unnormalized loop bound"),
    ],
)
def test_invalid_storage_plans(case, message):
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32", scope="shared.l1" if case == "l1-fill" else "shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((1,), "float32"))
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    annotations = {"multi_buffer_eligible": [ub]}
    body = unit(ir.TensorStore(ub, [0], ir.const(1, "float32")))
    if case in ("nested-owner", "storage-bound"):
        child = ir.For(
            j,
            0,
            prim.Cast("int32", ub[0]) if case == "storage-bound" else 2,
            1,
            ir.ForKind.DEFAULT,
            body,
            annotations={"multi_buffer_eligible": [ub]} if case == "nested-owner" else {},
        )
        body = unit(child, core=None)
    loop = unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations=annotations), core=None)
    if case == "external-read":
        loop = seq(loop, unit(ir.TensorStore(out, [0], ub[0])))
    if case in ("self-reading-fill", "l1-fill"):
        fill = ir.Evaluate(
            ir.Call(
                ir.Op.get("tl.tileop.fill"),
                [region(ub, 2), ub[0] if case == "self-reading-fill" else ir.const(0, "float32")],
                ty="handle",
            )
        )
        loop = seq(unit(fill), loop)
    before = kernel(
        loop,
        buffers=[ub],
        params=[out],
        annotations={"tl.buffer_versions_map": {ub: 2}, "tl.buffer_version_mode": {ub: "counter"}},
    )
    with pytest.raises(RuntimeError, match=message):
        transform.PrepareMultiBuffer()(before)


@pytest.mark.parametrize(
    "tail, partial", [(False, False), (False, True), (True, False)], ids=["initial-fill", "partial-fill", "final-fill"]
)
@pytest.mark.parametrize("versions", [1, 2], ids=["single-version", "ring"])
def test_external_fill_is_marked_for_broadcast(tail, partial, versions):
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    i = tirx.Var("i", "int32")
    fill = unit(
        ir.Evaluate(
            ir.Call(ir.Op.get("tl.tileop.fill"), [region(ub, 2, shape=[32 if partial else 64]), ir.const(0, "float32")], ty="handle")
        )
    )
    loop = unit(
        ir.For(
            i,
            0,
            4,
            1,
            ir.ForKind.DEFAULT,
            unit(ir.TensorStore(ub, [0], ir.const(1, "float32"))),
            annotations={"multi_buffer_eligible": [ub]},
        ),
        core=None,
    )
    before = kernel(seq(loop, fill) if tail else seq(fill, loop), buffers=[ub], annotations={"tl.buffer_versions_map": {ub: versions}})
    after = transform.PrepareMultiBuffer()(before)
    broadcast = [
        node
        for node in nodes(after, ir.RegionStmt)
        if "tl.ascend_task" in node.attrs and "tl.multi_buffer_broadcast_fill" in node.attrs["tl.ascend_task"]
    ]
    assert len(broadcast) == 1 and ub in broadcast[0].attrs["tl.ascend_task"]["tl.multi_buffer_broadcast_fill"]


def test_bound_data_and_sf_cannot_have_different_owners():
    data = tirx.Var("data", tirx.TensorType((1,), "int32", scope="shared.l0a"))
    sf = tirx.Var("sf", tirx.TensorType((1,), "int32", scope="shared.l0a.sf"))
    loops = []
    for buf in (data, sf):
        i = tirx.Var("i", "int32")
        loops.append(
            unit(
                ir.For(
                    i,
                    0,
                    4,
                    1,
                    ir.ForKind.DEFAULT,
                    unit(ir.TensorStore(buf, [0], i), core=2),
                    annotations={"multi_buffer_eligible": [buf]},
                ),
                core=None,
            )
        )
    before = kernel(
        seq(*loops),
        buffers=[data, sf],
        annotations={
            "tl.l0_sf_bindings": {sf: data},
            "tl.buffer_versions_map": {data: 2, sf: 2},
        },
    )
    with pytest.raises(RuntimeError, match="same owner loops"):
        transform.PrepareMultiBuffer()(before)


@pytest.mark.parametrize("contract", ["initialization", "read-modify-write", "partial-region"])
def test_explicit_write_owner_trusts_the_data_contract(contract):
    a, c = [tirx.Var(name, tirx.TensorType((64,), "float32")) for name in ("A", "C")]
    x = tirx.Var("x", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    i = tirx.Var("i", "int32")
    write = copy(a, x)
    if contract == "read-modify-write":
        write = copy(x, x)
    elif contract == "partial-region":
        write = copy(a, x, src_shape=[16], dst_shape=[16])
    body = seq(unit(write, guard=i > 0 if contract == "initialization" else None), unit(copy(x, c)))
    before = kernel(
        unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [x]}), core=None),
        buffers=[x],
        params=[a, c],
        annotations={"tl.buffer_versions_map": {x: 2}, "tl.buffer_version_mode": {x: "write_counter"}},
    )
    # Deliberately invalid data contracts: test annotation trust only, never
    # execute these or treat their acceptance as synchronization evidence.
    after = transform.PrepareMultiBuffer()(before)
    (owner,) = nodes(after, ir.For)
    assert owner.annotations["tl.multi_buffer_counter_map"][x].dtype == "int64"


@pytest.mark.parametrize(
    "case, message",
    [
        ("opaque", "opaque pointer"),
        ("mutable-guard", "unsnapshotted guard"),
        ("loop-break", "loop_break"),
        ("cross-stage", "multiple schedule stages"),
        ("changing-view", "loop-invariant buffer view geometry"),
    ],
)
def test_unsupported_write_counter_structure(case, message):
    a, c = [tirx.Var(name, tirx.TensorType((64,), "float32")) for name in ("A", "C")]
    x = tirx.Var("x", tirx.TensorType((256,), "float32", scope="shared.dyn"))
    i = tirx.Var("i", "int32")
    view_layout = proxy._make_tile_layout((64,), None, i * 64 if case == "changing-view" else 0)
    view = tirx.Var("view", tirx.TensorType((64,), "float32", scope="shared.dyn", layout=view_layout))
    decl_view = ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [x.data], ty_args=[view.ty], ty=view.ty))
    write = copy(a, view)
    if case == "opaque":
        write = seq(write, ir.Evaluate(tirx.call_extern("opaque_write", x.data, ty="int32")))
    elif case == "loop-break":
        write = seq(write, ir.Evaluate(tirx.call_intrin(ir.Op.get("tl.loop_break"), ty="handle")))
    if case == "changing-view":
        write = seq(decl_view, write)
    body = seq(
        unit(write, guard=x[0] > 0 if case == "mutable-guard" else i % 2 == 0),
        unit(copy(view, c), stage=1 if case == "cross-stage" else 0),
    )
    loop = unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [x]}), core=None)
    before = kernel(
        loop if case == "changing-view" else seq(decl_view, loop),
        buffers=[x],
        params=[a, c],
        annotations={"tl.buffer_versions_map": {x: 2}, "tl.buffer_version_mode": {x: "write_counter"}},
    )
    with pytest.raises(RuntimeError, match=message):
        transform.PrepareMultiBuffer()(before)
