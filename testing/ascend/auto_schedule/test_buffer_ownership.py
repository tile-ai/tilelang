"""AnnotateMultiBufferEligible selects complete storage owner frontiers."""

import pytest
from tilelang.ascend import transform
from tvm_tirx import ir, prim, tirx
from testing.ascend._ir import copy, kernel, nodes, region, seq
from testing.ascend.auto_schedule._scheduled_ir import unit


@pytest.mark.parametrize(
    "case, expected",
    [
        ("write-first", True),
        ("read-first", False),
        ("same-guard", True),
        ("disjoint-guards", False),
        ("exhaustive-writes", True),
        ("unreachable-then-write", True),
        ("manual-stage-order", True),
        ("vf-write-first", True),
        ("vf-read-first", False),
    ],
)
def test_write_first_ownership(case, expected):
    ub = tirx.Var("ub", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((4,), "int32", scope="shared.dyn" if case.startswith("vf-") else "global"))
    enabled = tirx.Var("enabled", "bool")
    i = tirx.Var("i", "int32")
    write = ir.TensorStore(ub, [0], i)
    read = ir.TensorStore(out, [i], ub[0])
    if case.startswith("vf-"):
        atomic_body = seq(write, read) if expected else seq(read, write)
        body = unit(
            ir.RegionStmt(
                ir.Op.get("tl.code_block"),
                [],
                [],
                ir.DictAttrs({"tl.block_name": "SIMD_VF"}),
                ir.SeqStmt([atomic_body]) if not isinstance(atomic_body, ir.SeqStmt) else atomic_body,
                [],
            )
        )
    elif case == "read-first":
        body = seq(unit(read), unit(write))
    elif case == "same-guard":
        body = seq(unit(write, guard=enabled), unit(read, guard=enabled))
    elif case == "disjoint-guards":
        body = seq(unit(write, guard=enabled), unit(read, guard=prim.Not(enabled)))
    elif case == "exhaustive-writes":
        body = seq(unit(write, guard=enabled), unit(write, guard=prim.Not(enabled)), unit(read))
    elif case == "unreachable-then-write":
        # In this loop the first guard is false and the second is true.
        # Equivalence must use boolean logic, not subtraction of predicates.
        body = seq(unit(write, guard=i < 0), unit(write, guard=i >= 0), unit(read))
    elif case == "manual-stage-order":
        body = seq(unit(read, stage=1), unit(write, stage=0))
    else:
        body = seq(unit(write), unit(read))
    loop = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body)
    before = kernel(
        unit(loop, core=None),
        buffers=[ub, out] if case.startswith("vf-") else [ub],
        params=[enabled] if case.startswith("vf-") else [out, enabled],
    )
    after = transform.AnnotateMultiBufferEligible()(before)
    (owner,) = nodes(after, ir.For)
    assert (ub in owner.annotations.get("multi_buffer_eligible", [])) == expected


def test_nested_alias_accesses_have_one_complete_owner():
    base = tirx.Var("base", tirx.TensorType((4,), "int32", scope="shared.dyn"))
    alias = tirx.Var("view", tirx.TensorType((2, 2), "int32", scope="shared.dyn"))
    decl_alias = ir.Bind(alias, ir.Call(ir.Op.get("tirx.decl_tensor"), [base.data], ty_args=[alias.ty], ty=alias.ty))
    out = tirx.Var("out", tirx.TensorType((4,), "int32"))
    outer, inner = tirx.Var("outer", "int32"), tirx.Var("inner", "int32")
    inner_loop = ir.For(inner, 0, 2, 1, ir.ForKind.DEFAULT, unit(ir.TensorStore(out, [inner], alias[0, inner])))
    outer_loop = ir.For(outer, 0, 4, 1, ir.ForKind.DEFAULT, seq(unit(ir.TensorStore(base, [0], outer)), unit(inner_loop, core=None)))
    before = kernel(seq(decl_alias, unit(outer_loop, core=None)), buffers=[base], params=[out])
    after = transform.AnnotateMultiBufferEligible()(before)
    owners = [loop for loop in nodes(after, ir.For) if base in loop.annotations.get("multi_buffer_eligible", [])]
    assert len(owners) == 1 and owners[0].var.same_as(outer)


@pytest.mark.parametrize("mode", ["auto", "write_counter"])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("case", ["zero-trip", "skipped-write", "later-write"])
def test_write_first_for_assumptions_are_shared_across_modes_and_task_boundaries(mode, atomic, case):
    a, c = [tirx.Var(name, tirx.TensorType((64,), "float32")) for name in ("A", "C")]
    x = tirx.Var("x", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    extent = 1 - i % 2 if case == "zero-trip" else 3
    guard = i % 2 == 0 if case == "skipped-write" else j == 1 if case == "later-write" else ir.const(True, "bool")
    writer = ir.If(guard, copy(a, x), None) if atomic else unit(copy(a, x), guard=guard)
    inner = unit(ir.For(j, 0, extent, 1, ir.ForKind.DEFAULT, writer), core=5 if atomic else None)
    body = seq(inner, unit(copy(x, x)), unit(copy(x, c)))
    before = kernel(
        unit(ir.For(i, 0, 3, 1, ir.ForKind.DEFAULT, body), core=None),
        buffers=[x],
        params=[a, c],
        annotations={"tl.buffer_versions_map": {x: 2}, "tl.buffer_version_mode": {x: mode}},
    )
    # The first two cases deliberately violate the execution assumptions.
    # Test only eligibility's policy; accepting them is not a correctness claim.
    after = transform.AnnotateMultiBufferEligible()(before)
    owners = [loop for loop in nodes(after, ir.For) if x in loop.annotations.get("multi_buffer_eligible", [])]
    assert len(owners) == 1 and owners[0].var.same_as(i)


def test_ss_packed_publication_has_one_shared_owner():
    words = tirx.Var("words", tirx.TensorType((2,), "uint32", scope="shared.ss"))
    packed = tirx.Var("packed", tirx.TensorType((1,), "uint64", scope="shared.ss"))
    decl_packed = ir.Bind(packed, ir.Call(ir.Op.get("tirx.decl_tensor"), [words.data], ty_args=[packed.ty], ty=packed.ty))
    out = tirx.Var("out", tirx.TensorType((4,), "uint64"))
    i = tirx.Var("i", "int32")
    tasks = [unit(ir.TensorStore(words, [sid], prim.Cast("uint32", i)), core=core) for sid, core in enumerate((1, 4))]
    tasks.append(unit(ir.TensorStore(out, [i], packed[0]), core=2))
    loop = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, seq(*tasks))
    before = kernel(seq(decl_packed, unit(loop, core=None)), buffers=[words], params=[out], annotations={"tl.split_subcores": True})
    after = transform.AnnotateMultiBufferEligible()(before)
    (owner,) = nodes(after, ir.For)
    claims = owner.annotations.get("multi_buffer_eligible", [])
    assert len(claims) == 1 and claims[0].same_as(words)


@pytest.mark.parametrize("manual", [False, True], ids=["explicit-owner", "manual-ring"])
def test_explicit_storage_policy_overrides_automatic_claims(manual, capfd):
    ub = tirx.Var("ub", tirx.TensorType((2,), "int32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((4,), "int32"))
    loops = []
    for index in range(2):
        i = tirx.Var(f"i{index}", "int32")
        loops.append(
            unit(
                ir.For(
                    i,
                    0,
                    4,
                    1,
                    ir.ForKind.DEFAULT,
                    seq(unit(ir.TensorStore(ub, [0], i)), unit(ir.TensorStore(out, [i], ub[0]))),
                    annotations={"multi_buffer_eligible": [ub]} if index == 0 else {},
                ),
                core=None,
            )
        )
    before = kernel(seq(*loops), buffers=[ub], params=[out], annotations={"tl.manual_multi_buffer": {ub: 2}} if manual else {})
    capfd.readouterr()
    after = transform.AnnotateMultiBufferEligible()(before)
    claims = [ub in loop.annotations.get("multi_buffer_eligible", []) for loop in nodes(after, ir.For)]
    assert claims == ([False, False] if manual else [True, False])
    if manual:
        assert "already manually multi-buffered" in capfd.readouterr().err


@pytest.mark.parametrize("control", ["assume", "bound"])
def test_nested_control_reads_belong_to_the_enclosing_owner(control):
    ub = tirx.Var("ub", tirx.TensorType((1,), "int32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((4,), "int32"))
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    child = ir.For(j, 0, ub[0] if control == "bound" else 1, 1, ir.ForKind.DEFAULT, unit(ir.TensorStore(out, [i], ub[0])))
    if control == "assume":
        child = ir.SeqStmt([ir.Evaluate(ir.Call(ir.Op.get("tirx.assume_always"), [ub[0] >= 0], ty="void")), child])
    body = seq(unit(ir.TensorStore(ub, [0], i + 1)), unit(child, core=None))
    before = kernel(unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body), core=None), buffers=[ub], params=[out])
    after = transform.AnnotateMultiBufferEligible()(before)
    owners = [loop.var for loop in nodes(after, ir.For) if ub in loop.annotations.get("multi_buffer_eligible", [])]
    assert len(owners) == 1 and owners[0].same_as(i)


def test_row_writes_and_whole_buffer_read_belong_to_outer_owner():
    a = tirx.Var("A", tirx.TensorType((4, 2, 64), "float32"))
    out = tirx.Var("out", tirx.TensorType((4, 2, 64), "float32"))
    ub = tirx.Var("ub", tirx.TensorType((2, 64), "float32", scope="shared.dyn"))
    i, row = tirx.Var("i", "int32"), tirx.Var("row", "int32")
    load_row = copy(a, ub, src_indices=[i, row, 0], src_shape=[1, 1, 64], dst_indices=[row, 0], dst_shape=[1, 64])
    rows = ir.For(row, 0, 2, 1, ir.ForKind.DEFAULT, unit(load_row))
    body = seq(unit(rows, core=None), unit(copy(ub, out, dst_indices=[i, 0, 0], dst_shape=[1, 2, 64])))
    before = kernel(unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body), core=None), buffers=[ub], params=[a, out])
    after = transform.AnnotateMultiBufferEligible()(before)
    owners = [loop.var for loop in nodes(after, ir.For) if ub in loop.annotations.get("multi_buffer_eligible", [])]
    assert len(owners) == 1 and owners[0].same_as(i)


@pytest.mark.parametrize(
    "versions, mode, explicit",
    [
        pytest.param(1, None, False, id="opt-out-inferred"),
        pytest.param(1, None, True, id="opt-out-explicit"),
        pytest.param(1, "auto", False, id="single-auto-inferred"),
        pytest.param(1, "auto", True, id="single-auto-explicit"),
        pytest.param(1, "iteration", True, id="single-iteration"),
        pytest.param(1, "counter", True, id="single-counter"),
        pytest.param(1, "write_counter", False, id="single-write-counter-inferred"),
        pytest.param(2, "write_counter", False, id="write-counter-inferred"),
        pytest.param(2, "write_counter", True, id="write-counter-explicit"),
        pytest.param(2, None, False, id="fixed-ring"),
        pytest.param(None, "auto", False, id="automatic-ring"),
    ],
)
def test_version_policy_controls_storage_and_alias_eligibility(versions, mode, explicit, capfd):
    ub = tirx.Var("ub", tirx.TensorType((2,), "int32", scope="shared.dyn"))
    alias = tirx.Var("view", tirx.TensorType((1, 2), "int32", scope="shared.dyn"))
    decl_alias = ir.Bind(alias, ir.Call(ir.Op.get("tirx.decl_tensor"), [ub.data], ty_args=[alias.ty], ty=alias.ty))
    out = tirx.Var("out", tirx.TensorType((2, 4), "int32"))
    owners = []
    for index in range(2):
        i = tirx.Var(f"owner{index}", "int32")
        write = ir.TensorStore(ub, [0], i) if index == 0 else ir.TensorStore(alias, [0, 0], i)
        read = alias[0, 0] if index == 0 else ub[0]
        owners.append(
            unit(
                ir.For(
                    i,
                    0,
                    4,
                    1,
                    ir.ForKind.DEFAULT,
                    seq(unit(write), unit(ir.TensorStore(out, [index, i], read))),
                    annotations={"multi_buffer_eligible": [ub]} if explicit else {},
                ),
                core=None,
            )
        )
    annotations = {}
    if versions is not None:
        annotations["tl.buffer_versions_map"] = {ub: versions}
    if mode is not None:
        annotations["tl.buffer_version_mode"] = {ub: mode}
    before = kernel(seq(decl_alias, *owners), buffers=[ub], params=[out], annotations=annotations)
    capfd.readouterr()
    after = transform.AnnotateMultiBufferEligible()(before)
    diagnostic = capfd.readouterr().err
    warning = "Ignoring explicit 'multi_buffer_eligible' claim"
    if explicit and versions == 1 and mode is None:
        assert diagnostic.count(warning) == 1
        assert "storage ub" in diagnostic
        assert "T.annotate_buffer_versions({buf: 1})" in diagnostic
        assert '(1, "auto")' in diagnostic
    else:
        assert warning not in diagnostic
    loops = nodes(after, ir.For)
    assert len(loops) == 2
    expected = versions != 1 or mode is not None
    assert all((ub in loop.annotations.get("multi_buffer_eligible", [])) == expected for loop in loops)


@pytest.mark.parametrize(
    "case, expected",
    [
        ("siblings", ["writer", "reader"]),
        ("nested-siblings", ["writer", "reader"]),
        ("fill-owner", ["writer", "reader"]),
        ("nested-fill", ["outer"]),
        ("nested-rmw", ["outer"]),
        ("nested-implicit-rmw", ["outer"]),
        ("nested-break", ["outer"]),
        ("outside-fill", None),
    ],
)
def test_write_counter_owner_frontier(case, expected):
    a = tirx.Var("A", tirx.TensorType((4, 64), "float32", scope="shared.dyn"))
    out = tirx.Var("out", tirx.TensorType((64,), "float32"))
    x = tirx.Var("x", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    outer, writer, reader = [tirx.Var(name, "int32") for name in ("outer", "writer", "reader")]
    fill = unit(ir.Evaluate(tirx.call_intrin(ir.Op.get("tl.tileop.fill"), region(x, 2), 0.0, ty="handle")))
    load = unit(copy(a, x, src_shape=[1, 64]), guard=writer % 2 == 0)
    read = unit(copy(x, out))
    write_loop = unit(ir.For(writer, 0, 3, 1, ir.ForKind.DEFAULT, load), core=None)
    read_loop = unit(ir.For(reader, 0, 2, 1, ir.ForKind.DEFAULT, read), core=None)
    body = seq(write_loop, read_loop)
    if case == "fill-owner":
        body = seq(unit(ir.For(writer, 0, 3, 1, ir.ForKind.DEFAULT, fill), core=None), read_loop)
    elif case == "nested-fill":
        body = seq(fill, read_loop)
    elif case in ("nested-rmw", "nested-implicit-rmw"):
        update = ir.TensorStore(x, [0], x[0] + 1)
        if case == "nested-implicit-rmw":
            update = ir.Evaluate(tirx.call_intrin(ir.Op.get("tl.tileop.reduce"), region(a, 1), region(x, 2), "sum", 0, False, ty="handle"))
        body = seq(fill, unit(ir.For(writer, 0, 3, 1, ir.ForKind.DEFAULT, seq(unit(update), read)), core=None))
    elif case == "nested-break":
        stop = unit(ir.Break(), guard=writer == 1)
        body = unit(ir.For(writer, 0, 3, 1, ir.ForKind.DEFAULT, seq(load, read, stop)), core=None)
    elif case == "outside-fill":
        body = seq(fill, body)
    if case.startswith("nested-"):
        body = unit(ir.For(outer, 0, 2, 1, ir.ForKind.DEFAULT, body), core=None)
    before = kernel(
        body,
        buffers=[a, x],
        params=[out],
        annotations={"tl.buffer_versions_map": {x: 2}, "tl.buffer_version_mode": {x: "write_counter"}},
    )
    if expected is None:
        with pytest.raises(RuntimeError, match="complete loop owners.*write_counter"):
            transform.AnnotateMultiBufferEligible()(before)
    else:
        after = transform.AnnotateMultiBufferEligible()(before)
        owners = [loop.var.name for loop in nodes(after, ir.For) if x in loop.annotations.get("multi_buffer_eligible", [])]
        assert owners == expected


@pytest.mark.parametrize(
    "placement, expected, mode",
    [
        pytest.param("inner", "inner", "auto", id="inner-inner"),
        pytest.param("outer", "outer", "auto", id="outer-outer"),
        pytest.param("hoisted", None, "auto", id="hoisted-None"),
        pytest.param("inner", "inner", "write_counter", id="inner-write-counter"),
        pytest.param("outer", "outer", "write_counter", id="outer-write-counter"),
        pytest.param("hoisted", None, "write_counter", id="hoisted-write-counter"),
    ],
)
def test_l0_sf_group_selects_one_complete_owner(placement, expected, mode):
    data = tirx.Var("data", tirx.TensorType((1,), "int32", scope="shared.l0a"))
    sf = tirx.Var("sf", tirx.TensorType((1,), "int32", scope="shared.l0a.sf"))
    out = tirx.Var("out", tirx.TensorType((4,), "int32"))
    outer, inner = tirx.Var("outer", "int32"), tirx.Var("inner", "int32")
    sf_write = unit(ir.TensorStore(sf, [0], 2), core=2)
    inner_body = seq(unit(ir.TensorStore(data, [0], inner), core=2), unit(ir.TensorStore(out, [inner], data[0] + sf[0]), core=2))
    if placement == "inner":
        inner_body = seq(sf_write, inner_body)
    outer_body = unit(ir.For(inner, 0, 4, 1, ir.ForKind.DEFAULT, inner_body), core=None)
    if placement == "outer":
        outer_body = seq(sf_write, outer_body)
    body = unit(ir.For(outer, 0, 4, 1, ir.ForKind.DEFAULT, outer_body), core=None)
    if placement == "hoisted":
        body = seq(sf_write, body)
    annotations = {"tl.l0_sf_bindings": {sf: data}}
    if mode == "write_counter":
        annotations.update({"tl.buffer_versions_map": {sf: 2}, "tl.buffer_version_mode": {sf: mode}})
    before = kernel(body, buffers=[data, sf], params=[out], annotations=annotations)
    if mode == "write_counter" and placement == "hoisted":
        with pytest.raises(RuntimeError, match="complete loop owners.*write_counter"):
            transform.AnnotateMultiBufferEligible()(before)
        return
    after = transform.AnnotateMultiBufferEligible()(before)
    for storage in (data, sf):
        owners = [loop.var.name for loop in nodes(after, ir.For) if storage in loop.annotations.get("multi_buffer_eligible", [])]
        assert owners == ([expected] if expected else [])


@pytest.mark.parametrize("conflict", [False, True])
def test_sf_version_override_applies_to_the_allocation_group(conflict):
    data = tirx.Var("data", tirx.TensorType((1,), "int32", scope="shared.l0a"))
    sf = tirx.Var("sf", tirx.TensorType((1,), "int32", scope="shared.l0a.sf"))
    versions = {sf: 2, **({data: 3} if conflict else {})}
    before = kernel(
        unit(ir.Evaluate(0)),
        buffers=[data, sf],
        annotations={"tl.l0_sf_bindings": {sf: data}, "tl.buffer_versions_map": versions},
    )
    if conflict:
        with pytest.raises(RuntimeError, match="Conflicting.*bound L0 data/SF group"):
            transform.AnnotateMultiBufferEligible()(before)
    else:
        after = transform.AnnotateMultiBufferEligible()(before)
        root = next(block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "tilelang_root")
        assert int(root.attrs["tl.buffer_versions_map"][data]) == 2


@pytest.mark.parametrize("initialization", ["none", "separate", "atomic", "clear"])
def test_implicit_read_modify_write_uses_the_same_write_first_analysis(initialization):
    a = tirx.Var("A", tirx.TensorType((4, 64), "float32"))
    r = tirx.Var("r", tirx.TensorType((4, 64), "float32", scope="shared.dyn"))
    x = tirx.Var("x", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    c = tirx.Var("C", tirx.TensorType((64,), "float32"))
    i = tirx.Var("i", "int32")
    reduction = ir.Evaluate(
        ir.Call(
            ir.Op.get("tl.tileop.reduce"),
            [region(r, 1), region(x, 2), "sum", 0, ir.const(initialization == "clear", "bool")],
            ty="handle",
        )
    )
    fill = ir.Evaluate(ir.Call(ir.Op.get("tl.tileop.fill"), [region(x, 2), ir.const(0, "float32")], ty="handle"))
    clear_reduction = ir.Evaluate(
        ir.Call(ir.Op.get("tl.tileop.reduce"), [region(r, 1), region(x, 2), "sum", 0, ir.const(True, "bool")], ty="handle")
    )
    tasks = [unit(seq(clear_reduction, reduction))] if initialization == "atomic" else [unit(reduction)]
    if initialization == "separate":
        tasks.insert(0, unit(fill))
    tasks.append(unit(copy(x, c)))
    before = kernel(
        seq(
            unit(copy(a, r)),
            unit(ir.For(i, 0, 2, 1, ir.ForKind.DEFAULT, seq(*tasks)), core=None),
        ),
        buffers=[r, x],
        params=[a, c],
        annotations={"tl.buffer_versions_map": {x: 2}, "tl.buffer_version_mode": {x: "write_counter"}},
    )
    if initialization == "none":
        with pytest.raises(RuntimeError, match="complete loop owners.*write_counter"):
            transform.AnnotateMultiBufferEligible()(before)
    else:
        before = transform.AnnotateMultiBufferEligible()(before)
        owners = [loop for loop in nodes(before, ir.For) if x in loop.annotations.get("multi_buffer_eligible", [])]
        assert len(owners) == 1 and owners[0].var.same_as(i)
