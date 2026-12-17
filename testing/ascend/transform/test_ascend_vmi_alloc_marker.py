"""Allocation markers for explicit VMI data slots and register arrays.

Explicit VMI allocations record ``tl.vmi.alloc_kind`` (``"data"`` or
``"data_array"``) directly in the ``tirx.alloc_tensor`` Call's ``DictAttrs``.
``NormalizePTOAllocMarkers`` validates ``SIMD_VF`` ownership and allocation
contracts (and normalizes any legacy region-level ``Var -> String`` maps onto
the owning ``alloc_tensor`` Call).

These are host-only IR tests: they cover Var identity, not numeric execution.
Compilation and device numerics live under ``testing/ascend/language/pto/``.
"""

import pytest
import tvm_tirx
from tvm_tirx import ir, tirx

import tilelang
from tilelang.ascend import transform as ascend
from testing.ascend._ir import nodes

Target = tvm_tirx.target.Target

_MARKER = "tl.vmi.alloc_kind"
_DATA = "data"
_DATA_ARRAY = "data_array"
_PTO_TARGET = Target({"kind": "ascend", "keys": ["pto", "ascend"]})
_ALLOC_OP = ir.Op.get("tirx.alloc_tensor")


def _slot(name="slot", dtype="int32", lanes=1, scope="local.var"):
    element = dtype if lanes == 1 else f"{dtype}x{lanes}"
    return tirx.Var(name, tirx.TensorType((1,), element, scope))


def _array(name="regs", shape=(2,), dtype="float32x64", scope="local"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope))


def _seq(stmt):
    if isinstance(stmt, ir.SeqStmt):
        return stmt
    if isinstance(stmt, (list, tuple)):
        return ir.SeqStmt(stmt)
    return ir.SeqStmt([stmt])


def _alloc(tv, annotations=None):
    return ir.Bind(tv, ir.Call(_ALLOC_OP, [], attrs=annotations, ty_args=[tv.ty], ty=tv.ty))


def _allocs(ir_node):
    return [
        b
        for b in nodes(ir_node, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.same_as(_ALLOC_OP)
    ]


def _alloc_attrs(bind):
    return dict(bind.value.attrs) if bind.value.attrs is not None else {}


def _marked_allocs(ir_node):
    return [b for b in _allocs(ir_node) if _MARKER in _alloc_attrs(b)]


def _marker(entries):
    return {_MARKER: dict(entries)}


def _scope_attr(body):
    return ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [ir.StringImm("simdvf")],
        [],
        ir.DictAttrs({"tl.simdvf_scope": ir.IntImm("int32", 1)}),
        _seq(body),
        [],
    )


def _marker_blocks(ir_node):
    return [block for block in nodes(ir_node, ir.RegionStmt) if _MARKER in (block.attrs or {})]


def _seq_statements(stmt):
    if isinstance(stmt, ir.SeqStmt):
        statements = []
        for child in stmt.seq:
            statements.extend(_seq_statements(child))
        return statements
    return [stmt]


def _module(body):
    return tvm_tirx.IRModule({"main": tirx.Function([], _seq(body))})


def _bind_module(body, target=_PTO_TARGET):
    mod = _module(body)
    if target is not None:
        mod = tirx.transform.BindTarget(target)(mod)
    return mod


def _normalize_module(body, target=_PTO_TARGET):
    return ascend.NormalizePTOAllocMarkers()(_bind_module(body, target))


def _normalize(body, target=_PTO_TARGET):
    return _normalize_module(body, target)["main"].body


def _unroll(body):
    mod = _normalize_module(body)
    return ascend.UnrollLoopSkipVF()(mod)["main"].body


def _lower_module(body):
    return tilelang.transform.LowerOpaqueBlock()(_normalize_module(body))


def _lower(body):
    return _lower_module(body)["main"].body


def _loop(body_fn, *, extent=2, kind=ir.ForKind.UNROLLED, explicit=True):
    var = tirx.Var("i", "int32")
    annotations = {} if explicit is None else {"tirx.unroll_explicit": explicit}
    return ir.For(var, 0, extent, 1, kind, _seq(body_fn(var)), annotations=annotations)


def _vf(body, alloc_buffers=(), *, scoped=True):
    stmts = [_alloc(b) if not isinstance(b, ir.Bind) else b for b in alloc_buffers]
    if isinstance(body, ir.SeqStmt):
        stmts.extend(body.seq)
    elif isinstance(body, (list, tuple)):
        stmts.extend(body)
    else:
        stmts.append(body)
    inner = _scope_attr(stmts) if scoped else _seq(stmts)
    return ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "SIMD_VF"}),
        _seq(inner),
        [],
    )


def _slot_uses(ir_node):
    stores = [node for node in nodes(ir_node, ir.TensorStore) if str(node.dest.scope()) == "local.var"]
    loads = [node for node in nodes(ir_node, ir.TensorLoad) if str(node.source.scope()) == "local.var"]
    return stores, loads


# ---------------------------------------------------------------------------
# Frontend registration and scope
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_frontend_registers_each_explicit_slot_once():
    import tilelang.ascend.language as T

    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.alloc_shared((256,), "int32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, work[0:128])
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                slot0 = T.vmi.alloc_var("int32", size=1)
                slot1 = T.vmi.alloc_var("int32", size=4)
                slot0 = T.vmi.vcmax(x, mask)
                slot1 = T.vmi.vload(work[0], size=4)
                T.vmi.vstore(T.vmi.vbrc(slot0, size=128, group=1), out[0], mask)
                T.vmi.vstore(T.vmi.vbrc(slot1, size=128, group=4), out[0], mask)
            T.copy(out, C)

    assert not _marker_blocks(main.body)
    (vf,) = [block for block in nodes(main.body, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    vf_allocs = _allocs(vf)
    assert len(vf_allocs) == 2
    assert all(str(_alloc_attrs(b)[_MARKER]) == _DATA for b in vf_allocs)
    assert not vf_allocs[0].var.same_as(vf_allocs[1].var)


@pytest.mark.pto
def test_frontend_registers_array_and_slot_kind_per_allocation():
    import tilelang.ascend.language as T

    @T.prim_func
    def vmi_mix(A: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            work = T.alloc_shared((128,), "float32")
            out = T.alloc_shared((128,), "float32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(128, size=128)
                x = T.vmi.vload(work[0], size=128)
                regs_a = T.vmi.alloc_local((2,), T.vmi.vreg(64, "float32"))
                regs_b = T.vmi.alloc_local((3,), T.vmi.vreg(64, "float32"))
                slot = T.vmi.alloc_var("float32", size=1)
                slot = T.vmi.vcmax(x, mask)
                regs_a[0] = T.vmi.vload(work[0], size=64)
                regs_b[1] = T.vmi.vload(work[64], size=64)
                T.vmi.vstore(T.vmi.vbrc(slot, size=128, group=1), out[0], mask)
            T.copy(out, C)

    @T.prim_func
    def simd_array(A: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            work = T.alloc_shared((128,), "float32")
            out = T.alloc_shared((128,), "float32")
            T.copy(A, work)
            with T.SimdVF():
                regs = T.simd.alloc_local((2,), "float32")
                regs[0] = T.simd.vld(work[0])
                regs[1] = T.simd.vld(work[64])
                T.simd.vsts(out[0], regs[0])
            T.copy(out, C)

    assert not _marker_blocks(vmi_mix.body)
    (vf,) = [block for block in nodes(vmi_mix.body, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    alloc_binds = _allocs(vf)
    assert len(alloc_binds) == 3

    for bind in alloc_binds:
        expected = _DATA if str(bind.var.scope()) == "local.var" else _DATA_ARRAY
        assert str(_alloc_attrs(bind)[_MARKER]) == expected

    # Pure SIMD allocations never receive a VMI marker.
    assert not _marker_blocks(simd_array.body)
    assert not _marked_allocs(simd_array.body)
    (simd_vf,) = [block for block in nodes(simd_array.body, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    (simd_regs,) = [b.var for b in _allocs(simd_vf)]
    (vmi_regs,) = [b.var for b in alloc_binds if b.var.name == "regs_a"]
    assert tuple(int(dim) for dim in simd_regs.shape) == tuple(int(dim) for dim in vmi_regs.shape)
    assert str(simd_regs.dtype) == str(vmi_regs.dtype)
    assert str(simd_regs.scope()) == str(vmi_regs.scope()) == "local"


@pytest.mark.pto
def test_frontend_rejects_mask_and_handle_register_arrays():
    import tilelang.ascend.language as T

    def build(vreg_type):
        @T.prim_func
        def main(A: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
            with T.Kernel(1):
                work = T.alloc_shared((128,), "float32")
                out = T.alloc_shared((128,), "float32")
                T.copy(A, work)
                with T.SimdVF():
                    T.vmi.alloc_local((2,), vreg_type)
                T.copy(out, C)

        return main

    with pytest.raises(TypeError, match="numeric non-bool"):
        build(T.vmi.mask(128))
    with pytest.raises(TypeError, match="numeric non-bool"):
        build(T.vmi.vreg(64, "handle"))


@pytest.mark.pto
def test_frontend_accepts_wide_and_tfloat_array_elements():
    import tilelang.ascend.language as T

    def build(vreg_type):
        @T.prim_func
        def main(A: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
            with T.Kernel(1):
                work = T.alloc_shared((128,), "float32")
                out = T.alloc_shared((128,), "float32")
                T.copy(A, work)
                with T.SimdVF():
                    T.vmi.alloc_local((2,), vreg_type)
                T.copy(out, C)

        return main

    cases = [
        ("float64x64", T.vmi.vreg(64, "float64"), None),
        ("float32x64", T.vmi.vreg(64, T.tfloat32), "tfloat32"),
    ]
    for expected_dtype, vreg_type, expected_tag in cases:
        func = build(vreg_type)
        assert not _marker_blocks(func.body)
        (vf,) = [node for node in nodes(func.body, ir.RegionStmt) if node.attrs.get("tl.block_name") == "SIMD_VF"]
        (alloc_bind,) = _allocs(vf)
        assert str(alloc_bind.var.dtype) == expected_dtype
        assert str(_alloc_attrs(alloc_bind)[_MARKER]) == _DATA_ARRAY
        if expected_tag is not None:
            (root,) = [node for node in nodes(func.body, ir.RegionStmt) if "tl.dtype_tags" in (node.attrs or {})]
            assert str(root.attrs["tl.dtype_tags"][alloc_bind.var]) == expected_tag


@pytest.mark.parametrize("api", ["alloc_local", "alloc_var"])
@pytest.mark.pto
def test_frontend_vmi_allocations_require_simdvf_scope(api):
    import tilelang.ascend.language as T

    def build():
        @T.prim_func
        def main(A: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
            with T.Kernel(1):
                if api == "alloc_local":
                    T.vmi.alloc_local((1,), T.vmi.vreg(64, "float32"))
                else:
                    T.vmi.alloc_var("float32", size=1)
                T.copy(A, C)

        return main

    with pytest.raises(RuntimeError, match=r"operations require a `T\.SimdVF\(\)` scope"):
        build()


@pytest.mark.pto
def test_frontend_ordinary_alloc_var_keeps_its_unrestricted_scope():
    import tilelang.ascend.language as T

    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            slot = T.alloc_var("int32")
            slot = 1  # noqa: F841 - the assignment itself is the behavior under test.
            T.copy(A, C)

    assert not _marker_blocks(main.body)
    assert not _marked_allocs(main.body)


# ---------------------------------------------------------------------------
# Normalization validates alloc_tensor attrs and normalizes legacy region maps
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_normalize_moves_legacy_region_map_to_alloc_tensor_attrs():
    slot_a = _slot(name="duplicate")
    slot_b = _slot(name="duplicate")
    slot_c = _slot(name="nested_owner")
    slot_d = _slot(name="second")

    nested = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "nested_owner_block", "tl.owner_probe": "owner"}),
        ir.SeqStmt([_alloc(slot_c), ir.TensorStore(slot_c, [0], ir.IntImm("int32", 3))]),
        [],
    )
    vf_one = _vf(
        ir.TensorStore(slot_a, [0], ir.IntImm("int32", 1)),
        alloc_buffers=[slot_a],
    )
    vf_two = _vf(
        ir.SeqStmt(
            [
                ir.TensorStore(slot_b, [0], ir.IntImm("int32", 2)),
                ir.TensorStore(slot_d, [0], ir.IntImm("int32", 4)),
                nested,
            ]
        ),
        alloc_buffers=[slot_b, slot_d],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs(
            {
                "tl.block_name": "tilelang_root",
                _MARKER: {slot_a: _DATA, slot_c: _DATA, slot_d: _DATA},
                "tl.owner_probe": "kept",
            }
        ),
        ir.SeqStmt([vf_one, vf_two]),
        [],
    )
    after = _normalize(root)

    (root_after,) = [b for b in nodes(after, ir.RegionStmt) if b.attrs.get("tl.block_name") == "tilelang_root"]
    assert _MARKER not in root_after.attrs
    assert root_after.attrs["tl.owner_probe"] == "kept"
    assert not _marker_blocks(after)

    by_var = {b.var: b for b in _allocs(after)}
    assert str(_alloc_attrs(by_var[slot_a])[_MARKER]) == _DATA
    assert _MARKER not in _alloc_attrs(by_var[slot_b])
    assert str(_alloc_attrs(by_var[slot_c])[_MARKER]) == _DATA
    assert str(_alloc_attrs(by_var[slot_d])[_MARKER]) == _DATA

    # Repeated normalization is a no-op.
    rebound = _bind_module(after)
    repeated = ascend.NormalizePTOAllocMarkers()(rebound)
    assert repeated["main"].body.same_as(rebound["main"].body)


@pytest.mark.pto
def test_normalize_array_marker_is_idempotent():
    regs = _array()
    vf = _vf(
        ir.TensorStore(regs, [1], ir.TensorLoad(regs, [0])),
        alloc_buffers=[_alloc(regs, annotations={_MARKER: _DATA_ARRAY})],
    )
    mod = _bind_module(vf)
    once = ascend.NormalizePTOAllocMarkers()(mod)
    twice = ascend.NormalizePTOAllocMarkers()(once)
    assert once["main"].body.same_as(mod["main"].body)
    assert once["main"].body.same_as(twice["main"].body)
    (alloc_bind,) = _allocs(once["main"].body)
    assert str(_alloc_attrs(alloc_bind)[_MARKER]) == _DATA_ARRAY


@pytest.mark.pto
def test_normalize_drops_residual_map_entry():
    slot = _slot()
    stale = _slot(name="stale")
    vf = _vf(
        ir.TensorStore(slot, [0], ir.IntImm("int32", 1)),
        alloc_buffers=[slot],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({slot: _DATA, stale: _DATA})}),
        _seq(vf),
        [],
    )
    after = _normalize(root)

    assert not _marker_blocks(after)
    (alloc_bind,) = _marked_allocs(after)
    assert alloc_bind.var.same_as(slot)
    assert str(_alloc_attrs(alloc_bind)[_MARKER]) == _DATA


# ---------------------------------------------------------------------------
# Early and late explicit unroll clone alloc_tensor annotations with the Var
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_unroll_copies_marker_to_each_cloned_vf_allocation():
    out = tirx.Var("out", tirx.TensorType((2,), "int32"))
    slot = _slot()

    def body(i):
        return _vf(
            ir.SeqStmt(
                [
                    ir.TensorStore(slot, [0], i),
                    ir.TensorStore(out, [i], ir.TensorLoad(slot, [0])),
                ]
            ),
            alloc_buffers=[_alloc(slot, annotations={_MARKER: _DATA})],
        )

    after = _unroll(_loop(body))

    vfs = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    assert len(vfs) == 2
    assert not _marker_blocks(after)
    data_vars = []
    out_indices = []
    for vf in vfs:
        (alloc_bind,) = _allocs(vf)
        assert str(_alloc_attrs(alloc_bind)[_MARKER]) == _DATA
        allocation = alloc_bind.var
        assert not allocation.same_as(slot)
        stores, loads = _slot_uses(vf)
        assert len(stores) == 1 and stores[0].dest.same_as(allocation)
        assert len(loads) == 1 and loads[0].source.same_as(allocation)
        (out_store,) = [node for node in nodes(vf, ir.TensorStore) if node.dest.same_as(out)]
        assert isinstance(out_store.value, ir.TensorLoad)
        assert out_store.value.source.same_as(allocation)
        assert int(out_store.value.indices[0]) == 0
        out_indices.append(int(out_store.indices[0]))
        data_vars.append(allocation)
    assert not data_vars[0].same_as(data_vars[1])
    assert sorted(out_indices) == [0, 1]


@pytest.mark.pto
def test_unroll_clones_array_allocation_and_marker():
    out = tirx.Var("out", tirx.TensorType((2,), "float32x64"))
    regs = _array(name="regs")
    twin = _array(name="regs")

    def body(i):
        marked = _vf(
            ir.SeqStmt(
                [
                    ir.TensorStore(regs, [1], ir.TensorLoad(regs, [0])),
                    ir.TensorStore(out, [i], ir.TensorLoad(regs, [1])),
                ]
            ),
            alloc_buffers=[_alloc(regs, annotations={_MARKER: _DATA_ARRAY})],
        )
        unmarked = _vf(
            ir.TensorStore(twin, [0], ir.TensorLoad(twin, [0])),
            alloc_buffers=[twin],
        )
        return ir.SeqStmt([marked, unmarked])

    after = _unroll(_loop(body))

    vfs = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    assert len(vfs) == 4
    marked_vfs = [block for block in vfs if _marked_allocs(block)]
    assert len(marked_vfs) == 2

    data_vars = []
    out_indices = []
    for block in marked_vfs:
        (alloc_bind,) = _allocs(block)
        assert str(_alloc_attrs(alloc_bind)[_MARKER]) == _DATA_ARRAY
        allocation = alloc_bind.var
        stores = [node for node in nodes(block, ir.TensorStore) if str(node.dest.scope()) == "local"]
        loads = [node for node in nodes(block, ir.TensorLoad) if str(node.source.scope()) == "local"]
        assert len(stores) == 1 and stores[0].dest.same_as(allocation)
        assert len(loads) == 2 and all(load.source.same_as(allocation) for load in loads)
        (out_store,) = [node for node in nodes(block, ir.TensorStore) if node.dest.same_as(out)]
        assert isinstance(out_store.value, ir.TensorLoad)
        assert out_store.value.source.same_as(allocation)
        assert int(out_store.value.indices[0]) == 1
        out_indices.append(int(out_store.indices[0]))
        data_vars.append(allocation)
    assert not data_vars[0].same_as(data_vars[1])
    assert sorted(out_indices) == [0, 1]


@pytest.mark.pto
def test_late_unroll_clones_marked_array_allocation_and_marker():
    out = tirx.Var("out", tirx.TensorType((2,), "int32x64", "local"))
    regs = _array(dtype="int32x64")
    i = tirx.Var("i", "int32")
    body = ir.SeqStmt(
        [
            _alloc(regs, annotations={_MARKER: _DATA_ARRAY}),
            ir.TensorStore(regs, [1], ir.TensorLoad(regs, [0])),
            ir.TensorStore(out, [i], ir.TensorLoad(regs, [1])),
        ]
    )
    loop = ir.For(
        i,
        0,
        2,
        1,
        ir.ForKind.UNROLLED,
        body,
        annotations={"tirx.unroll_explicit": True},
    )
    after = tilelang.transform.UnrollLoop()(_module(loop))["main"].body

    statements = _seq_statements(after)
    assert not any(isinstance(stmt, ir.For) for stmt in statements)
    segments = []
    for stmt in statements:
        if (
            isinstance(stmt, ir.Bind)
            and isinstance(stmt.value, ir.Call)
            and isinstance(stmt.value.op, ir.Op)
            and stmt.value.op.same_as(_ALLOC_OP)
        ):
            segments.append((stmt, []))
        else:
            assert segments, "a cloned statement appeared before its allocation"
            segments[-1][1].append(stmt)
    assert len(segments) == 2

    data_vars = []
    out_indices = []
    for allocation, clone_body in segments:
        assert str(_alloc_attrs(allocation)[_MARKER]) == _DATA_ARRAY
        data = allocation.var
        assert not data.same_as(regs)
        stores = [node for stmt in clone_body for node in nodes(stmt, ir.TensorStore)]
        loads = [node for stmt in clone_body for node in nodes(stmt, ir.TensorLoad)]
        assert len([node for node in stores if node.dest.same_as(data)]) == 1
        assert len(loads) == 2 and all(node.source.same_as(data) for node in loads)
        (out_store,) = [node for node in stores if node.dest.same_as(out)]
        assert isinstance(out_store.value, ir.TensorLoad)
        assert out_store.value.source.same_as(data)
        assert int(out_store.value.indices[0]) == 1
        out_indices.append(int(out_store.indices[0]))
        data_vars.append(data)
    assert not data_vars[0].same_as(data_vars[1])
    assert sorted(out_indices) == [0, 1]


# ---------------------------------------------------------------------------
# Ownership and validation checks
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_normalize_rejects_allocation_outside_simd_vf():
    slot = _slot()
    outside = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "plain"}),
        ir.SeqStmt([_alloc(slot, annotations={_MARKER: _DATA}), ir.TensorStore(slot, [0], ir.IntImm("int32", 3))]),
        [],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root"}),
        ir.SeqStmt([outside, _vf(ir.Evaluate(0))]),
        [],
    )
    with pytest.raises(RuntimeError, match="SIMD_VF"):
        _normalize(root)


@pytest.mark.pto
def test_normalize_accepts_vf_owner_without_scope_statement():
    slot = _slot()
    owner = _vf(
        ir.TensorStore(slot, [0], ir.IntImm("int32", 3)),
        alloc_buffers=[_alloc(slot, annotations={_MARKER: _DATA})],
        scoped=False,
    )
    after = _normalize(owner)
    (alloc_bind,) = _marked_allocs(after)
    assert alloc_bind.var.same_as(slot)
    assert str(_alloc_attrs(alloc_bind)[_MARKER]) == _DATA


@pytest.mark.parametrize("block_name", ["", "nested"], ids=["unnamed", "named"])
@pytest.mark.pto
def test_lower_opaque_preserves_alloc_tensor_marker(block_name):
    regs = _array(shape=(2, 3))
    slot = _slot()
    plain = _array(name="plain", shape=(2, 3))
    body = ir.SeqStmt(
        [
            _alloc(regs, annotations={_MARKER: _DATA_ARRAY}),
            _alloc(slot, annotations={_MARKER: _DATA}),
            _alloc(plain),
            ir.TensorStore(regs, [1, 2], ir.TensorLoad(regs, [1, 2])),
            ir.TensorStore(plain, [0, 0], ir.TensorLoad(plain, [0, 0])),
            ir.TensorStore(slot, [0], ir.IntImm("int32", 3)),
        ]
    )
    attrs = {"tl.block_name": block_name} if block_name else {}
    owner = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(attrs),
        body,
        [],
    )
    after = _lower(_vf(owner))

    allocations = {node.var.name: node for node in _allocs(after)}
    assert str(_alloc_attrs(allocations["regs"])[_MARKER]) == _DATA_ARRAY
    assert str(_alloc_attrs(allocations["slot"])[_MARKER]) == _DATA
    assert _MARKER not in _alloc_attrs(allocations["plain"])
    assert not _marker_blocks(after)


@pytest.mark.parametrize("dtype,tag", [("float64x64", None), ("float32x64", "tfloat32")])
@pytest.mark.pto
def test_lower_opaque_accepts_wide_and_tfloat_array_markers(dtype, tag):
    regs = _array(dtype=dtype)
    attrs = {"tl.dtype_tags": {regs: tag}} if tag is not None else {}
    owner = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(attrs),
        ir.SeqStmt([_alloc(regs, annotations={_MARKER: _DATA_ARRAY}), ir.TensorStore(regs, [1], ir.TensorLoad(regs, [0]))]),
        [],
    )
    after = _lower(_vf(owner))
    (allocation,) = _allocs(after)
    assert str(_alloc_attrs(allocation)[_MARKER]) == _DATA_ARRAY
    assert str(allocation.var.dtype) == dtype


@pytest.mark.parametrize(
    "make_marker,message",
    [
        (lambda slot: {_MARKER: _DATA}, "to be a map"),
        (
            lambda slot: {_MARKER: {"not_a_var": _DATA}},
            "map keys must be allocation Vars",
        ),
        (lambda slot: {_MARKER: {slot: 7}}, "map values must be strings"),
    ],
    ids=["not-a-map", "non-var-key", "non-string-value"],
)
@pytest.mark.pto
def test_normalize_rejects_malformed_annotation_container(make_marker, message):
    slot = _slot()
    block = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs(make_marker(slot)),
        ir.SeqStmt([_alloc(slot), ir.Evaluate(0)]),
        [],
    )
    with pytest.raises(RuntimeError, match=message):
        _normalize(_vf(block))


@pytest.mark.pto
def test_normalize_rejects_invalid_allocation_markers():
    def normalized(buffer, kind):
        return _normalize(_vf(ir.Evaluate(0), alloc_buffers=[_alloc(buffer, annotations={_MARKER: kind})]))

    regs = _array()
    with pytest.raises(RuntimeError, match="supports only"):
        normalized(regs, "mask_array")
    with pytest.raises(RuntimeError, match="may only mark a local.var allocation"):
        normalized(regs, _DATA)
    with pytest.raises(RuntimeError, match="may only mark a local allocation"):
        normalized(_slot(), _DATA_ARRAY)
    with pytest.raises(RuntimeError, match="numeric non-bool element type"):
        normalized(_array(name="bool_regs", dtype="boolx64"), _DATA_ARRAY)
    with pytest.raises(RuntimeError, match="multi-lane vector element dtype"):
        normalized(tirx.Var("lane1", tirx.TensorType((2,), "float32", "local")), _DATA_ARRAY)
    with pytest.raises(RuntimeError, match="positive compile-time integer"):
        normalized(_array(name="dynamic", shape=(tirx.Var("n", "int32"),)), _DATA_ARRAY)
    with pytest.raises(RuntimeError, match="positive compile-time integer"):
        normalized(_array(name="empty", shape=(0,)), _DATA_ARRAY)


@pytest.mark.pto
def test_marker_representations_reject_conflicting_kinds():
    slot = _slot()
    vf = _vf(
        ir.TensorStore(slot, [0], ir.IntImm("int32", 1)),
        alloc_buffers=[_alloc(slot, annotations={_MARKER: _DATA})],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({slot: _DATA_ARRAY})}),
        _seq(vf),
        [],
    )
    with pytest.raises(RuntimeError, match="conflicting"):
        _normalize(root)


@pytest.mark.parametrize("target", [None, Target("cuda")], ids=["no-target", "non-pto"])
@pytest.mark.pto
def test_marker_passes_are_no_ops_without_a_pto_target(target):
    slot = _slot()
    # Intentionally outside SIMD_VF; non-PTO targets must skip the pass cleanly.
    body = ir.SeqStmt([_alloc(slot, annotations={_MARKER: _DATA})])
    mod = _bind_module(body, target)
    normalized = ascend.NormalizePTOAllocMarkers()(mod)
    assert normalized["main"].body.same_as(mod["main"].body)


@pytest.mark.pto
def test_flatten_preserves_array_marker_and_index():
    regs = _array(shape=(2, 3))
    body = ir.TensorStore(regs, [1, 2], ir.TensorLoad(regs, [0, 0]))
    lowered = _lower(_vf(body, alloc_buffers=[_alloc(regs, annotations={_MARKER: _DATA_ARRAY})]))
    (allocation,) = _allocs(lowered)
    assert str(_alloc_attrs(allocation)[_MARKER]) == _DATA_ARRAY

    mod = tvm_tirx.IRModule({"main": tirx.Function([], _seq(lowered))})
    flat = tilelang.transform.FlattenBuffer()(mod)["main"].body

    (flat_allocation,) = _allocs(flat)
    assert flat_allocation.var.name == regs.name
    assert tuple(int(dim) for dim in flat_allocation.var.shape) == (6,)
    assert str(flat_allocation.var.dtype) == "float32x64"
    assert str(_alloc_attrs(flat_allocation)[_MARKER]) == _DATA_ARRAY

    (store,) = nodes(flat, ir.TensorStore)
    assert int(store.indices[0]) == 5, "one register index per array element"
    (load,) = nodes(flat, ir.TensorLoad)
    assert int(load.indices[0]) == 0
