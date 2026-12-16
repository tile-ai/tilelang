"""Allocation markers for explicit VMI data slots.

The frontend records ``tl.vmi.alloc_kind = {slot: "data"}`` on the
enclosing ``tl.kernel_root`` block.  ``NormalizePTOAllocMarkers`` converts those
entries into scoped ``tl.code_block`` carriers in the ``SeqStmt`` that owns the
``tirx.alloc_tensor`` binding, and early explicit unroll remaps each carrier's
``TensorVar`` with the clone.  ``LowerOpaqueBlock`` preserves the carriers and
the ``TensorVar``, then ``ImportPTOAllocMarkers`` moves the kind onto the final
``tirx.alloc_tensor`` call attributes consumed by code generation.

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


def _marker(entries):
    return {_MARKER: dict(entries)}


def _carrier(data, kind=_DATA, body=None):
    return ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [data],
        [],
        ir.DictAttrs({_MARKER: kind}),
        _seq(body or ir.Evaluate(0)),
        [],
    )


def _scope_attr(body):
    return ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [ir.StringImm("simdvf")],
        [],
        ir.DictAttrs({"tl.simdvf_scope": ir.IntImm("int32", 1)}),
        _seq(body),
        [],
    )


def _is_carrier(node):
    return (
        isinstance(node, ir.RegionStmt)
        and node.op.name == "tl.code_block"
        and _MARKER in node.attrs
        and isinstance(node.attrs[_MARKER], (str, ir.StringImm))
    )


def _marker_blocks(ir_node):
    return [block for block in nodes(ir_node, ir.RegionStmt) if _MARKER in block.attrs and not _is_carrier(block)]


def _mapping(block):
    return block.attrs[_MARKER]


def _carriers(ir_node):
    return [node for node in nodes(ir_node, ir.RegionStmt) if _is_carrier(node)]


def _scope(ir_node):
    scopes = [node for node in nodes(ir_node, ir.RegionStmt) if node.op.name == "tl.code_block" and "tl.simdvf_scope" in node.attrs]
    assert len(scopes) == 1, scopes
    return scopes[0]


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
    # Marker-carrying functions bind the PTO target and turn block maps into
    # tl.code_block carriers before the early unroll clones them.
    mod = _normalize_module(body)
    return ascend.UnrollLoopSkipVF()(mod)["main"].body


def _lower_module(body):
    return tilelang.transform.LowerOpaqueBlock()(_normalize_module(body))


def _lower(body):
    return _lower_module(body)["main"].body


def _imported(body, target=_PTO_TARGET):
    # BindTarget -> Normalize -> LowerOpaqueBlock -> Import.
    mod = _lower_module(body)
    if target is not None:
        mod = tirx.transform.BindTarget(target)(mod)
    return ascend.ImportPTOAllocMarkers()(mod)["main"].body


def _import_raw(body, target=_PTO_TARGET):
    mod = _bind_module(body, target)
    return ascend.ImportPTOAllocMarkers()(mod)["main"].body


def _loop(body_fn, *, extent=2, kind=ir.ForKind.UNROLLED, explicit=True):
    var = tirx.Var("i", "int32")
    annotations = {} if explicit is None else {"tirx.unroll_explicit": explicit}
    return ir.For(var, 0, extent, 1, kind, _seq(body_fn(var)), annotations=annotations)


def _vf(body, alloc_buffers=(), *, scoped=True):
    stmts = [_alloc(b) for b in alloc_buffers]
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


def _direct_allocs(block):
    stmts = list(block.body.seq)
    if block.attrs.get("tl.block_name") == "SIMD_VF":
        for stmt in list(stmts):
            if isinstance(stmt, ir.RegionStmt) and "tl.simdvf_scope" in stmt.attrs:
                stmts.extend(stmt.body.seq)
    return [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.Bind)
        and isinstance(stmt.value, ir.Call)
        and isinstance(stmt.value.op, ir.Op)
        and stmt.value.op.same_as(_ALLOC_OP)
    ]


def _owner_of(ir_node, data):
    for block in nodes(ir_node, ir.RegionStmt):
        if _is_carrier(block) or "tl.simdvf_scope" in block.attrs:
            continue
        if any(alloc.var.same_as(data) for alloc in _direct_allocs(block)):
            return block
    raise AssertionError(f"no block owns the TensorVar {data}")


def _assert_carrier_inside_scope(block, data, kind):
    scope = _scope(block)
    carriers = [node for node in nodes(scope.body, ir.RegionStmt) if _is_carrier(node) and node.args[0].same_as(data)]
    assert len(carriers) == 1, carriers
    (carrier,) = carriers
    assert str(carrier.attrs[_MARKER]) == kind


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

    blocks = _marker_blocks(main.body)
    assert len(blocks) == 1, "all frontend slots merge into one block map"
    mapping = _mapping(blocks[0])
    assert len(mapping) == 2
    assert all(str(value) == _DATA for value in mapping.values())

    (vf,) = [block for block in nodes(main.body, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    vf_allocs = [b.var for b in _allocs(vf)]
    assert len(vf_allocs) == 2
    keys = list(mapping.keys())
    for key in keys:
        assert any(key.same_as(tv) for tv in vf_allocs)
    assert not keys[0].same_as(keys[1])


@pytest.mark.pto
def test_frontend_registers_array_and_slot_kind_per_allocation():
    # A VMI data array and a pure SIMD register array can have identical
    # shape, dtype, and scope.  Only the VMI allocation is marked, and its
    # kind distinguishes it from a lane-1 slot.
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

    blocks = _marker_blocks(vmi_mix.body)
    assert len(blocks) == 1, "the VMI block map is recorded once"
    mapping = _mapping(blocks[0])
    (vf,) = [block for block in nodes(vmi_mix.body, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    allocations = [b.var for b in _allocs(vf)]
    assert len(allocations) == 3
    assert len(mapping) == len(allocations), "one entry per marked VMI allocation"

    def kind_for(data):
        matches = [str(value) for key, value in mapping.items() if key.same_as(data)]
        assert len(matches) == 1, matches
        return matches[0]

    for allocation in allocations:
        assert any(key.same_as(allocation) for key in mapping)
        expected = "data" if str(allocation.scope()) == "local.var" else "data_array"
        assert kind_for(allocation) == expected

    keys = list(mapping.keys())
    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            assert not left.same_as(right)

    # The pure SIMD allocation has the same shape/dtype/scope as the VMI data
    # array but never receives a marker.
    assert not _marker_blocks(simd_array.body)
    (simd_vf,) = [block for block in nodes(simd_array.body, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    (simd_regs,) = [b.var for b in _allocs(simd_vf)]
    (vmi_regs,) = [tv for tv in allocations if tv.name == "regs_a"]
    assert tuple(int(dim) for dim in simd_regs.shape) == tuple(int(dim) for dim in vmi_regs.shape)
    assert str(simd_regs.dtype) == str(vmi_regs.dtype)
    assert str(simd_regs.scope()) == str(vmi_regs.scope()) == "local"


@pytest.mark.pto
def test_frontend_rejects_mask_and_handle_register_arrays():
    # Only numeric data arrays are supported.  A mask element type would be
    # reclassified as VMI data on read, and a handle is not register data.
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
    # The element contract is numeric, not a width whitelist: float64 and the
    # canonical tfloat32 vector descriptor are both valid register array
    # elements.  Under Scheme A, tfloat32 lowers to float32x64 storage plus a
    # tl.dtype_tags entry on tl.kernel_root.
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
        (block,) = _marker_blocks(func.body)
        (vf,) = [node for node in nodes(func.body, ir.RegionStmt) if node.attrs.get("tl.block_name") == "SIMD_VF"]
        (allocation,) = [b.var for b in _allocs(vf)]
        assert str(allocation.dtype) == expected_dtype
        if expected_tag is not None:
            assert str(block.attrs["tl.dtype_tags"][allocation]) == expected_tag
        mapping = _mapping(block)
        assert len(mapping) == 1
        (key,) = mapping.keys()
        assert key.same_as(allocation)
        assert str(mapping[key]) == _DATA_ARRAY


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
    # The VMI APIs are SIMD_VF-only; the ordinary allocation API is not.
    import tilelang.ascend.language as T

    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            slot = T.alloc_var("int32")
            slot = 1  # noqa: F841 - the assignment itself is the behavior under test.
            T.copy(A, C)

    assert not _marker_blocks(main.body)


# ---------------------------------------------------------------------------
# Ownership normalization emits scoped tl.code_block carriers
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_normalize_moves_marker_to_allocation_owner():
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

    # The outer map is consumed; unrelated annotations survive on the block.
    (root_after,) = [b for b in nodes(after, ir.RegionStmt) if b.attrs.get("tl.block_name") == "tilelang_root"]
    assert _MARKER not in root_after.attrs
    assert root_after.attrs["tl.owner_probe"] == "kept"
    assert not _marker_blocks(after)

    # Each owner carries only its own marked allocation, with the original
    # TensorVar and the allocation still in place.  The marker sits inside the
    # existing outermost SIMD_VF scope statement.
    owner_a = _owner_of(after, slot_a)
    assert owner_a.attrs.get("tl.block_name") == "SIMD_VF"
    (allocation_a,) = _direct_allocs(owner_a)
    assert allocation_a.var.same_as(slot_a)
    _assert_carrier_inside_scope(owner_a, slot_a, _DATA)

    # The unmarked same-name twin in the other VF gains no carrier by name;
    # the multi-slot owner emits only its own marked slot.
    owner_b = _owner_of(after, slot_b)
    owner_d = _owner_of(after, slot_d)
    assert owner_b.same_as(owner_d)
    assert not any(carrier.args[0].same_as(slot_b) for carrier in _carriers(owner_b))
    _assert_carrier_inside_scope(owner_b, slot_d, _DATA)
    (allocation_b,) = [b for b in _direct_allocs(owner_b) if b.var.same_as(slot_b)]
    assert allocation_b.var.same_as(slot_b)

    # A plain non-VF block nested inside the VF may own an allocation; its
    # carrier is emitted in that block's body and its annotations survive.
    owner_c = _owner_of(after, slot_c)
    assert owner_c.attrs.get("tl.block_name") == "nested_owner_block"
    (allocation_c,) = _direct_allocs(owner_c)
    assert allocation_c.var.same_as(slot_c)
    assert owner_c.attrs["tl.owner_probe"] == "owner"
    (carrier_c,) = [carrier for carrier in _carriers(owner_c) if carrier.args[0].same_as(slot_c)]
    assert str(carrier_c.attrs[_MARKER]) == _DATA

    # Ownership metadata only: no allocation carries the imported attribute yet,
    # and every slot use still refers to an original TensorVar.
    assert all(_MARKER not in _alloc_attrs(b) for b in _allocs(after))
    stores, _ = _slot_uses(after)
    assert len(stores) == 4
    originals = [slot_a, slot_b, slot_c, slot_d]
    for store in stores:
        assert any(store.dest.same_as(data) for data in originals)

    # The carriers are now in the regions normalization emits them into, so a
    # repeated pass must accept them unchanged, including the nested owner.
    rebound = _bind_module(after)
    repeated = ascend.NormalizePTOAllocMarkers()(rebound)
    assert repeated["main"].body.same_as(rebound["main"].body)


@pytest.mark.pto
def test_normalize_emits_carriers_in_allocation_order():
    first = _slot(name="first")
    second = _slot(name="second")
    vf = _vf(
        ir.SeqStmt(
            [
                ir.TensorStore(first, [0], ir.IntImm("int32", 1)),
                ir.TensorStore(second, [0], ir.IntImm("int32", 2)),
            ]
        ),
        alloc_buffers=[first, second],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({first: _DATA, second: _DATA})}),
        _seq(vf),
        [],
    )
    after = _normalize(root)

    (owner,) = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    scope = _scope(owner)
    assert isinstance(scope.body, ir.SeqStmt)
    alloc_first, alloc_second, outer_carrier = scope.body.seq
    assert isinstance(alloc_first, ir.Bind) and alloc_first.var.same_as(first)
    assert isinstance(alloc_second, ir.Bind) and alloc_second.var.same_as(second)
    assert _is_carrier(outer_carrier)
    assert outer_carrier.args[0].same_as(first)
    assert len(outer_carrier.body.seq) == 1
    inner_carrier = outer_carrier.body.seq[0]
    assert _is_carrier(inner_carrier)
    assert inner_carrier.args[0].same_as(second)


@pytest.mark.pto
def test_normalize_array_marker_is_idempotent():
    regs = _array()
    vf = _vf(
        ir.TensorStore(regs, [1], ir.TensorLoad(regs, [0])),
        alloc_buffers=[regs],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({regs: _DATA_ARRAY})}),
        _seq(vf),
        [],
    )
    once = _normalize_module(root)
    twice = ascend.NormalizePTOAllocMarkers()(once)

    # The carrier is already on the owner, so a second run leaves the function
    # untouched instead of adding another marker authority.
    assert once["main"].body.same_as(twice["main"].body)

    (owner,) = [block for block in nodes(once["main"].body, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    assert not _marker_blocks(once["main"].body)
    _assert_carrier_inside_scope(owner, regs, _DATA_ARRAY)
    assert len(_carriers(once["main"].body)) == 1


@pytest.mark.pto
def test_normalize_keeps_existing_allocation_annotation_without_carrier():
    slot = _slot()
    vf = _vf(
        ir.SeqStmt(
            [
                _alloc(slot, annotations={_MARKER: _DATA}),
                ir.TensorStore(slot, [0], ir.IntImm("int32", 1)),
            ]
        )
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({slot: _DATA})}),
        _seq(vf),
        [],
    )
    after = _normalize(root)

    assert not _marker_blocks(after)
    assert not _carriers(after)
    (allocation,) = _allocs(after)
    assert str(_alloc_attrs(allocation)[_MARKER]) == _DATA
    assert allocation.var.same_as(slot)


# Note: the legacy statement-allocation vs block-allocation test was removed
# because `tvm-tirx` unifies all tensor allocations into `Bind(tirx.alloc_tensor)`,
# and `NormalizePTOAllocMarkers` always emits a `tl.code_block` carrier unless
# `Bind(tirx.alloc_tensor)` already carries the attribute (only
# `ImportPTOAllocMarkers` attaches it to `Bind`).


@pytest.mark.pto
def test_normalize_drops_residual_map_entry_but_emits_the_real_carrier():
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

    # A map entry without an allocation is stale metadata: it is dropped with
    # the consumed block map and never matched to the allocation by position or
    # name.  The real entry still produces exactly one carrier.
    assert not _marker_blocks(after)
    assert len(_carriers(after)) == 1
    (carrier,) = _carriers(after)
    assert carrier.args[0].same_as(slot)
    assert not any(c.args[0].same_as(stale) for c in _carriers(after))
    _assert_carrier_inside_scope(_owner_of(after, slot), slot, _DATA)


# ---------------------------------------------------------------------------
# Early explicit unroll clones the carrier with the allocation Var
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
            alloc_buffers=[slot],
        )

    root = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(_marker({slot: _DATA})),
        _seq(_loop(body)),
        [],
    )
    after = _unroll(root)

    vfs = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    assert len(vfs) == 2
    assert not _marker_blocks(after)
    data_vars = []
    out_indices = []
    for vf in vfs:
        (allocation,) = [b.var for b in _allocs(vf)]
        _assert_carrier_inside_scope(vf, allocation, _DATA)
        assert len(_carriers(vf)) == 1
        # Each clone reads and writes its own slot only: one store of the
        # induction value and one load feeding the distinct output store.
        stores, loads = _slot_uses(vf)
        assert len(stores) == 1
        assert stores[0].dest.same_as(allocation)
        assert len(loads) == 1
        assert loads[0].source.same_as(allocation)
        (out_store,) = [node for node in nodes(vf, ir.TensorStore) if node.dest.same_as(out)]
        assert isinstance(out_store.value, ir.TensorLoad)
        assert out_store.value.source.same_as(allocation)
        assert int(out_store.value.indices[0]) == 0
        out_indices.append(int(out_store.indices[0]))
        data_vars.append(allocation)
    assert not data_vars[0].same_as(data_vars[1])
    assert sorted(out_indices) == [0, 1]

    # No surviving carrier names the original TensorVar: each clone references
    # only its own fresh allocation.
    carrier_nodes = [carrier.args[0] for carrier in _carriers(after)]
    assert len(carrier_nodes) == len(vfs)
    for carrier_data in carrier_nodes:
        assert not carrier_data.same_as(slot)
    assert all(any(carrier_data.same_as(data) for data in data_vars) for carrier_data in carrier_nodes)


@pytest.mark.pto
def test_unroll_clones_array_allocation_and_marker():
    out = tirx.Var("out", tirx.TensorType((2,), "float32x64"))
    regs = _array(name="regs")
    # Same name, different TensorVar, and deliberately unmarked: the clone must
    # follow identities, never names or allocation order.
    twin = _array(name="regs")

    def body(i):
        marked = _vf(
            ir.SeqStmt(
                [
                    ir.TensorStore(regs, [1], ir.TensorLoad(regs, [0])),
                    ir.TensorStore(out, [i], ir.TensorLoad(regs, [1])),
                ]
            ),
            alloc_buffers=[regs],
        )
        unmarked = _vf(
            ir.TensorStore(twin, [0], ir.TensorLoad(twin, [0])),
            alloc_buffers=[twin],
        )
        return ir.SeqStmt([marked, unmarked])

    root = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(_marker({regs: _DATA_ARRAY})),
        _seq(_loop(body)),
        [],
    )
    after = _unroll(root)

    vfs = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    assert len(vfs) == 4, "both the marked array and its unmarked twin are cloned"
    marked_vfs = [block for block in vfs if _carriers(block)]
    assert len(marked_vfs) == 2

    data_vars = []
    out_indices = []
    for block in marked_vfs:
        (allocation,) = [b.var for b in _allocs(block)]
        _assert_carrier_inside_scope(block, allocation, _DATA_ARRAY)
        # Count the register accesses inside this clone block only: a single
        # store into the clone array plus the two loads that feed that store
        # and the output.  Selecting by TensorVar over the whole module would
        # accept cross-clone uses.
        stores = [node for node in nodes(block, ir.TensorStore) if str(node.dest.scope()) == "local"]
        loads = [node for node in nodes(block, ir.TensorLoad) if str(node.source.scope()) == "local"]
        assert len(stores) == 1
        assert stores[0].dest.same_as(allocation)
        assert len(loads) == 2
        assert all(load.source.same_as(allocation) for load in loads)
        (out_store,) = [node for node in nodes(block, ir.TensorStore) if node.dest.same_as(out)]
        assert isinstance(out_store.value, ir.TensorLoad)
        assert out_store.value.source.same_as(allocation)
        assert int(out_store.value.indices[0]) == 1
        out_indices.append(int(out_store.indices[0]))
        data_vars.append(allocation)
    assert not data_vars[0].same_as(data_vars[1])
    assert sorted(out_indices) == [0, 1]

    # The unmarked twin allocations never receive a carrier, and no surviving
    # carrier names either original TensorVar.
    twin_vars = []
    for block in vfs:
        if _carriers(block):
            continue
        (twin_var,) = [b.var for b in _allocs(block)]
        twin_vars.append(twin_var)
        assert all(node.dest.same_as(twin_var) for node in nodes(block, ir.TensorStore) if str(node.dest.scope()) == "local")
        assert all(node.source.same_as(twin_var) for node in nodes(block, ir.TensorLoad) if str(node.source.scope()) == "local")
    assert len(twin_vars) == 2
    for carrier in _carriers(after):
        assert not carrier.args[0].same_as(regs)
        assert not any(carrier.args[0].same_as(data) for data in twin_vars)


@pytest.mark.pto
def test_unroll_keeps_original_data_var_when_no_clone_rebuilds_the_allocation():
    # The carrier is inside the cloned loop, but its allocation lives on the
    # enclosing block, so the freshener has no replacement Var for it.  The
    # carrier must then keep the original identity rather than become dangling.
    outer = _slot(name="outer")
    loop = _loop(lambda i: _carrier(outer))
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root"}),
        ir.SeqStmt([_alloc(outer), loop]),
        [],
    )
    after = ascend.UnrollLoopSkipVF()(_module(root))["main"].body

    carriers = _carriers(after)
    assert len(carriers) == 2
    assert all(carrier.args[0].same_as(outer) for carrier in carriers)
    assert not nodes(after, ir.For)


@pytest.mark.pto
def test_late_unroll_clones_marked_array_allocation_and_marker():
    # LowerOpaqueBlock hands allocations to code generation as Bind(alloc_tensor)
    # statements.  If one is still inside an explicitly unrolled body at the
    # late UnrollLoop pass, that pass clones the allocation.  Every clone must
    # own a fresh TensorVar, keep the data_array string marker, and read/write
    # only its own registers.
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
        assert len(loads) == 2
        assert all(node.source.same_as(data) for node in loads)
        (out_store,) = [node for node in stores if node.dest.same_as(out)]
        assert isinstance(out_store.value, ir.TensorLoad)
        assert out_store.value.source.same_as(data)
        assert int(out_store.value.indices[0]) == 1
        out_indices.append(int(out_store.indices[0]))
        data_vars.append(data)
    assert not data_vars[0].same_as(data_vars[1])
    assert sorted(out_indices) == [0, 1]


@pytest.mark.pto
def test_normalize_rejects_allocation_outside_simd_vf():
    slot = _slot()
    outside = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "plain"}),
        ir.SeqStmt([_alloc(slot), ir.TensorStore(slot, [0], ir.IntImm("int32", 3))]),
        [],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({slot: _DATA})}),
        ir.SeqStmt([outside, _vf(ir.Evaluate(0))]),
        [],
    )
    with pytest.raises(RuntimeError, match="SIMD_VF"):
        _normalize(root)


@pytest.mark.pto
def test_normalize_accepts_vf_owner_without_scope_statement():
    # In tvm-tirx, Bind(alloc_tensor) stays in scope inside SeqStmt without
    # requiring tl.simdvf_scope as an outermost guard, so NormalizePTOAllocMarkers
    # accepts a SIMD_VF without tl.simdvf_scope and places the carrier inside it.
    slot = _slot()
    owner = _vf(
        ir.TensorStore(slot, [0], ir.IntImm("int32", 3)),
        alloc_buffers=[slot],
        scoped=False,
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({slot: _DATA})}),
        _seq(owner),
        [],
    )
    after = _normalize(root)
    (vf_after,) = [b for b in nodes(after, ir.RegionStmt) if b.attrs.get("tl.block_name") == "SIMD_VF"]
    (carrier,) = [c for c in _carriers(vf_after) if c.args[0].same_as(slot)]
    assert str(carrier.attrs[_MARKER]) == _DATA


@pytest.mark.parametrize("placement", ["outside-vf", "other-vf"])
@pytest.mark.pto
def test_normalize_rejects_existing_carrier_outside_owning_vf(placement):
    # A carrier for a marked allocation is only an existing marker when it is
    # in the region normalization would emit it into.  A carrier at the root,
    # or in a different SIMD_VF, must not suppress emission for the real owner.
    slot = _slot()
    owner = _vf(
        ir.TensorStore(slot, [0], ir.IntImm("int32", 1)),
        alloc_buffers=[slot],
    )
    if placement == "outside-vf":
        body = ir.SeqStmt([_carrier(slot), owner])
    else:
        body = ir.SeqStmt([owner, _vf(_carrier(slot))])
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root"}),
        body,
        [],
    )

    with pytest.raises(RuntimeError, match="owning marker region"):
        _normalize(root)


# ---------------------------------------------------------------------------
# LowerOpaqueBlock preserves carriers; Import attaches final annotations
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("block_name", ["", "nested"], ids=["unnamed", "named"])
@pytest.mark.pto
def test_lower_opaque_preserves_carrier_and_import_transfers(block_name):
    slot = _slot()
    body = ir.TensorStore(slot, [0], ir.IntImm("int32", 3))
    attrs = _marker({slot: _DATA})
    if block_name:
        attrs["tl.block_name"] = block_name
    owner = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(attrs),
        ir.SeqStmt([_alloc(slot), body]),
        [],
    )
    root = _vf(owner)

    lowered = _lower(root)
    (allocation,) = _allocs(lowered)
    assert allocation.var.same_as(slot)
    assert _MARKER not in _alloc_attrs(allocation)
    assert not _marker_blocks(lowered)
    (carrier,) = [node for node in _carriers(lowered) if node.args[0].same_as(slot)]
    assert str(carrier.attrs[_MARKER]) == _DATA

    imported = _imported(root)
    (allocation,) = _allocs(imported)
    assert allocation.var.same_as(slot)
    assert str(_alloc_attrs(allocation)[_MARKER]) == _DATA
    assert not _carriers(imported)
    assert not _marker_blocks(imported)
    stores, _ = _slot_uses(imported)
    assert len(stores) == 1


@pytest.mark.pto
def test_lower_opaque_materializes_allocation_before_scope_marker():
    # The final allocation may be materialized lexically before the
    # tl.simdvf_scope region.  Import must match it by TensorVar identity, not
    # by lexical containment inside the scope.
    slot = _slot()
    vf = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "SIMD_VF"}),
        ir.SeqStmt([_alloc(slot), _scope_attr(ir.TensorStore(slot, [0], ir.IntImm("int32", 3)))]),
        [],
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", **_marker({slot: _DATA})}),
        _seq(vf),
        [],
    )

    lowered = _lower(root)
    (vf_lowered,) = [block for block in nodes(lowered, ir.RegionStmt) if block.attrs.get("tl.block_name") == "SIMD_VF"]
    statements = _seq_statements(vf_lowered.body)
    allocation_index = next(
        index
        for index, stmt in enumerate(statements)
        if isinstance(stmt, ir.Bind)
        and isinstance(stmt.value, ir.Call)
        and isinstance(stmt.value.op, ir.Op)
        and stmt.value.op.same_as(_ALLOC_OP)
    )
    scope_index = next(
        index for index, stmt in enumerate(statements) if any("tl.simdvf_scope" in node.attrs for node in nodes(stmt, ir.RegionStmt))
    )
    assert allocation_index < scope_index

    imported = _imported(root)
    (allocation,) = _allocs(imported)
    assert str(_alloc_attrs(allocation)[_MARKER]) == _DATA
    assert not _carriers(imported)


@pytest.mark.parametrize("block_name", ["", "nested"], ids=["unnamed", "named"])
@pytest.mark.pto
def test_lower_opaque_transfers_array_kind_and_leaves_unmarked_alloc(block_name):
    regs = _array(shape=(2, 3))
    slot = _slot()
    plain = _array(name="plain", shape=(2, 3))
    body = ir.SeqStmt(
        [
            _alloc(regs),
            _alloc(slot),
            _alloc(plain),
            ir.TensorStore(regs, [1, 2], ir.TensorLoad(regs, [1, 2])),
            ir.TensorStore(plain, [0, 0], ir.TensorLoad(plain, [0, 0])),
            ir.TensorStore(slot, [0], ir.IntImm("int32", 3)),
        ]
    )
    attrs = _marker({regs: _DATA_ARRAY, slot: _DATA})
    if block_name:
        attrs["tl.block_name"] = block_name
    owner = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(attrs),
        body,
        [],
    )
    after = _imported(_vf(owner))

    allocations = {node.var.name: node for node in _allocs(after)}
    assert str(_alloc_attrs(allocations["regs"])[_MARKER]) == _DATA_ARRAY
    assert str(_alloc_attrs(allocations["slot"])[_MARKER]) == _DATA
    assert _MARKER not in _alloc_attrs(allocations["plain"])
    # The carrier is consumed, not duplicated next to the allocations.
    assert not _carriers(after)
    assert not _marker_blocks(after)


@pytest.mark.parametrize("dtype,tag", [("float64x64", None), ("float32x64", "tfloat32")])
@pytest.mark.pto
def test_lower_opaque_accepts_wide_and_tfloat_array_markers(dtype, tag):
    # The allocation validator accepts every numeric width, including float64
    # and tfloat32 (represented as float32x64 + tl.dtype_tags under Scheme A),
    # and excludes only bool/handle.
    regs = _array(dtype=dtype)
    attrs = _marker({regs: _DATA_ARRAY})
    if tag is not None:
        attrs["tl.dtype_tags"] = {regs: tag}
    owner = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(attrs),
        ir.SeqStmt([_alloc(regs), ir.TensorStore(regs, [1], ir.TensorLoad(regs, [0]))]),
        [],
    )
    after = _imported(_vf(owner))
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
        block = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({_MARKER: {buffer: kind}}),
            ir.SeqStmt([_alloc(buffer), ir.Evaluate(0)]),
            [],
        )
        return _normalize(_vf(block))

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


@pytest.mark.parametrize(
    ("make_statement", "message"),
    [
        (lambda slot: _carrier(slot), "without an active allocation"),
        (
            lambda slot: ir.SeqStmt(
                [
                    _alloc(slot),
                    ir.RegionStmt(
                        ir.Op.get("tl.code_block"),
                        [ir.IntImm("int32", 0)],
                        [],
                        ir.DictAttrs({_MARKER: _DATA}),
                        _seq(ir.Evaluate(0)),
                        [],
                    ),
                ]
            ),
            "carrier arg must be a Var/TensorVar",
        ),
        (
            lambda slot: ir.SeqStmt(
                [
                    _alloc(slot),
                    ir.RegionStmt(
                        ir.Op.get("tl.code_block"),
                        [slot],
                        [],
                        ir.DictAttrs({_MARKER: ir.IntImm("int32", 1)}),
                        _seq(ir.Evaluate(0)),
                        [],
                    ),
                ]
            ),
            "to be a map",
        ),
    ],
    ids=["orphan", "non-var-node", "non-string-value"],
)
@pytest.mark.pto
def test_import_rejects_malformed_carrier(make_statement, message):
    slot = _slot()
    with pytest.raises(RuntimeError, match=message):
        _import_raw(make_statement(slot))


@pytest.mark.pto
def test_marker_representations_reject_conflicting_kinds():
    slot = _slot()

    # Carrier vs carrier.
    carrier_pair = ir.SeqStmt(
        [
            _alloc(slot),
            _carrier(slot, _DATA, _carrier(slot, _DATA_ARRAY)),
        ]
    )
    with pytest.raises(RuntimeError, match="conflicting"):
        _import_raw(carrier_pair)

    # Final allocation annotation vs carrier.
    annotated = ir.SeqStmt(
        [
            _alloc(slot, annotations={_MARKER: _DATA_ARRAY}),
            _carrier(slot, _DATA),
        ]
    )
    with pytest.raises(RuntimeError, match="conflicting"):
        _import_raw(annotated)

    # Frontend block map vs carrier.
    vf = _vf(
        ir.SeqStmt(
            [
                _carrier(slot, _DATA),
                ir.TensorStore(slot, [0], ir.IntImm("int32", 1)),
            ]
        ),
        alloc_buffers=[slot],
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


@pytest.mark.pto
def test_import_rejects_invalid_carrier_kind_and_allocation_contract():
    slot = _slot()
    invalid_kind = ir.SeqStmt([_alloc(slot), _carrier(slot, "mask_array")])
    with pytest.raises(RuntimeError, match="supports only"):
        _import_raw(invalid_kind)

    shared = tirx.Var("shared_slot", tirx.TensorType((1,), "int32", "shared"))
    invalid_scope = ir.SeqStmt([_alloc(shared), _carrier(shared)])
    with pytest.raises(RuntimeError, match="may only mark a local.var allocation"):
        _import_raw(invalid_scope)


@pytest.mark.parametrize("target", [None, Target("cuda")], ids=["no-target", "non-pto"])
@pytest.mark.pto
def test_marker_passes_are_no_ops_without_a_pto_target(target):
    slot = _slot()
    body = ir.SeqStmt([_alloc(slot), _carrier(slot)])
    mod = _bind_module(body, target)

    normalized = ascend.NormalizePTOAllocMarkers()(mod)
    assert normalized["main"].body.same_as(mod["main"].body)
    imported = ascend.ImportPTOAllocMarkers()(mod)
    assert imported["main"].body.same_as(mod["main"].body)
    assert _carriers(imported)


# ---------------------------------------------------------------------------
# Array markers survive flattening and keep one register index per element
# ---------------------------------------------------------------------------
@pytest.mark.pto
def test_flatten_preserves_array_marker_and_index():
    regs = _array(shape=(2, 3))
    body = ir.TensorStore(regs, [1, 2], ir.TensorLoad(regs, [0, 0]))
    owner = ir.RegionStmt(
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs(_marker({regs: _DATA_ARRAY})),
        ir.SeqStmt([_alloc(regs), body]),
        [],
    )
    lowered = _imported(_vf(owner))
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
