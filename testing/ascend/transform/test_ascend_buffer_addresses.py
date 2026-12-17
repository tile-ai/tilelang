"""Exact placement of physical on-chip allocations after version/layout lowering."""

import pytest

import tilelang.ascend.language as T
import tvm_tirx
from tvm_tirx import ir, tirx
from tilelang.ascend import transform
from testing.ascend._ir import nodes, seq


SCOPES = [
    pytest.param("shared.dyn", 32, 248 * 1024, id="ub"),
    pytest.param("shared.l1", 512, 512 * 1024, id="l1"),
    pytest.param("shared.l0a", 512, 64 * 1024, id="l0a"),
    pytest.param("shared.l0b", 512, 64 * 1024, id="l0b"),
    pytest.param("shared.l0c", 1024, 256 * 1024, id="l0c"),
    pytest.param("shared.ss", 32, 3 * 1024, id="ss"),
]


def _allocs(ir_node):
    return [
        b
        for b in nodes(ir_node, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor"
    ]


def _allocation_program(buffers, addresses=None, *, aliases=True, aiv_storages=None, simt=False, params=()):
    # Input to the allocator already has physical versions and flattened sizes.
    # Frontend version-count validation belongs to AutoSchedule.
    stores = seq(*[ir.TensorStore(buffer, [0], ir.const(index, buffer.dtype)) for index, buffer in enumerate(buffers)])
    if simt:
        stores = ir.RegionStmt(
            ir.Op.get("tl.code_block"),
            [],
            [],
            ir.DictAttrs({"tl.block_name": "SIMT_VF"}),
            stores if isinstance(stores, ir.SeqStmt) else ir.SeqStmt([stores]),
            [],
        )
    allocs = [ir.Bind(buffer, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[buffer.ty], ty=buffer.ty)) for buffer in buffers]
    body = ir.SeqStmt([*allocs, stores])
    attrs = {"tl.block_name": "tilelang_root"}
    if aliases:
        # Even an explicit positive alias permission cannot authorize overlap.
        attrs["tl.buffer_alias_map"] = {buffer: [other for other in buffers if not other.same_as(buffer)] for buffer in buffers}
    if addresses is not None:
        attrs["tl.ascend_buffer_addresses"] = addresses
    if aiv_storages is not None:
        attrs["tl.aiv_storage_map"] = aiv_storages
    root = ir.RegionStmt(ir.Op.get("tl.kernel_root"), [], [], ir.DictAttrs(attrs), body, [])
    launch = ir.RegionStmt(
        ir.Op.get("tirx.launch_thread"),
        [ir.StringImm("blockIdx.x"), 1],
        [tirx.Var("bx", "int32")],
        ir.DictAttrs({}),
        ir.SeqStmt([root]),
        [],
    )
    return tvm_tirx.IRModule({"main": tirx.Function(list(params), ir.SeqStmt([launch]), None, ir.DictAttrs({"global_symbol": "main"}))})


def _buffer(name, size=512, scope="shared.l1"):
    return tirx.Var(name, tirx.TensorType((size // 4,), "uint32", scope))


def _decl_byte_offsets(after):
    analyzer = tvm_tirx.sym.Analyzer()
    offsets = {}
    for b in nodes(after, ir.Bind):
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.decl_tensor":
            ptr = b.value.args[0]
            total = 0
            while isinstance(ptr, ir.Call) and isinstance(ptr.op, ir.Op):
                if ptr.op.name == "tirx.ptr_byte_offset":
                    total += int(analyzer.simplify(ptr.args[1]))
                    ptr = ptr.args[0]
                elif ptr.op.name == "tirx.tensor_data_ptr":
                    ptr = ptr.args[0]
                    break
                else:
                    break
            if isinstance(ptr, ir.Var) and ptr in offsets:
                total += offsets[ptr]
            offsets[b.var] = total
    return offsets


def _store_offsets(after):
    decl_offsets = _decl_byte_offsets(after)
    return [
        decl_offsets.get(store.dest, 0) + int(tvm_tirx.sym.Analyzer().simplify(store.indices[0])) * 4
        for store in nodes(after, ir.TensorStore)
    ]


@pytest.mark.parametrize("scope,alignment,capacity", SCOPES)
@pytest.mark.parametrize("disable_reuse", [False, True])
def test_exact_plan_keeps_holes_and_physical_addresses(scope, alignment, capacity, disable_reuse):
    a, b = _buffer("a", alignment, scope), _buffer("b", 2 * alignment, scope)
    before = _allocation_program([a, b], {a: 4 * alignment, b: 0})
    after = transform.MergeUBAllocations(disable_reuse=disable_reuse)(before)
    assert _store_offsets(after) == [4 * alignment, 0]
    (allocation,) = _allocs(after)
    assert allocation.var.dtype == "uint8"
    assert int(allocation.var.shape[0]) == 5 * alignment
    assert "tl.ascend_buffer_addresses" not in after["main"].attrs
    assert not any("tl.ascend_buffer_addresses" in r.attrs for r in nodes(after, ir.RegionStmt) if r.attrs is not None)


@pytest.mark.parametrize("scope,alignment,capacity", SCOPES)
def test_single_allocation_can_end_at_capacity(scope, alignment, capacity):
    a = _buffer("a", alignment, scope)
    after = transform.MergeUBAllocations()(_allocation_program([a], {a: capacity - alignment}))
    (allocation,) = _allocs(after)
    assert int(allocation.var.shape[0]) == capacity
    assert _store_offsets(after) == [capacity - alignment]


@pytest.mark.parametrize("scope,alignment,capacity", SCOPES)
def test_partial_plan_first_fits_unplaced_buffers_without_reuse(scope, alignment, capacity):
    large, fixed, small = [_buffer(name, size * alignment, scope) for name, size in [("large", 2), ("fixed", 1), ("small", 1)]]
    after = transform.MergeUBAllocations()(_allocation_program([large, fixed, small], {fixed: alignment}))
    assert _store_offsets(after) == [2 * alignment, alignment, 0]
    (allocation,) = _allocs(after)
    assert int(allocation.var.shape[0]) == 4 * alignment


@pytest.mark.parametrize("scope,alignment,capacity", SCOPES)
@pytest.mark.parametrize("case", ["overlap", "capacity", "unaligned"])
def test_scope_specific_physical_constraints(scope, alignment, capacity, case):
    a, b = _buffer("a", 2 * alignment, scope), _buffer("b", alignment, scope)
    addresses = {a: 0, b: alignment}
    message = "overlap"
    if case == "capacity":
        addresses = {a: capacity - alignment}
        message = "capacity"
    elif case == "unaligned":
        addresses = {a: alignment // 2}
        message = "aligned integer addresses"
    with pytest.raises(RuntimeError, match=message):
        transform.MergeUBAllocations()(_allocation_program([a, b], addresses))


@pytest.mark.parametrize(
    "case,message",
    [
        ("unknown", "unknown allocation"),
        ("scope", "does not support storage scope"),
        ("negative", "aligned integer addresses"),
        ("boolean", "integer addresses"),
        ("overflow", "capacity"),
        ("dynamic", "positive constant"),
        ("empty", "must not be empty"),
        ("duplicate", "one allocation per storage"),
        ("no-contract", "scheduled allocation"),
    ],
)
def test_invalid_physical_plans_fail(case, message):
    a, b = _buffer("a"), _buffer("b")
    params = ()
    if case == "dynamic":
        n = tirx.Var("n", "int32")
        a = tirx.Var("a", tirx.TensorType((n,), "uint32", "shared.l1"))
        params = (n,)
    elif case == "overflow":
        a = _buffer("a", 2**62)
    elif case == "scope":
        a = _buffer("a", scope="local")
    addresses = {a: 0, b: 1024}
    if case == "unknown":
        addresses[_buffer("unknown")] = 2048
    elif case == "negative":
        addresses[a] = -512
    elif case == "boolean":
        addresses[a] = ir.const(True, "bool")
    elif case == "empty":
        addresses = {}
    buffers = [a, b, a] if case == "duplicate" else [a, b]
    with pytest.raises(RuntimeError, match=message):
        transform.MergeUBAllocations()(_allocation_program(buffers, addresses, aliases=case != "no-contract", params=params))


def test_dead_allocation_cleanup_preserves_invalid_unknown_placement():
    a, unknown = _buffer("a"), _buffer("unknown")
    before = _allocation_program([a], {unknown: 512})
    after = transform.AscendRemoveNoOp()(before)
    with pytest.raises(RuntimeError, match="unknown allocation"):
        transform.MergeUBAllocations()(after)


def test_existing_dynamic_arena_is_rejected():
    a = _buffer("a")
    arena = _buffer("arena", scope="shared.l1.dyn")
    with pytest.raises(RuntimeError, match="existing shared.l1.dyn arena"):
        transform.MergeUBAllocations()(_allocation_program([a, arena], {a: 0}))


@pytest.mark.parametrize("simt", [False, True])
def test_ub_placement_accounts_for_simt_context(simt):
    a = _buffer("a", 64, "shared.dyn")
    before = _allocation_program([a], {a: 216 * 1024 - 32}, simt=simt)
    if simt:
        with pytest.raises(RuntimeError, match="capacity of 221184 bytes"):
            transform.MergeUBAllocations()(before)
    else:
        assert _store_offsets(transform.MergeUBAllocations()(before)) == [216 * 1024 - 32]


@pytest.mark.parametrize("conflict", [None, "same-aiv", "common"])
def test_ub_overlap_uses_physical_aiv_address_spaces(conflict):
    common, v0, v1 = [_buffer(name, 32, "shared.dyn") for name in ("common", "v0", "v1")]
    addresses = {v0: 0, v1: 0}
    if conflict == "common":
        addresses[common] = 0
    before = _allocation_program([common, v0, v1], addresses, aiv_storages={v0: 0, v1: 0 if conflict == "same-aiv" else 1})
    if conflict:
        with pytest.raises(RuntimeError, match="overlap"):
            transform.MergeUBAllocations()(before)
    else:
        assert _store_offsets(transform.MergeUBAllocations()(before)) == [32, 0, 0]


def test_different_pools_use_independent_addresses():
    buffers = [_buffer(str(i), alignment, scope) for i, (scope, alignment, _) in enumerate(item.values for item in SCOPES)]
    before = _allocation_program(buffers, {buffer: 1024 for buffer in buffers})
    after = transform.MergeUBAllocations()(before)
    assert _store_offsets(after) == [1024] * len(buffers)
    assert len(_allocs(after)) == len(buffers)


@pytest.mark.parametrize("address", [True, -512, 1, 1.5, 524288, 2**64])
def test_frontend_rejects_invalid_addresses(address):
    with pytest.raises(ValueError, match="byte address"):
        T.annotate_buffer_addresses({_buffer("a"): address})


@pytest.mark.parametrize("scope", ["shared", "global", "local.fragment", "shared.l0a.sf"])
def test_frontend_rejects_scopes_without_independent_placement(scope):
    with pytest.raises(ValueError, match="does not support storage scope"):
        T.annotate_buffer_addresses({_buffer("a", scope=scope): 0})


def test_frontend_aliases_share_one_storage_address():
    with pytest.raises(ValueError, match="same byte address"):

        @T.prim_func
        def main():
            with T.Kernel(1):
                a = T.alloc_l1((128,), "uint32")
                view = T.view(a, (512,), dtype="uint8")
                T.annotate_buffer_addresses({a: 0, view: 512})


def test_absent_placement_preserves_existing_no_contract_behavior():
    before = _allocation_program([_buffer("a")], aliases=False)
    ir.assert_structural_equal(before, transform.MergeUBAllocations()(before))


def test_ub_placement_honors_released_ub_reserves():
    """Placed UB allocations honor Bisheng reserve-release flags on plain AscendC only."""
    from tilelang.transform import PassConfigKey

    flag_cfg = {PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--cce-disable-vf-stack-reserved-ubuf"]}
    full = _buffer("full", 250 * 1024, "shared.dyn")
    tail = _buffer("tail", 4 * 1024, "shared.dyn")

    @T.prim_func
    def _placed_at_248k():
        with T.Kernel(1):
            ub = T.alloc_shared((1024,), "uint32")
            T.annotate_buffer_addresses({ub: 248 * 1024})

    assert _placed_at_248k is not None
    with pytest.raises(ValueError, match="262144-byte capacity"):
        T.annotate_buffer_addresses({tail: 256 * 1024})
    for buf, addr in ((full, 0), (tail, 248 * 1024)):
        before = _allocation_program([buf], {buf: addr})
        with pytest.raises(RuntimeError, match="capacity of 253952 bytes"):
            transform.MergeUBAllocations()(before)
        with tvm_tirx.transform.PassContext(config=flag_cfg):
            assert _store_offsets(transform.MergeUBAllocations()(before)) == [addr]
            pto_before = tvm_tirx.IRModule(
                {"main": before["main"].with_attr("target", tvm_tirx.target.Target({"kind": "ascend", "keys": ["pto", "ascend"]}))}
            )
            with pytest.raises(RuntimeError, match="capacity of 253952 bytes"):
                transform.MergeUBAllocations()(pto_before)


def test_pto_codegen_preserves_nonzero_merged_l1_l0_ub_addresses():
    """PTO codegen preserves non-zero offset-bound decl_tensor bases across L1, L0, and UB."""
    import tilelang

    @T.prim_func
    def main(
        A: T.Tensor((16, 16), "bfloat16"),
        B: T.Tensor((16, 16), "bfloat16"),
        C: T.Tensor((16, 16), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((16, 16), "bfloat16")
            b_l1 = T.alloc_l1((16, 16), "bfloat16")
            a_l0 = T.alloc_l0a((16, 16), "bfloat16")
            b_l0 = T.alloc_l0b((16, 16), "bfloat16")
            c_l0 = T.alloc_l0c((16, 16), "float32")
            ub0 = T.alloc_shared((16, 16), "float32")
            ub1 = T.alloc_shared((16, 16), "float32")
            T.annotate_buffer_versions(
                {
                    a_l1: 1,
                    b_l1: 1,
                    a_l0: 1,
                    b_l0: 1,
                    c_l0: 1,
                    ub0: 1,
                    ub1: 1,
                }
            )
            T.annotate_buffer_addresses(
                {
                    a_l1: 1024,
                    b_l1: 4096,
                    a_l0: 512,
                    b_l0: 1024,
                    c_l0: 2048,
                    ub0: 256,
                    ub1: 2048,
                }
            )
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, c_l0, transpose_B=True, clear_accum=True)
            T.copy(c_l0, ub0)
            T.copy(ub0, C)
            T.copy(C, ub1)
            T.copy(ub1, C)

    source = tilelang.lower(main, target="pto").kernel_source
    assert "pto.const(1024, dtype=pto.int64)" in source, source
    assert "pto.const(4096, dtype=pto.int64)" in source, source
    assert "pto.const(512, dtype=pto.int64)" in source, source
    assert "pto.const(2048, dtype=pto.int64)" in source, source
    assert "pto.const(256, dtype=pto.int64)" in source, source
