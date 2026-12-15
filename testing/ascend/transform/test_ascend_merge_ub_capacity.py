"""On-chip capacity check in MergeUBAllocations.

The pass must reject a plan whose footprint exceeds the capacity of the targeted
scope, with a short message naming the scope and the required bytes, and must
stay silent when no capacity is known (no target, or a non-Ascend target).
UB uses the dav-3510 default 248 KiB budget, plus reserves released by
``tl.device_compile_flags``, and minus 32 KiB when the kernel contains SIMT_VF.
"""

import pytest
import tvm_tirx as tvm
from tvm_tirx import ir, tirx

from tilelang.ascend import transform

UB_CAPACITY = 248 * 1024
SIMT_VF_UB_CAPACITY = UB_CAPACITY - 32 * 1024

# (scope, display name, per-buffer elements, capacity); every entry overflows.
OVERFLOW_SCOPES = [
    ("shared.dyn", "UB", 32768, UB_CAPACITY),  # 2 x 128 KB
    ("shared.l1", "L1", 76800, 512 * 1024),  # 2 x 300 KB
    ("shared.l0c", "L0C", 51200, 256 * 1024),  # 2 x 200 KB
    ("shared.l0a", "L0A", 12288, 64 * 1024),  # 2 x 48 KB
    ("shared.l0b", "L0B", 12288, 64 * 1024),  # 2 x 48 KB
]


def module(buffers, body=None, contract=None, target="ascend", wrap=None, aiv=None):
    """Module whose buffers are allocated at the top level.

    ``buffers`` is a list of ``(name, shape, dtype, scope)``. Pass ``target=None``
    for a target-less module, ``contract`` to attach ``tl.buffer_alias_map``, and
    ``aiv`` to attach ``tl.aiv_storage_map``.
    """
    decls = [tirx.Var(name, tirx.TensorType(shape, dtype, scope)) for name, shape, dtype, scope in buffers]
    allocs = [ir.Bind(buf, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[buf.ty], ty=buf.ty)) for buf in decls]
    body = (
        body
        if body is not None
        else ir.SeqStmt([*allocs, *[ir.TensorStore(buf, [0], ir.const(0, buf.dtype)) for buf in decls]])
    )
    if wrap is not None:
        body = wrap(body)
    by_name = {buf.name: buf for buf in decls}
    attrs = {"global_symbol": "main"}
    if contract is not None:
        attrs["tl.buffer_alias_map"] = {by_name[src]: [by_name[dst] for dst in dsts] for src, dsts in contract.items()}
    if aiv is not None:
        attrs["tl.aiv_storage_map"] = {by_name[name]: sid for name, sid in aiv.items()}
    if target is not None:
        attrs["target"] = tvm.target.Target(target)
    func = tirx.Function([], body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body]), None, ir.DictAttrs(attrs))
    return tvm.IRModule({"main": func})


def run(mod, **kwargs):
    return transform.MergeUBAllocations(**kwargs)(mod)


def assert_overflow(mod, name, required, capacity, **kwargs):
    with pytest.raises(RuntimeError) as error:
        run(mod, **kwargs)
    message = str(error.value)
    assert f"{name} memory overflow" in message
    assert f"{required} bytes required" in message
    assert f"capacity {capacity} bytes" in message


@pytest.mark.parametrize("scope,name,elements,capacity", OVERFLOW_SCOPES)
def test_every_scope_is_checked(scope, name, elements, capacity):
    buffers = [("x", (elements,), "int32", scope), ("y", (elements,), "int32", scope)]
    assert_overflow(module(buffers), name, 2 * elements * 4, capacity)


def test_no_target_and_non_ascend_skip_the_check():
    buffers = [("x", (32768,), "int32", "shared.dyn"), ("y", (32768,), "int32", "shared.dyn")]
    run(module(buffers, target=None))
    run(module(buffers, target="llvm"))


def test_reuse_decides_the_verdict():
    """The check reads the plan, not the sum: reuse makes the same shapes fit."""
    buffers = [("a", (32768,), "int32", "shared.dyn"), ("b", (32768,), "int32", "shared.dyn")]
    shared = module(buffers, contract={"a": ["b"], "b": ["a"]})
    run(shared)  # one 128 KB slot: fits
    assert_overflow(shared, "UB", 2 * 128 * 1024, UB_CAPACITY, disable_reuse=True)


def test_simt_vf_reserves_ub():
    """SIMT_VF parks its 32 KB thread context in the UB, lowering the limit."""
    buffers = [("ub0", (61440,), "int32", "shared.dyn")]  # 240 KB
    wrap_simt = lambda body: ir.RegionStmt(  # noqa: E731
        ir.Op.get("tl.code_block"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "SIMT_VF"}),
        body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body]),
        [],
    )
    assert_overflow(module(buffers, wrap=wrap_simt), "UB", 240 * 1024, SIMT_VF_UB_CAPACITY)


def test_constant_floor_of_a_mixed_scope_is_fatal():
    """A symbolic allocation must not hide constants that alone exceed capacity."""
    n = tirx.Var("n", "int32")
    buffers = [("ub0", (32768,), "int32", "shared.dyn"), ("ub1", (32768,), "int32", "shared.dyn"), ("dyn", (n,), "int32", "shared.dyn")]
    assert_overflow(module(buffers), "UB", 2 * 128 * 1024, UB_CAPACITY)


def test_symbolic_floor_counts_a_reused_slot_once():
    """Aliased constant buffers share one arena slot beneath a dynamic allocation."""
    n = tirx.Var("n", "int32")
    buffers = [("ub0", (32768,), "int32", "shared.dyn"), ("ub1", (32768,), "int32", "shared.dyn"), ("dyn", (n,), "int32", "shared.dyn")]
    shared = module(buffers, contract={"ub0": ["ub1"], "ub1": ["ub0"]})
    run(shared)  # one 128 KB slot: the dynamic tail does not revive the sum
    assert_overflow(shared, "UB", 2 * 128 * 1024, UB_CAPACITY, disable_reuse=True)


def test_symbolic_floor_is_common_plus_the_larger_aiv():
    """Private AIV arenas overlap; the constant floor keeps the larger one."""
    n = tirx.Var("n", "int32")
    aiv = {"v0": 0, "v1": 1}
    buffers = [("v0", (51200,), "int32", "shared.dyn"), ("v1", (51200,), "int32", "shared.dyn"), ("dyn", (n,), "int32", "shared.dyn")]
    run(module(buffers, contract={"v0": [], "v1": [], "dyn": []}, aiv=aiv))  # max(200 KB, 200 KB) fits

    # 80 KB on both AIVs, 200 KB on AIV0, 40 KB on AIV1.
    buffers = [("common", (20480,), "int32", "shared.dyn"), ("v0", (51200,), "int32", "shared.dyn")]
    buffers += [("v1", (10240,), "int32", "shared.dyn"), ("dyn", (n,), "int32", "shared.dyn")]
    contract = {"common": [], "v0": [], "v1": [], "dyn": []}
    assert_overflow(module(buffers, contract=contract, aiv=aiv), "UB", (80 + 200) * 1024, UB_CAPACITY)


# --- end to end through the pipeline (source only, no NPU required) ---------


def _two_ub_copy_kernel(tile_elements, unlimit):
    import tilelang
    import tilelang.ascend.language as T

    @T.prim_func
    def kernel(a: T.Tensor((tile_elements,), "float32"), c: T.Tensor((tile_elements,), "float32")):
        with T.Kernel(1):
            if unlimit:
                T.annotate_unlimit_memory("shared")
            ub0 = T.alloc_shared((tile_elements,), "float32")
            ub1 = T.alloc_shared((tile_elements,), "float32")
            T.copy(a, ub0)
            T.copy(ub0, c)
            T.copy(a, ub1)
            T.copy(ub1, c)

    return tilelang.lower(kernel, target="ascend")


def test_lowering_rejects_ub_overflow():
    """2 x 128 KB of UB: rejected by the planner instead of silently overflowing."""
    with pytest.raises(RuntimeError, match="UB memory overflow"):
        _two_ub_copy_kernel(32768, unlimit=False)


def test_lowering_fits_when_ub_is_small_enough():
    assert _two_ub_copy_kernel(16384, unlimit=False).kernel_source


def test_unlimit_does_not_waive_the_physical_capacity():
    """unlimit only lifts the scheduling budget; the physical check still applies."""
    with pytest.raises(RuntimeError, match="UB memory overflow"):
        _two_ub_copy_kernel(32768, unlimit=True)


def _gm_ub_gm_copy(compile_flags=None):
    """One float32[64000] UB buffer: 250 KiB, with the scheduler budget removed."""
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.transform import PassConfigKey

    @T.prim_func
    def kernel(a: T.Tensor((64000,), "float32"), c: T.Tensor((64000,), "float32")):
        with T.Kernel(1):
            T.annotate_unlimit_memory("shared")
            ub = T.alloc_shared((64000,), "float32")
            T.copy(a, ub)
            T.copy(ub, c)

    if compile_flags is None:
        return tilelang.lower(kernel, target="ascend")
    with tilelang.transform.PassContext(config={PassConfigKey.TL_DEVICE_COMPILE_FLAGS: compile_flags}):
        return tilelang.lower(kernel, target="ascend")


def test_vf_stack_reservation_changes_the_lowering_budget():
    """250 KiB exceeds 248 KiB and fits once the 6 KiB VF-stack reserve is released."""
    with pytest.raises(RuntimeError) as error:
        _gm_ub_gm_copy()
    message = str(error.value)
    assert "UB memory overflow" in message
    assert "256000 bytes required" in message
    assert "capacity 253952 bytes" in message
    assert _gm_ub_gm_copy(["--cce-disable-vf-stack-reserved-ubuf"]).kernel_source


def test_asc_reserved_ub_flag_releases_two_kib():
    """249 KiB exceeds 248 KiB and fits the 250 KiB budget from the API reserve."""
    from tilelang.transform import PassConfigKey

    buffers = [("ub0", (63744,), "int32", "shared.dyn")]  # 249 KiB
    mod = module(buffers)
    assert_overflow(mod, "UB", 249 * 1024, UB_CAPACITY)
    with tvm.transform.PassContext(config={PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--cce-disable-asc-reserved-ubuf"]}):
        run(mod)


def test_sequential_floor_includes_alignment_padding():
    """Aligned static prefix catches L0A overflow even when a dynamic buffer sorts first."""
    n = tirx.Var("n", "int32")
    buffers = [("a_dyn", (n,), "int32", "shared.l0a"), ("b0", (1,), "int32", "shared.l0a"), ("b1", (16383,), "int32", "shared.l0a")]
    # b0 occupies [0, 4), b1 aligns to 512 and ends at 66044 -> 66048 > 65536.
    assert_overflow(module(buffers), "L0A", 66048, 64 * 1024, align_bytes=32, disable_reuse=True)


def test_large_static_allocation_does_not_wrap_int32():
    """A 2 GiB static shape must not wrap int32 byte arithmetic below capacity."""
    buffers = [("huge", (536870912,), "int32", "shared.dyn")]
    assert_overflow(module(buffers), "UB", 2147483648, UB_CAPACITY)


def test_pto_target_ignores_bisheng_ub_reserve_flags():
    """PTO does not forward tl.device_compile_flags, so Bisheng flags cannot widen UB."""
    from tilelang.transform import PassConfigKey

    buffers = [("ub0", (64000,), "int32", "shared.dyn")]  # 250 KiB
    pto_mod = module(buffers, target={"kind": "ascend", "keys": ["pto", "ascend"]})
    with tvm.transform.PassContext(config={PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--cce-disable-vf-stack-reserved-ubuf"]}):
        assert_overflow(pto_mod, "UB", 250 * 1024, UB_CAPACITY)


def test_no_contract_respects_aiv_private_ub():
    """Private AIV0/AIV1 UBs remain independent even without a buffer-alias contract."""
    buffers = [("v0", (51200,), "int32", "shared.dyn"), ("v1", (51200,), "int32", "shared.dyn")]
    run(module(buffers, aiv={"v0": 0, "v1": 1}))


def test_autoschedule_handles_missing_and_non_ascend_targets():
    """Target-less AutoSchedule keeps Ascend pool limits; non-Ascend targets fail cleanly."""
    from testing.ascend._ir import copy, seq
    from testing.ascend.auto_schedule._scheduled_ir import unit

    a = tirx.Var("A", tirx.TensorType((4, 64), "float32", scope="global"))
    c = tirx.Var("C", tirx.TensorType((4, 64), "float32", scope="global"))
    ub = tirx.Var("ub", tirx.TensorType((64,), "float32", scope="shared.dyn"))
    i = tirx.Var("i", "int32")
    loop = ir.For(
        i,
        0,
        4,
        1,
        ir.ForKind.DEFAULT,
        seq(
            unit(copy(a, ub, src_indices=[i, 0], src_shape=[1, 64]), core=0, cost=(1, 1)),
            unit(copy(ub, c, dst_indices=[i, 0], dst_shape=[1, 64]), core=0, cost=(1, 1)),
        ),
        annotations={"num_stages": 2, "multi_buffer_eligible": [ub]},
    )
    alloc_ub = ir.Bind(ub, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[ub.ty], ty=ub.ty))
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root"}),
        ir.SeqStmt([alloc_ub, unit(loop, core=None)]),
        [],
    )
    func = tirx.Function([a, c], ir.SeqStmt([root]), None, ir.DictAttrs({"global_symbol": "main"}))
    transform.AutoSchedule()(tvm.IRModule({"main": func}))
    with pytest.raises(RuntimeError, match="requires an Ascend target"):
        transform.AutoSchedule()(tvm.IRModule({"main": func.with_attr("target", tvm.target.Target("llvm"))}))
