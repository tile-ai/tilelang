"""Host-only tests for physical version alignment of manually reshaped UB rings."""

import pytest
import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import nodes, calls, kernel, copy
from testing.ascend.auto_schedule._scheduled_ir import unit


def _layout_snapshots(main):
    snapshots = []

    @tvm.instrument.pass_instrument
    class Capture:
        def run_before_pass(self, mod, info):
            if info.name == "tl.RewriteAscendBufferVersionLayout":
                snapshots.append(mod)

        def run_after_pass(self, mod, info):
            if info.name == "tl.RewriteAscendBufferVersionLayout":
                snapshots.append(mod)

    with tvm.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(main, target="ascend", enable_device_compile=False)

    return snapshots


@pytest.mark.parametrize(
    "dtype,slot_extent,count_only,partial_first",
    [("float16", 10, False, False), ("uint8", 20, False, False), ("float16", 10, True, False), ("float16", 10, False, True)],
)
def test_declared_version_carrier(dtype, slot_extent, count_only, partial_first):
    raw = tirx.decl_buffer((20,), "float16", name="raw", scope="shared.dyn")
    ring = tirx.decl_buffer((2, slot_extent), dtype, name="ring", data=raw.data)
    partial = tirx.decl_buffer((2, 1), dtype, name="partial", data=raw.data)
    body = tirx.AttrStmt(
        {raw.data: 2},
        "tl.buffer_version",
        1,
        tirx.SeqStmt(
            [
                tirx.AllocBuffer(raw),
                *([tirx.DeclBuffer(partial)] if partial_first else []),
                tirx.DeclBuffer(ring),
                tirx.BufferStore(ring, tirx.const(1, dtype), [1, 0]),
                tirx.Evaluate(ring.access_ptr("r", offset=slot_extent, extent=slot_extent)),
            ]
        ),
    )
    if count_only:
        body = tirx.AttrStmt({raw.data: tirx.const(0, "int32")}, "tl.manual_multi_buffer_slot_bits", 1, body)
    mod = tvm.IRModule({"main": tirx.PrimFunc([], body)})
    after = transform.RewriteAscendBufferVersionLayout()(mod)
    (allocation,) = nodes(after, tirx.AllocBuffer)
    (declaration,) = [node for node in nodes(after, tirx.DeclBuffer) if node.buffer.name == "ring"]
    (store,) = nodes(after, tirx.BufferStore)
    (pointer,) = calls(after, "tirx.tvm_access_ptr")
    aligned_extent = 32 if dtype == "uint8" else 16
    if count_only:
        assert tuple(map(int, allocation.buffer.shape)) == (20,)
        assert tuple(map(int, declaration.buffer.shape)) == (2, slot_extent)
        assert tuple(map(int, store.indices)) == (1, 0)
        assert int(pointer.args[2]) == slot_extent
    else:
        assert tuple(map(int, allocation.buffer.shape)) == (32,)
        assert tuple(map(int, declaration.buffer.shape)) == (2 * aligned_extent,)
        assert tuple(map(int, store.indices)) == (aligned_extent,)
        assert int(pointer.args[2]) == aligned_extent
    assert int(pointer.args[3]) == slot_extent


def _rewrite_uint32_storage(slot_bytes, access):
    raw = tirx.decl_buffer((2 * slot_bytes // 4,), "uint32", name="raw", scope="shared.dyn")
    ring = tirx.decl_buffer((2, slot_bytes), "uint8", name="ring", data=raw.data)
    body = tirx.SeqStmt([tirx.AllocBuffer(raw), tirx.DeclBuffer(ring), access(raw, ring)])
    body = tirx.AttrStmt({raw.data: 2}, "tl.buffer_version", 1, body)
    return transform.RewriteAscendBufferVersionLayout()(tvm.IRModule({"main": tirx.PrimFunc([], body)}))


@pytest.mark.parametrize(
    "access",
    [
        lambda raw, ring: tirx.Evaluate(raw[3]),  # Byte 12 would move to byte 34.
        lambda raw, ring: tirx.BufferStore(raw, tirx.const(1, "uint32"), [2]),  # Bytes [8, 12) straddle the padding.
        lambda raw, ring: tirx.Evaluate(raw.access_ptr("r", offset=3, extent=1)),
    ],
    ids=["misaligned-load", "split-store", "misaligned-pointer"],
)
def test_incompatible_version_access(access):
    with pytest.raises(ValueError, match="cannot represent.*32-bit"):
        _rewrite_uint32_storage(10, access)


def test_version_pointer_spans_padding():
    # The start is representable, but the second uint32 belongs to the next slot.
    with pytest.raises(ValueError, match="crosses a 32-byte-aligned version slot"):
        _rewrite_uint32_storage(20, lambda raw, ring: tirx.Evaluate(raw.access_ptr("r", offset=4, extent=2)))


def test_compatible_version_access():
    # A 32-bit element can still fit entirely before the first padding gap.
    after = _rewrite_uint32_storage(10, lambda raw, ring: tirx.Evaluate(raw[1]))
    (load,) = nodes(after, tirx.BufferLoad)
    assert int(load.indices[0]) == 1

    # The allocation dtype alone does not imply a uint32 access.
    after = _rewrite_uint32_storage(10, lambda raw, ring: tirx.Evaluate(ring[1, 2]))
    (load,) = nodes(after, tirx.BufferLoad)
    assert int(load.indices[0]) == 34

    after = _rewrite_uint32_storage(20, lambda raw, ring: tirx.Evaluate(raw[5]))
    (load,) = nodes(after, tirx.BufferLoad)
    assert int(load.indices[0]) == 8


@pytest.mark.parametrize(
    "dtype,slot_extent,versions,count_only,expected_pitch,shaped_owner",
    [
        ("float16", 10, 2, False, 16, False),
        ("uint8", 20, 2, False, 32, False),
        ("float16", 16, 2, False, 16, False),
        ("float16", 10, 2, True, 10, False),
        ("float16", 10, 2, True, 10, True),
        ("float16", 10, 2, False, 16, True),
        ("float16", 10, 1, False, 10, False),
    ],
)
def test_manual_version_view_survives_lowering(dtype, slot_extent, versions, count_only, expected_pitch, shaped_owner):
    elements = slot_extent * tvm.DataType(dtype).bits // 16
    raw_shape = (versions, elements) if shaped_owner else (versions * elements,)
    row_extent = 32 if dtype == "uint8" else 16

    @T.prim_func
    def main(A: T.Tensor((4, row_extent), dtype), B: T.Tensor((4, row_extent), dtype)):
        with T.Kernel(1):
            raw = T.alloc_shared(raw_shape, "float16")
            if shaped_owner:
                ring = raw
            elif dtype == "float16":
                ring = T.reshape(raw, (versions, slot_extent))
            else:
                ring = T.view(raw, (versions, slot_extent), dtype=dtype)
            if count_only:
                T.annotate_manual_multi_buffer({raw: versions})
            else:
                T.annotate_manual_multi_buffer(ring)
            for k in T.serial(4):
                T.copy(A[k, :slot_extent], ring[k % versions, :])
                T.copy(ring[k % versions, :], B[k, :slot_extent])

    _, after = _layout_snapshots(main)
    assert all(node.attr_key != "tl.manual_multi_buffer_slot_bits" for node in nodes(after, tirx.AttrStmt))
    (allocation,) = nodes(after, tirx.AllocBuffer)
    (loop,) = nodes(after, tirx.For)
    expected_shape = raw_shape if count_only else (versions * expected_pitch * tvm.DataType(dtype).bits // 16,)
    assert tuple(map(int, allocation.buffer.shape)) == expected_shape
    pointers = [ptr for ptr in calls(after, "tirx.tvm_access_ptr") if ptr.args[1].same_as(allocation.buffer.data)]
    assert len(pointers) == 2
    analyzer = tvm.arith.Analyzer()
    for pointer in pointers:
        for iteration in range(4):
            expected = iteration % versions * expected_pitch
            offset = tirx.stmt_functor.substitute(pointer.args[2], {loop.loop_var: iteration})
            assert int(analyzer.simplify(offset)) == expected
        assert int(pointer.args[3]) == slot_extent


@pytest.mark.parametrize("width,rows_per_slot,expected_stride", [(5, 1, 32), (8, 1, 32), (3, 2, 10)])
def test_manual_ring_dma_row_stride(width, rows_per_slot, expected_stride):
    @T.prim_func
    def main(A: T.Tensor((2, 32), "float16"), B: T.Tensor((2, 32), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            if rows_per_slot == 1:
                ring = T.reshape(raw, (2, 10))
                T.annotate_manual_multi_buffer(ring)
                T.copy(A[:, :width], ring[:, :width])
                T.copy(ring[:, :width], B[:, :width])
            else:
                ring = T.reshape(raw, (2, 2, 5))
                T.annotate_manual_multi_buffer(ring)
                T.copy(A[:, :width], ring[1, :, :width])
                T.copy(ring[1, :, :width], B[:, :width])

    _, after = _layout_snapshots(main)
    for name in ("tl.ascend_copy_gm_to_ubuf", "tl.ascend_copy_ubuf_to_gm"):
        (dma,) = calls(after, name)
        # Both descriptors end in GM stride, UB stride (bytes).
        assert tuple(int(dma.args[i]) for i in (3, 4, -2, -1)) == (2, width * 2, 64, expected_stride)


def test_manual_ring_rejects_irregular_dma_stride():
    # Row starts at bytes 0, 10, 20 would become 0, 10, 32 after padding.
    @T.prim_func
    def main(A: T.Tensor((3, 32), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            ring = T.reshape(raw, (2, 10))
            rows = T.reshape(raw, (4, 5))
            T.annotate_manual_multi_buffer(ring)
            T.copy(A[:, :3], rows[:3, :3])

    with pytest.raises(ValueError, match="crosses a 32-byte-aligned version slot"):
        tilelang.lower(main, target="ascend", enable_device_compile=False)


def _dma_addresses(dma, ub_index, evaluate):
    """Expand actual DMA descriptors into ordered (GM byte, UB byte) pairs."""
    gm, ub = dma.args[1 - ub_index], dma.args[ub_index]
    gm_base, ub_base = [evaluate(ptr.args[2]) * tvm.DataType(ptr.args[0].dtype).bits // 8 for ptr in (gm, ub)]
    rows, width, gm_step, ub_step = [evaluate(dma.args[i]) for i in (3, 4, -2, -1)]
    return [(gm_base + i * gm_step + j, ub_base + i * ub_step + j) for i in range(rows) for j in range(width)]


@pytest.mark.parametrize("dtype,slot", [("float16", 10), ("uint8", 20), ("float32", 5), ("float16", 18), ("float16", 16)])
@pytest.mark.parametrize("versions,first,count", [(1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 1, 2)])
@pytest.mark.parametrize("extra", [0, 8], ids=["compact-gm", "strided-gm"])
def test_ring_dma_addresses(dtype, slot, versions, first, count, extra):
    elem_bytes = tvm.DataType(dtype).bits // 8
    slot_bytes = slot * elem_bytes
    gm_width = slot + extra
    pitch = (slot_bytes + 31) // 32 * 32

    @T.prim_func
    def main(A: T.Tensor((count, gm_width), dtype), B: T.Tensor((count, gm_width), dtype)):
        with T.Kernel(1):
            raw = T.alloc_shared((versions * slot_bytes // 2,), "float16")
            ring = T.view(raw, (versions, slot), dtype=dtype)
            T.annotate_manual_multi_buffer(ring)
            T.copy(A[:, :slot], ring[first : first + count, :])
            T.copy(ring[first : first + count, :], B[:, :slot])

    before, after = _layout_snapshots(main)
    expected = [(i * gm_width * elem_bytes + j, (first + i) * pitch + j) for i in range(count) for j in range(slot_bytes)]
    for ub_index, name in enumerate(("tl.ascend_copy_gm_to_ubuf", "tl.ascend_copy_ubuf_to_gm")):
        (planned,) = calls(before, name)
        (dma,) = calls(after, name)
        # Planning owns the geometry. Address lowering may only move the base.
        assert [int(a) for a in planned.args[3:]] == [int(a) for a in dma.args[3:]]
        assert _dma_addresses(dma, ub_index, int) == expected


@pytest.mark.parametrize("pad", ["none", "pad_value", "data_select"])
def test_dynamic_whole_slot_dma(pad):
    @T.prim_func
    def main(A: T.Tensor((3, 10), "float16"), B: T.Tensor((3, 10), "float16"), n: T.int32):
        with T.Kernel(1):
            raw = T.alloc_shared((30,), "float16")
            ring = T.reshape(raw, (3, 10))
            T.annotate_manual_multi_buffer(ring)
            if pad == "pad_value":
                T.copy(A[:n, :], ring[:n, :], pad_value=0.0)
            elif pad == "data_select":
                T.ascend_set_copy_pad_value(0.0, dtype="float16")
                T.copy(A[:n, :], ring[:n, :], data_select=True)
            else:
                T.copy(A[:n, :], ring[:n, :])
            T.copy(ring[:n, :], B[:n, :])

    _, after = _layout_snapshots(main)
    (func,) = list(after.functions.values())
    n = next(p for p in func.params if p.name == "n")
    analyzer = tvm.arith.Analyzer()
    for ub_index, name in enumerate(("tl.ascend_copy_gm_to_ubuf", "tl.ascend_copy_ubuf_to_gm")):
        (dma,) = calls(after, name)
        if ub_index == 0:
            assert int(dma.args[6]) == (0 if pad == "none" else 6)
        for count in (1, 2, 3):

            def evaluate(expr, count=count):
                return int(analyzer.simplify(tirx.stmt_functor.substitute(expr, {n: count})))

            assert _dma_addresses(dma, ub_index, evaluate) == [(i * 20 + j, i * 32 + j) for i in range(count) for j in range(20)]


@pytest.mark.parametrize("load", [True, False])
def test_reject_unproven_flat_dma_span(load):
    @T.prim_func
    def main(A: T.Tensor((20,), "float16"), n: T.int32):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            ring = T.reshape(raw, (2, 10))
            T.annotate_manual_multi_buffer(ring)
            if load:
                T.copy(A[:n], raw[:n])
            else:
                T.copy(raw[:n], A[:n])

    with pytest.raises(ValueError, match="cannot be proven to fit"):
        tilelang.lower(main, target="ascend", enable_device_compile=False)


@pytest.mark.parametrize("count_only", [False, True])
def test_flat_whole_ring_alias(count_only):
    @T.prim_func
    def main(A: T.Tensor((20,), "float16"), B: T.Tensor((20,), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            ring = T.reshape(raw, (2, 10))
            if count_only:
                T.annotate_manual_multi_buffer({raw: 2})
            else:
                T.annotate_manual_multi_buffer(ring)
            T.copy(A, raw)
            T.copy(raw, B)

    _, after = _layout_snapshots(main)
    pitch = 20 if count_only else 32
    for ub_index, name in enumerate(("tl.ascend_copy_gm_to_ubuf", "tl.ascend_copy_ubuf_to_gm")):
        (dma,) = calls(after, name)
        assert _dma_addresses(dma, ub_index, int) == [(i, i // 20 * pitch + i % 20) for i in range(40)]


def test_reject_incompatible_dma_row_boundaries():
    # Each GM row spans two slots. GM has a gap every two slots, UB after each.
    @T.prim_func
    def main(A: T.Tensor((2, 32), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((40,), "float16")
            ring = T.reshape(raw, (4, 10))
            wide = T.reshape(raw, (2, 20))
            T.annotate_manual_multi_buffer(ring)
            T.copy(A[:, :20], wide[:, :])

    with pytest.raises(tvm.error.TVMError, match="incompatible 2D row boundaries"):
        tilelang.lower(main, target="ascend", enable_device_compile=False)


def test_auto_versioned_dma_addresses():
    @T.prim_func
    def main(A: T.Tensor((4, 10), "float16"), B: T.Tensor((4, 10), "float16")):
        with T.Kernel(1):
            ub = T.alloc_shared((10,), "float16")
            T.annotate_buffer_versions({ub: 2})
            for k in T.serial(4):
                T.copy(A[k, :], ub)
                T.copy(ub, B[k, :])

    _, after = _layout_snapshots(main)
    (loop,) = nodes(after, tirx.For)
    analyzer = tvm.arith.Analyzer()
    for ub_index, name in enumerate(("tl.ascend_copy_gm_to_ubuf", "tl.ascend_copy_ubuf_to_gm")):
        (dma,) = calls(after, name)
        for k in range(4):

            def evaluate(expr, k=k):
                return int(analyzer.simplify(tirx.stmt_functor.substitute(expr, {loop.loop_var: k})))

            assert _dma_addresses(dma, ub_index, evaluate) == [(k * 20 + j, (k % 2) * 32 + j) for j in range(20)]


def test_reject_right_padding_overflow():
    # The 10-byte payload fits, but writing 32 bytes at offset 4 overruns UB.
    @T.prim_func
    def main(A: T.Tensor((2, 10), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            ring = T.reshape(raw, (2, 10))
            T.annotate_manual_multi_buffer(ring)
            T.copy(A[:, :5], ring[:, 2:7], pad_value=0.0)

    with pytest.raises(ValueError, match="right padding would overlap"):
        tilelang.lower(main, target="ascend", enable_device_compile=False)


def test_dynamic_intra_slot_width():
    @T.prim_func
    def main(A: T.Tensor((2, 10), "float16"), B: T.Tensor((2, 10), "float16"), n: T.int32):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            ring = T.reshape(raw, (2, 10))
            T.annotate_manual_multi_buffer(ring)
            T.copy(A[:, :n], ring[:, :n])
            T.copy(ring[:, :n], B[:, :n])

    _, after = _layout_snapshots(main)
    (func,) = list(after.functions.values())
    n = next(p for p in func.params if p.name == "n")
    analyzer = tvm.arith.Analyzer()
    for ub_index, name in enumerate(("tl.ascend_copy_gm_to_ubuf", "tl.ascend_copy_ubuf_to_gm")):
        (dma,) = calls(after, name)
        for width in (1, 5, 10):

            def evaluate(expr, width=width):
                return int(analyzer.simplify(tirx.stmt_functor.substitute(expr, {n: width})))

            assert _dma_addresses(dma, ub_index, evaluate) == [(i * 20 + j, i * 32 + j) for i in range(2) for j in range(width * 2)]


@pytest.mark.parametrize("case", ["dynamic", "static", "bounded", "second-slot", "aligned", "count-only"])
def test_raw_ub_to_l1_slot_span(case):
    # 48 logical bytes per slot, 64 physical. A 64-byte burst is an integral
    # number of blocks but would read 16 bytes of padding.
    slot = 32 if case == "aligned" else 24

    @T.prim_func
    def main(A: T.Tensor((2, slot), "float16"), n: T.int32):
        with T.Kernel(1):
            raw = T.alloc_shared((2 * slot,), "float16")
            ring = T.reshape(raw, (2, slot))
            l1 = T.alloc_l1((2 * slot,), "float16")
            if case == "count-only":
                T.annotate_manual_multi_buffer({raw: 2})
            else:
                T.annotate_manual_multi_buffer(ring)
            T.copy(A[:, :], ring[:, :])
            if case == "static":
                T.copy(raw[:32], l1[:32])
            elif case == "bounded":
                T.copy(raw[: T.min(n, 1) * 16], l1[: T.min(n, 1) * 16])
            elif case == "second-slot":
                T.copy(ring[1, :16], l1[:16])
            else:
                T.copy(raw[: n * 16], l1[: n * 16])

    if case in ("dynamic", "static"):
        with pytest.raises(ValueError, match="version slot"):
            _layout_snapshots(main)
        return
    _, after = _layout_snapshots(main)
    (dma,) = calls(after, "tl.ascend_copy_ubuf_to_cbuf")
    assert int(dma.args[1].args[2]) == (32 if case == "second-slot" else 0)
    assert int(dma.args[4]) == 1


@pytest.mark.parametrize("bounded", [True, False])
def test_dynamic_access_ptr_span(bounded):
    raw = tirx.decl_buffer((2, 24), "float16", name="raw", scope="shared.dyn")
    n = tirx.Var("n", "int32")
    extent = tirx.min(n, 16) if bounded else n
    pointer = raw.access_ptr("r", offset=32, extent=extent)
    body = tirx.SeqStmt([tirx.AllocBuffer(raw), tirx.Evaluate(pointer)])
    body = tirx.AttrStmt({raw.data: 2}, "tl.buffer_version", 1, body)
    mod = tvm.IRModule({"main": tirx.PrimFunc([n], body)})
    if not bounded:
        with pytest.raises(ValueError, match="version slot"):
            transform.RewriteAscendBufferVersionLayout()(mod)
        return
    (ptr,) = calls(transform.RewriteAscendBufferVersionLayout()(mod), "tirx.tvm_access_ptr")
    assert int(ptr.args[2]) == 40


@pytest.mark.parametrize("pitch", [16, 18])
def test_nd2nz_post_copy_slot_span(pitch):
    # Two 16-block bursts fit in 1040 bytes only without the 2-block gap.
    @T.prim_func
    def main(A: T.Tensor((2, 520), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((1040,), "float16")
            ring = T.reshape(raw, (2, 520))
            l1 = T.alloc_l1((1024,), "float16")
            T.annotate_manual_multi_buffer(ring)
            T.copy(A[:, :], ring[:, :])
            T.ascend_nd2nz_post_copy(l1[0], raw[0], 16, 32, src_pitch=pitch, dst_pitch=16, dtype="float16")

    if pitch == 18:
        with pytest.raises(ValueError, match="version slot"):
            _layout_snapshots(main)
        return
    _, after = _layout_snapshots(main)
    assert len(calls(after, "tl.ascend_nd2nz_post_copy")) == 1


@pytest.mark.parametrize("op", ["raw", "scatter-src", "scatter-dst", "l0c-nd", "l0c-nz", "dual-m", "dual-n"])
@pytest.mark.parametrize("fits", [True, False], ids=["inside", "crossing"])
def test_strided_version_operand_span(op, fits):
    # Deliberately declare just the payload. The final row/panel may touch
    # the next slot even when the sum of payload lengths fits.
    slot = 552 if fits else 520  # FP16 elements, both padded to a multiple of 16
    raw = tirx.decl_buffer((2, slot), "float16", name="raw", scope="shared.dyn")
    scope = "shared.l1" if op == "raw" else "shared.dyn" if op.startswith("scatter") else "shared.l0c"
    other = tirx.decl_buffer((2048,), "float16", name="other", scope=scope)
    src = raw.access_ptr("r", offset=0, extent=512)
    dst = raw.access_ptr("w", offset=0, extent=512)
    peer = other.access_ptr("rw")
    if op == "raw":
        name = "ascend_copy_ubuf_to_cbuf"
        args = [peer, src, 0, 2, 16, 2, 0]  # (16 + 2 + 16) blocks
    elif op.startswith("scatter"):
        name = "ascend_nd2nz_scatter"
        if op == "scatter-src":
            # The source is contiguous. Start 32 elements into the slot.
            args = [raw.access_ptr("r", offset=32, extent=1), peer, 16, 32, 16, "half", "half"]
        else:
            args = [peer, dst, 16, 32, 18, "half", "half"]
    else:
        name = "ascend_copy_matrix_cc_to_ub"
        dual = {"dual-m": 1, "dual-n": 2}.get(op, 0)
        nz = op == "l0c-nz"
        cols, rows = (64 if dual == 2 else 32), (32 if dual == 1 else 16)
        args = [dst, peer, 0, cols, rows, 288 if nz else 34, 32, dual] + [0] * 18
        args[14] = int(not nz)
    call = tirx.call_intrin("void", tvm.ir.Op.get("tl." + name), *args)
    body = tirx.SeqStmt([tirx.AllocBuffer(raw), tirx.AllocBuffer(other), tirx.Evaluate(call)])
    body = tirx.AttrStmt({raw.data: 2}, "tl.buffer_version", 1, body)
    mod = tvm.IRModule({"main": tirx.PrimFunc([], body)})
    if fits:
        after = transform.RewriteAscendBufferVersionLayout()(mod)
        assert len(calls(after, "tl." + name)) == 1
    else:
        with pytest.raises(ValueError, match="version slot"):
            transform.RewriteAscendBufferVersionLayout()(mod)


def test_manual_slot_bits_follow_projected_storage():
    sid = tirx.Var("sid", "int32")
    storage = tirx.decl_buffer((16, (sid + 1) * 16), "float32", name="storage", scope="shared.dyn")
    accum = tirx.decl_buffer((16, 16), "float32", name="accum", scope="shared.l0c")
    before = kernel(
        unit(copy(accum, storage, dst_shape=[16, 16]), core=0),
        buffers=[accum, storage],
        annotations={"tl.manual_multi_buffer": {storage.data: 16}, "tl.manual_multi_buffer_slot_bits": {storage.data: (sid + 1) * 16 * 32}},
    )
    thread = tirx.IterVar(tvm.ir.Range(0, 2), sid, tirx.IterVar.ThreadIndex, "cthread")
    before = tvm.IRModule({"main": before["main"].with_body(tirx.AttrStmt(thread, "thread_extent", 2, before["main"].body))})
    after = transform.AssignCore()(before)
    root = next(block for block in nodes(after, tirx.SBlock) if block.name_hint == "tilelang_root")
    slot_bits = root.annotations["tl.manual_multi_buffer_slot_bits"]
    assert len(slot_bits) == 2
    for owner, buffer_name in enumerate(["storage_aiv0", "storage_aiv1"]):
        (allocation,) = [buffer for buffer in root.alloc_buffers if buffer.name == buffer_name]
        assert int(tvm.arith.Analyzer().simplify(slot_bits[allocation.data])) == (owner + 1) * 16 * 32
