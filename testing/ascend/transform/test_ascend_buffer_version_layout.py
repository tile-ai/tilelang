"""Host-only tests for physical version alignment of manually reshaped UB rings."""

import pytest
import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import nodes, calls, kernel, copy
from testing.ascend.auto_schedule._scheduled_ir import unit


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
    with pytest.raises(tvm.error.TVMError, match="cannot represent.*32-bit"):
        _rewrite_uint32_storage(10, access)


def test_version_pointer_spans_padding():
    # The start is representable, but the second uint32 belongs to the next slot.
    with pytest.raises(tvm.error.TVMError, match="crosses a 32-byte-aligned version slot"):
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

    snapshots = []

    @tvm.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.RewriteAscendBufferVersionLayout":
                snapshots.append(mod)

    with tvm.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(main, target="ascend", enable_device_compile=False)

    (after,) = snapshots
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

    snapshots = []

    @tvm.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.RewriteAscendBufferVersionLayout":
                snapshots.append(mod)

    with tvm.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(main, target="ascend", enable_device_compile=False)

    (after,) = snapshots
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

    with pytest.raises(tvm.error.TVMError, match="crosses a 32-byte-aligned version slot"):
        tilelang.lower(main, target="ascend", enable_device_compile=False)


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
