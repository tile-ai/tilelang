"""The common allocator consumes pairwise compatibility without assuming transitivity."""

import pytest
import tvm_tirx
from tvm_tirx import ir, tirx
from tilelang.ascend import transform
from testing.ascend._ir import nodes


def _alloc(v):
    return ir.Bind(v, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[v.ty], ty=v.ty))


def _allocs(ir_node):
    return [
        b
        for b in nodes(ir_node, ir.Bind)
        if isinstance(b.value, ir.Call) and isinstance(b.value.op, ir.Op) and b.value.op.name == "tirx.alloc_tensor"
    ]


def _decl_byte_offsets(ir_node):
    analyzer = tvm_tirx.sym.Analyzer()
    offsets = {}
    for b in nodes(ir_node, ir.Bind):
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


def _store_elem_offset(store, decl_offsets):
    elem_bytes = ir.PrimType(store.dest.dtype).dtype.bits // 8
    base_bytes = decl_offsets.get(store.dest, 0)
    assert base_bytes % elem_bytes == 0
    return base_bytes // elem_bytes + int(tvm_tirx.sym.Analyzer().simplify(store.indices[0]))


@pytest.mark.parametrize("disable_reuse", [False, True])
def test_packer_respects_complete_allocation_conflicts(disable_reuse):
    a, b, c = [tirx.Var(name, tirx.TensorType((size,), "int32", "shared.dyn")) for name, size in [("a", 64), ("b", 32), ("c", 32)]]
    # a is compatible with either b or c; b and c must remain disjoint.
    contract = {a: [b, c], b: [a], c: [a]}
    body = ir.SeqStmt(
        [
            *[_alloc(buffer) for buffer in (a, b, c)],
            *[ir.TensorStore(buffer, [0], index) for index, buffer in enumerate((a, b, c))],
        ]
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", "tl.buffer_alias_map": contract}),
        body,
        [],
    )
    before = tvm_tirx.IRModule({"main": tirx.Function([], ir.SeqStmt([root]), None, ir.DictAttrs({"global_symbol": "main"}))})
    after = transform.MergeUBAllocations(disable_reuse=disable_reuse)(before)
    assert "tl.buffer_alias_map" not in after["main"].attrs
    assert not any(node.attrs is not None and "tl.buffer_alias_map" in node.attrs for node in nodes(after, ir.RegionStmt))
    decl_offsets = _decl_byte_offsets(after)
    offsets = {int(store.value): _store_elem_offset(store, decl_offsets) for store in nodes(after, ir.TensorStore)}
    assert offsets[1] + 32 <= offsets[2] or offsets[2] + 32 <= offsets[1]
    if disable_reuse:
        for left, left_size, right, right_size in [(0, 64, 1, 32), (0, 64, 2, 32)]:
            assert offsets[left] + left_size <= offsets[right] or offsets[right] + right_size <= offsets[left]
    else:
        assert any(offsets[0] < offsets[index] + 32 and offsets[index] < offsets[0] + 64 for index in (1, 2))


@pytest.mark.parametrize("disable_reuse", [False, True])
def test_subcore_ub_allocations_have_independent_address_spaces(disable_reuse):
    common, dq, epi = [
        tirx.Var(name, tirx.TensorType((size,), "int32", "shared.dyn")) for name, size in [("common", 32), ("dq", 128), ("epi", 64)]
    ]
    buffers = (common, dq, epi)
    body = ir.SeqStmt(
        [
            *[_alloc(buffer) for buffer in buffers],
            *[ir.TensorStore(buffer, [0], index) for index, buffer in enumerate(buffers)],
        ]
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs(
            {
                "tl.block_name": "tilelang_root",
                "tl.buffer_alias_map": {buffer: [] for buffer in buffers},
                "tl.aiv_storage_map": {dq: 0, epi: 1},
            }
        ),
        body,
        [],
    )
    launch = ir.RegionStmt(
        ir.Op.get("tirx.launch_thread"),
        [ir.StringImm("blockIdx.x"), 1],
        [tirx.Var("block", "int32")],
        ir.DictAttrs({}),
        ir.SeqStmt([root]),
        [],
    )
    after = transform.MergeUBAllocations(disable_reuse=disable_reuse)(
        tvm_tirx.IRModule({"main": tirx.Function([], ir.SeqStmt([launch]), None, ir.DictAttrs({"global_symbol": "main"}))})
    )
    decl_offsets = _decl_byte_offsets(after)
    offsets = {int(store.value): _store_elem_offset(store, decl_offsets) for store in nodes(after, ir.TensorStore)}
    assert set(offsets) == {0, 1, 2}
    (allocation,) = _allocs(after)
    allocated_bytes = int(tvm_tirx.sym.Analyzer().simplify(allocation.var.shape[0])) * ir.PrimType(allocation.var.dtype).dtype.bits // 8
    # Private AIV storage shares numeric addresses, while the common buffer
    # must remain disjoint on both cores. Placement order is not the contract.
    assert allocated_bytes == (32 + max(128, 64)) * 4
    for index, size in enumerate((32, 128, 64)):
        assert offsets[index] >= 0 and (offsets[index] + size) * 4 <= allocated_bytes
        if index:
            assert offsets[0] + 32 <= offsets[index] or offsets[index] + size <= offsets[0]
    assert offsets[1] < offsets[2] + 64 and offsets[2] < offsets[1] + 128


def test_ss_allocations_remain_disjoint_and_aligned_even_with_alias_contract():
    a, b = [tirx.Var(name, tirx.TensorType((2,), "uint32", "shared.ss")) for name in ("a", "b")]
    contract = {a: [b], b: [a]}
    body = ir.SeqStmt(
        [
            _alloc(a),
            _alloc(b),
            ir.TensorStore(a, [0], ir.const(1, "uint32")),
            ir.TensorStore(b, [0], ir.const(2, "uint32")),
        ]
    )
    root = ir.RegionStmt(
        ir.Op.get("tl.kernel_root"),
        [],
        [],
        ir.DictAttrs({"tl.block_name": "tilelang_root", "tl.buffer_alias_map": contract}),
        body,
        [],
    )
    launch = ir.RegionStmt(
        ir.Op.get("tirx.launch_thread"),
        [ir.StringImm("blockIdx.x"), 1],
        [tirx.Var("bx", "int32")],
        ir.DictAttrs({}),
        ir.SeqStmt([root]),
        [],
    )
    before = tvm_tirx.IRModule({"main": tirx.Function([], ir.SeqStmt([launch]), None, ir.DictAttrs({"global_symbol": "main"}))})
    after = transform.MergeUBAllocations(disable_reuse=False)(before)
    decl_offsets = _decl_byte_offsets(after)
    stores = nodes(after, ir.TensorStore)
    offsets = [_store_elem_offset(store, decl_offsets) * 4 for store in stores]
    assert sorted(offsets) == [0, 32]
    allocations = _allocs(after)
    assert len(allocations) == 1
