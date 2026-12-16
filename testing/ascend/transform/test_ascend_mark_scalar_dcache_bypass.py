"""Writable GM uses scalar dcache bypass; read-only GM and VF accesses do not."""

import pytest
import tvm_tirx
from tvm_tirx import ir, tirx
from tilelang.ascend import transform
from tilelang.utils.language import tensor_access_ptr
from testing.ascend._ir import calls, nodes


@pytest.mark.parametrize("writer", ["scalar", "mte3", "fixpipe"])
def test_only_writable_global_storage_bypasses_dcache(writer):
    writable = tirx.Var("writable", tirx.TensorType((64,), "float32", "global"))
    readonly = tirx.Var("readonly", tirx.TensorType((64,), "float32", "global"))
    local = tirx.Var("local", tirx.TensorType((64,), "float32", "shared.dyn"))
    read = ir.TensorStore(local, [0], writable[0] + readonly[0])
    if writer == "scalar":
        write = ir.TensorStore(writable, [0], local[0])
    else:
        op = "tl.ascend_copy_ubuf_to_gm" if writer == "mte3" else "tl.ascend_copy_matrix_cc_to_gm"
        # The pass runs on lowered DMA intrinsics. The destination access_ptr
        # is the write footprint; transfer geometry is irrelevant here.
        write = ir.Evaluate(ir.Call(ir.Op.get(op), [tensor_access_ptr(writable, "w"), tensor_access_ptr(local, "r")], ty="void"))
    # Put the read first: writability is a property of the entire function.
    before = tvm_tirx.IRModule(
        {"main": tirx.Function([writable, readonly], ir.SeqStmt([read, write]), None, ir.DictAttrs({"global_symbol": "main"}))}
    )
    after = transform.MarkScalarDcacheBypass()(before)
    (bypass,) = calls(after, "tl.ascend_read_gm_bypass_dcache")
    assert bypass.args[0].args[0].source.same_as(writable)
    writes = calls(after, "tl.ascend_write_gm_bypass_dcache")
    assert len(writes) == (1 if writer == "scalar" else 0)
    if writes:
        assert writes[0].args[0].args[0].source.same_as(writable)
    assert any(load.source.same_as(readonly) for load in nodes(after, ir.TensorLoad))
    assert any(store.dest.same_as(local) for store in nodes(after, ir.TensorStore))


@pytest.mark.parametrize("kind", ["SIMT_VF", "SIMD_VF"])
def test_vf_memory_operations_keep_their_own_access_path(kind):
    buffer = tirx.Var("buffer", tirx.TensorType((64,), "float32", "global"))
    body = ir.TensorStore(buffer, [0], buffer[0] + ir.const(1, "float32"))
    vf = ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs({"tl.block_name": kind}), ir.SeqStmt([body]), [])
    before = tvm_tirx.IRModule({"main": tirx.Function([buffer], ir.SeqStmt([vf]), None, ir.DictAttrs({"global_symbol": "main"}))})
    after = transform.MarkScalarDcacheBypass()(before)
    ir.assert_structural_equal(after, before)
