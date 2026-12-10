import tvm_ffi

import tilelang
from tilelang import tvm
import tilelang.language as T
import tilelang.transform

ir = tvm.ir
sym = tvm.sym
tirx = tvm.tirx
op = tvm.ir.op
Axis = tvm.tirx.layout.Axis
Iter = tvm.tirx.layout.Iter
TileLayout = tvm.tirx.layout.TileLayout


def test_access_ptr_builds_tl_access_ptr_from_bufferload_1d():
    buf = ir.Var("A", tirx.TensorType((64,), "uint8", "global"))
    load = ir.TensorLoad(buf, [ir.IntImm("int32", 16)])

    ptr = T.access_ptr(load, "r", 16)

    assert isinstance(ptr, ir.Call)
    assert ptr.op.same_as(op.Op.get("tl.access_ptr"))
    assert len(ptr.args) == 3
    # args: (base_load, extent, rw_mask)
    assert isinstance(ptr.args[0], ir.TensorLoad)
    assert isinstance(ptr.args[1], ir.IntImm)
    assert int(ptr.args[1].value) == 16
    assert isinstance(ptr.args[2], ir.IntImm)
    assert int(ptr.args[2].value) == 1


def test_access_ptr_defaults_to_element_extent_for_bufferload():
    buf = ir.Var("A", tirx.TensorType((64,), "float16", "global"))
    load = ir.TensorLoad(buf, [ir.IntImm("int32", 7)])

    ptr = T.access_ptr(load, "rw")

    assert isinstance(ptr, ir.Call)
    assert ptr.op.same_as(op.Op.get("tl.access_ptr"))
    assert isinstance(ptr.args[0], ir.TensorLoad)
    assert isinstance(ptr.args[1], ir.IntImm)
    assert int(ptr.args[1].value) == 1
    assert isinstance(ptr.args[2], ir.IntImm)
    assert int(ptr.args[2].value) == 3


def test_access_ptr_multiplies_extents_for_2d_load():
    buf = ir.Var("A", tirx.TensorType((8, 8), "float16", "global"))
    load = ir.TensorLoad(buf, [ir.IntImm("int32", 2), ir.IntImm("int32", 3)])

    ptr = T.access_ptr(load, "w", 4, 5)

    assert isinstance(ptr, ir.Call)
    assert ptr.op.same_as(op.Op.get("tl.access_ptr"))
    assert isinstance(ptr.args[0], ir.TensorLoad)
    # extent = 4*5 = 20
    assert isinstance(ptr.args[1], ir.IntImm)
    assert int(ptr.args[1].value) == 20
    assert isinstance(ptr.args[2], ir.IntImm)
    assert int(ptr.args[2].value) == 2


def test_lower_access_ptr_rewrites_to_tvm_access_ptr():
    buf = ir.Var("A", tirx.TensorType((8, 8), "float16", "global"))
    load = ir.TensorLoad(buf, [ir.IntImm("int32", 2), ir.IntImm("int32", 3)])
    ptr = T.access_ptr(load, "w", 4, 5)

    func = tirx.Function([buf], ir.SeqStmt([ir.Evaluate(ptr)]), ir.PrimType("void"), ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm.IRModule.from_expr(func)
    lowered = tilelang.transform.LowerAccessPtr()(mod)

    calls: list[ir.Call] = []
    tvm_ffi.structural_walk(lowered["main"].body, (ir.Call, lambda e: calls.append(e)))
    assert any(c.op.same_as(op.Op.get("tl.tvm_access_ptr")) for c in calls)
    assert not any(c.op.same_as(op.Op.get("tl.access_ptr")) for c in calls)

    # Check the lowered tvm_access_ptr carries the expected linear offset/extents.
    acc = [c for c in calls if c.op.same_as(op.Op.get("tl.tvm_access_ptr"))][0]
    assert len(acc.args) == 5
    analyzer = sym.Analyzer()
    offset = analyzer.simplify(acc.args[2])
    extent = analyzer.simplify(acc.args[3])
    assert isinstance(offset, ir.IntImm)
    assert int(offset.value) == 19
    assert isinstance(extent, ir.IntImm)
    assert int(extent.value) == 20
    assert isinstance(acc.args[4], ir.IntImm)
    assert int(acc.args[4].value) == 2


def test_lower_access_ptr_preserves_buffer_element_offset():
    elem_offset = ir.IntImm("int32", 5)
    layout = TileLayout.from_iters([Iter(8, 8, Axis.m), Iter(8, 1, Axis.m)], [], {Axis.m: elem_offset})
    buf = ir.Var("A", tirx.TensorType((8, 8), "float16", "global", layout=layout))
    load = ir.TensorLoad(buf, [ir.IntImm("int32", 2), ir.IntImm("int32", 3)])
    ptr = T.access_ptr(load, "r", 1)

    func = tirx.Function([buf], ir.SeqStmt([ir.Evaluate(ptr)]), ir.PrimType("void"), ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm.IRModule.from_expr(func)
    lowered = tilelang.transform.LowerAccessPtr()(mod)

    calls = []
    tvm_ffi.structural_walk(lowered["main"].body, (ir.Call, lambda expr: calls.append(expr)))
    acc = [call for call in calls if call.op.same_as(op.Op.get("tl.tvm_access_ptr"))][0]
    offset = sym.Analyzer().simplify(acc.args[2])
    assert isinstance(offset, ir.IntImm)
    assert int(offset.value) == 24


def test_access_ptr_preserves_buffer_ptr_type():
    buf = ir.Var("A", tirx.TensorType((64,), "float16", "shared.dyn"))
    ptr = T.access_ptr(buf, "rw")
    assert ptr.ty == ir.PtrType(ir.PrimType("float16"), "shared.dyn")
