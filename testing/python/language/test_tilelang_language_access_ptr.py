import tvm_ffi

import tilelang
import tvm_tirx
import tilelang.language as T
import tilelang.transform

ir = tvm_tirx.ir
sym = tvm_tirx.sym
tirx = tvm_tirx.tirx
op = tvm_tirx.ir.op
Axis = tvm_tirx.tirx.layout.Axis
Iter = tvm_tirx.tirx.layout.Iter
TileLayout = tvm_tirx.tirx.layout.TileLayout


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


def test_lower_access_ptr_rewrites_to_address_of():
    buf = ir.Var("A", tirx.TensorType((8, 8), "float16", "global"))
    load = ir.TensorLoad(buf, [ir.IntImm("int32", 2), ir.IntImm("int32", 3)])
    ptr = T.access_ptr(load, "w", 4, 5)

    func = tirx.Function([buf], ir.SeqStmt([ir.Evaluate(ptr)]), ir.PrimType("void"), ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm_tirx.IRModule.from_expr(func)
    lowered = tilelang.transform.LowerAccessPtr()(mod)

    calls: list[ir.Call] = []
    tvm_ffi.structural_walk(lowered["main"].body, (ir.Call, lambda e: calls.append(e)))
    assert any(c.op.same_as(op.Op.get("tirx.address_of")) for c in calls)
    assert not any(c.op.same_as(op.Op.get("tl.access_ptr")) for c in calls)

    # Matching pointer type lowers Form 1 tl.access_ptr directly to tirx.address_of.
    acc = [c for c in calls if c.op.same_as(op.Op.get("tirx.address_of"))][0]
    assert len(acc.args) == 1
    assert isinstance(acc.args[0], ir.TensorLoad)
    assert acc.args[0].source.same_as(buf)
    assert [int(idx.value) for idx in acc.args[0].indices] == [2, 3]
    assert acc.ty == ir.PtrType(ir.PrimType("float16"), "global")


def test_lower_access_ptr_reinterpreted_preserves_buffer_element_offset():
    elem_offset = ir.IntImm("int32", 5)
    layout = TileLayout.from_iters([Iter(8, 8, Axis.m), Iter(8, 1, Axis.m)], [], {Axis.m: elem_offset})
    buf = ir.Var("A", tirx.TensorType((8, 8), "float16", "global", layout=layout))
    load = ir.TensorLoad(buf, [ir.IntImm("int32", 2), ir.IntImm("int32", 3)])
    reinterp_ty = ir.PtrType(ir.PrimType("uint8"), "global")
    ptr = ir.Call(op.Op.get("tl.access_ptr"), [load, ir.IntImm("int32", 1), ir.IntImm("int32", 1)], ty=reinterp_ty)

    func = tirx.Function([buf], ir.SeqStmt([ir.Evaluate(ptr)]), ir.PrimType("void"), ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm_tirx.IRModule.from_expr(func)
    lowered = tilelang.transform.LowerAccessPtr()(mod)

    calls = []
    tvm_ffi.structural_walk(lowered["main"].body, (ir.Call, lambda expr: calls.append(expr)))
    assert not any(call.op.same_as(op.Op.get("tl.access_ptr")) for call in calls)
    acc = [call for call in calls if call.op.same_as(op.Op.get("tirx.ptr_byte_offset"))][0]
    assert acc.ty == reinterp_ty
    byte_offset = sym.Analyzer().simplify(acc.args[1])
    assert isinstance(byte_offset, ir.IntImm)
    # elem_offset = 2 * 8 + 3 + 5 = 24 float16 elements = 48 bytes.
    assert int(byte_offset.value) == 48


def test_lower_access_ptr_form2_ptr_byte_offset():
    buf = ir.Var("A", tirx.TensorType((8, 8), "float16", "global"))
    base = tirx.ptr_byte_offset(buf.data, ir.IntImm("int32", 38), ty=buf.data.ty)
    ptr = ir.Call(op.Op.get("tl.access_ptr"), [base, ir.IntImm("int32", 20), ir.IntImm("int32", 2)], ty=buf.data.ty)

    func = tirx.Function([buf], ir.SeqStmt([ir.Evaluate(ptr)]), ir.PrimType("void"), ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm_tirx.IRModule.from_expr(func)
    lowered = tilelang.transform.LowerAccessPtr()(mod)

    calls = []
    tvm_ffi.structural_walk(lowered["main"].body, (ir.Call, lambda expr: calls.append(expr)))
    assert not any(call.op.same_as(op.Op.get("tl.access_ptr")) for call in calls)
    acc = [call for call in calls if call.op.same_as(op.Op.get("tirx.ptr_byte_offset"))][0]
    byte_offset = sym.Analyzer().simplify(acc.args[1])
    assert isinstance(byte_offset, ir.IntImm)
    assert int(byte_offset.value) == 38


def test_access_ptr_preserves_buffer_ptr_type():
    buf = ir.Var("A", tirx.TensorType((64,), "float16", "shared.dyn"))
    ptr = T.access_ptr(buf, "rw")
    assert ptr.ty == ir.PtrType(ir.PrimType("float16"), "shared.dyn")
