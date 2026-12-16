import tvm_ffi

import tilelang
import tilelang.testing
import tvm_tirx
from tvm_tirx import ir, sym, tirx
import tilelang.language as T


def _collect_access_ptr_form1_indices(func: tvm_tirx.tirx.Function):
    indices = []

    def _visit(node):
        if (
            isinstance(node, ir.Call)
            and isinstance(node.op, ir.Op)
            and str(node.op.name) == "tl.access_ptr"
            and isinstance(node.args[0], ir.TensorLoad)
        ):
            indices.append(list(node.args[0].indices))

    tvm_ffi.structural_walk(func.body, _visit, order="post")
    return indices


def _collect_access_ptr_form2_byte_offsets(func: tvm_tirx.tirx.Function):
    offsets = []

    def _visit(node):
        if (
            isinstance(node, ir.Call)
            and isinstance(node.op, ir.Op)
            and str(node.op.name) == "tl.access_ptr"
            and isinstance(node.args[0], ir.Call)
            and isinstance(node.args[0].op, ir.Op)
            and str(node.args[0].op.name) == "tirx.ptr_byte_offset"
        ):
            offsets.append(node.args[0].args[1])

    tvm_ffi.structural_walk(func.body, _visit, order="post")
    return offsets


def test_flatten_buffer_flattens_access_ptr_form1_tensor_load():
    @T.prim_func
    def before(A: T.Tensor((4, 8), "float16")):
        T.evaluate(T.access_ptr(A[2, 3], "r", 1))

    mod = tvm_tirx.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    before_indices = _collect_access_ptr_form1_indices(mod["main"])
    assert len(before_indices) == 1
    assert len(before_indices[0]) == 2

    mod = tilelang.transform.FlattenBuffer()(mod)
    after_indices = _collect_access_ptr_form1_indices(mod["main"])
    assert len(after_indices) == 1
    assert len(after_indices[0]) == 1
    flat_idx = sym.Analyzer().simplify(after_indices[0][0])
    assert isinstance(flat_idx, ir.IntImm)
    assert int(flat_idx.value) == 19


def test_flatten_buffer_promotes_access_ptr_form1_offset_to_int64():
    @T.prim_func
    def before(A: T.Tensor((1,), "float16")):
        for i in T.serial(1 << 30):
            T.evaluate(T.access_ptr(A[i * 4], "r", 1))

    mod = tvm_tirx.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    before_indices = _collect_access_ptr_form1_indices(mod["main"])
    assert len(before_indices) == 1
    assert str(before_indices[0][0].ty) == "int32"

    mod = tilelang.transform.FlattenBuffer()(mod)
    after_indices = _collect_access_ptr_form1_indices(mod["main"])
    assert len(after_indices) == 1
    assert str(after_indices[0][0].ty) == "int64"


def test_flatten_buffer_promotes_access_ptr_form2_byte_offset_to_int64():
    @T.prim_func
    def before(A: T.Tensor((1,), "float16")):
        for i in T.serial(1 << 30):
            T.evaluate(
                ir.Call(
                    ir.Op.get("tl.access_ptr"),
                    [
                        tirx.ptr_byte_offset(A.data, i * 4, ty=A.data.ty),
                        ir.IntImm("int32", 1),
                        ir.IntImm("int32", 1),
                    ],
                    ty=A.data.ty,
                )
            )

    mod = tvm_tirx.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    before_offsets = _collect_access_ptr_form2_byte_offsets(mod["main"])
    assert len(before_offsets) == 1
    assert str(before_offsets[0].ty) == "int32"

    mod = tilelang.transform.FlattenBuffer()(mod)
    after_offsets = _collect_access_ptr_form2_byte_offsets(mod["main"])
    assert len(after_offsets) == 1
    assert str(after_offsets[0].ty) == "int64"


def test_flatten_buffer_keeps_safe_access_ptr_offsets_int32():
    @T.prim_func
    def before(A: T.Tensor((1,), "float16")):
        for i in T.serial(1 << 20):
            T.evaluate(T.access_ptr(A[i * 2], "r", 1))
            T.evaluate(
                ir.Call(
                    ir.Op.get("tl.access_ptr"),
                    [
                        tirx.ptr_byte_offset(A.data, i * 2, ty=A.data.ty),
                        ir.IntImm("int32", 1),
                        ir.IntImm("int32", 1),
                    ],
                    ty=A.data.ty,
                )
            )

    mod = tvm_tirx.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    before_form1 = _collect_access_ptr_form1_indices(mod["main"])
    before_form2 = _collect_access_ptr_form2_byte_offsets(mod["main"])
    assert len(before_form1) == 1 and str(before_form1[0][0].ty) == "int32"
    assert len(before_form2) == 1 and str(before_form2[0].ty) == "int32"

    mod = tilelang.transform.FlattenBuffer()(mod)
    after_form1 = _collect_access_ptr_form1_indices(mod["main"])
    after_form2 = _collect_access_ptr_form2_byte_offsets(mod["main"])
    assert len(after_form1) == 1 and str(after_form1[0][0].ty) == "int32"
    assert len(after_form2) == 1 and str(after_form2[0].ty) == "int32"


if __name__ == "__main__":
    tilelang.testing.main()
