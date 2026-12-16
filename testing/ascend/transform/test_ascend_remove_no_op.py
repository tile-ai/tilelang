import tvm_tirx
from tvm_tirx import ir, tirx
from tvm_tirx.script import tirx as T

import tilelang
from tilelang.ascend import transform


def test_ascend_remove_no_op_preserves_handle_store():
    pointer_type = ir.PtrType(ir.PrimType("void"))
    buffer = tirx.Var("pointer", tirx.TensorType((1,), "uint64", "local.var"))
    value = tirx.Var("value", pointer_type)
    store = ir.TensorStore(buffer, [0], tirx.reinterpret(value, ty="uint64"))
    func = tirx.Function([buffer, value], ir.SeqStmt([store]), None, ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm_tirx.IRModule({"main": func})

    after = transform.AscendRemoveNoOp()(mod)["main"]

    assert isinstance(after.body, ir.SeqStmt) and len(after.body.seq) == 1
    assert isinstance(after.body.seq[0], ir.TensorStore)
    ir.assert_structural_equal(after.body.seq[0], store)


def test_ascend_remove_no_op_removes_numeric_self_store():
    @T.function(private=True)
    def before(a: T.Tensor((1,), "float32")):
        a[0] = a[0]

    mod = tvm_tirx.IRModule({"main": before})
    after = transform.AscendRemoveNoOp()(mod)["main"]

    assert isinstance(after.body, ir.SeqStmt) and len(after.body.seq) == 0


if __name__ == "__main__":
    tilelang.testing.main()
