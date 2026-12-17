import tvm_tirx
from tvm_tirx import ir, tirx
from tvm_tirx.script import tirx as T

import tilelang
from tilelang.ascend import transform


def test_ascend_remove_no_op_preserves_handle_store():
    """Pointer-carrier uint64 local.var store must not be dropped as a no-op."""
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


def test_ascend_remove_no_op_bool_stores():
    """Non-self bool stores are preserved; direct bool self-stores are removed."""
    buf = tirx.Var("flag", tirx.TensorType((1,), "bool", "local.var"))
    val = tirx.Var("v", "bool")
    keep_store = ir.TensorStore(buf, [0], val)
    self_store = ir.TensorStore(buf, [0], ir.TensorLoad(buf, [0]))
    func = tirx.Function([buf, val], ir.SeqStmt([keep_store, self_store]), None, ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm_tirx.IRModule({"main": func})

    after = transform.AscendRemoveNoOp()(mod)["main"]

    assert isinstance(after.body, ir.SeqStmt) and len(after.body.seq) == 1
    ir.assert_structural_equal(after.body.seq[0], keep_store)


def test_ascend_remove_no_op_preserves_empty_non_code_block_region():
    """Empty non-code_block RegionStmts (e.g., launch_thread) must not be dropped."""
    bx = tirx.Var("bx", "int32")
    region = ir.RegionStmt(
        ir.Op.get("tirx.launch_thread"),
        [ir.StringImm("blockIdx.x"), ir.IntImm("int32", 1)],
        [bx],
        ir.DictAttrs({}),
        ir.SeqStmt([]),
        [],
    )
    func = tirx.Function([], ir.SeqStmt([region]), None, ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm_tirx.IRModule({"main": func})

    after = transform.AscendRemoveNoOp()(mod)["main"]

    assert isinstance(after.body, ir.SeqStmt) and len(after.body.seq) == 1
    assert isinstance(after.body.seq[0], ir.RegionStmt)
    assert after.body.seq[0].op.same_as(ir.Op.get("tirx.launch_thread"))


def test_ascend_remove_no_op_removes_chained_dead_allocations():
    """Fixpoint loop must continue past iteration 2 to drop newly dead allocations."""
    a = tirx.Var("a", tirx.TensorType((1,), "float32", "local.var"))
    b = tirx.Var("b", tirx.TensorType((1,), "float32", "local.var"))
    alloc_a = ir.Bind(a, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[a.ty], ty=a.ty))
    alloc_b = ir.Bind(b, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[b.ty], ty=b.ty))
    # First iteration drops b (write-only? No: self-store on b makes b dead,
    # and once a's only consumer is gone a becomes dead too).
    self_b = ir.TensorStore(b, [0], ir.TensorLoad(b, [0]))
    self_a = ir.TensorStore(a, [0], ir.TensorLoad(a, [0]))
    func = tirx.Function([], ir.SeqStmt([alloc_a, alloc_b, self_a, self_b]), None, ir.DictAttrs({"global_symbol": "main"}))
    mod = tvm_tirx.IRModule({"main": func})

    after = transform.AscendRemoveNoOp()(mod)["main"]

    assert isinstance(after.body, ir.SeqStmt) and len(after.body.seq) == 0


def test_ascend_remove_no_op_removes_numeric_self_store():
    @T.function(private=True)
    def before(a: T.Tensor((1,), "float32")):
        a[0] = a[0]

    mod = tvm_tirx.IRModule({"main": before})
    after = transform.AscendRemoveNoOp()(mod)["main"]

    assert isinstance(after.body, ir.SeqStmt) and len(after.body.seq) == 0


if __name__ == "__main__":
    tilelang.testing.main()
