import tvm_ffi
import tvm_tirx as tvm
from tvm_tirx import ir
from tvm_tirx.ir import Bind, Call, DictAttrs, Evaluate, For, ForKind, IntImm, Op, PtrType, SeqStmt, TensorStore, Var
from tvm_tirx.tirx import Function, Select, TensorType

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.utils.language import tensor_access_ptr


def test_simplify_inlines_bind_inside_nested_call_attrs():
    """tl.Simplify simplifies CallObj::attrs even when Call is nested inside compound PrimExprs."""
    simplify_pass = tvm_ffi.get_global_func("tl.transform.Simplify")(True)
    out_buf = Var("out", TensorType([IntImm("int32", 4)], ir.PrimType("int32"), tvm.runtime.MemoryScope("global")))
    dummy_op = Op.get("tirx.call_extern")
    xb = Var("xb", "int32")

    inner_call = Call(
        dummy_op,
        [ir.StringImm("inner")],
        DictAttrs({"k": Select(xb == IntImm("int32", 3), IntImm("int32", 5), IntImm("int32", 9))}),
        ty=ir.PrimType("int32"),
    )
    outer_call = Call(
        dummy_op,
        [ir.StringImm("outer")],
        DictAttrs({"nested_expr": inner_call + IntImm("int32", 2)}),
        ty=ir.PrimType("int32"),
    )
    loop_var = Var("i", "int32")
    loop = For(
        loop_var,
        IntImm("int32", 0),
        IntImm("int32", 2),
        IntImm("int32", 1),
        ForKind.DEFAULT,
        Evaluate(outer_call + IntImm("int32", 3)),
        {"loop_attr": inner_call + IntImm("int32", 4)},
    )
    func = Function(
        [out_buf],
        SeqStmt([Bind(xb, IntImm("int32", 3)), TensorStore(out_buf, [IntImm("int32", 0)], inner_call + IntImm("int32", 1)), loop]),
        ir.PrimType("void"),
        DictAttrs({"global_symbol": "f_nest"}),
    )
    simplified = str(simplify_pass(tvm.IRModule({"f_nest": func})))
    assert "xb" not in simplified
    assert "T.int32(5)" in simplified


@tilelang.testing.requires_cuda
def test_cuda_codegen_bind_ptr_void_tensor_access_ptr():
    """CUDA codegen emits valid void* bindings for unnarrowed Ptr(Void) from tensor_access_ptr."""
    import torch

    @T.prim_func
    def main(A: T.Tensor((4, 128), "float32"), B: T.Tensor((4, 128), "float32")):
        with T.Kernel(1, threads=128) as _:
            tx = T.get_thread_binding(0)
            s = T.alloc_shared((4, 128), "float32", scope="shared.dyn")
            ptr = tensor_access_ptr(s, "rw", offset=0)
            T.evaluate(ptr)
            B[0, tx] = A[0, tx]

    kernel = tilelang.compile(main, out_idx=[1], target="cuda")
    assert "void*" in kernel.get_kernel_source()
    a = torch.randn((4, 128), dtype=torch.float32, device="cuda")
    b = kernel(a)
    torch.testing.assert_close(b[0], a[0])


def test_c_and_c_host_codegen_bind_ptr_void():
    """C and C-host codegens emit valid void* bindings for Ptr(Void)."""
    ptr_i32_ty = PtrType(ir.PrimType("int32"), tvm.runtime.MemoryScope("global"))
    out_buf = Var("out", ptr_i32_ty)
    ptr_void_ty = PtrType(ir.PrimType("void"), tvm.runtime.MemoryScope("global"))
    p_var = Var("p_void", ptr_void_ty)
    c_ptr = Call(Op.get("tirx.call_extern"), [ir.StringImm("my_ptr_fn")], ty=ptr_void_ty)
    func = Function(
        [out_buf],
        SeqStmt([Bind(p_var, c_ptr), Evaluate(p_var)]),
        ir.PrimType("void"),
        DictAttrs({"global_symbol": "f_void_ptr", "target": tvm.target.Target("c")}),
    )
    mod = tvm.IRModule({"f_void_ptr": func})
    c_src = tvm_ffi.get_global_func("target.build.tilelang_c")(mod, tvm.target.Target("c")).inspect_source()
    h_src = tvm_ffi.get_global_func("target.build.tilelang_c_host")(mod, tvm.target.Target("c")).inspect_source()
    assert "void* p_void" in c_src
    assert "void* p_void" in h_src


if __name__ == "__main__":
    tilelang.testing.main()
