import tilelang
import pytest
from tilelang.testing.ir import collect_nodes
from tvm_tirx import ir
from tvm_tirx.script import ir as I
from tvm_tirx.script import tirx as T


def test_unroll_decl_buffer_defs_are_fresh():
    @I.ir_module
    class Before:
        @T.function
        def main(A: T.Tensor((16,), "float32")):
            for i in T.unroll(2, annotations={"pragma_unroll_explicit": True}):
                A_flat = T.decl_tensor(A.data, ty_args=[T.Tensor((16,), "float32")])
                A_flat[0] = T.float32(i)

    after = tilelang.transform.UnrollLoop()(Before)
    body = after["main"].body

    decls = [stmt for stmt in body.seq if isinstance(stmt, ir.Bind) and isinstance(stmt.value, ir.Call) and stmt.value.op.name == "tirx.decl_tensor"]
    stores = [stmt for stmt in body.seq if isinstance(stmt, ir.TensorStore)]

    assert len(decls) == 2
    assert len(stores) == 2
    assert not decls[0].var.same_as(decls[1].var)
    assert decls[0].value.args[0].args[0].same_as(decls[1].value.args[0].args[0])
    assert stores[0].dest.same_as(decls[0].var)
    assert stores[1].dest.same_as(decls[1].var)


def test_unroll_explicit_loops_only():
    @I.ir_module
    class Before:
        @T.function
        def main(A: T.Tensor((4,), "int32")):
            for i in T.unroll(2, annotations={"pragma_unroll_explicit": True}):
                A[i] = i
            for j in T.unroll(2, annotations={"pragma_unroll_explicit": False}):
                A[j + 2] = j

    after = tilelang.transform.UnrollLoop()(Before)
    body = after["main"].body

    assert isinstance(body, ir.SeqStmt)
    assert isinstance(body.seq[0], ir.TensorStore)
    assert isinstance(body.seq[1], ir.TensorStore)
    assert isinstance(body.seq[2], ir.For)
    assert body.seq[2].kind == ir.ForKind.UNROLLED


def test_unroll_explicit_loops_preserves_dynamic_and_factor_loops():
    @I.ir_module
    class Before:
        @T.function
        def main(n: T.int32, A: T.Tensor((16,), "int32")):
            for i in T.unroll(2, annotations={"pragma_unroll_explicit": True}):
                A[i] = i
            for j in T.unroll(n):
                A[j] = j
            for k in T.unroll(8, annotations={"pragma_unroll_factor": 4}):
                A[k + 8] = k

    after = tilelang.transform.UnrollLoop()(Before)
    loops = collect_nodes(after["main"].body, ir.For)

    assert [loop.var.name for loop in loops] == ["j", "k"]
    assert loops[0].kind == ir.ForKind.UNROLLED
    assert int(loops[1].annotations["pragma_unroll_factor"]) == 4


def test_explicit_unroll_rejects_break_targeting_loop():
    @I.ir_module
    class Before:
        @T.function
        def main(A: T.Tensor((2,), "int32")):
            for i in T.unroll(2, annotations={"pragma_unroll_explicit": True}):
                A[i] = i
                if A[i] != 0:
                    T.evaluate(T.call_intrin("tl.loop_break", ty="handle"))

    with pytest.raises(ValueError, match="cannot be fully expanded"):
        tilelang.transform.UnrollLoop()(Before)


def test_non_explicit_unroll_allows_break():
    @I.ir_module
    class Before:
        @T.function
        def main(A: T.Tensor((2,), "int32")):
            for i in T.unroll(2):
                A[i] = i
                if A[i] != 0:
                    T.evaluate(T.call_intrin("tl.loop_break", ty="handle"))

    after = tilelang.transform.UnrollLoop()(Before)
    body = after["main"].body
    assert isinstance(body, ir.SeqStmt) and len(body.seq) == 1
    assert isinstance(body.seq[0], ir.For)
    assert body.seq[0].kind == ir.ForKind.UNROLLED


def test_explicit_unroll_allows_break_targeting_nested_loop():
    @I.ir_module
    class Before:
        @T.function
        def main(A: T.Tensor((4,), "int32")):
            for i in T.unroll(2, annotations={"pragma_unroll_explicit": True}):
                for j in T.serial(2):
                    A[i * 2 + j] = j
                    if A[i * 2 + j] != 0:
                        T.evaluate(T.call_intrin("tl.loop_break", ty="handle"))

    after = tilelang.transform.UnrollLoop()(Before)
    loops = collect_nodes(after["main"].body, ir.For)

    assert len(loops) == 2
    assert all(loop.kind == ir.ForKind.DEFAULT for loop in loops)


if __name__ == "__main__":
    test_unroll_decl_buffer_defs_are_fresh()
    test_unroll_explicit_loops_only()
    test_unroll_explicit_loops_preserves_dynamic_and_factor_loops()
