import tvm_tirx
import tilelang as tl
import tilelang.testing
import tilelang.language as T


@T.prim_func
def negative_index_before(A: T.Tensor((16,), T.float32), B: T.Tensor((16,), T.float32)):
    T.func_attr({"tirx.noalias": True})
    B[0] = A[T.int32(-1)]


@T.prim_func
def negative_index_expected(A: T.Tensor((16,), T.float32), B: T.Tensor((16,), T.float32)):
    T.func_attr({"tirx.noalias": True})
    B[0] = A[T.int32(15)]


@T.prim_func
def negative_index_loop_before(A: T.Tensor((16,), T.float32), B: T.Tensor((4,), T.float32)):
    T.func_attr({"tirx.noalias": True})
    for i in T.serial(4):
        B[i] = A[-i - 1]


@T.prim_func
def negative_index_loop_expected(A: T.Tensor((16,), T.float32), B: T.Tensor((4,), T.float32)):
    T.func_attr({"tirx.noalias": True})
    for i in T.serial(4):
        B[i] = A[15 - i]


@T.prim_func
def negative_index_symbolic_before(shift: T.int32, A: T.Tensor((16,), T.float32), B: T.Tensor((16,), T.float32)):
    T.func_attr({"tirx.noalias": True})
    for i in T.serial(16):
        B[i] = A[shift + i]


def test_legalize_negative_index_scalar():
    mod = tvm_tirx.IRModule.from_expr(negative_index_before.with_attr("global_symbol", "main"))
    transformed = tl.transform.LegalizeNegativeIndex()(mod)
    tvm_tirx.ir.assert_structural_equal(transformed["main"], negative_index_expected.with_attr("global_symbol", "main"))


def test_legalize_negative_index_affine_expr():
    mod = tvm_tirx.IRModule.from_expr(negative_index_loop_before.with_attr("global_symbol", "main"))
    transformed = tl.transform.LegalizeNegativeIndex()(mod)
    tvm_tirx.ir.assert_structural_equal(transformed["main"], negative_index_loop_expected.with_attr("global_symbol", "main"))


def test_legalize_negative_index_symbolic_passthrough():
    mod = tvm_tirx.IRModule.from_expr(negative_index_symbolic_before.with_attr("global_symbol", "main"))
    transformed = tl.transform.LegalizeNegativeIndex()(mod)
    tvm_tirx.ir.assert_structural_equal(transformed["main"], negative_index_symbolic_before.with_attr("global_symbol", "main"))


if __name__ == "__main__":
    tilelang.testing.main()
