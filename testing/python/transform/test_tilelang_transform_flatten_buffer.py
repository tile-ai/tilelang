import tilelang
import tilelang.testing
from tilelang import tvm
import tilelang.language as T


def _collect_tvm_access_ptr_offsets(func: tvm.tirx.PrimFunc):
    offsets = []

    def _visit(node):
        if isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op) and str(node.op.name) == "tirx.tvm_access_ptr":
            offsets.append(node.args[2])

    tvm.tirx.stmt_functor.post_order_visit(func.body, _visit)
    return offsets


def test_flatten_buffer_promotes_tvm_access_ptr_offset_to_int64():
    @T.prim_func
    def before(A: T.Buffer((1,), "float16")):
        for i in T.serial(1 << 30):
            T.evaluate(
                T.tvm_access_ptr(
                    T.type_annotation(T.float16),
                    A.data,
                    i * 4,
                    1,
                    1,
                )
            )

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    before_offsets = _collect_tvm_access_ptr_offsets(mod["main"])
    assert len(before_offsets) == 1
    assert str(before_offsets[0].dtype) == "int32"

    mod = tilelang.transform.FlattenBuffer()(mod)
    after_offsets = _collect_tvm_access_ptr_offsets(mod["main"])
    assert len(after_offsets) == 1
    assert str(after_offsets[0].dtype) == "int64"


def test_flatten_buffer_keeps_safe_tvm_access_ptr_offset_int32():
    @T.prim_func
    def before(A: T.Buffer((1,), "float16")):
        for i in T.serial(1 << 20):
            T.evaluate(
                T.tvm_access_ptr(
                    T.type_annotation(T.float16),
                    A.data,
                    i * 2,
                    1,
                    1,
                )
            )

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    before_offsets = _collect_tvm_access_ptr_offsets(mod["main"])
    assert len(before_offsets) == 1
    assert str(before_offsets[0].dtype) == "int32"

    mod = tilelang.transform.FlattenBuffer()(mod)
    after_offsets = _collect_tvm_access_ptr_offsets(mod["main"])
    assert len(after_offsets) == 1
    assert str(after_offsets[0].dtype) == "int32"


def _collect_buffer_store_indices(func: tvm.tirx.PrimFunc):
    indices = []

    def _visit(node):
        if isinstance(node, tvm.tirx.BufferStore):
            indices.append(node.indices[0])

    tvm.tirx.stmt_functor.post_order_visit(func.body, _visit)
    return indices


def test_flatten_buffer_constant_index_above_int32_is_not_wrapped():
    # (70000 - 1) * 70000 + (70000 - 1) = 4899999999 does not fit in int32.
    @T.prim_func
    def before(B: T.Buffer((70000, 70000), "int8")):
        B[69999, 69999] = T.int8(1)
        for j in T.serial(4):
            B[69999, j] = T.int8(1)
        B[1, 1] = T.int8(1)

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.FlattenBuffer()(mod)
    const_idx, loop_idx, small_idx = _collect_buffer_store_indices(mod["main"])
    assert str(const_idx.dtype) == "int64"
    assert int(const_idx) == 4899999999
    assert str(loop_idx.dtype) == "int64"
    assert "4899930000" in str(loop_idx)
    assert str(small_idx.dtype) == "int32"
    assert int(small_idx) == 70001


def test_flatten_buffer_constant_index_wrapping_to_int32_max():
    # 49151 * 131072 + 131071 = 6442450943 wraps to exactly INT32_MAX in int32.
    @T.prim_func
    def before(B: T.Buffer((65536, 131072), "int8")):
        B[49151, 131071] = T.int8(1)

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.FlattenBuffer()(mod)
    (idx,) = _collect_buffer_store_indices(mod["main"])
    assert str(idx.dtype) == "int64"
    assert int(idx) == 6442450943


def test_flatten_buffer_constant_index_with_int64_elem_offset():
    # The index product is computed in int32 even though elem_offset is int64.
    @T.prim_func
    def before(A: T.Buffer((70000, 70000), "int8")):
        B = T.decl_buffer((70000, 70000), "int8", data=A.data, elem_offset=T.int64(1))
        B[69999, 69999] = T.int8(1)

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.FlattenBuffer()(mod)
    (idx,) = _collect_buffer_store_indices(mod["main"])
    assert str(idx.dtype) == "int64"
    assert int(idx) == 4900000000


def test_flatten_buffer_constant_index_with_mixed_dtype_shape():
    # The leading int32 dims are multiplied in int32 before the int64 dim.
    @T.prim_func
    def before(A: T.Buffer((70000 * 70000 * 2,), "int8")):
        B = T.decl_buffer((T.int32(70000), T.int32(70000), T.int64(2)), "int8", data=A.data)
        B[69999, 69999, 1] = T.int8(1)

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.FlattenBuffer()(mod)
    (idx,) = _collect_buffer_store_indices(mod["main"])
    assert str(idx.dtype) == "int64"
    assert int(idx) == 2 * 70000 * 70000 - 1


def test_flatten_buffer_promotes_int32_elem_offset():
    @T.prim_func
    def before(A: T.Buffer((70000, 70000), "int8"), row: T.int32):
        B = T.decl_buffer((4,), "int8", data=A.data, elem_offset=row * 70000)
        B[0] = T.int8(1)
        C = T.decl_buffer((4,), "int8", data=A.data, elem_offset=T.if_then_else(row > 0, row * 70000, 0))
        C[0] = T.int8(1)

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.FlattenBuffer()(mod)
    row = mod["main"].params[1]
    for idx in _collect_buffer_store_indices(mod["main"]):
        assert str(idx.dtype) == "int64"
        # The row offset must be computed in int64, not wrapped in int32 and then widened.
        last_row = tvm.tirx.stmt_functor.substitute(idx, {row: tvm.tirx.IntImm("int32", 69999)})
        assert int(tvm.arith.Analyzer().simplify(last_row)) == 69999 * 70000


if __name__ == "__main__":
    tilelang.testing.main()
