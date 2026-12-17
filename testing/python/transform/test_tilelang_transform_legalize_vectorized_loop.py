import pytest
import torch

import tvm_tirx
import tilelang as tl
import tilelang.language as T
import tilelang.testing
from tilelang.testing.ir import collect_nodes
from tvm_tirx import ir, prim


def vectorize_access_legalize(M: int = 64, N: int = 64):
    dtype = T.float32
    vec_len = 8

    @T.prim_func
    def main(
        A: T.Tensor((M, N, vec_len), dtype=T.float32),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            A_shared = T.alloc_shared((M, N, vec_len), dtype=dtype)
            tid = T.get_thread_binding()
            for j in T.serial(N):
                for v in T.vectorized(vec_len):
                    A_shared[tid, j, v] = A[tid, j, v]

    @T.prim_func
    def expected(
        A: T.Tensor((M, N, vec_len), dtype=T.float32),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            A_shared = T.alloc_shared((M, N, vec_len), dtype=dtype)
            tid = T.get_thread_binding()
            for j, v_2 in T.grid(M, vec_len // 4):
                for vec in T.vectorized(4):
                    A_shared[tid, j, v_2 * 4 + vec] = A[tid, j, v_2 * 4 + vec]

    return main, expected


def assert_vectorize_access(M: int = 64, N: int = 64):
    func, expected = vectorize_access_legalize(M, N)
    mod = tvm_tirx.IRModule({func.attrs["global_symbol"]: func})
    mod = tvm_tirx.tirx.transform.BindTarget(tvm_tirx.target.Target("cuda"))(mod)
    transformed = tl.transform.LegalizeVectorizedLoop()(mod)
    tvm_tirx.ir.assert_structural_equal(transformed["main"].body, expected.body, True)


def test_vectorize_access():
    assert_vectorize_access(64, 64)


@tilelang.testing.requires_cuda
def test_vectorized_nonzero_min_uses_aligned_vector_width():
    @T.prim_func
    def before(
        A: T.Tensor((8,), T.int32),
        B: T.Tensor((8,), T.int32),
    ):
        for value in T.vectorized(2, 6):
            B[value] = A[value] + 1

    @T.prim_func
    def expected(
        A: T.Tensor((8,), T.int32),
        B: T.Tensor((8,), T.int32),
    ):
        for value_outer in T.serial(2):
            for vec in T.vectorized(2):
                B[2 + (value_outer * 2 + vec)] = A[2 + (value_outer * 2 + vec)] + 1

    mod = tvm_tirx.IRModule.from_expr(before)
    mod = tvm_tirx.tirx.transform.BindTarget(tvm_tirx.target.Target("cuda"))(mod)
    transformed = tl.transform.LegalizeVectorizedLoop()(mod)
    tvm_tirx.ir.assert_structural_equal(transformed["before"].body, expected.body, True)


@tilelang.testing.requires_cuda
def test_vectorized_split_preserves_large_int64_extent():
    tir = tvm_tirx.tirx
    start, extent = 2, 1 << 32
    a = ir.Var("A", tir.TensorType((start + extent,), "int32"))
    i = ir.Var("i", "int64")
    body = ir.SeqStmt([ir.TensorStore(a, [i], ir.TensorLoad(a, [i]) + 1)])
    loop = ir.For(i, start, start + extent, ir.IntImm("int64", 1), ir.ForKind.VECTORIZED, body)
    func = tir.Function([a], ir.SeqStmt([loop])).with_attr("global_symbol", "main")
    mod = tvm_tirx.tirx.transform.BindTarget(tvm_tirx.target.Target("cuda"))(tvm_tirx.IRModule.from_expr(func))
    mod = tl.transform.LegalizeVectorizedLoop()(mod)
    loops = collect_nodes(mod["main"].body, ir.For)
    assert len(loops) == 2
    assert all(str(loop.var.ty) == "int64" for loop in loops)
    assert int(loops[0].end - loops[0].begin) * int(loops[1].end - loops[1].begin) == extent


def _guarded_cast_store(memory_guard):
    @T.prim_func
    def main(
        A: T.Tensor((512,), T.float32),
        Flags: T.Tensor((1,), T.int32),
        Out: T.Tensor((512,), T.bfloat16),
        n: T.int32,
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            local = T.alloc_local((16,), T.float32)
            for i in T.serial(16):
                local[i] = A[tx * 16 + i]
            for i in T.vectorized(16):
                if (Flags[0] if memory_guard else n) > 0:
                    Out[T.cast(tx * 16 + i, T.int64)] = local[i] / 2

    return main


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("memory_guard", [True, False])
def test_guarded_cast_store_vector_width(memory_guard):
    mod = tvm_tirx.IRModule.from_expr(_guarded_cast_store(memory_guard))
    mod = tvm_tirx.tirx.transform.BindTarget(tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100"}))(mod)
    mod = tl.transform.DecoupleTypeCast()(mod)
    mod = tl.transform.LegalizeVectorizedLoop()(mod)

    store_widths = []
    for node in collect_nodes(mod["main"].body, ir.For):
        if node.kind == ir.ForKind.VECTORIZED:
            for stmt in collect_nodes(node.body, ir.TensorStore):
                if stmt.dest.name == "Out":
                    store_widths.append(int(node.end - node.begin))

    # A memory guard prevents cast staging, so FP32 limits the width to eight.
    # A scalar guard permits staging and the BF16 copy should retain 16 lanes.
    # The int64 address cast must not restrict either data vector width.
    assert store_widths == [8 if memory_guard else 16]


def _conditional_store_with_int64_guard(kind, in_dtype, group_size, bind_condition=False):
    tir = tvm_tirx.tirx
    a = ir.Var("A", tir.TensorType((32,), in_dtype))
    out = ir.Var("Out", tir.TensorType((32,), "bfloat16"))
    local = ir.Var("local", tir.TensorType((32,), in_dtype, "local"))
    n = ir.Var("n", "int64")
    i = ir.Var("i", "int32")
    idx_expr = prim.Cast(ir.PrimType("int64"), i)
    cond_expr = idx_expr < n
    store_idx = i
    binds = []
    if bind_condition:
        idx_var = ir.Var("idx", "int64")
        cond_var = ir.Var("cond", "bool")
        binds = [ir.Bind(idx_var, idx_expr), ir.Bind(cond_var, idx_var < n)]
        cond_expr = cond_var
        store_idx = idx_var
    local_val = ir.TensorLoad(local, [i])
    value = prim.Cast(ir.PrimType("bfloat16"), local_val) if in_dtype != "bfloat16" else local_val
    other = -value
    if kind == "if":
        body = ir.SeqStmt(
            [ir.If(cond_expr, ir.SeqStmt([ir.TensorStore(out, [store_idx], value)]), ir.SeqStmt([ir.TensorStore(out, [store_idx], other)]))]
        )
    else:
        select = tir.if_then_else if kind == "if_then_else" else prim.Select
        body = ir.SeqStmt([ir.TensorStore(out, [store_idx], select(cond_expr, value, other))])
    if binds:
        body = ir.SeqStmt([*binds, *body.seq])
    copy_i = ir.Var("copy_i", "int32")
    copy = ir.For(copy_i, 0, 32, 1, ir.ForKind.DEFAULT, ir.SeqStmt([ir.TensorStore(local, [copy_i], ir.TensorLoad(a, [copy_i]))]))
    loop = ir.For(i, 0, 32, 1, ir.ForKind.VECTORIZED, body)
    alloc_local = ir.Bind(local, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ty_args=[local.ty]))
    assume = ir.Evaluate(ir.Call(ir.Op.get("tirx.assume_always"), [n % group_size == 0], ty=ir.PrimType("void")))
    return tir.Function([a, out, n], ir.SeqStmt([assume, alloc_local, copy, loop])).with_attr("global_symbol", "main")


@pytest.mark.parametrize("bind_condition", [False, True])
@pytest.mark.parametrize("kind", ["if", "if_then_else", "select"])
@pytest.mark.parametrize("in_dtype,group_size,width", [("bfloat16", 16, 16), ("bfloat16", 8, 8), ("float32", 16, 8)])
def test_uniform_int64_guard_preserves_data_vector_width(kind, in_dtype, group_size, width, bind_condition):
    func = _conditional_store_with_int64_guard(kind, in_dtype, group_size, bind_condition=bind_condition)
    mod = tvm_tirx.IRModule.from_expr(func)
    mod = tvm_tirx.tirx.transform.BindTarget(tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100"}))(mod)
    if in_dtype == "bfloat16":
        mod = tl.transform.DecoupleTypeCast()(mod)
    mod = tl.transform.LegalizeVectorizedLoop()(mod)
    widths = [int(node.end - node.begin) for node in collect_nodes(mod["main"].body, ir.For) if node.kind == ir.ForKind.VECTORIZED]
    # The condition is uniform only within group_size lanes. Its int64 cast
    # stays scalar, while an FP32 cast in either branch still limits data lanes.
    assert widths == [width]


def test_vector_predicate_keeps_condition_cast_constraint():
    if "ascend" not in tvm_tirx.target.Target.list_kinds():
        pytest.skip("Ascend target is not enabled")
    func = _conditional_store_with_int64_guard("select", "bfloat16", 16)
    mod = tvm_tirx.IRModule.from_expr(func)
    mod = tvm_tirx.tirx.transform.BindTarget(tvm_tirx.target.Target({"kind": "ascend", "max_vector_bits": 256}))(mod)
    mod = tl.transform.LegalizeVectorizedLoop()(mod)
    widths = [int(node.end - node.begin) for node in collect_nodes(mod["main"].body, ir.For) if node.kind == ir.ForKind.VECTORIZED]
    # A target with lane-wise predicates can vectorize the condition itself.
    assert widths == [4]


@pytest.mark.parametrize("rbits_group", [1, 4, 16])
def test_condition_cast_preserves_rbits_grouping(rbits_group):
    tir = tvm_tirx.tirx
    a = ir.Var("A", tir.TensorType((16,), "bfloat16"))
    out = ir.Var("Out", tir.TensorType((16,), "bfloat16"))
    i = ir.Var("i", "int32")
    value = ir.Var("value", "float32")
    rounded = ir.Call(
        ir.Op.get("tl.cast"),
        [value, prim.Cast(ir.PrimType("uint32"), i // rbits_group)],
        attrs=ir.DictAttrs({"round": "rs"}),
        ty=ir.PrimType("bfloat16"),
    )
    body = ir.SeqStmt([ir.If(rounded > ir.const(0, "bfloat16"), ir.SeqStmt([ir.TensorStore(out, [i], ir.TensorLoad(a, [i]))]), None)])
    func = tir.Function([a, out, value], ir.SeqStmt([ir.For(i, 0, 16, 1, ir.ForKind.VECTORIZED, body)])).with_attr("global_symbol", "main")
    mod = tvm_tirx.IRModule.from_expr(func)
    mod = tvm_tirx.tirx.transform.BindTarget(tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a"}))(mod)
    mod = tl.transform.LegalizeVectorizedLoop()(mod)
    widths = [int(node.end - node.begin) for node in collect_nodes(mod["main"].body, ir.For) if node.kind == ir.ForKind.VECTORIZED]
    # A scalar data operand does not make lane-dependent rounding bits uniform.
    assert (max(widths) if widths else 1) == rbits_group


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(10)
def test_memory_guarded_cast_store_cuda():
    kernel = tl.compile(_guarded_cast_store(True), target={"kind": "cuda", "arch": "sm_100"})
    a = torch.arange(512, device="cuda", dtype=torch.float32)
    flags = torch.zeros((1,), device="cuda", dtype=torch.int32)
    out = torch.full((512,), -1, device="cuda", dtype=torch.bfloat16)
    expected = out.clone()

    kernel(a, flags, out, 1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    flags.fill_(1)
    kernel(a, flags, out, 1)
    torch.testing.assert_close(out, (a / 2).to(torch.bfloat16), rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
