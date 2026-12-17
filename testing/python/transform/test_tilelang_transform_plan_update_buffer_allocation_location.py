import tilelang as tl
import tilelang.language as T
import tilelang.testing
import tvm_tirx
from tilelang.cuda.pipeline import CUDAPassPipelineBodyPrologue
from tilelang.testing.ir import collect_nodes
from tvm_tirx import ir


def _apply_plan_update(func: tvm_tirx.tirx.Function) -> tvm_tirx.IRModule:
    target = tvm_tirx.target.Target("cuda")
    mod = tvm_tirx.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm_tirx.tirx.transform.BindTarget(target)(mod)
    mod = CUDAPassPipelineBodyPrologue(mod, target)
    mod = tl.cuda.transform.LowerSharedTmem()(mod)
    mod = tl.transform.IfStmtBinding()(mod)
    mod = tl.transform.PlanAndUpdateBufferAllocationLocation()(mod)
    return mod


def _find_region(stmt: ir.Stmt, block_name: str) -> ir.RegionStmt:
    root_op = ir.Op.get("tl.kernel_root")
    regions = [
        node
        for node in collect_nodes(stmt, ir.RegionStmt)
        if node.op.same_as(root_op) and node.attrs and str(node.attrs.get("tl.block_name", "")) == block_name
    ]
    assert len(regions) == 1, f"Expected exactly one region named {block_name}, got {len(regions)}"
    return regions[0]


def _find_first_for(stmt: ir.Stmt) -> ir.For:
    loops = collect_nodes(stmt, ir.For)
    assert loops, "Expected at least one loop"
    return loops[0]


def _local_var_names(stmts) -> set[str]:
    alloc_op = ir.Op.get("tirx.alloc_tensor")
    return {
        node.var.name
        for node in stmts
        if isinstance(node, ir.Bind)
        and isinstance(node.value, ir.Call)
        and node.value.op.same_as(alloc_op)
        and str(node.var.ty.scope) == "local.var"
    }


@tilelang.testing.requires_cuda
def test_plan_update_keeps_loop_header_local_var_outside_loop_body():
    @T.prim_func
    def func(x: T.Tensor((256,), "int64")):
        with T.Kernel(256, threads=128):
            a, b = T.alloc_var(T.int), T.alloc_var(T.int)
            T.fill(x[a:b], 0)

    mod = _apply_plan_update(func)
    main = mod["main"]

    tilelang_root = _find_region(main.body, "tilelang_root")
    root_local_vars = _local_var_names(tilelang_root.body.seq)
    assert {"a", "b"} <= root_local_vars

    loop = _find_first_for(main.body)
    loop_body_local_vars = _local_var_names(collect_nodes(loop.body, ir.Bind))
    assert "b" not in loop_body_local_vars


if __name__ == "__main__":
    tilelang.testing.main()
