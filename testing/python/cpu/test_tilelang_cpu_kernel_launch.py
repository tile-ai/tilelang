"""CPU launch validation and metadata lowering."""

import pytest
import tvm_ffi

import tilelang
import tilelang.cpu.language as T
import tvm_tirx
from tvm_tirx import ir


def _nodes(func, kind):
    nodes = []
    tvm_ffi.structural_walk(func.body, (kind, nodes.append), order="post")
    return nodes


@pytest.mark.parametrize("count", [0, -1, True, 1.5, "4"])
def test_cpu_num_threads_validation(count):
    with pytest.raises(ValueError, match="cpu_num_threads must be a positive integer"):

        @T.prim_func
        def main(A: T.Tensor((2,), T.int32)):
            with T.Kernel(2, cpu_num_threads=count) as bx:
                A[bx] = 1


@pytest.mark.parametrize("parallel", [False, True])
def test_cpu_launch_thread_count_is_per_kernel(parallel):
    @T.prim_func
    def main(A: T.Tensor((8,), T.int32)):
        with T.Kernel(2, 2, cpu_num_threads=3) as (bx, by):
            A[bx * 2 + by] = 1
        with T.Kernel(2, 2, cpu_num_threads=5) as (bx, by):
            A[4 + bx * 2 + by] = 2

    kernel_root_op = ir.Op.get("tl.kernel_root")
    grid_launch_op = ir.Op.get("tl.grid_launch")
    blocks = [block for block in _nodes(main, ir.RegionStmt) if block.op == kernel_root_op and "tl.cpu_num_threads" in block.attrs]
    assert sorted(int(block.attrs["tl.cpu_num_threads"]) for block in blocks) == [3, 5]
    assert all("tl.cpu_num_threads" not in loop.annotations for loop in _nodes(main, ir.For))

    mod = tvm_tirx.IRModule.from_expr(main)
    with tvm_tirx.transform.PassContext(config={"tl.cpu_parallel": parallel}):
        prepared = tilelang.cpu.transform.LowerCPUKernelLaunch()(mod)
        materialized = tilelang.transform.MaterializeKernelLaunch(lower_thread_binding=False)(prepared)
        lowered = tilelang.transform.LowerOpaqueBlock()(materialized)
    result = prepared["main"]
    launches = [r for r in _nodes(result, ir.RegionStmt) if r.op == grid_launch_op]
    assert len(launches) == 4
    outer = [r for r in launches if str(r.args[0].value) == "blockIdx.x"]
    inner = [r for r in launches if str(r.args[0].value) == "blockIdx.y"]
    assert sorted(int(r.attrs["tl.cpu_num_threads"]) for r in outer) == [3, 5]
    assert all("tl.cpu_num_threads" not in r.attrs for r in inner)
    assert all("tl.cpu_num_threads" not in block.attrs for block in _nodes(result, ir.RegionStmt) if block.op == kernel_root_op)
    if parallel:
        assert all(int(r.attrs["tl.cpu_grid_dim"]) == 0 for r in outer)
        assert all(int(r.attrs["tl.cpu_grid_dim"]) == 1 for r in inner)
    else:
        assert all("tl.cpu_grid_dim" not in r.attrs for r in launches)

    for original, serial in zip(launches, _nodes(lowered["main"], ir.For), strict=True):
        assert serial.kind == ir.ForKind.DEFAULT
        assert serial.var.same_as(original.body_params[0])
        orig_annos = {k: v for k, v in original.attrs.items() if k != "thread_tag"}
        tvm_tirx.ir.assert_structural_equal(orig_annos, dict(serial.annotations))


def test_cpu_launch_marks_only_grid_loops():
    @T.prim_func
    def main(A: T.Tensor((48,), T.int32)):
        with T.Kernel(2, 3, 4) as (bx, by, bz):
            for i in T.serial(2):
                A[((bx * 3 + by) * 4 + bz) * 2 + i] = 1

    with tvm_tirx.transform.PassContext(config={"tl.cpu_parallel": True}):
        prepared = tilelang.cpu.transform.LowerCPUKernelLaunch()(tvm_tirx.IRModule.from_expr(main))
        materialized = tilelang.transform.MaterializeKernelLaunch(lower_thread_binding=False)(prepared)
    grid_launch_op = ir.Op.get("tl.grid_launch")
    launches = [r for r in _nodes(prepared["main"], ir.RegionStmt) if r.op == grid_launch_op]
    grid = {str(r.args[0].value): r for r in launches}
    assert [int(grid[f"blockIdx.{axis}"].attrs["tl.cpu_grid_dim"]) for axis in "xyz"] == [0, 1, 2]
    assert all("tl.cpu_grid_dim" not in loop.annotations for loop in _nodes(prepared["main"], ir.For))
    serial = _nodes(materialized["main"], ir.For)
    assert sorted(int(loop.annotations["tl.cpu_grid_dim"]) for loop in serial if "tl.cpu_grid_dim" in loop.annotations) == [0, 1, 2]
    assert sum("tl.cpu_grid_dim" not in loop.annotations for loop in serial) == 1


def test_cpu_launch_without_thread_count_is_unchanged():
    @T.prim_func
    def main(A: T.Tensor((2,), T.int32)):
        with T.Kernel(2) as bx:
            A[bx] = 1

    result = tilelang.cpu.transform.LowerCPUKernelLaunch()(tvm_tirx.IRModule.from_expr(main))["main"]
    tvm_tirx.ir.assert_structural_equal(main, result)
