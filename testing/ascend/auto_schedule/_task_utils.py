"""Minimal task input shared by scheduling and latency tests."""

import tvm_ffi
import tvm_tirx as tvm
from tvm_tirx import ir, tirx

import tilelang.ascend.language as T
import tilelang.ascend.transform as ascend_transform
from tilelang.backend.target import determine_target


def _make_program(latency=None, ii=None):
    @T.prim_func
    def main(A: T.Tensor((16,), "float32"), B: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            temp = T.alloc_shared((16,), "float32")
            with T.Task(latency=latency, ii=ii):
                T.copy(A, temp)
            T.copy(temp, B)

    return main


def _bind_target(program):
    mod = tvm.IRModule.from_expr(program.with_attr("global_symbol", "main"))
    return tirx.transform.BindTarget(determine_target("ascend"))(mod)


def _materialize_schedule_units(mod):
    return ascend_transform.MaterializeScheduleUnits()(mod)


def _collect_task_metadata(mod):
    metadata = {"latency": [], "ii": [], "core_mask": []}

    def visit(node):
        if isinstance(node, ir.RegionStmt) and "tl.ascend_task" in node.attrs:
            task_meta = node.attrs["tl.ascend_task"]
            for key in metadata:
                if key in task_meta:
                    metadata[key].append(int(task_meta[key]))

    tvm_ffi.structural_walk(mod["main"].body, visit, order="post")
    return metadata


def _collect_schedule_units(mod):
    units = []

    def visit(node):
        if isinstance(node, ir.RegionStmt) and "tl.schedule_unit" in node.attrs:
            units.append(node)

    tvm_ffi.structural_walk(mod["main"].body, visit, order="post")
    return units
