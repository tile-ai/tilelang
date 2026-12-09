from __future__ import annotations

import tvm_ffi
from tvm_tirx.ir import For, ForKind, TensorLoad, TensorStore, Var
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass

from tilelang.utils.language import is_local


def _var_used_in_expr(expr, var: Var) -> bool:
    used = False

    def visit(node):
        nonlocal used
        if isinstance(node, Var) and node.same_as(var):
            used = True
            return tvm_ffi.VisitInterrupt(True)
        return None

    tvm_ffi.structural_walk(expr, visit)
    return used


def ParallelLocalIndexChecker():
    """Reject indexing a thread-private local tensor with a T.Parallel loop variable.

    Local tensors have no cross-thread ownership layout. A local access may
    appear inside a parallel loop when its index is independent of the parallel
    loop variables, for example a replicated scalar ``scale_local[0]``. For an
    indexed per-thread loop, use ``T.serial``, ``T.vectorized``, or ``T.unroll``;
    for distributed ownership, allocate a fragment instead.
    """

    def pass_fn(func: Function, mod, ctx):
        parallel_loop_stack: list[For] = []

        def check_indices(tensor: Var, indices) -> None:
            if not parallel_loop_stack or not is_local(tensor):
                return
            for loop in parallel_loop_stack:
                if any(_var_used_in_expr(index, loop.var) for index in indices):
                    raise ValueError(
                        "[Tilelang Semantic Check] "
                        f"Local buffer `{tensor.name}` is indexed by T.Parallel loop variable `{loop.var}`. "
                        "Local buffers are thread-private and do not participate in parallel layout inference. "
                        "Use T.serial/T.vectorized/T.unroll for per-thread local indexing, or T.alloc_fragment "
                        "when the indexed dimension should be distributed across threads."
                    )

        def on_for(op: For, visitor):
            is_parallel = op.kind == ForKind.PARALLEL
            if is_parallel:
                parallel_loop_stack.append(op)
            try:
                return visitor.default_visit(op)
            finally:
                if is_parallel:
                    parallel_loop_stack.pop()

        def on_load(op: TensorLoad, visitor):
            check_indices(op.source, op.indices)
            return visitor.default_visit(op)

        def on_store(op: TensorStore, visitor):
            check_indices(op.dest, op.indices)
            return visitor.default_visit(op)

        tvm_ffi.structural_visit(
            func.body,
            [
                (For, on_for),
                (TensorLoad, on_load),
                (TensorStore, on_store),
            ],
        )
        return func

    return function_pass(pass_fn, opt_level=0, name="tl.ParallelLocalIndexChecker")
