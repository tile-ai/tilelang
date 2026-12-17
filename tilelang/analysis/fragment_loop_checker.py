from __future__ import annotations

import tvm_ffi
from tvm_tirx.ir import For, ForKind, IntImm, TensorLoad, TensorStore
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass

from tilelang.utils.language import is_fragment, unwrap_single_seq as _unwrap_single_seq, var_used_in_expr as _var_used_in_expr


def collect_fragment_accesses(statement) -> list[TensorLoad | TensorStore]:
    """
    Collect fragment accesses in the loop body.

    Args:
        statement: The TIR statement to analyze

    Returns:
        List of fragment tensor accesses in the loop body.
    """
    accesses: list[TensorLoad | TensorStore] = []

    def visit_access(node):
        if (isinstance(node, TensorLoad) and is_fragment(node.source)) or (isinstance(node, TensorStore) and is_fragment(node.dest)):
            accesses.append(node)

    tvm_ffi.structural_walk(statement, visit_access)
    return accesses


def FragmentLoopChecker():
    """
    When using T.Parallel over a local/fragment buffer, there are several restrictions
    to ensure that the parallelization is valid.

    1. The range of loop can not be symbolic.

    Returns:
        A function_pass that applies the check.
    """

    def pass_fn(func: Function, mod, ctx):
        loop_stack: list[For] = []

        def on_for(op: For, visitor):
            loop_stack.append(op)
            try:
                child = _unwrap_single_seq(op.body)
                if not isinstance(child, For):
                    accesses = collect_fragment_accesses(child)
                    loops_with_symbolic_ranges = [
                        loop
                        for loop in loop_stack
                        if loop.kind == ForKind.PARALLEL and not (isinstance(loop.begin, IntImm) and isinstance(loop.end, IntImm))
                    ]
                    for access in accesses:
                        for loop in loops_with_symbolic_ranges:
                            if any(_var_used_in_expr(index, loop.var) for index in access.indices):
                                raise ValueError(
                                    "[Tilelang Semantic Check] "
                                    f"Loop variable {loop.var} in a T.Parallel loop with symbolic range "
                                    f"(begin={loop.begin}, end={loop.end}) is used to index "
                                    "a fragment buffer, which is not allowed in Tilelang."
                                )
                return visitor.default_visit(op)
            finally:
                loop_stack.pop()

        tvm_ffi.structural_visit(func.body, (For, on_for))
        return func

    return function_pass(pass_fn, opt_level=0, name="tl.FragmentLoopChecker")
