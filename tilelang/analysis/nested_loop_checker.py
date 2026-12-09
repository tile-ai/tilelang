from __future__ import annotations

import tvm_ffi
from tvm_tirx.ir import Call, For, ForKind, Op, SeqStmt
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass


def is_pipelined_for(op: For) -> bool:
    """Check if a for loop is pipelined."""
    if op.annotations is None:
        return False
    anno_keys = ("num_stages", "tl_pipeline_order", "tl_pipeline_stage")
    return any(key in op.annotations for key in anno_keys)


def is_tile_op(op: Call) -> bool:
    """Check if a call is a tile-op (must not appear inside T.Parallel).

    Per-iteration intrinsics like `tl.reducer_update` are plain builtins
    (no TLOpBuilder), so they pass this check by construction.
    """
    return isinstance(op.op, Op) and op.op.get_attr("TLOpBuilder") is not None


def _unwrap_single_seq(stmt):
    while isinstance(stmt, SeqStmt) and len(stmt.seq) == 1:
        stmt = stmt.seq[0]
    return stmt


def NestedLoopChecker():
    """
    User-friendly pass which identifies any invalid nested-loop pattern.

    We define the following rules:
    - (Rule 1) T.serial can be nested inside any other loop type without restriction.
    - (Rule 2) Consecutive T.Parallel nested loops are not allowed. Including any TileOp
      (T.copy, etc.) which has "parallel" behaviours is also forbidden.
      Only strict continuous Parallel loops are allowed.
    - (Rule 3) T.Pipelined inside a T.Parallel is forbidden.

    Returns:
        A function_pass that applies the check.
    """

    def pass_fn(func: Function, mod, ctx):
        in_parallel_context = False

        def on_for(op: For, visitor):
            nonlocal in_parallel_context
            if op.kind == ForKind.PARALLEL:
                child = _unwrap_single_seq(op.body)
                # Special case: continuous nested parallel loop is allowed.
                if isinstance(child, For) and child.kind == ForKind.PARALLEL:
                    return visitor.visit(child)

                if in_parallel_context:
                    raise ValueError(
                        "[Tilelang Semantic Check] Nested parallel loops are not allowed. Please check your loop structure."
                    )
                in_parallel_context = True
                try:
                    return visitor.default_visit(op)
                finally:
                    in_parallel_context = False
            elif is_pipelined_for(op):
                if in_parallel_context:
                    raise ValueError(
                        "[Tilelang Semantic Check] Pipelined loop cannot be nested inside a parallel loop. Please check your loop structure."
                    )
            return visitor.default_visit(op)

        def on_call(op: Call, visitor):
            if in_parallel_context and is_tile_op(op):
                raise ValueError(
                    f'[Tilelang Semantic Check] Only elementwise operations are allowed inside a parallel loop. Got a tile-op "{op.op}".'
                )
            return visitor.default_visit(op)

        tvm_ffi.structural_visit(
            func.body,
            [
                (For, on_for),
                (Call, on_call),
            ],
        )
        return func

    return function_pass(pass_fn, opt_level=0, name="tl.NestedLoopChecker")
