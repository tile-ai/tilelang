"""Disable software pipelining for loops with irregular exits.

A ``T.Pipelined`` loop whose body contains ``continue`` / ``break`` cannot be
software-pipelined: ``InjectSoftwarePipeline`` emits the stage-1 statements
of the last trip as an epilogue after the loop, and the loop exit goes with
them, producing CUDA that nvcc rejects (``a continue statement may only be
used within a loop``). Moving the exit back into the loop would not be
enough either: with ``num_stages=1`` a ``continue`` also skips the copy
issued for the next trip, and after an early ``break`` the epilogue would
still run the last trips.

This pass therefore strips the pipeline annotations (``num_stages``,
``tl_pipeline_order``, ``tl_pipeline_stage``) from any loop whose body
contains a loop exit targeting that loop, so ``PipelinePlanning`` leaves it
as a plain sequential loop and it compiles exactly like ``T.serial``.

A loop exit inside a *nested* loop targets that nested loop, so nested
``For`` / ``While`` bodies are not attributed to the loop being checked.
"""

from __future__ import annotations

import tvm_ffi
from tvm_tirx.ir import Break, Call, Continue, For, Stmt, While
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass

# Loop annotations consumed by PipelinePlanning to enable software
# pipelining. They are set by the frontend for T.Pipelined loops.
_PIPELINE_ANNOTATIONS = ("num_stages", "tl_pipeline_order", "tl_pipeline_stage")

# Op name suffixes of legacy loop-exit intrinsics.
_LOOP_EXIT_OP_SUFFIXES = ("continue_loop", "break_loop", "loop_break")


def _is_loop_exit_call(op: Call) -> bool:
    return hasattr(op.op, "name") and any(op.op.name.endswith(suffix) for suffix in _LOOP_EXIT_OP_SUFFIXES)


def _body_has_loop_exit(body: Stmt) -> bool:
    """Detect a continue/break that targets the loop being checked."""
    found = False

    def on_exit(node, visitor):
        nonlocal found
        found = True
        return tvm_ffi.VisitInterrupt(True)

    def on_call(node: Call, visitor):
        nonlocal found
        if _is_loop_exit_call(node):
            found = True
            return tvm_ffi.VisitInterrupt(True)
        return visitor.default_visit(node)

    def on_nested_loop(node, visitor):
        # A loop exit inside a nested loop targets that loop, not the loop
        # being checked. Prune recursion into nested loops.
        return None

    tvm_ffi.structural_visit(
        body,
        [
            (Break, on_exit),
            (Continue, on_exit),
            (Call, on_call),
            (For, on_nested_loop),
            (While, on_nested_loop),
        ],
    )
    return found


def DisablePipelineForIrregularLoop():
    """Create a TIRx pass that disables software pipelining for irregular loops.

    Loops whose body contains ``continue`` / ``break`` targeting the loop
    itself lose their pipeline annotations and are lowered as plain
    sequential loops, instead of producing invalid CUDA with a loop exit in
    the software-pipeline epilogue.

    Returns:
        A TIRx Function pass.
    """

    def pass_fn(func: Function, mod, ctx) -> Function:
        def on_for(op: For, mutator) -> Stmt:
            # Recurse first so nested pipelined loops are handled as well.
            new_body = mutator.mutate(op.body)
            if not _body_has_loop_exit(new_body):
                if new_body.same_as(op.body):
                    return op
                return For(op.var, op.begin, op.end, op.step, op.kind, new_body, op.annotations, loc=op.loc)
            if not op.annotations or not any(key in op.annotations for key in _PIPELINE_ANNOTATIONS):
                if new_body.same_as(op.body):
                    return op
                return For(op.var, op.begin, op.end, op.step, op.kind, new_body, op.annotations, loc=op.loc)
            annotations = {key: value for key, value in op.annotations.items() if key not in _PIPELINE_ANNOTATIONS}
            return For(op.var, op.begin, op.end, op.step, op.kind, new_body, annotations, loc=op.loc)

        new_body = tvm_ffi.structural_mutate(func.body, (For, on_for))
        return func.with_body(new_body, loc=func.loc)

    return function_pass(pass_fn, opt_level=0, name="tl.DisablePipelineForIrregularLoop")
