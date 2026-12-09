"""Mark host-side Metal kernel calls for MPS synchronization."""

from __future__ import annotations

import tvm_ffi
from tvm_tirx.ir import Call, DictAttrs, Evaluate, Op, RegionStmt, SeqStmt
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass


"""
Transformation pass to mark host-side kernel calls for Metal/MPS synchronization.

To execute TVM-generated Metal kernels within a PyTorch environment, the TVM runtime
must utilize PyTorch's active Metal command buffer (MPS). This ensures correct
execution ordering and memory consistency between PyTorch operators and TVM kernels.

This pass identifies calls to `tirx.call_packed_lowered` occurring within a
`tirx.compute_scope` region and wraps them with a `metal_context` code block. This
signals the downstream host C codegen to inject specific runtime logic that:
1. Retrieves the current command buffer from `torch::mps`.
2. Passes this stream to the TVM runtime before the kernel executes.
"""


def MarkHostMetalContext():
    def pass_fn(func: Function, mod, ctx):
        call_packed_lowered_op = Op.get("tirx.call_packed_lowered")
        compute_scope_op = Op.get("tirx.compute_scope")
        code_block_op = Op.get("tl.code_block")
        is_in_compute_scope = False

        def on_region(stmt: RegionStmt, mutator):
            nonlocal is_in_compute_scope
            if stmt.op.same_as(compute_scope_op):
                assert not is_in_compute_scope
                old_value, is_in_compute_scope = is_in_compute_scope, True
                try:
                    return mutator.mutate(stmt.body)
                finally:
                    is_in_compute_scope = old_value
            return mutator.default_mutate(stmt)

        def on_evaluate(op: Evaluate, mutator):
            if is_in_compute_scope and isinstance(op.value, Call) and op.value.op.same_as(call_packed_lowered_op):
                return RegionStmt(
                    code_block_op,
                    [],
                    [],
                    DictAttrs({"metal_context": ""}),
                    SeqStmt([op], loc=op.loc),
                    loc=op.loc,
                )
            return op

        new_body = tvm_ffi.structural_mutate(
            func.body,
            [
                (RegionStmt, on_region),
                (Evaluate, on_evaluate),
            ],
        )
        return func.with_body(new_body, loc=func.loc)

    return function_pass(pass_fn, opt_level=0, name="tl.MarkHostMetalContext")


__all__ = ["MarkHostMetalContext"]
