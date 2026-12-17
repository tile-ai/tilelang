from __future__ import annotations

import tvm_ffi
from tvm_tirx import ir, prim
from tvm_tirx.ir import Bind, FloatImm, IntImm, PrimType, SeqStmt, TensorStore, Var
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass

from tilelang.language.dtypes import is_bool_dtype, is_float_dtype


def HoistBroadcastValues():
    """
    TIRx Pass: HoistBroadcastValues.

    This pass scans the TIR for Broadcast operations involving immediate constants (IntImm, FloatImm).
    It extracts these constants into variables defined via Bind immediately preceding
    the statement where the broadcast occurs.
    """

    def pass_fn(func: Function, mod, ctx):
        hoist_enabled = False
        pending_defs: list[tuple[Var, IntImm | FloatImm]] = []

        def on_broadcast(op: prim.Broadcast, mutator):
            if hoist_enabled:
                if isinstance(op.value, (IntImm, FloatImm)):
                    val = mutator.mutate(op.value)
                    new_var = Var("broadcast_var", val.ty)
                    pending_defs.append((new_var, val))
                    return prim.Broadcast(new_var, op.lanes, loc=op.loc)
                if isinstance(op.value, prim.Cast) and isinstance(op.value.value, (IntImm, FloatImm)):
                    inner = op.value.value
                    target_ty = op.value.ty
                    if isinstance(target_ty, PrimType) and target_ty.dtype.lanes == 1:
                        if is_float_dtype(target_ty.dtype):
                            val = FloatImm(target_ty, float(inner.value), loc=op.value.loc)
                        elif is_bool_dtype(target_ty.dtype):
                            val = ir.const(bool(inner.value), target_ty, loc=op.value.loc)
                        else:
                            val = IntImm(target_ty, int(inner.value), loc=op.value.loc)
                        new_var = Var("broadcast_var", val.ty)
                        pending_defs.append((new_var, val))
                        return prim.Broadcast(new_var, op.lanes, loc=op.loc)
            return mutator.default_mutate(op)

        def on_tensor_store(op: TensorStore, mutator):
            nonlocal hoist_enabled, pending_defs
            saved_hoist = hoist_enabled
            saved_defs = pending_defs

            hoist_enabled = True
            pending_defs = []
            try:
                new_indices = [mutator.mutate(idx) for idx in op.indices]
                new_value = mutator.mutate(op.value)
                new_stmt = TensorStore(op.dest, new_indices, new_value, loc=op.loc)

                if pending_defs:
                    stmts = [Bind(var, val, loc=op.loc) for var, val in pending_defs]
                    stmts.append(new_stmt)
                    return SeqStmt(stmts, loc=op.loc)
                return new_stmt
            finally:
                hoist_enabled = saved_hoist
                pending_defs = saved_defs

        def on_bind(op: Bind, mutator):
            nonlocal hoist_enabled, pending_defs
            saved_hoist = hoist_enabled
            saved_defs = pending_defs

            hoist_enabled = True
            pending_defs = []
            try:
                new_value = mutator.mutate(op.value)
                new_stmt = Bind(op.var, new_value, loc=op.loc)

                if pending_defs:
                    stmts = [Bind(var, val, loc=op.loc) for var, val in pending_defs]
                    stmts.append(new_stmt)
                    return SeqStmt(stmts, loc=op.loc)
                return new_stmt
            finally:
                hoist_enabled = saved_hoist
                pending_defs = saved_defs

        new_body = tvm_ffi.structural_mutate(
            func.body,
            [
                (prim.Broadcast, on_broadcast),
                (TensorStore, on_tensor_store),
                (Bind, on_bind),
            ],
        )
        return func.with_body(new_body, loc=func.loc)

    return function_pass(pass_fn, opt_level=0, name="tl.HoistBroadcastValues")
