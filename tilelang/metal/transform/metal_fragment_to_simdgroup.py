"""Rewrite local.fragment to metal.simdgroup for Metal GEMM accumulators.

On Metal (both Metal 3 and Metal 4), GEMM accumulators allocated as
``local.fragment`` are routed to the simdgroup GEMM path and must have their
scope rewritten to ``metal.simdgroup`` before layout inference.  Metal 4
cooperative-tensor GEMM targets shared/global or explicit
``metal.cooperative_tensor`` outputs, which are untouched by this pass.
"""

from __future__ import annotations

from functools import lru_cache

import tvm_ffi
from tvm_tirx import IRModule, tirx
from tvm_tirx.ir import Bind, Call, Evaluate, Op, Stmt, TensorLoad, Var
from tvm_tirx.tirx import Function, TensorType
from tvm_tirx.tirx.transform import function_pass


@lru_cache(maxsize=1)
def _get_gemm_ops():
    return frozenset({Op.get("tl.tileop.gemm")})


def _extract_buffer_var_from_region(region_call):
    if not isinstance(region_call, Call) or len(region_call.args) < 1:
        return None
    buf_load = region_call.args[0]
    if isinstance(buf_load, TensorLoad):
        return buf_load.source
    return None


def _collect_fragment_gemm_accum_vars(body: Stmt) -> set[Var]:
    accum_vars: set[Var] = set()
    gemm_ops = _get_gemm_ops()

    def _visitor(node):
        if isinstance(node, Evaluate) and isinstance(node.value, Call):
            call = node.value
            if call.op in gemm_ops and len(call.args) >= 3:
                var = _extract_buffer_var_from_region(call.args[2])
                if var is not None and tirx.is_tensor_var(var) and str(var.scope()) == "local.fragment":
                    accum_vars.add(var)

    tvm_ffi.structural_walk(body, _visitor, order="post")
    return accum_vars


def _rewrite_scope(body: Stmt, var_map: dict[Var, Var]) -> Stmt:
    alloc_tensor_op = Op.get("tirx.alloc_tensor")

    def on_bind(stmt: Bind, mutator):
        new_var = var_map.get(stmt.var)
        if new_var is None:
            return mutator.default_mutate(stmt)
        val = stmt.value
        if isinstance(val, Call) and val.op.same_as(alloc_tensor_op):
            new_args = [mutator.mutate(arg) for arg in val.args]
            new_val = Call(alloc_tensor_op, new_args, ty_args=[new_var.ty], attrs=val.attrs, loc=val.loc)
        else:
            new_val = mutator.mutate(val)
        return Bind(new_var, new_val, loc=stmt.loc)

    def on_var(var: Var, mutator):
        return var_map.get(var, var)

    return tvm_ffi.structural_mutate(
        body,
        [
            (Bind, on_bind),
            (Var, on_var),
        ],
    )


def _metal_fragment_to_simdgroup(func: Function, mod: IRModule, ctx) -> Function:
    target = func.attrs.get("target", None) if func.attrs else None
    if target is None or target.kind.name != "metal":
        return func

    accum_vars = _collect_fragment_gemm_accum_vars(func.body)
    if not accum_vars:
        return func

    var_map: dict[Var, Var] = {}
    for var in accum_vars:
        new_ty = TensorType(var.shape, var.dtype, scope="metal.simdgroup", align=var.ty.data_alignment)
        var_map[var] = Var(var.name, new_ty, loc=var.loc)

    return func.with_body(_rewrite_scope(func.body, var_map), loc=func.loc)


MetalFragmentToSimdgroup = function_pass(
    _metal_fragment_to_simdgroup,
    opt_level=0,
    name="tl.MetalFragmentToSimdgroup",
)

__all__ = ["MetalFragmentToSimdgroup"]
