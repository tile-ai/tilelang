from __future__ import annotations

import tvm_ffi
from tvm_tirx import tirx
from tvm_tirx.ir import (
    Bind,
    Call,
    Evaluate,
    For,
    ForKind,
    IntImm,
    Op,
    RegionStmt,
    TensorLoad,
    TensorStore,
    Var,
)
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass

_VF_BLOCK_NAMES = ("SIMD_VF", "SIMT_VF")
_REGION_WRITE_ACCESS_MASK = 2
_BLOCK_NAME_ATTR = "tl.block_name"
_COPY_OP_NAMES = ("tl.tileop.ascend_copy", "tl.tileop.copy")


def _get_vf_block_name(stmt: RegionStmt) -> str | None:
    if not (isinstance(stmt.op, Op) and stmt.op.name == "tl.code_block"):
        return None
    if stmt.attrs is None:
        return None
    name = stmt.attrs.get(_BLOCK_NAME_ATTR)
    if name is None:
        return None
    name_str = str(name)
    return name_str if name_str in _VF_BLOCK_NAMES else None


def VFChecker():
    """Check VF block usage rules:
    - All T.Parallel loops must be inside SIMD_VF or SIMT_VF blocks.
    - Copy operations outside VF blocks must have matching source and destination dtypes.
    - SIMD_VF blocks must not access global memory.
    - Buffers allocated inside a VF block must not escape that VF scope.
    - local.var buffers allocated outside a VF block must not be modified inside it.
    """

    def pass_fn(func: Function, mod, ctx):
        inside_vf = False
        inside_simd_vf = False
        vf_scope_stack: list[tuple[RegionStmt, str]] = []
        vf_alloc_owners: dict[Var, tuple[RegionStmt, str, str]] = {}
        vf_local_vars: set[Var] = set()

        def check_vf_allocation_scope(tensor: Var) -> None:
            owner_info = vf_alloc_owners.get(tensor)
            if owner_info is None:
                return
            owner, owner_name, name = owner_info
            if any(owner.same_as(scope) for scope, _ in vf_scope_stack):
                return
            raise ValueError(
                "[TileLang Semantic Check] "
                f"Buffer '{name}' is allocated inside VF block "
                f"'{owner_name}' but accessed outside its allocation scope. "
                "Move the allocation before entering the VF block."
            )

        def check_vf_local_var_write(tensor: Var) -> None:
            if inside_vf and str(tensor.scope()) == "local.var" and tensor not in vf_local_vars:
                raise ValueError(
                    "[TileLang Semantic Check] "
                    f"local.var buffer '{tensor}' is modified "
                    "inside a SIMD_VF/SIMT_VF block but is defined outside the VF block. "
                    "This is not allowed because the variable would need pointer-type capture."
                )

        def check_copy(call: Call) -> None:
            if len(call.args) < 2:
                return
            src_region = call.args[0]
            dst_region = call.args[1]
            if not isinstance(src_region, Call) or not isinstance(dst_region, Call):
                return
            if not src_region.args or not dst_region.args:
                return
            src_load = src_region.args[0]
            dst_load = dst_region.args[0]
            if not isinstance(src_load, TensorLoad) or not isinstance(dst_load, TensorLoad):
                return
            src_buf = src_load.source
            dst_buf = dst_load.source
            check_vf_allocation_scope(src_buf)
            check_vf_allocation_scope(dst_buf)

            if not inside_vf and src_buf.dtype != dst_buf.dtype and str(src_buf.scope()) != "shared.l0c":
                raise ValueError(
                    "[TileLang Semantic Check] "
                    f"T.copy() from dtype '{src_buf.dtype}' to dtype '{dst_buf.dtype}' "
                    "outside a VF block is not allowed. "
                    "DMA copies cannot perform type casting — perform the cast "
                    "inside a VF block (T.SimdVF() or T.SimtVF()) instead."
                )

            if inside_simd_vf and (str(src_buf.scope()) == "global" or str(dst_buf.scope()) == "global"):
                raise ValueError(
                    "[TileLang Semantic Check] "
                    f"T.copy() involving global buffer '{src_buf.name}' -> '{dst_buf.name}' "
                    "inside a SIMD_VF block is not allowed. "
                    "SIMD_VF blocks cannot access global memory — move the copy "
                    "outside the SIMD_VF block."
                )

        def on_region(op: RegionStmt, visitor):
            nonlocal inside_vf, inside_simd_vf, vf_local_vars
            vf_name = _get_vf_block_name(op)
            if vf_name is not None:
                was_inside = inside_vf
                was_simd = inside_simd_vf
                saved_local_vars = vf_local_vars
                vf_local_vars = set()
                inside_vf = True
                inside_simd_vf = vf_name == "SIMD_VF"
                vf_scope_stack.append((op, vf_name))
                try:
                    return visitor.visit(op.body)
                finally:
                    vf_scope_stack.pop()
                    inside_vf = was_inside
                    inside_simd_vf = was_simd
                    vf_local_vars = saved_local_vars
            return visitor.default_visit(op)

        def on_bind(op: Bind, visitor):
            if inside_vf and tirx.is_tensor_var(op.var):
                val = op.value
                if isinstance(val, Call) and isinstance(val.op, Op) and val.op.name == "tirx.alloc_tensor":
                    owner, owner_name = vf_scope_stack[-1]
                    vf_alloc_owners[op.var] = (owner, owner_name, op.var.name)
                    if str(op.var.scope()) == "local.var":
                        vf_local_vars.add(op.var)
            return visitor.default_visit(op)

        def on_for(op: For, visitor):
            if op.kind == ForKind.PARALLEL and not inside_vf:
                raise ValueError(
                    "[TileLang Semantic Check] "
                    f"T.Parallel loop '{op.var.name}' must be inside a VF block "
                    "(T.SimdVF() or T.SimtVF()). "
                    "Parallel loops outside VF blocks are not supported on Ascend NPU."
                )
            return visitor.default_visit(op)

        def on_evaluate(op: Evaluate, visitor):
            call = op.value
            if isinstance(call, Call) and isinstance(call.op, Op) and call.op.name in _COPY_OP_NAMES:
                check_copy(call)
            return visitor.default_visit(op)

        def on_call(op: Call, visitor):
            if isinstance(op.op, Op) and op.op.name == "tl.region" and len(op.args) >= 2:
                buffer_load = op.args[0]
                access_mask = op.args[1]
                if (
                    isinstance(buffer_load, TensorLoad)
                    and isinstance(access_mask, IntImm)
                    and int(access_mask.value) & _REGION_WRITE_ACCESS_MASK
                ):
                    check_vf_local_var_write(buffer_load.source)
            return visitor.default_visit(op)

        def on_store(op: TensorStore, visitor):
            check_vf_allocation_scope(op.dest)
            check_vf_local_var_write(op.dest)
            if not inside_vf:
                value = op.value
                if isinstance(value, TensorLoad) and value.source.dtype != op.dest.dtype:
                    raise ValueError(
                        "[TileLang Semantic Check] "
                        f"Buffer store from dtype '{value.source.dtype}' to dtype '{op.dest.dtype}' "
                        "outside a VF block implies a type cast. "
                        "DMA copies cannot perform type casting — perform the cast "
                        "inside a VF block (T.SimdVF() or T.SimtVF()) instead."
                    )

            if inside_simd_vf and str(op.dest.scope()) == "global":
                raise ValueError(
                    "[TileLang Semantic Check] "
                    f"TensorStore to global buffer '{op.dest.name}' inside a SIMD_VF block "
                    "is not allowed. SIMD_VF blocks cannot access global memory — move the "
                    "store outside the SIMD_VF block."
                )
            return visitor.default_visit(op)

        def on_load(op: TensorLoad, visitor):
            check_vf_allocation_scope(op.source)
            if inside_simd_vf and str(op.source.scope()) == "global":
                raise ValueError(
                    "[TileLang Semantic Check] "
                    f"TensorLoad from global buffer '{op.source.name}' inside a SIMD_VF block "
                    "is not allowed. SIMD_VF blocks cannot access global memory — move the "
                    "load outside the SIMD_VF block."
                )
            return visitor.default_visit(op)

        tvm_ffi.structural_visit(
            func.body,
            [
                (RegionStmt, on_region),
                (Bind, on_bind),
                (For, on_for),
                (Evaluate, on_evaluate),
                (Call, on_call),
                (TensorStore, on_store),
                (TensorLoad, on_load),
            ],
        )
        return func

    return function_pass(pass_fn, opt_level=0, name="tl.ascend.VFChecker")
