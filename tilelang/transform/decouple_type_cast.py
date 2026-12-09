"""
Decouple type cast vectorization constraints.

When a vectorized loop has mixed-precision operations between local and memory
tensors, the vectorization length would be constrained by the GCD of all
involved dtypes.

This pass decouples the constraints by inserting a local tensor as an
intermediate stage, allowing optimal vectorization for both computation and
memory access.

Mixed-precision is detected by the presence of Cast nodes (or ``tl.cast`` calls)
in the loop body.

The staging cast tensors together with the transformed loops are wrapped in a
``tl.lexical_alloc_scope`` region so their allocations stay lexically scoped to
the use site (see StorageRewrite) instead of being hoisted to the kernel entry.
"""

from __future__ import annotations

import tvm_ffi
from tvm_tirx import ir, sym, tirx
from tvm_tirx.ir import (
    Bind,
    Call,
    CallEffectKind,
    Evaluate,
    Expr,
    For,
    ForKind,
    If,
    IntImm,
    Op,
    RegionStmt,
    SeqStmt,
    Stmt,
    TensorLoad,
    TensorStore,
    Var,
)
from tvm_tirx.tirx import Cast, Function, Select, TensorType
from tvm_tirx.tirx.transform import function_pass

from tilelang.utils.language import (
    is_fragment,
    is_global,
    is_local,
    is_local_var,
    is_shared,
)

# Cache built-in Ops to avoid repeated lookups
_IF_THEN_ELSE_OP = Op.get("prim.if_then_else")
_ALLOC_TENSOR_OP = Op.get("tirx.alloc_tensor")


def is_local_buffer(tensor: Var) -> bool:
    """Check if a tensor variable is local/register-level."""
    if tensor is None or not tirx.is_tensor_var(tensor):
        return False
    return is_local(tensor) or is_fragment(tensor) or is_local_var(tensor)


def is_global_or_shared_buffer(tensor: Var) -> bool:
    """Check if a tensor variable is a global or shared tensor."""
    if tensor is None or not tirx.is_tensor_var(tensor):
        return False
    return is_global(tensor) or is_shared(tensor)


def _substitute_vars(node, var_map: dict[Var, Expr]):
    if not var_map:
        return node
    return tvm_ffi.structural_map(node, (Var, lambda v: var_map.get(v, v)))


def _unwrap_single_seq(stmt: Stmt) -> Stmt:
    while isinstance(stmt, SeqStmt) and len(stmt.seq) == 1:
        stmt = stmt.seq[0]
    return stmt


# ---------------------------------------------------------------------------
# Mixed-precision detection: check for Cast nodes in the statement tree
# ---------------------------------------------------------------------------


def _has_cast(stmt: Stmt) -> bool:
    """Check if a statement tree contains any Cast node outside of indices."""
    found = False

    def on_cast(op: Cast, visitor):
        nonlocal found
        found = True
        return tvm_ffi.VisitInterrupt(True)

    def on_if(op: If, visitor):
        res = visitor.visit(op.then_case)
        if res is not None:
            return res
        if op.else_case is not None and len(op.else_case.seq) > 0:
            return visitor.visit(op.else_case)
        return None

    def on_select(op: Select, visitor):
        res = visitor.visit(op.true_value)
        if res is not None:
            return res
        return visitor.visit(op.false_value)

    def on_call(op: Call, visitor):
        nonlocal found
        if isinstance(op.op, Op) and op.op.name == "tl.cast":
            found = True
            return tvm_ffi.VisitInterrupt(True)
        if op.op.same_as(_IF_THEN_ELSE_OP):
            res = visitor.visit(op.args[1])
            if res is not None:
                return res
            return visitor.visit(op.args[2])
        for arg in op.args:
            res = visitor.visit(arg)
            if res is not None:
                return res
        return None

    def on_store(op: TensorStore, visitor):
        return visitor.visit(op.value)

    def on_load(op: TensorLoad, visitor):
        return None

    tvm_ffi.structural_visit(
        stmt,
        [
            (Cast, on_cast),
            (If, on_if),
            (Select, on_select),
            (Call, on_call),
            (TensorStore, on_store),
            (TensorLoad, on_load),
        ],
    )
    return found


def _expr_depends_on_var(expr: Expr, var: Var) -> bool:
    """Check if an expression references the given Var."""
    found = False

    def visitor(node):
        nonlocal found
        if isinstance(node, Var) and node.same_as(var):
            found = True
            return tvm_ffi.VisitInterrupt(True)
        return None

    tvm_ffi.structural_walk(expr, visitor)
    return found


# ---------------------------------------------------------------------------
# Collection: gather all shared/global TensorStores and TensorLoads
# ---------------------------------------------------------------------------


def _collect_memory_accesses(stmt: Stmt, loop_var: Var) -> tuple[list[TensorStore], list[TensorLoad]]:
    """Collect shared/global TensorStore and TensorLoad nodes.

    Skips index expressions and branch conditions. Skips TensorLoads whose
    indices do not depend on ``loop_var`` (scalar broadcasts).
    """
    stores: list[TensorStore] = []
    loads: list[TensorLoad] = []

    def on_store(op: TensorStore, visitor):
        if is_global_or_shared_buffer(op.dest):
            stores.append(op)
        return visitor.visit(op.value)

    def on_load(op: TensorLoad, visitor):
        if is_global_or_shared_buffer(op.source) and any(_expr_depends_on_var(idx, loop_var) for idx in op.indices):
            loads.append(op)
        return None

    def on_if(op: If, visitor):
        visitor.visit(op.then_case)
        if op.else_case is not None and len(op.else_case.seq) > 0:
            visitor.visit(op.else_case)
        return None

    def on_select(op: Select, visitor):
        visitor.visit(op.true_value)
        visitor.visit(op.false_value)
        return None

    def on_call(op: Call, visitor):
        if op.op.same_as(_IF_THEN_ELSE_OP):
            visitor.visit(op.args[1])
            visitor.visit(op.args[2])
        else:
            for arg in op.args:
                visitor.visit(arg)
        return None

    tvm_ffi.structural_visit(
        stmt,
        [
            (TensorStore, on_store),
            (TensorLoad, on_load),
            (If, on_if),
            (Select, on_select),
            (Call, on_call),
        ],
    )
    return stores, loads


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


BindEnv = dict[Var, Expr]


def _substitute_bind_env(node, env: BindEnv):
    """Apply the current flat-Bind environment to a statement or expression."""
    result = node
    for var, replacement in env.items():
        result = _substitute_vars(result, {var: replacement})
    return result


def _is_tensor_bind(stmt: Bind) -> bool:
    if tirx.is_tensor_var(stmt.var):
        return True
    if isinstance(stmt.value, Call) and isinstance(stmt.value.op, Op) and stmt.value.op.same_as(_ALLOC_TENSOR_OP):
        return True
    return False


def _normalize_flat_binds(stmt: Stmt, env: BindEnv) -> Stmt | None:
    """Inline primitive flat Bind statements according to sequential dominance.

    Tensor allocation/declaration Binds are preserved untouched.
    """
    if isinstance(stmt, Bind):
        if _is_tensor_bind(stmt):
            return _substitute_bind_env(stmt, env)
        env[stmt.var] = _substitute_bind_env(stmt.value, env)
        return None

    if isinstance(stmt, SeqStmt):
        local_env = dict(env)
        result: list[Stmt] = []
        for child in stmt.seq:
            normalized = _normalize_flat_binds(child, local_env)
            if normalized is not None:
                result.append(normalized)
        if not result:
            return None
        return SeqStmt(result, loc=stmt.loc) if len(result) > 1 else result[0]

    if isinstance(stmt, If):
        condition = _substitute_bind_env(stmt.condition, env)
        then_case = _normalize_flat_binds(stmt.then_case, dict(env))
        has_else = stmt.else_case is not None and len(stmt.else_case.seq) > 0
        else_case = _normalize_flat_binds(stmt.else_case, dict(env)) if has_else else None
        normalized_else = None
        if has_else:
            normalized_else = else_case if else_case is not None else Evaluate(0, loc=stmt.loc)
        return If(
            condition,
            then_case if then_case is not None else Evaluate(0, loc=stmt.loc),
            normalized_else,
            loc=stmt.loc,
        )

    if isinstance(stmt, For):
        body = _normalize_flat_binds(stmt.body, dict(env))
        return For(
            stmt.var,
            _substitute_bind_env(stmt.begin, env),
            _substitute_bind_env(stmt.end, env),
            _substitute_bind_env(stmt.step, env),
            stmt.kind,
            body if body is not None else Evaluate(0, loc=stmt.loc),
            stmt.annotations,
            loc=stmt.loc,
        )

    return _substitute_bind_env(stmt, env)


def normalize_flat_binds(stmt: Stmt) -> Stmt:
    """Return ``stmt`` with dominating flat Bind values substituted into uses."""
    normalized = _normalize_flat_binds(stmt, {})
    return normalized if normalized is not None else stmt


def extract_if_condition(stmt: Stmt) -> tuple[Expr | None, Stmt]:
    """Combine leading guards without evaluating an inner guard eagerly."""
    condition: Expr | None = None
    cur = _unwrap_single_seq(stmt)
    while isinstance(cur, If) and (cur.else_case is None or len(cur.else_case.seq) == 0):
        condition = cur.condition if condition is None else tirx.if_then_else(condition, cur.condition, tirx.const(False, "bool"))
        cur = _unwrap_single_seq(cur.then_case)
    return condition, cur


def _can_repeat_condition(condition: Expr | None) -> bool:
    """Only repeat guards that cannot observe or modify mutable state."""
    if condition is None:
        return True
    pure = True

    def visit(node):
        nonlocal pure
        if isinstance(node, TensorLoad):
            pure = False
            return tvm_ffi.VisitInterrupt(False)
        if isinstance(node, Call):
            effect = node.op.get_attr("TCallEffectKind") if isinstance(node.op, Op) else None
            if effect is None or int(effect) > CallEffectKind.Pure.value:
                pure = False
                return tvm_ffi.VisitInterrupt(False)
        return None

    tvm_ffi.structural_walk(condition, visit)
    return pure


# Cast entry: (original tensor var, original indices, cast tensor var)
CastEntry = tuple[Var, list[Expr], Var]


def _buf_indices_match(
    buf_a: Var,
    indices_a: list[Expr],
    buf_b: Var,
    indices_b: list[Expr],
) -> bool:
    """Check if two (tensor, indices) pairs refer to the same access pattern."""
    if not buf_a.same_as(buf_b):
        return False
    if len(indices_a) != len(indices_b):
        return False
    return all(tvm_ffi.structural_equal(a, b) for a, b in zip(indices_a, indices_b))


def _find_cast_entry(
    entries: list[CastEntry],
    tensor: Var,
    indices: list[Expr],
) -> Var | None:
    """Find the cast tensor for a given (tensor, indices) pair, or None."""
    for orig_buf, orig_indices, cast_buf in entries:
        if _buf_indices_match(orig_buf, orig_indices, tensor, indices):
            return cast_buf
    return None


def _replace_access(stmt: Stmt, store_entries: list[CastEntry], load_entries: list[CastEntry], ordinal: Expr) -> Stmt:
    """Replace memory TensorStores/TensorLoads with cast tensor accesses."""

    def on_store(op: TensorStore, mutator):
        new_value = mutator.mutate(op.value)
        cast_buf = _find_cast_entry(store_entries, op.dest, list(op.indices))
        if cast_buf is not None:
            return TensorStore(cast_buf, [ordinal], new_value, loc=op.loc)
        if not new_value.same_as(op.value):
            return TensorStore(op.dest, list(op.indices), new_value, loc=op.loc)
        return op

    def on_load(op: TensorLoad, mutator):
        cast_buf = _find_cast_entry(load_entries, op.source, list(op.indices))
        if cast_buf is not None:
            return TensorLoad(cast_buf, [ordinal], loc=op.loc)
        return op

    return tvm_ffi.structural_mutate(
        stmt,
        [
            (TensorStore, on_store),
            (TensorLoad, on_load),
        ],
    )


def DecoupleTypeCast():
    """Create a TIRx pass that decouples type cast vectorization constraints.

    This pass inserts a local tensor as an intermediate stage for vectorized
    loops where the body contains Cast nodes (mixed-precision operations).

    Returns:
        A TIRx Function pass.
    """

    def pass_fn(func: Function, mod, ctx) -> Function:
        var_counter = 0

        def make_unique_name(base: str) -> str:
            nonlocal var_counter
            name = f"{base}"
            if var_counter > 0:
                name += f"_{var_counter}"
            var_counter += 1
            return name

        def make_for(original: For, new_body: Stmt) -> For:
            return For(
                original.var,
                original.begin,
                original.end,
                original.step,
                original.kind,
                new_body,
                original.annotations,
                loc=original.loc,
            )

        def create_cast_entries(accesses: list[TensorStore | TensorLoad], extent: IntImm) -> list[CastEntry]:
            entries: list[CastEntry] = []
            for access in accesses:
                tensor = access.dest if isinstance(access, TensorStore) else access.source
                indices = list(access.indices)
                if _find_cast_entry(entries, tensor, indices) is not None:
                    continue
                cache_name = make_unique_name(f"{tensor.name}_local_cast")
                cast_tensor = Var(cache_name, TensorType((extent,), tensor.dtype, "local"))
                entries.append((tensor, indices, cast_tensor))
            return entries

        def create_copy_loops(
            op: For,
            entries: list[CastEntry],
            direction: str,
            condition: Expr | None = None,
        ) -> list[For]:
            copy_loops: list[For] = []
            for orig_tensor, orig_indices, cast_tensor in entries:
                copy_var = Var(f"{op.var.name}_copy", op.var.ty)
                new_indices = [_substitute_vars(idx, {op.var: copy_var}) for idx in orig_indices]
                ordinal = copy_var - op.begin

                if direction == "to_memory":
                    copy_store: Stmt = TensorStore(
                        orig_tensor,
                        new_indices,
                        TensorLoad(cast_tensor, [ordinal], loc=op.loc),
                        loc=op.loc,
                    )
                else:
                    copy_store = TensorStore(
                        cast_tensor,
                        [ordinal],
                        TensorLoad(orig_tensor, new_indices, loc=op.loc),
                        loc=op.loc,
                    )

                if condition is not None:
                    new_condition = _substitute_vars(condition, {op.var: copy_var})
                    copy_store = If(new_condition, [copy_store], None, loc=op.loc)

                copy_loop = For(
                    copy_var,
                    op.begin,
                    op.end,
                    op.step,
                    ForKind.VECTORIZED,
                    [copy_store],
                    op.annotations,
                    loc=op.loc,
                )
                copy_loops.append(copy_loop)
            return copy_loops

        def wrap_with_allocations(body: Stmt, entries: list[CastEntry], loc) -> Stmt:
            if not entries:
                return body
            alloc_stmts: list[Stmt] = [
                Bind(cast_tensor, Call(_ALLOC_TENSOR_OP, [], attrs=ir.DictAttrs({}), ty_args=[cast_tensor.ty], loc=loc), loc=loc)
                for _, _, cast_tensor in entries
            ]
            if isinstance(body, SeqStmt):
                alloc_stmts.extend(body.seq)
            else:
                alloc_stmts.append(body)
            return RegionStmt(Op.get("tl.lexical_alloc_scope"), [], [], None, alloc_stmts, loc=loc)

        def on_for(op: For, mutator) -> Stmt:
            new_body = mutator.mutate(op.body)

            # Only transform unit-step vectorized loops with static positive extent.
            if op.kind != ForKind.VECTORIZED:
                return make_for(op, new_body) if not new_body.same_as(op.body) else op
            extent_expr = sym.Analyzer().simplify(op.end - op.begin)
            if not isinstance(extent_expr, IntImm):
                return make_for(op, new_body) if not new_body.same_as(op.body) else op
            extent_val = int(extent_expr.value)
            if extent_val <= 0:
                return make_for(op, new_body) if not new_body.same_as(op.body) else op
            if not isinstance(op.step, IntImm) or int(op.step.value) != 1:
                return make_for(op, new_body) if not new_body.same_as(op.body) else op

            normalized_body = normalize_flat_binds(new_body)
            if not _has_cast(normalized_body):
                return make_for(op, new_body) if not new_body.same_as(op.body) else op

            condition, root_stmt = extract_if_condition(normalized_body)
            if not isinstance(root_stmt, TensorStore) or not _can_repeat_condition(condition):
                return make_for(op, new_body) if not new_body.same_as(op.body) else op

            stores, loads = _collect_memory_accesses(normalized_body, op.var)
            if not stores and not loads:
                return make_for(op, new_body) if not new_body.same_as(op.body) else op

            extent = ir.IntImm(op.var.ty.dtype, extent_val)
            store_entries = create_cast_entries(stores, extent)
            uncovered_loads = [ld for ld in loads if _find_cast_entry(store_entries, ld.source, list(ld.indices)) is None]
            load_entries = create_cast_entries(uncovered_loads, extent)

            rmw_entries = [
                entry
                for entry in store_entries
                if any(_buf_indices_match(entry[0], entry[1], ld.source, list(ld.indices)) for ld in loads)
            ]
            copy_from_loops = create_copy_loops(op, load_entries + rmw_entries, direction="from_memory", condition=condition)

            load_replacement_entries = store_entries + load_entries
            compute_body = normalized_body
            if store_entries or load_entries:
                compute_body = _replace_access(compute_body, store_entries, load_replacement_entries, op.var - op.begin)
            compute_loop = For(
                op.var,
                op.begin,
                op.end,
                op.step,
                ForKind.VECTORIZED,
                compute_body,
                op.annotations,
                loc=op.loc,
            )

            copy_to_loops = create_copy_loops(op, store_entries, direction="to_memory", condition=condition)

            all_stmts: list[Stmt] = copy_from_loops + [compute_loop] + copy_to_loops
            result: Stmt = SeqStmt(all_stmts, loc=op.loc) if len(all_stmts) > 1 else all_stmts[0]
            return wrap_with_allocations(result, store_entries + load_entries, op.loc)

        new_body = tvm_ffi.structural_mutate(func.body, (For, on_for))
        return func.with_body(new_body, loc=func.loc)

    return function_pass(pass_fn, opt_level=0, name="tl.DecoupleTypeCast")
