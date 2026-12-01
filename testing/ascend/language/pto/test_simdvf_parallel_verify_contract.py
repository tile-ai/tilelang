"""Verify contracts for PTO mask control flow, comparisons, Min/Max and access predicates.

Hardware independent: each case lowers TileLang IR for the PTO target with
:func:`tilelang.engine.lower.lower` (TileLang IR only, no PTOAS/Bisheng device
compile and no device execution) and inspects the modules captured around
``VerifyParallelToPTO`` and ``VectorizeParallelToPTO``.

Expected contract after this change (design section 3.3):

* A floating-point ``Min``/``Max`` whose two operands are both lane-uniform and
  carry a runtime value is rejected by Verify. The diagnostic names the source
  operation (``Min``/``Max``), the element type and the lane-uniform reason.
  This holds for f16/bf16/f32, for ``Min`` and ``Max``, and for an omitted,
  explicitly-true and explicitly-false ``tl.pto.relaxed_minmax``.
* One runtime floating-point scalar plus a constant is rejected by the same
  rule; two constants are not rejected by it.
* A lane-varying operand is not mistaken for a double scalar merely because
  the source TIR operand is lane-1 typed.
* FP8 ``Min``/``Max`` with any runtime operand is rejected and names the
  operation and the concrete dtype, independent of the operand shape and of
  ``tl.pto.relaxed_minmax``. An explicit conversion to a supported type follows
  that type's rule instead.
* FP8 comparisons that would emit ``vcmp``/``vcmps`` are rejected and name the
  compare op (``lt``/``le``/``gt``/``ge``/``eq``/``ne``) and dtype. An explicit
  conversion to f16 follows the f16 rule.
* Floating-point comparisons with two lane-uniform operands are rejected if
  either operand contains a runtime value. Constant comparisons can reach
  Verify before folding.
* Inside an auto-converted ``T.Parallel`` an access predicate is admitted only
  when it is absent or the expression alone simplifies to true. Vectorize
  drops the admitted field and a branch store still uses its branch mask.
  ``False`` and defined-but-unprovable runtime expressions are rejected with
  the non-trivial-predicate diagnostic; an undefined reference is reported
  before simplification.
* Outside the unit Verify leaves the field to the existing codegen contract:
  a predicate that survives to codegen is rejected there, including explicit
  ``True``. Verify itself admits the region-level access.
"""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_pto_target
from pto_parallel_test_utils import lower_capture as _lower_capture
import tvm

pytestmark = pytest.mark.pto

_E = 256
_LANES = 64


# ---------------------------------------------------------------------------
# Capture and lowering helpers
# ---------------------------------------------------------------------------


def _minmax_config(config):
    """PassContext config for the relaxed Min/Max selector.

    ``"default"`` omits the key so the built-in default is exercised; the
    other two values pin it explicitly.
    """
    if config == "default":
        return None
    return {tilelang.PassConfigKey.TL_PTO_RELAXED_MINMAX: config == "true"}


def _body_of(mod):
    assert len(mod.functions) == 1, f"expected a single function, got {list(mod.functions)}"
    return next(iter(mod.functions.values())).body


def _collect(mod, predicate):
    found = []

    def visit(node):
        if predicate(node):
            found.append(node)

    tvm.tirx.stmt_functor.post_order_visit(_body_of(mod), visit)
    return found


def _call_name(node):
    if not isinstance(node, tvm.tirx.Call):
        return None
    return getattr(node.op, "name", None)


def _is_vmi_call(node, tail):
    return _call_name(node) == f"tl.vmi.{tail}"


def _binds_in_order(mod):
    ordered = []

    def visit(stmt):
        if isinstance(stmt, tvm.tirx.SeqStmt):
            for child in stmt.seq:
                visit(child)
        elif isinstance(stmt, (tvm.tirx.For, tvm.tirx.SBlock)):
            visit(stmt.body)
        elif isinstance(stmt, tvm.tirx.SBlockRealize):
            visit(stmt.block)
        elif isinstance(stmt, tvm.tirx.AttrStmt):
            visit(stmt.body)
        elif isinstance(stmt, tvm.tirx.IfThenElse):
            visit(stmt.then_case)
            if stmt.else_case is not None:
                visit(stmt.else_case)
        elif isinstance(stmt, tvm.tirx.Bind):
            ordered.append(stmt)

    visit(_body_of(mod))
    return ordered


def _bind_value(var, mod):
    for bind in _binds_in_order(mod):
        if bind.var.same_as(var):
            return bind.value
    return None


def _vstores(mod):
    return _collect(mod, lambda n: _is_vmi_call(n, "vstore"))


def _vstore_mask(store):
    return store.args[3]


def _root_mask_vars(mod, lanes):
    """Vars bound to the unit root create_mask (shared full or tail prefix)."""
    roots = []
    for bind in _binds_in_order(mod):
        value = bind.value
        if not _is_vmi_call(value, "create_mask"):
            continue
        arg = value.args[0]
        is_shared = isinstance(arg, tvm.tirx.IntImm) and int(arg.value) == lanes
        is_tail = isinstance(arg, tvm.tirx.BufferLoad) and arg.buffer.name.startswith("remaining")
        if is_shared or is_tail:
            roots.append(bind.var)
    return roots


def _single_root_mask(mod, lanes):
    roots = _root_mask_vars(mod, lanes)
    assert len(roots) == 1, f"expected exactly one root mask, got {roots}"
    return roots[0]


def _mask_and_parts(var, mod):
    """(parent, condition) of a mask bound as ``vand(parent, condition)``."""
    value = _bind_value(var, mod)
    assert _is_vmi_call(value, "vand"), f"mask {var} is not bound by vand: {value}"
    assert len(value.args) == 2, value
    return value.args[0], value.args[1]


# ---------------------------------------------------------------------------
# Access-predicate helpers
# ---------------------------------------------------------------------------


def _predicated_accesses(mod):
    """Every BufferLoad/BufferStore that still carries an access predicate."""
    found = []

    def visit(node):
        if isinstance(node, (tvm.tirx.BufferLoad, tvm.tirx.BufferStore)) and node.predicate is not None:
            found.append(node)
        if isinstance(node, tvm.tirx.AttrStmt) and isinstance(node.node, tvm.tirx.PrimExpr):
            tvm.tirx.stmt_functor.post_order_visit(node.node, visit)

    tvm.tirx.stmt_functor.post_order_visit(_body_of(mod), visit)
    return found


def _unit_vars(func):
    found = []

    def visit(node):
        if isinstance(node, tvm.tirx.For) and node.kind == tvm.tirx.ForKind.PARALLEL:
            found.append(node.loop_var)

    tvm.tirx.stmt_functor.post_order_visit(func.body, visit)
    return found


def _expr_uses_var(expr, vars):
    found = []

    def visit(node):
        if isinstance(node, tvm.tirx.Var):
            found.append(any(node.same_as(var) for var in vars))

    tvm.tirx.stmt_functor.post_order_visit(expr, visit)
    return any(found)


def _param_var(func, name):
    for param in func.params:
        if param.name == name:
            return param
    raise AssertionError(f"kernel has no parameter named `{name}`: {[p.name for p in func.params]}")


def _attach_unit_access_predicate(func, make_predicate):
    """Attach the predicate to accesses whose indices use the unit IV.

    Region-level copies use their own loop variables, so this deliberately
    leaves them untouched and only exercises the unit contract.
    """
    unit_vars = _unit_vars(func)
    assert unit_vars, "the kernel must contain a T.Parallel unit"

    def in_unit(indices):
        return any(_expr_uses_var(index, unit_vars) for index in indices)

    def post(node):
        if isinstance(node, tvm.tirx.BufferStore) and in_unit(node.indices):
            return tvm.tirx.BufferStore(node.buffer, node.value, node.indices, make_predicate())
        if isinstance(node, tvm.tirx.BufferLoad) and in_unit(node.indices):
            return tvm.tirx.BufferLoad(node.buffer, node.indices, predicate=make_predicate())
        return None

    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, post, ["tirx.BufferStore", "tirx.BufferLoad"])
    return func.with_body(body)


def _append_to_region(body, stmt):
    if isinstance(body, tvm.tirx.SeqStmt):
        return tvm.tirx.SeqStmt(list(body.seq) + [stmt])
    return tvm.tirx.SeqStmt([body, stmt])


def _shared_buffers(func):
    """Distinct shared-scope buffers used by *func*, in first-use order."""
    found = []

    def visit(node):
        if not isinstance(node, (tvm.tirx.BufferLoad, tvm.tirx.BufferStore)):
            return
        buffer = node.buffer
        if buffer.scope() not in ("shared", "shared.dyn"):
            return
        if any(buffer.data.same_as(other.data) for other in found):
            return
        found.append(buffer)

    tvm.tirx.stmt_functor.post_order_visit(func.body, visit)
    return found


def _attach_region_level_load_predicate(func, make_predicate):
    """Use a predicated region-level load as a live store value beside the unit.

    A bare ``Evaluate(load)`` is dead-code-eliminated before codegen, so the
    load is consumed by a store into a *different* buffer: the self-store
    elision in ``AscendRemoveNoOp`` compares value and destination indices, and
    a same-buffer load would be removed with it.
    """
    buffers = _shared_buffers(func)
    assert len(buffers) >= 2, f"expected at least two shared buffers, got {buffers}"
    load_buffer, store_buffer = buffers[0], buffers[1]

    def post(node):
        if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
            load = tvm.tirx.BufferLoad(
                load_buffer,
                [tvm.tirx.IntImm("int32", 0)],
                predicate=make_predicate(),
            )
            stmt = tvm.tirx.BufferStore(
                store_buffer,
                load,
                [tvm.tirx.IntImm("int32", 0)],
            )
            return tvm.tirx.SBlock(
                node.iter_vars,
                node.reads,
                node.writes,
                node.name_hint,
                _append_to_region(node.body, stmt),
                init=node.init,
                alloc_buffers=node.alloc_buffers,
                match_buffers=node.match_buffers,
                annotations=node.annotations,
            )
        return None

    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, post, ["tirx.SBlock"])
    return func.with_body(body)


def _attach_region_level_store_predicate(func, make_predicate):
    """Append a predicated store beside the unit in the SIMD_VF region."""

    state = {}

    def post(node):
        if isinstance(node, tvm.tirx.BufferStore) and node.buffer.scope() in ("shared", "shared.dyn"):
            state.setdefault("buffer", node.buffer)
        if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
            buffer = state["buffer"]
            stmt = tvm.tirx.BufferStore(
                buffer,
                tvm.tirx.const(0, buffer.dtype),
                [tvm.tirx.IntImm("int32", 0)],
                make_predicate(),
            )
            return tvm.tirx.SBlock(
                node.iter_vars,
                node.reads,
                node.writes,
                node.name_hint,
                _append_to_region(node.body, stmt),
                init=node.init,
                alloc_buffers=node.alloc_buffers,
                match_buffers=node.match_buffers,
                annotations=node.annotations,
            )
        return None

    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, post, ["tirx.BufferStore", "tirx.SBlock"])
    return func.with_body(body)


# ---------------------------------------------------------------------------
# Kernels: floating-point Min/Max
# ---------------------------------------------------------------------------


def _minmax(op):
    return T.min if op == "min" else T.max


def _k_float_scalar_pair_minmax(dtype, op):
    value_dtype = getattr(T, dtype)
    mm = _minmax(op)

    @T.prim_func
    def main(X: value_dtype, Y: value_dtype, Out: T.Tensor((_E,), dtype)):
        with T.Kernel(1):
            out = T.alloc_shared((_E,), dtype)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    out[i] = mm(X, Y)
            T.copy(out, Out)

    return main


def _k_float_scalar_constant_minmax(dtype, op):
    value_dtype = getattr(T, dtype)
    mm = _minmax(op)

    @T.prim_func
    def main(X: value_dtype, Out: T.Tensor((_E,), dtype)):
        with T.Kernel(1):
            out = T.alloc_shared((_E,), dtype)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    out[i] = mm(X, value_dtype(0.5))
            T.copy(out, Out)

    return main


def _k_float_scalar_bind_minmax(dtype, op):
    """A legal Bind alias of a runtime value (`lo = s[0]`) as one operand."""
    value_dtype = getattr(T, dtype)
    mm = _minmax(op)

    @T.prim_func
    def main(S: T.Tensor((_E,), dtype), X: value_dtype, Out: T.Tensor((_E,), dtype)):
        with T.Kernel(1):
            s = T.alloc_shared((_E,), dtype)
            out = T.alloc_shared((_E,), dtype)
            T.copy(S, s)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    lo = s[0]
                    out[i] = mm(lo, X)
            T.copy(out, Out)

    return main


def _k_float_constant_minmax(dtype, op):
    value_dtype = getattr(T, dtype)
    mm = _minmax(op)

    @T.prim_func
    def main(Out: T.Tensor((_E,), dtype)):
        with T.Kernel(1):
            out = T.alloc_shared((_E,), dtype)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    out[i] = mm(value_dtype(1.0), value_dtype(2.0))
            T.copy(out, Out)

    return main


def _k_float_minmax_unclassifiable_operand(dtype="float32"):
    """An interleaved load operand that the lane analysis cannot classify."""
    value_dtype = getattr(T, dtype)

    @T.prim_func
    def main(A: T.Tensor((2 * _E,), dtype), X: value_dtype, Out: T.Tensor((_E,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((2 * _E,), dtype)
            out = T.alloc_shared((_E,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    out[i] = T.min(a[2 * i], X)
            T.copy(out, Out)

    return main


# ---------------------------------------------------------------------------
# Kernels: FP8 Min/Max
# ---------------------------------------------------------------------------


def _k_fp8_vector_scalar_minmax(dtype, op):
    value_dtype = getattr(T, dtype)
    mm = _minmax(op)

    @T.prim_func
    def main(A: T.Tensor((_E,), dtype), X: value_dtype, Out: T.Tensor((_E,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((_E,), dtype)
            out = T.alloc_shared((_E,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    out[i] = mm(a[i], X)
            T.copy(out, Out)

    return main


def _k_fp8_vector_vector_minmax(dtype, op):
    mm = _minmax(op)

    @T.prim_func
    def main(A: T.Tensor((_E,), dtype), B: T.Tensor((_E,), dtype), Out: T.Tensor((_E,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((_E,), dtype)
            b = T.alloc_shared((_E,), dtype)
            out = T.alloc_shared((_E,), dtype)
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    out[i] = mm(a[i], b[i])
            T.copy(out, Out)

    return main


def _to_f16(value):
    """Explicit FP8 -> f16 conversion through the supported f32 step."""
    return T.Cast(T.float16, T.Cast(T.float32, value))


def _k_fp8_cast_minmax(dtype, op):
    mm = _minmax(op)

    @T.prim_func
    def main(A: T.Tensor((_E,), dtype), B: T.Tensor((_E,), dtype), Out: T.Tensor((_E,), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((_E,), dtype)
            b = T.alloc_shared((_E,), dtype)
            out = T.alloc_shared((_E,), "float16")
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    out[i] = mm(_to_f16(a[i]), _to_f16(b[i]))
            T.copy(out, Out)

    return main


# ---------------------------------------------------------------------------
# Kernels: comparisons
# ---------------------------------------------------------------------------


_CMP_NODE = {
    "lt": tvm.tirx.LT,
    "le": tvm.tirx.LE,
    "gt": tvm.tirx.GT,
    "ge": tvm.tirx.GE,
    "eq": tvm.tirx.EQ,
    "ne": tvm.tirx.NE,
}


def _k_uniform_float_compare(condition):
    @T.prim_func
    def main(A: T.Tensor((_E,), "float32"), x: T.float32, Out: T.Tensor((_E,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((_E,), "float32")
            out = T.alloc_shared((_E,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    if condition(x, a):
                        out[i] = a[i]
                    else:
                        out[i] = T.float32(-1)
            T.copy(out, Out)

    return main


def _k_fp8_compare(dtype, cmp, shape):
    value_dtype = getattr(T, dtype)
    compare = _CMP_NODE[cmp]

    if shape == "vector":

        @T.prim_func
        def main(A: T.Tensor((_E,), dtype), B: T.Tensor((_E,), dtype), Out: T.Tensor((_E,), "float16")):
            with T.Kernel(1):
                a = T.alloc_shared((_E,), dtype)
                b = T.alloc_shared((_E,), dtype)
                out = T.alloc_shared((_E,), "float16")
                T.copy(A, a)
                T.copy(B, b)
                with T.SimdVF(lanes=_LANES):
                    for i in T.Parallel(_E):
                        if compare(a[i], b[i]):
                            out[i] = T.float16(1.0)
                        else:
                            out[i] = T.float16(0.0)
                T.copy(out, Out)

        return main

    if shape == "scalar_right":

        @T.prim_func
        def main(A: T.Tensor((_E,), dtype), B: T.Tensor((_E,), dtype), Out: T.Tensor((_E,), "float16")):
            with T.Kernel(1):
                a = T.alloc_shared((_E,), dtype)
                b = T.alloc_shared((_E,), dtype)
                out = T.alloc_shared((_E,), "float16")
                T.copy(A, a)
                T.copy(B, b)
                with T.SimdVF(lanes=_LANES):
                    for i in T.Parallel(_E):
                        if compare(a[i], value_dtype(0.5)):
                            out[i] = T.float16(1.0)
                        else:
                            out[i] = T.float16(0.0)
                T.copy(out, Out)

        return main

    if shape == "scalar_left":

        @T.prim_func
        def main(A: T.Tensor((_E,), dtype), B: T.Tensor((_E,), dtype), Out: T.Tensor((_E,), "float16")):
            with T.Kernel(1):
                a = T.alloc_shared((_E,), dtype)
                b = T.alloc_shared((_E,), dtype)
                out = T.alloc_shared((_E,), "float16")
                T.copy(A, a)
                T.copy(B, b)
                with T.SimdVF(lanes=_LANES):
                    for i in T.Parallel(_E):
                        if compare(value_dtype(0.5), a[i]):
                            out[i] = T.float16(1.0)
                        else:
                            out[i] = T.float16(0.0)
                T.copy(out, Out)

        return main

    raise AssertionError(shape)


def _k_fp8_compare_after_f16_cast(dtype):
    @T.prim_func
    def main(A: T.Tensor((_E,), dtype), B: T.Tensor((_E,), dtype), Out: T.Tensor((_E,), "float16")):
        with T.Kernel(1):
            a = T.alloc_shared((_E,), dtype)
            b = T.alloc_shared((_E,), dtype)
            out = T.alloc_shared((_E,), "float16")
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    if _to_f16(a[i]) < _to_f16(b[i]):
                        out[i] = T.float16(1.0)
                    else:
                        out[i] = T.float16(0.0)
            T.copy(out, Out)

    return main


# ---------------------------------------------------------------------------
# Kernel: unit branch with a scalar flag (access-predicate cases)
# ---------------------------------------------------------------------------


def _k_branch_with_flag(E=_E, lanes=_LANES):
    @T.prim_func
    def main(A: T.Tensor((E,), "float32"), flag: T.bool, Out: T.Tensor((E,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((E,), "float32")
            out = T.alloc_shared((E,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if a[i] > T.float32(0.0):
                        out[i] = T.float32(1.0)
            T.copy(out, Out)

    return main


def _unit_predicate(case, func):
    if case == "true":
        return tvm.tirx.const(True, "bool")
    if case == "constant_expression":
        return tvm.tirx.GT(tvm.tirx.IntImm("int32", 1), tvm.tirx.IntImm("int32", 0))
    if case == "false":
        return tvm.tirx.const(False, "bool")
    if case == "runtime_flag":
        return _param_var(func, "flag")
    if case == "unit_range":
        return tvm.tirx.LT(_unit_vars(func)[0], tvm.tirx.IntImm("int32", _E))
    if case == "undefined":
        return tvm.tirx.Or(
            tvm.tirx.const(True, "bool"),
            tvm.tirx.GT(tvm.tirx.Var("ghost", "int32"), tvm.tirx.IntImm("int32", 0)),
        )
    raise AssertionError(case)


@pytest.mark.parametrize(
    ("make_condition", "reason"),
    [
        (lambda i: tvm.tirx.LT(i < 2, i < 4), "ordered comparison of bool operands has no lane-mask lowering"),
        (lambda i: tvm.tirx.Select(i == 0, i < 2, i < 4), "a bool-valued Select has no vreg lowering"),
        (lambda i: tvm.tirx.Min(i < 2, i < 4), "Min/Max of bool operands has no lane-mask lowering"),
        (lambda i: tvm.tirx.Max(i < 2, i < 4), "Min/Max of bool operands has no lane-mask lowering"),
        (
            lambda i: tvm.tirx.bitwise_and(i, 1) > 0,
            "bitwise mask combine `tirx.bitwise_and` requires bool (lane-mask) operands",
        ),
    ],
    ids=["bool-lt", "bool-select", "bool-min", "bool-max", "int-bitwise-and"],
)
def test_invalid_mask_operand_reports_unit(make_condition, reason):
    # Inject at the Verify boundary so earlier simplification cannot fold the operation.
    stages, _ = _lower_capture(_k_branch_with_flag())
    mod = stages["verify_input"].clone()

    for gv, func in list(mod.functions_items()):
        (iv,) = _unit_vars(func)
        condition = make_condition(iv)

        def replace_condition(node, condition=condition):
            return tvm.tirx.IfThenElse(condition, node.then_case, node.else_case)

        body = tvm.tirx.stmt_functor.ir_transform(func.body, None, replace_condition, ["tirx.IfThenElse"])
        mod.update_func(gv, func.with_body(body))
    with normalize_pto_target("pto"), pytest.raises(Exception) as caught:
        ascend_transform.VerifyParallelToPTO()(mod)
    message = str(caught.value)
    assert f"[VerifyParallelToPTO] type: {reason}" in message, message
    assert "[at region #0, unit #0 " in message, message


# ---------------------------------------------------------------------------
# Runtime floating-point scalar Min/Max diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("config", ["default", "true", "false"])
def test_runtime_float_scalar_pair_minmax_is_rejected(dtype, op, config):
    """Both operands are runtime lane-uniform floats: no scalar float ALU."""
    _, error = _lower_capture(
        _k_float_scalar_pair_minmax(dtype, op),
        expect_error=True,
        pass_configs=_minmax_config(config),
    )
    assert error is not None, f"{op} over two runtime {dtype} scalars must be rejected"
    message = str(error)
    assert "[VerifyParallelToPTO]" in message, message
    assert op.capitalize() in message, f"the diagnostic must name {op.capitalize()}: {message}"
    assert dtype in message, f"the diagnostic must name {dtype}: {message}"
    assert "lane-uniform" in message, f"the diagnostic must give the lane-uniform reason: {message}"


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("op", ["min", "max"])
def test_runtime_float_scalar_with_constant_minmax_is_rejected(dtype, op):
    """A runtime float scalar plus a constant is still a double scalar."""
    _, error = _lower_capture(_k_float_scalar_constant_minmax(dtype, op), expect_error=True)
    assert error is not None
    message = str(error)
    assert op.capitalize() in message and dtype in message and "lane-uniform" in message, message


@pytest.mark.parametrize("op", ["min", "max"])
def test_runtime_float_scalar_bind_alias_minmax_is_rejected(op):
    """A legal Bind alias of a runtime value is classified by its definition."""
    _, error = _lower_capture(_k_float_scalar_bind_minmax("float32", op), expect_error=True)
    assert error is not None, "a Bind-aliased runtime scalar must still be rejected"
    message = str(error)
    assert op.capitalize() in message and "float32" in message and "lane-uniform" in message, message


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("op", ["min", "max"])
def test_constant_float_minmax_pair_is_accepted(dtype, op):
    """Compile-time constants do not trigger the runtime double-scalar rule."""
    _, error = _lower_capture(_k_float_constant_minmax(dtype, op))
    assert error is None, f"a constant {op} pair must not be rejected: {error}"


def test_minmax_with_an_unclassifiable_operand_keeps_the_original_diagnostic():
    """`kUnknown` keeps the access/classification diagnostic, not the new rule."""
    _, error = _lower_capture(_k_float_minmax_unclassifiable_operand(), expect_error=True)
    assert error is not None, "an interleaved Min operand must be rejected"
    message = str(error)
    assert "two lane-uniform operands" not in message, f"an unclassifiable operand must not be reported as a double scalar: {message}"
    assert "classified" in message or "cannot prove" in message, f"expected the original access/classification diagnostic, got: {message}"


# ---------------------------------------------------------------------------
# FP8 Min/Max diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("config", ["default", "true", "false"])
def test_runtime_fp8_minmax_reports_operation_and_dtype(dtype, op, config):
    """Runtime FP8 Min/Max is rejected in Verify in both selector modes."""
    _, error = _lower_capture(
        _k_fp8_vector_vector_minmax(dtype, op),
        expect_error=True,
        pass_configs=_minmax_config(config),
    )
    assert error is not None, f"runtime {op} on {dtype} must be rejected"
    message = str(error)
    assert "[VerifyParallelToPTO]" in message, message
    assert op.capitalize() in message, f"the diagnostic must name {op.capitalize()}: {message}"
    assert dtype in message, f"the diagnostic must name {dtype}: {message}"


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize(
    "shape",
    ["scalar_pair", "scalar_constant", "vector_scalar"],
)
def test_runtime_fp8_minmax_mixed_forms_are_rejected(dtype, shape):
    """The runtime check does not depend on the operand shape or lane class."""
    if shape == "scalar_pair":
        func = _k_float_scalar_pair_minmax(dtype, "max")
    elif shape == "scalar_constant":
        func = _k_float_scalar_constant_minmax(dtype, "max")
    else:
        func = _k_fp8_vector_scalar_minmax(dtype, "max")

    _, error = _lower_capture(func, expect_error=True)
    assert error is not None, f"{shape} runtime {dtype} Max must be rejected"
    message = str(error)
    assert "Max" in message and dtype in message, message


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("op", ["min", "max"])
def test_fp8_minmax_constant_pair_is_not_rejected_by_runtime_rule(dtype, op):
    """Pure constants keep the existing constant handling, not the runtime rule."""
    stages, error = _lower_capture(_k_float_constant_minmax(dtype, op))
    assert error is None
    assert "verify_output" in stages and "vectorize" in stages


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("op", ["min", "max"])
def test_fp8_minmax_after_explicit_f16_cast_uses_the_f16_rule(dtype, op):
    """An explicit f16 conversion is judged as f16, not as FP8."""
    _, error = _lower_capture(_k_fp8_cast_minmax(dtype, op))
    assert error is None, f"the f16 {op} form must lower after an explicit cast: {error}"


# ---------------------------------------------------------------------------
# Comparison diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("condition", "op"),
    [
        pytest.param(lambda x, a: x > T.float32(0.5), "lt", id="scalar_parameter"),
        pytest.param(lambda x, a: a[0] <= T.float32(0.5), "le", id="uniform_load"),
    ],
)
def test_runtime_uniform_float_compare_is_rejected(condition, op):
    _, error = _lower_capture(_k_uniform_float_compare(condition), expect_error=True)
    message = str(error)
    assert "[VerifyParallelToPTO]" in message and f"{op} comparison on float32" in message, message
    assert "two lane-uniform operands with a runtime value" in message, message


def test_constant_uniform_float_compare_is_accepted():
    stages, _ = _lower_capture(_k_uniform_float_compare(lambda x, a: T.infinity("float32") > T.float32(1)))
    # Check that this exercises Verify even when ordinary literals fold earlier.
    assert _collect(stages["verify_input"], lambda node: isinstance(node, (tvm.tirx.LT, tvm.tirx.GT)) and node.a.dtype == "float32")
    assert "vectorize" in stages


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("cmp", ["lt", "le", "gt", "ge", "eq", "ne"])
def test_fp8_vector_compare_is_rejected(dtype, cmp):
    """Every relational op on FP8 vectors has no vcmp/vcmps lowering."""
    _, error = _lower_capture(_k_fp8_compare(dtype, cmp, "vector"), expect_error=True)
    assert error is not None, f"the FP8 {cmp} comparison must be rejected"
    message = str(error)
    assert "[VerifyParallelToPTO]" in message, message
    # Simplify reverses GT/GE into LT/LE before Verify.
    assert f"{dict(gt='lt', ge='le').get(cmp, cmp)} comparison" in message, f"the diagnostic must name the compare op: {message}"
    assert dtype in message, f"the diagnostic must name {dtype}: {message}"
    assert "vcmp" in message, message


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("cmp", ["lt", "gt"])
@pytest.mark.parametrize("shape", ["scalar_right", "scalar_left"])
def test_fp8_vector_scalar_compare_is_rejected(dtype, cmp, shape):
    """Vector/scalar (either side) still emits vcmp/vcmps and is rejected."""
    _, error = _lower_capture(_k_fp8_compare(dtype, cmp, shape), expect_error=True)
    assert error is not None, f"the FP8 {shape} {cmp} comparison must be rejected"
    message = str(error)
    # Simplify reverses GT/GE into LT/LE before Verify.
    assert f"{dict(gt='lt', ge='le').get(cmp, cmp)} comparison" in message and dtype in message, message


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_compare_after_explicit_f16_cast_is_accepted(dtype):
    """An explicit conversion to f16 is judged by the f16 comparison rule."""
    _, error = _lower_capture(_k_fp8_compare_after_f16_cast(dtype))
    assert error is None, f"the f16 comparison must lower: {error}"


# ---------------------------------------------------------------------------
# Unit access predicates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["true", "constant_expression"])
def test_unit_access_predicate_contract_admits_true(case):
    """A true predicate is admitted, dropped by Vectorize, mask unchanged."""
    func = _k_branch_with_flag()
    predicate = _unit_predicate(case, func)
    func = _attach_unit_access_predicate(func, lambda: predicate)

    stages, error = _lower_capture(func)
    assert error is None, f"the {case} predicate must lower: {error}"
    assert "verify_output" in stages, "Verify must complete for an admitted predicate"
    assert _predicated_accesses(stages["verify_input"]), (
        "the explicit field must still reach Verify; an earlier simplification would hide it"
    )
    assert not _predicated_accesses(stages["vectorize"]), "Vectorize must drop the admitted constant-true predicate"

    stores = _vstores(stages["vectorize"])
    assert len(stores) == 1
    root = _single_root_mask(stages["vectorize"], _LANES)
    parent, condition = _mask_and_parts(_vstore_mask(stores[0]), stages["vectorize"])
    assert parent.same_as(root), "the branch store must still use the branch mask over the root"
    assert _bind_value(condition, stages["vectorize"]) is not None, "the branch condition must still be materialised"


@pytest.mark.parametrize(
    "case, fragment",
    [
        ("false", "non-trivial access predicate"),
        ("runtime_flag", "non-trivial access predicate"),
        ("unit_range", "non-trivial access predicate"),
        ("undefined", "never defined in this kernel"),
    ],
)
def test_unit_access_predicate_contract_rejects_unprovable(case, fragment):
    """Only an expression-local truth proof admits a predicate."""
    func = _k_branch_with_flag()
    predicate = _unit_predicate(case, func)
    func = _attach_unit_access_predicate(func, lambda: predicate)

    _, error = _lower_capture(func, expect_error=True)
    assert error is not None, f"the {case} predicate must be rejected"
    message = str(error)
    assert "[VerifyParallelToPTO]" in message, message
    assert fragment in message, f"expected `{fragment}` for {case}, got: {message}"
    if case == "undefined":
        assert "ghost" in message, message


# ---------------------------------------------------------------------------
# Region-level (outside the unit) access predicates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, case, fragment",
    [
        ("load", "true", "does not support predicated loads yet"),
        ("load", "runtime_flag", "does not support predicated loads yet"),
        ("store", "true", "does not support predicated stores yet"),
    ],
)
def test_region_access_predicate_is_left_to_codegen(kind, case, fragment):
    """Verify admits a region-level field; a surviving field fails in codegen."""
    func = _k_branch_with_flag()
    predicate = _unit_predicate(case, func)
    attach = _attach_region_level_load_predicate if kind == "load" else _attach_region_level_store_predicate
    func = attach(func, lambda: predicate)

    stages, error = _lower_capture(func, expect_error=True)
    assert "verify_output" in stages, "Verify must admit the region-level access predicate"
    assert "vectorize" in stages, "Vectorize must complete with the region-level field"
    assert _predicated_accesses(stages["vectorize"]), "the region-level field must survive Vectorize to exercise the codegen contract"
    # Later passes may remove a constant-true field. Exercise codegen directly
    # with a surviving field, independently of those simplifications.
    flag = tvm.tirx.Var("flag", "bool")
    buf = tvm.tirx.decl_buffer((16,), "float32", name="data")
    pred = tvm.tirx.const(True, "bool") if case == "true" else flag
    body = (
        tvm.tirx.Evaluate(tvm.tirx.BufferLoad(buf, [0], predicate=pred))
        if kind == "load"
        else tvm.tirx.BufferStore(buf, tvm.tirx.const(1, "float32"), [0], pred)
    )
    raw = tvm.tirx.PrimFunc([buf.data, flag], body).with_attr("global_symbol", "main")
    target = normalize_pto_target("pto")
    build = tvm.ffi.get_global_func("target.build.tilelang_pto_without_compile")
    with target, pytest.raises(Exception, match=fragment):
        build(tvm.IRModule({"main": raw}), target)


@pytest.mark.parametrize("dtype", ["float64", "int64", "uint64"])
@pytest.mark.parametrize("op", ["min", "max"])
def test_scalar_minmax_keeps_base_dtype_restrictions(dtype, op):
    value_dtype = getattr(T, dtype)
    mm = _minmax(op)

    @T.prim_func
    def main(X: value_dtype, Y: value_dtype, Out: T.Tensor((_E,), "int32")):
        with T.Kernel(1):
            out = T.alloc_shared((_E,), "int32")
            with T.SimdVF(lanes=_LANES):
                for i in T.Parallel(_E):
                    if mm(X, Y) > value_dtype(0):
                        out[i] = 1
            T.copy(out, Out)

    stages, _ = _lower_capture(main, expect_error=True)
    # Simplify may replace integer Min/Max comparisons by boolean logic.
    # Check the dtype contract on an actual Min/Max node at Verify's boundary.
    mod = stages["verify_input"].clone()
    for global_var, func in list(mod.functions_items()):
        params = {param.name: param for param in func.params}
        operation = tvm.tirx.Min if op == "min" else tvm.tirx.Max
        condition = tvm.tirx.GT(operation(params["X"], params["Y"]), tvm.tirx.const(0, dtype))

        def inject(node, condition=condition):
            if isinstance(node, tvm.tirx.IfThenElse):
                return tvm.tirx.IfThenElse(condition, node.then_case, node.else_case)
            return None

        body = tvm.tirx.stmt_functor.ir_transform(func.body, None, inject, ["tirx.IfThenElse"])
        mod.update_func(global_var, func.with_body(body))
    with normalize_pto_target("pto"), pytest.raises(Exception) as caught:
        ascend_transform.VerifyParallelToPTO()(mod)
    message = str(caught.value)
    assert "[VerifyParallelToPTO]" in message and dtype in message
    assert op.capitalize() in message and "base element dtype rule" in message


@pytest.mark.parametrize("kind", ["load", "store"])
def test_region_predicate_nested_access_keeps_scope_check(kind):
    func = _k_branch_with_flag()
    global_buffer = func.buffer_map[func.params[0]]
    predicate = tvm.tirx.BufferLoad(global_buffer, [0]) > tvm.tirx.const(0, global_buffer.dtype)
    attach = _attach_region_level_load_predicate if kind == "load" else _attach_region_level_store_predicate
    _, error = _lower_capture(attach(func, lambda: predicate), expect_error=True)
    assert error is not None
    message = str(error)
    assert "[VerifyParallelToPTO]" in message and "scope global" in message


@pytest.mark.parametrize("position", ["condition", "metadata", "index"])
def test_unit_checks_predicated_loads_in_nested_expression_positions(position):
    stages, _ = _lower_capture(_k_branch_with_flag())
    mod = stages["verify_input"].clone()
    for global_var, func in list(mod.functions_items()):
        source, destination = _shared_buffers(func)[:2]

        def inject(node, source=source, destination=destination):
            if not isinstance(node, tvm.tirx.For) or "pto_parallel_loop_layout" not in node.annotations:
                return None
            indices = [node.loop_var] if position == "condition" else [0]
            access = tvm.tirx.BufferLoad(source, indices, predicate=tvm.tirx.const(False, "bool"))
            if position == "condition":
                body = tvm.tirx.IfThenElse(access > 0, node.body, None)
            elif position == "metadata":
                body = tvm.tirx.AttrStmt(access, "test_metadata", tvm.tirx.const(0), node.body)
            else:
                body = tvm.tirx.Evaluate(tvm.tirx.BufferLoad(destination, [tvm.tirx.Cast("int32", access)]))
            return tvm.tirx.For(node.loop_var, node.min, node.extent, node.kind, body, annotations=node.annotations)

        mod.update_func(global_var, func.with_body(tvm.tirx.stmt_functor.ir_transform(func.body, None, inject, ["tirx.For"])))
    diagnostic = "address expression contains a loaded value" if position == "index" else "non-trivial access predicate"
    with normalize_pto_target("pto"), pytest.raises(Exception, match=rf"\[VerifyParallelToPTO\].*{diagnostic}"):
        ascend_transform.VerifyParallelToPTO()(mod)


def test_unit_predicate_does_not_expand_bind_definitions():
    stages, _ = _lower_capture(_k_branch_with_flag())
    mod = stages["verify_input"].clone()
    flag = tvm.tirx.Var("bound_true", "bool")

    def inject(node):
        if not isinstance(node, tvm.tirx.For) or "pto_parallel_loop_layout" not in node.annotations:
            return None

        def predicate(store):
            if isinstance(store, tvm.tirx.BufferStore):
                return tvm.tirx.BufferStore(store.buffer, store.value, store.indices, flag)
            return None

        body = tvm.tirx.stmt_functor.ir_transform(node.body, None, predicate, ["tirx.BufferStore"])
        body = tvm.tirx.SeqStmt([tvm.tirx.Bind(flag, tvm.tirx.const(True, "bool")), body])
        return tvm.tirx.For(node.loop_var, node.min, node.extent, node.kind, body, annotations=node.annotations)

    for global_var, func in list(mod.functions_items()):
        mod.update_func(global_var, func.with_body(tvm.tirx.stmt_functor.ir_transform(func.body, None, inject, ["tirx.For"])))
    with normalize_pto_target("pto"), pytest.raises(Exception, match=r"\[VerifyParallelToPTO\].*non-trivial access predicate"):
        ascend_transform.VerifyParallelToPTO()(mod)


@pytest.mark.parametrize("position", ["block_init", "loop_header", "metadata"])
def test_region_access_predicate_is_preserved_in_other_expression_positions(position):
    stages, _ = _lower_capture(_k_branch_with_flag())
    mod = stages["verify_input"].clone()
    for global_var, func in list(mod.functions_items()):
        source = _shared_buffers(func)[0]
        access = tvm.tirx.BufferLoad(source, [0], predicate=tvm.tirx.const(True, "bool"))
        if position == "block_init":
            extra = tvm.tirx.SBlockRealize(
                [],
                tvm.tirx.const(True, "bool"),
                tvm.tirx.SBlock([], [], [], "predicate_init", tvm.tirx.Evaluate(0), init=tvm.tirx.Evaluate(access)),
            )
        elif position == "loop_header":
            extra = tvm.tirx.For(
                tvm.tirx.Var("k", "int32"), 0, tvm.tirx.Cast("int32", access), tvm.tirx.ForKind.SERIAL, tvm.tirx.Evaluate(0)
            )
        else:
            extra = tvm.tirx.AttrStmt(access, "test_metadata", tvm.tirx.const(0), tvm.tirx.Evaluate(0))

        def inject(node, extra=extra):
            if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
                return tvm.tirx.SBlock(
                    node.iter_vars,
                    node.reads,
                    node.writes,
                    node.name_hint,
                    _append_to_region(node.body, extra),
                    node.init,
                    node.alloc_buffers,
                    node.match_buffers,
                    node.annotations,
                )
            return None

        mod.update_func(global_var, func.with_body(tvm.tirx.stmt_functor.ir_transform(func.body, None, inject, ["tirx.SBlock"])))
    with normalize_pto_target("pto"):
        verified = ascend_transform.VerifyParallelToPTO()(mod)
        converted = ascend_transform.VectorizeParallelToPTO()(verified)
    assert _predicated_accesses(converted), "unit-external access must retain its predicate"
