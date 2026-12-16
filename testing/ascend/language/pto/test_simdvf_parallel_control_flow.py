"""PTO Parallel control-flow tests: host structure and diagnostics.

Hardware independent: each case lowers TileLang IR for the PTO target with
:func:`tilelang.engine.lower.lower` (TileLang IR only, no PTOAS/Bisheng device
compile and no device execution) and inspects the module produced by
``VectorizeParallelToPTO`` through a capture wrapper.

Expected contract after this change:

* Vectorize converts the source statement tree recursively. A lane-varying
  ``if`` becomes two branch masks derived from the current active mask:
  ``M_then = active & cond`` and, when an else arm exists,
  ``M_else = active & ~M_then``. Branch stores use their own branch mask;
  statements after the If use the restored parent mask. The root chunk/tail
  mask is never modified.
* No missing arm is padded: there is no destination read-back and no
  unconditional full-mask store of a conditional destination.
* The condition is converted once at the original If entry, so its loads are
  emitted before any branch store (the entry snapshot).
* A scalar bool condition keeps a scalar ``IfThenElse``; both arms run under
  the enclosing active mask.
* A ``T.serial`` shell inside a branch, an ``if`` inside a shell and nested
  If/Serial combinations keep their shell and scope their Bind environments.
* An explicit access predicate inside a unit is admitted only when it is absent
  or the expression alone simplifies to truth; Vectorize drops that field.
  Predicate diagnostics, FP8 and runtime scalar Min/Max diagnostics live in
  ``test_simdvf_parallel_verify_contract.py``.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

import tilelang.ascend.language as T
from tilelang.ascend import transform as ascend_transform
from pto_parallel_test_utils import lower_capture as _lower_capture
import tvm


# ---------------------------------------------------------------------------
# Capture and lowering helpers
# ---------------------------------------------------------------------------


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


def _vmi_calls(mod):
    calls = {}

    def visit(node):
        name = _call_name(node)
        if isinstance(name, str) and name.startswith("tl.vmi."):
            calls.setdefault(name, []).append(node)

    tvm.tirx.stmt_functor.post_order_visit(_body_of(mod), visit)
    return calls


def _vmi_call_names(mod):
    return {name: len(calls) for name, calls in _vmi_calls(mod).items()}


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


def _bind_value(var, binds=None, mod=None):
    if binds is None:
        binds = _binds_in_order(mod)
    for bind in binds:
        if bind.var.same_as(var):
            return bind.value
    return None


def _ordered_statements(mod):
    """All Bind/BufferStore/Evaluate/For nodes in emitted source order."""

    ordered = []

    def visit(stmt):
        if isinstance(stmt, tvm.tirx.SeqStmt):
            for child in stmt.seq:
                visit(child)
        elif isinstance(stmt, tvm.tirx.For):
            ordered.append(stmt)
            visit(stmt.body)
        elif isinstance(stmt, tvm.tirx.SBlock):
            visit(stmt.body)
        elif isinstance(stmt, tvm.tirx.SBlockRealize):
            visit(stmt.block)
        elif isinstance(stmt, tvm.tirx.AttrStmt):
            visit(stmt.body)
        elif isinstance(stmt, tvm.tirx.IfThenElse):
            ordered.append(stmt)
            visit(stmt.then_case)
            if stmt.else_case is not None:
                visit(stmt.else_case)
        elif isinstance(stmt, (tvm.tirx.Bind, tvm.tirx.BufferStore, tvm.tirx.Evaluate)):
            ordered.append(stmt)

    visit(_body_of(mod))
    return ordered


def _resolve_var(expr, mod, limit=8):
    """Follow a chain of Bind-defined Vars to its defining expression."""
    binds = _binds_in_order(mod)
    for _ in range(limit):
        if not isinstance(expr, tvm.tirx.Var):
            break
        value = _bind_value(expr, binds)
        if value is None:
            break
        expr = value
    return expr


def _expr_buffer_loads(expr):
    found = []

    def visit(node):
        if isinstance(node, tvm.tirx.BufferLoad):
            found.append(node.buffer.name)

    tvm.tirx.stmt_functor.post_order_visit(expr, visit)
    return found


def _access_ptr_buffer(expr):
    """Buffer read by a tl.access_ptr(...) descriptor (its first argument)."""
    found = []

    def visit(node):
        if isinstance(node, tvm.tirx.BufferLoad):
            found.append(node.buffer)

    tvm.tirx.stmt_functor.post_order_visit(expr, visit)
    return found[0] if found else None


def _vstores(mod):
    return _collect(mod, lambda n: _is_vmi_call(n, "vstore"))


def _vstore_destination(store):
    return _access_ptr_buffer(store.args[1]).name


def _vstore_value(store):
    return store.args[0]


def _vstore_mask(store):
    return store.args[3]


def _vload_buffers(mod, binds=None):
    """Buffers read by vload (follows the access_ptr of every vload call)."""
    if binds is None:
        binds = _binds_in_order(mod)
    result = []
    for call in _vmi_calls(mod).get("tl.vmi.vload", []):
        buffer = _access_ptr_buffer(call.args[0])
        if buffer is not None:
            result.append(buffer.name)
    return result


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
    value = _bind_value(var, mod=mod)
    assert _is_vmi_call(value, "vand"), f"mask {var} is not bound by vand: {value}"
    assert len(value.args) == 2, value
    return value.args[0], value.args[1]


def _mask_complement_parts(var, mod):
    """(parent, then_mask) of a mask bound as ``vand(parent, vnot(then))``."""
    parent, complement = _mask_and_parts(var, mod)
    resolved = _resolve_var(complement, mod)
    assert _is_vmi_call(resolved, "vnot"), f"expected vnot in {resolved}"
    return parent, resolved.args[0]


def _assert_no_read_back(mod, destination):
    buffers = _vload_buffers(mod)
    assert destination not in buffers, f"a read-back vload of `{destination}` must not be emitted; got {buffers}"
    for store in _vstores(mod):
        if _vstore_destination(store) == destination:
            loads = _expr_buffer_loads(_vstore_value(store))
            assert destination not in loads, f"the value of a conditional store must not read `{destination}` back; got {loads}"


def _first_index(nodes, predicate):
    for index, node in enumerate(nodes):
        if predicate(node):
            return index
    return None


# ---------------------------------------------------------------------------
# Kernels: branch masks
# ---------------------------------------------------------------------------


def _k_then_only(E=256, lanes=64, dtype="float32"):
    @T.prim_func
    def main(A: T.Tensor((E,), dtype), Y: T.Tensor((E,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((E,), dtype)
            y = T.alloc_shared((E,), dtype)
            T.copy(A, a)
            T.copy(A, y)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if a[i] > T.float32(0.0):
                        y[i] = T.float32(1.0)
            T.copy(y, Y)

    return main


def _k_divergent_destinations(E=256, lanes=64, dtype="float32"):
    @T.prim_func
    def main(
        A: T.Tensor((E,), dtype),
        B: T.Tensor((E,), dtype),
        Y: T.Tensor((E,), dtype),
        Z: T.Tensor((E,), dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((E,), dtype)
            b = T.alloc_shared((E,), dtype)
            y = T.alloc_shared((E,), dtype)
            z = T.alloc_shared((E,), dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(A, y)
            T.copy(A, z)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if a[i] > T.float32(0.0):
                        y[i] = T.float32(1.0)
                    else:
                        z[i] = T.float32(2.0)
            T.copy(y, Y)
            T.copy(z, Z)

    return main


def _k_condition_source_overwritten(E=256, lanes=64, dtype="float32"):
    @T.prim_func
    def main(A: T.Tensor((E,), dtype), Y: T.Tensor((2, E), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((E,), dtype)
            y = T.alloc_shared((2, E), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if a[i] > T.float32(0.0):
                        a[i] = T.float32(0.0)
                        y[0, i] = T.float32(1.0)
                    else:
                        a[i] = T.float32(-1.0)
                        y[1, i] = T.float32(2.0)
            T.copy(y, Y)

    return main


def _k_branch_bind(E=256, lanes=64, dtype="float32"):
    @T.prim_func
    def main(A: T.Tensor((E,), dtype), C: T.Tensor((E,), dtype), Y: T.Tensor((E,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((E,), dtype)
            c = T.alloc_shared((E,), dtype)
            y = T.alloc_shared((E,), dtype)
            T.copy(A, a)
            T.copy(C, c)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if c[i] > T.float32(0.0):
                        t = a[i]
                        a[i] = T.float32(0.0)
                        y[i] = t
                    else:
                        t = a[i]
                        a[i] = T.float32(-1.0)
                        y[i] = t
            T.copy(y, Y)

    return main


def _k_serial_inside_if(E=256, lanes=64, dtype="float32", iters=3):
    @T.prim_func
    def main(A: T.Tensor((E,), dtype), Y: T.Tensor((E,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((E,), dtype)
            y = T.alloc_shared((E,), dtype)
            T.copy(A, a)
            T.copy(A, y)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if a[i] > T.float32(0.0):
                        for _k in T.serial(iters):
                            y[i] = y[i] + T.float32(1.0)
            T.copy(y, Y)

    return main


def _k_unconditional(E=256, lanes=64, dtype="float32"):
    @T.prim_func
    def main(A: T.Tensor((E,), dtype), Y: T.Tensor((E,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((E,), dtype)
            y = T.alloc_shared((E,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    y[i] = a[i] + T.float32(1.0)
            T.copy(y, Y)

    return main


# ---------------------------------------------------------------------------
# Kernels: expression migration
# ---------------------------------------------------------------------------


def _k_uniform_minmax_scalar(E=256, lanes=64, op="min"):
    """One runtime int8 Min/Max over two scalars, folded into a varying add."""
    mm = T.min if op == "min" else T.max

    @T.prim_func
    def main(
        M: T.int8,
        N: T.int8,
        A: T.Tensor((E,), "int8"),
        Y: T.Tensor((E,), "int8"),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((E,), "int8")
            y = T.alloc_shared((E,), "int8")
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    c = mm(M, N)
                    y[i] = a[i] + c * c
            T.copy(y, Y)

    return main


# ---------------------------------------------------------------------------
# Branch-mask structure
# ---------------------------------------------------------------------------


@pytest.mark.pto
def test_then_only_uses_a_branch_mask_and_no_read_back():
    E, lanes = 256, 64
    stages, _ = _lower_capture(_k_then_only(E, lanes))
    mod = stages["vectorize"]

    stores = _vstores(mod)
    assert len(stores) == 1, f"expected one masked store, got {[_vstore_destination(s) for s in stores]}"
    assert _vstore_destination(stores[0]) == "y"

    root = _single_root_mask(mod, lanes)
    mask = _vstore_mask(stores[0])
    parent, cond = _mask_and_parts(mask, mod)
    assert parent.same_as(root), "the branch mask must intersect the unit's root mask"
    assert _bind_value(cond, mod=mod) is not None and (
        _is_vmi_call(_bind_value(cond, mod=mod), "vcmp") or _is_vmi_call(_bind_value(cond, mod=mod), "vcmps")
    ), f"the branch condition must be a vector compare, got {_bind_value(cond, mod=mod)}"
    _assert_no_read_back(mod, "y")

    names = _vmi_call_names(mod)
    assert names.get("tl.vmi.vand", 0) == 1, f"only the branch intersection is needed, got {names}"
    assert "tl.vmi.vnot" not in names, f"a then-only branch must not build a complement, got {names}"

    ordered = _ordered_statements(mod)
    condition_load = _first_index(
        ordered,
        lambda n: isinstance(n, tvm.tirx.Bind) and _is_vmi_call(n.value, "vload") and "a" in _expr_buffer_loads(n.value),
    )
    first_store = _first_index(ordered, lambda n: isinstance(n, tvm.tirx.Evaluate) and _is_vmi_call(n.value, "vstore"))
    assert condition_load is not None and first_store is not None
    assert condition_load < first_store, "the condition load must be emitted at the If entry, before the branch store"


@pytest.mark.pto
def test_divergent_destinations_use_their_own_branch_mask():
    E, lanes = 256, 64
    stages, _ = _lower_capture(_k_divergent_destinations(E, lanes))
    mod = stages["vectorize"]

    stores = _vstores(mod)
    assert len(stores) == 2, f"each destination keeps one store, got {len(stores)}"
    by_destination = {_vstore_destination(store): store for store in stores}
    assert set(by_destination) == {"y", "z"}
    then_mask = _vstore_mask(by_destination["y"])
    else_mask = _vstore_mask(by_destination["z"])
    assert not then_mask.same_as(else_mask)
    _assert_no_read_back(mod, "y")
    _assert_no_read_back(mod, "z")


@pytest.mark.pto
def test_condition_entry_snapshot_precedes_both_branch_writes():
    E, lanes = 256, 64
    stages, _ = _lower_capture(_k_condition_source_overwritten(E, lanes))
    mod = stages["vectorize"]

    stores = _vstores(mod)
    assert len(stores) == 4, f"each arm has an a-update and a y-write, got {len(stores)}"
    assert [s for s in stores if _vstore_destination(s) == "a"].__len__() == 2
    assert len(_vmi_calls(mod).get("tl.vmi.vload", [])) == 1, "the condition must be read exactly once"

    ordered = _ordered_statements(mod)
    condition_load = _first_index(
        ordered,
        lambda n: isinstance(n, tvm.tirx.Bind) and _is_vmi_call(n.value, "vload") and "a" in _expr_buffer_loads(n.value),
    )
    first_store = _first_index(ordered, lambda n: isinstance(n, tvm.tirx.Evaluate) and _is_vmi_call(n.value, "vstore"))
    assert condition_load is not None and first_store is not None
    assert condition_load < first_store, "both arms must use the entry condition, not a re-read after a write"
    root = _single_root_mask(mod, lanes)
    then_mask, else_mask = _vstore_mask(stores[0]), _vstore_mask(stores[2])
    assert _mask_and_parts(then_mask, mod)[0].same_as(root)
    parent, complement = _mask_complement_parts(else_mask, mod)
    assert parent.same_as(root) and complement.same_as(then_mask)
    for mask in (then_mask, else_mask):
        defined = _first_index(ordered, lambda n, mask=mask: isinstance(n, tvm.tirx.Bind) and n.var.same_as(mask))
        assert defined is not None and defined < first_store


@pytest.mark.pto
def test_branch_bind_reads_once_and_uses_the_entry_value():
    E, lanes = 256, 64
    stages, _ = _lower_capture(_k_branch_bind(E, lanes))
    mod = stages["vectorize"]

    stores = _vstores(mod)
    assert len(stores) == 4, f"each arm has an a-update and a y-write, got {len(stores)}"
    by_destination = {}
    for store in stores:
        by_destination.setdefault(_vstore_destination(store), []).append(store)
    assert set(by_destination) == {"a", "y"}
    # Each arm's Bind is one explicit source read; the arm's y value consumes
    # it, so `a` is loaded once per arm and never re-read after the overwrite.
    assert _vload_buffers(mod).count("a") == 2, f"each branch bind reads once, got {_vload_buffers(mod)}"
    for store in by_destination["y"]:
        bound = _resolve_var(_vstore_value(store), mod)
        assert _is_vmi_call(bound, "vload") and "a" in _expr_buffer_loads(bound), (
            f"the y store must consume its arm's snapshot Bind, got {bound}"
        )


# ---------------------------------------------------------------------------
# Expression migration
# ---------------------------------------------------------------------------


@pytest.mark.pto
@pytest.mark.parametrize("op", ["min", "max"])
def test_uniform_minmax_stays_scalar_in_the_unit(op):
    """A fully lane-uniform integer Min/Max stays a scalar computation.

    Forcing a mask would promote the selected int8 scalars into a vreg, and
    `c * c` would then become an int8 vector multiply the VMI element set does
    not carry. Only the add's scalar operand may be broadcast.
    """
    stages, error = _lower_capture(_k_uniform_minmax_scalar(op=op))
    assert error is None, f"the uniform integer {op} form must lower, got: {error}"

    names = _vmi_call_names(stages["vectorize"])
    for vector_op in ("tl.vmi.vmin", "tl.vmi.vmax", "tl.vmi.vmins", "tl.vmi.vmaxs", "tl.vmi.vsel"):
        assert names.get(vector_op, 0) == 0, f"a fully lane-uniform {op} must not use {vector_op}, got {names}"
    assert names.get("tl.vmi.vcmp", 0) == 0 and names.get("tl.vmi.vcmps", 0) == 0, (
        f"the uniform condition must not become a vector compare, got {names}"
    )
    assert names.get("tl.vmi.vbrc", 0) == 1, f"only the add's scalar operand should be broadcast, got {names}"
    assert names.get("tl.vmi.vmul", 0) == 0, f"the int8 scalar multiply must not become a vmul, got {names}"
    assert _collect(stages["vectorize"], lambda n: isinstance(n, (tvm.tirx.Min, tvm.tirx.Max))), (
        "the scalar Min/Max node must survive (the integer path stays scalar)"
    )


# ---------------------------------------------------------------------------
# Expression regressions kept from the pre-mask suite
# ---------------------------------------------------------------------------


def _k_uniform_bool_select(op, E=256, lanes=64):
    """A fully lane-uniform boolean condition selecting two int8 scalars."""

    combine = {
        "and": lambda p, q: (p > 0) & (q > 0),
        "or": lambda p, q: (p > 0) | (q > 0),
        "eq": lambda p, q: (p > 0) == (q > 0),
        "not": lambda p, q: ~(p > 0),
    }[op]

    @T.prim_func
    def main(
        P: T.int32,
        Q: T.int32,
        M: T.int8,
        N: T.int8,
        A: T.Tensor((E,), "int8"),
        Y: T.Tensor((E,), "int8"),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((E,), "int8")
            y = T.alloc_shared((E,), "int8")
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    c = tvm.tirx.Select(combine(P, Q), M, N)
                    y[i] = a[i] + c * c
            T.copy(y, Y)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("op", ["and", "or", "eq", "not"])
def test_uniform_boolean_combination_stays_scalar_in_the_unit(op):
    """`(P>0) <op> (Q>0)` over runtime scalars must not build a lane mask.

    Forcing the mask promotes the selected int8 scalars into a vreg, and
    `c * c` then becomes an int8 `vmul` the VMI element set does not carry.
    """
    stages, error = _lower_capture(_k_uniform_bool_select(op))
    assert error is None, f"a fully lane-uniform `{op}` must lower, got: {error}"

    names = _vmi_call_names(stages["vectorize"])
    assert names.get("tl.vmi.vsel", 0) == 0, f"scalar Select must not become vsel: {names}"
    assert names.get("tl.vmi.vcmp", 0) == 0 and names.get("tl.vmi.vcmps", 0) == 0, (
        f"the uniform condition must stay a scalar compare: {names}"
    )
    for mask_op in ("tl.vmi.vand", "tl.vmi.vor", "tl.vmi.vnot"):
        assert names.get(mask_op, 0) == 0, f"a fully lane-uniform combination must not lift to {mask_op}: {names}"
    assert names.get("tl.vmi.vmul", 0) == 0, f"the int8 scalar multiply must not become a vmul: {names}"
    assert _collect(stages["vectorize"], lambda n: isinstance(n, tvm.tirx.Select)), "the scalar Select must survive"


@pytest.mark.pto
def test_conditional_offset_destination_keeps_its_masked_store():
    E, lanes = 128, 64

    @T.prim_func
    def main(A: T.Tensor((E,), "int32"), Y: T.Tensor((E + 8,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((E,), "int32")
            y = T.alloc_shared((E + 8,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if a[i] > 0:
                        y[i + 8] = a[i] + i
            T.copy(y, Y)

    stages, error = _lower_capture(main)
    assert error is None, f"the offset conditional must lower, got: {error}"
    stores = _vstores(stages["vectorize"])
    assert len(stores) == 1
    assert _vstore_destination(stores[0]) == "y"
    _assert_no_read_back(stages["vectorize"], "y")


@pytest.mark.pto
def test_conditional_interleaved_destination_is_rejected():
    E, lanes = 150, 128

    @T.prim_func
    def main(A: T.Tensor((E,), "float32"), Y: T.Tensor((2 * E,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((E,), "float32")
            y = T.alloc_shared((2 * E,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if a[i] > 0:
                        y[2 * i] = a[i]
            T.copy(y, Y)

    _, error = _lower_capture(main, expect_error=True)
    assert error is not None, "an interleaved conditional destination must be rejected"
    assert "continuous" in str(error) or "cannot prove" in str(error), f"expected an address diagnostic, got: {error}"


@pytest.mark.pto
def test_2d_outer_vectorized_conditional_write_uses_a_branch_mask():
    """The vectorized coordinate is selected by the layout, not by the syntax."""
    E, F, lanes = 128, 4, 64

    @T.prim_func
    def main(A: T.Tensor((F, E), "int32"), C: T.Tensor((F, E), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((F, E), "int32")
            c = T.alloc_shared((F, E), "int32")
            T.copy(A, a)
            T.copy(A, c)
            with T.SimdVF(lanes=lanes):
                for i, j in T.Parallel(E, F):
                    if a[j, i] > 0:
                        c[j, i] = a[j, i] + i
            T.copy(c, C)

    stages, error = _lower_capture(main)
    assert error is None, f"the 2D outer-vectorized conditional must lower, got: {error}"
    stores = _vstores(stages["vectorize"])
    assert len(stores) == 1
    mask = _vstore_mask(stores[0])
    assert not mask.same_as(_single_root_mask(stages["vectorize"], lanes))
    _assert_no_read_back(stages["vectorize"], "c")


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.pto
def test_lane_uniform_store_is_rejected():
    E, lanes = 128, 128

    @T.prim_func
    def main(A: T.Tensor((E,), "float32"), B: T.Tensor((E,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((E,), "float32")
            b = T.alloc_shared((E,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    if i < E // 2:
                        b[0] = a[i]
            T.copy(b, B)

    _, error = _lower_capture(main, expect_error=True)
    assert error is not None, "a lane-uniform store must stay rejected at this stage"
    assert "lane-uniform" in str(error), f"expected the lane-uniform rejection, got: {error}"


@pytest.mark.pto
def test_while_inside_parallel_is_rejected():
    E, lanes = 128, 64

    @T.prim_func
    def main(A: T.Tensor((E,), "float32"), Y: T.Tensor((E,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((E,), "float32")
            y = T.alloc_shared((E,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    while a[i] > T.float32(0.0):
                        y[i] = T.float32(1.0)
            T.copy(y, Y)

    _, error = _lower_capture(main, expect_error=True)
    assert error is not None
    assert "while loops inside T.Parallel" in str(error), f"unexpected diagnostic: {error}"


def _unsupported_control_flow(kind):
    if kind == "pipelined":

        @T.prim_func
        def main(A: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
            with T.Kernel(1):
                a = T.alloc_shared((128,), "float32")
                y = T.alloc_shared((128,), "float32")
                T.copy(A, a)
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(128):
                        for k in T.Pipelined(4, num_stages=2):
                            y[i] = a[i] + T.float32(k)
                T.copy(y, Y)

        return main
    if kind == "break":

        @T.prim_func
        def main(A: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
            with T.Kernel(1):
                a = T.alloc_shared((128,), "float32")
                y = T.alloc_shared((128,), "float32")
                T.copy(A, a)
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(128):
                        for k in T.serial(4):
                            if a[i] > T.float32(0):
                                break
                            y[i] = a[i] + T.float32(k)
                T.copy(y, Y)

        return main
    if kind == "continue":

        @T.prim_func
        def main(A: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
            with T.Kernel(1):
                a = T.alloc_shared((128,), "float32")
                y = T.alloc_shared((128,), "float32")
                T.copy(A, a)
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(128):
                        for k in T.serial(4):
                            if a[i] > T.float32(0):
                                continue
                            y[i] = a[i] + T.float32(k)
                T.copy(y, Y)

        return main
    if kind == "lazy_call":

        @T.prim_func
        def main(A: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
            with T.Kernel(1):
                a = T.alloc_shared((128,), "float32")
                y = T.alloc_shared((128,), "float32")
                T.copy(A, a)
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(128):
                        y[i] = T.if_then_else(a[i] > T.float32(0), a[i], -a[i])
                T.copy(y, Y)

        return main


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind, diagnostic",
    [
        ("pipelined", "Pipelined loop cannot be nested inside a parallel loop"),
        ("break", "unsupported Call `tirx.break_loop`"),
        ("continue", "unsupported Call `tirx.continue_loop`"),
        ("lazy_call", "unsupported Call `tirx.if_then_else`"),
    ],
)
def test_unsupported_control_flow_is_rejected(kind, diagnostic):
    _, error = _lower_capture(_unsupported_control_flow(kind), expect_error=True)
    assert error is not None, f"{kind} must be rejected"
    assert diagnostic in str(error), str(error)


@pytest.mark.pto
def test_per_lane_scalar_inside_a_unit_is_rejected():
    E, lanes = 150, 64

    @T.prim_func
    def main(S: T.Tensor((E,), "float32"), Y: T.Tensor((E,), "float32")):
        with T.Kernel(1):
            s = T.alloc_shared((E,), "float32")
            y = T.alloc_shared((E,), "float32")
            T.copy(S, s)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    t = T.alloc_var("float32")
                    t = s[i]
                    y[i] = t
            T.copy(y, Y)

    _, error = _lower_capture(main, expect_error=True)
    assert error is not None, "a per-lane scalar must be rejected"
    assert "only UB (shared/shared.dyn) accesses are supported" in str(error), f"expected the scope diagnostic, got: {error}"


def _view_over_bound_pointer(func, tag="alias"):
    """Write one unit store through a view of a Bind-produced pointer."""

    state = {}

    def post(node):
        if isinstance(node, tvm.tirx.BufferStore) and "view" not in state:
            src = node.buffer
            pointer = tvm.tirx.Var(
                tag + "_ptr",
                tvm.ir.PointerType(tvm.ir.PrimType(src.dtype), src.scope()),
            )
            view = tvm.tirx.decl_buffer(src.shape, src.dtype, data=pointer, scope=src.scope())
            state["view"] = view
            state["bind"] = tvm.tirx.Bind(pointer, src.data)
            return tvm.tirx.BufferStore(view, node.value, node.indices)
        if isinstance(node, tvm.tirx.SeqStmt) and "bind" in state and "spliced" not in state:
            state["spliced"] = True
            return tvm.tirx.SeqStmt([state["bind"]] + list(node.seq))
        return None

    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, post, ["tirx.BufferStore", "tirx.SeqStmt"])
    return func.with_body(body)


@pytest.mark.pto
def test_buffer_view_over_a_bound_data_pointer_is_rejected():
    _, error = _lower_capture(_view_over_bound_pointer(_k_unconditional()), expect_error=True)
    assert error is not None
    assert "bound by a handle Bind" in str(error), f"unexpected diagnostic: {error}"


@contextmanager
def _invalid_shell_header_hook(case):
    """Inject a bad header at Verify so earlier simplification cannot erase it."""

    original = ascend_transform.VerifyParallelToPTO

    def factory():
        real = original()

        def run(mod):
            # Use a defined scalar parameter for the non-constant step case.
            functions = {name: func for name, func in mod.functions.items()}
            runtime_step = tvm.tirx.Var("runtime_step", "int32")
            if case == "runtime_step":
                functions = {
                    name: tvm.tirx.PrimFunc(list(func.params) + [runtime_step], func.body, func.ret_type, func.buffer_map, func.attrs)
                    for name, func in functions.items()
                }
                mod = tvm.IRModule(functions, mod.attrs)
            unit = _collect(mod, lambda n: isinstance(n, tvm.tirx.For) and n.kind == tvm.tirx.ForKind.PARALLEL)[0]

            def post(node):
                if isinstance(node, tvm.tirx.For) and node.loop_var.name == "_k":
                    minimum, extent, step = node.min, node.extent, node.step
                    local_bound = None
                    if case == "negative_extent":
                        extent = tvm.tirx.IntImm("int32", -1)
                    elif case == "lane_extent":
                        extent = unit.loop_var
                    elif case == "lane_minimum":
                        minimum = unit.loop_var
                    elif case == "buffer_extent":
                        loads = _collect(mod, lambda n: isinstance(n, tvm.tirx.BufferLoad))
                        source = next(load.buffer for load in loads if load.buffer.scope() in ("shared", "shared.dyn"))
                        extent = tvm.tirx.Cast("int32", tvm.tirx.BufferLoad(source, [0]))
                    elif case == "unit_bind_extent":
                        local_bound = tvm.tirx.Var("local_bound", "int32")
                        extent = local_bound
                    else:
                        step = {"zero_step": 0, "negative_step": -1, "runtime_step": runtime_step}[case]
                    shell = tvm.tirx.For(
                        node.loop_var,
                        minimum,
                        extent,
                        node.kind,
                        node.body,
                        node.thread_binding,
                        node.annotations,
                        step=step,
                    )
                    if local_bound is not None:
                        return tvm.tirx.SeqStmt([tvm.tirx.Bind(local_bound, node.extent), shell])
                    return shell
                return None

            functions = {
                name: func.with_body(tvm.tirx.stmt_functor.ir_transform(func.body, None, post)) for name, func in mod.functions.items()
            }
            return real(tvm.IRModule(functions, mod.attrs))

        return run

    ascend_transform.VerifyParallelToPTO = factory
    try:
        yield
    finally:
        ascend_transform.VerifyParallelToPTO = original


@pytest.mark.pto
@pytest.mark.parametrize(
    "case, diagnostic",
    [
        ("negative_extent", "negative extent"),
        ("zero_step", "positive constant step"),
        ("negative_step", "positive constant step"),
        ("runtime_step", "positive constant step"),
        ("lane_extent", "shell bounds must not reference"),
        ("lane_minimum", "shell bounds must not reference"),
        ("buffer_extent", "shell bounds must not reference"),
        ("unit_bind_extent", "shell bounds must not reference"),
    ],
)
def test_invalid_serial_shell_header_is_rejected(case, diagnostic):
    with _invalid_shell_header_hook(case):
        _, error = _lower_capture(_k_serial_inside_if(), expect_error=True)
    assert error is not None, f"{case} must be rejected"
    assert "[VerifyParallelToPTO] loop structure" in str(error), str(error)
    assert diagnostic in str(error), str(error)
