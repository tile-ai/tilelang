"""Loop-shell tests: T.serial inside T.Parallel, constant and runtime bounds.

Hardware independent: each case lowers TileLang IR for the PTO target with
:func:`tilelang.engine.lower.lower` and inspects the module produced by
``VectorizeParallelToPTO`` (no PTOAS/device compile and no device execution).

Expected contract after this stage:

* a constant-bound or runtime-bound ``T.serial`` loop inside ``T.Parallel`` is
  admitted by Verify as a preserved shell and copied through as a scalar loop;
  only its body is vectorized. The shell keeps its own For node and a runtime
  extent stays a runtime expression;
* the shell keeps its UB round-trip: a value read and written inside the loop
  stays in its shared buffer, and the seed store before the loop and the
  in-shell update target the same buffer. The per-lane register promotion an
  earlier draft assumed is not implemented. Ordering of the remaining UB
  accesses is handled by PTOAS barriers;
* a shell without a memory-carried value (no buffer both read and written
  inside the loop) is preserved as-is;
* Verify and Vectorize bind the same induction-variable range before entering
  the shell body: for the unsimplified address ``i * (1 + k // 4)`` with ``k in
  [0, 4)`` both prove the address lane-continuous, so no Simplify may run
  between them. The regression builds that address at the Verify boundary and
  runs Verify -> Vectorize on the same module;
* a shell whose bounds reference the lane variable, a variable bound inside the
  unit or a buffer load is rejected by Verify with a
  ``[VerifyParallelToPTO] loop structure`` diagnostic; a bound that is not a
  lane-uniform scalar expression (for example an opaque call) is rejected too.
  Generic undefined-reference checks belong to the frontend/TIR and are not
  repeated here.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

import tilelang.ascend.language as T
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_pto_target
from pto_parallel_test_utils import lower_capture as _lower_capture
import tvm

pytestmark = pytest.mark.pto


def _body_of(mod):
    assert len(mod.functions) == 1, f"expected a single function, got {list(mod.functions)}"
    return next(iter(mod.functions.values())).body


def _collect(root, predicate):
    """All statement/expression nodes under *root* that satisfy *predicate*."""
    found = []

    def visit(node):
        if predicate(node):
            found.append(node)

    tvm.tirx.stmt_functor.post_order_visit(root, visit)
    return found


def _contains_node(tree, node):
    """Whether *tree* contains the exact IR node *node*."""
    found = []

    def visit(candidate):
        found.append(candidate.same_as(node))

    tvm.tirx.stmt_functor.post_order_visit(tree, visit)
    return any(found)


def _call_name(node):
    if isinstance(node, tvm.tirx.Call):
        return getattr(node.op, "name", None)
    return None


def _is_vmi_call(node, name):
    return _call_name(node) == f"tl.vmi.{name}"


def _vmi_calls(root, name):
    return _collect(root, lambda node: _is_vmi_call(node, name))


def _access_ptr_buffer(expr):
    """Buffer named by the first BufferLoad of a tl.access_ptr descriptor."""
    loads = _collect(expr, lambda node: isinstance(node, tvm.tirx.BufferLoad))
    return loads[0].buffer if loads else None


def _vstores(root):
    return _vmi_calls(root, "vstore")


def _vstore_destination(store):
    return _access_ptr_buffer(store.args[1])


def _vload_buffers(root):
    buffers = []
    for call in _vmi_calls(root, "vload"):
        buffer = _access_ptr_buffer(call.args[0])
        if buffer is not None:
            buffers.append(buffer)
    return buffers


def _serial_loops(root):
    return _collect(root, lambda node: isinstance(node, tvm.tirx.For) and node.kind == tvm.tirx.ForKind.SERIAL)


def _serial_shells(root):
    """Innermost serial loops that still carry a converted store.

    The source shell qualifies. An enclosing chunk loop also contains the
    converted body, so it is excluded by the nested-shell check.
    """
    loops = [loop for loop in _serial_loops(root) if _vstores(loop.body)]
    shells = []
    for loop in loops:
        nested = [other for other in loops if not other.same_as(loop) and _contains_node(loop.body, other)]
        if not nested:
            shells.append(loop)
    return shells


def _buffer_stores(root):
    return _collect(root, lambda node: isinstance(node, tvm.tirx.BufferStore))


def _carries_a_buffer(body):
    """Whether the shell body reads and writes the same buffer."""
    destinations = [buffer for buffer in (_vstore_destination(store) for store in _vstores(body)) if buffer is not None]
    return any(read.same_as(destination) for read in _vload_buffers(body) for destination in destinations)


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _k_newton_inside(E, lanes, dtype="float32"):
    """Seed store + 3-step Newton self-RMW on y_ub: the canonical carry."""
    P = (E + lanes - 1) // lanes * lanes

    @T.prim_func
    def main(X: T.Tensor((P,), dtype), Y: T.Tensor((P,), dtype)):
        with T.Kernel(1):
            x_ub = T.alloc_shared((P,), dtype)
            y_ub = T.alloc_shared((P,), dtype)
            T.copy(X, x_ub)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    y_ub[i] = T.float32(1.0)
                    for _t in T.serial(3):
                        y_ub[i] = y_ub[i] * (T.float32(2.0) - x_ub[i] * y_ub[i])
            T.copy(y_ub, Y)

    return main


def _k_shell_no_carry(E, lanes, dtype="float32"):
    """Loop body only reads x and writes out: no carried value, no seed."""
    P = (E + lanes - 1) // lanes * lanes

    @T.prim_func
    def main(X: T.Tensor((P,), dtype), Y: T.Tensor((P,), dtype)):
        with T.Kernel(1):
            x_ub = T.alloc_shared((P,), dtype)
            out_ub = T.alloc_shared((P,), dtype)
            T.copy(X, x_ub)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    for _t in T.serial(3):
                        out_ub[i] = x_ub[i] * T.float32(2.0)
            T.copy(out_ub, Y)

    return main


def _k_shell_carried_store(E, lanes):
    """A serial shell that stores one value per lane: the range-proof canvas."""

    P = (E + lanes - 1) // lanes * lanes

    @T.prim_func
    def main(X: T.Tensor((P,), "float32"), Y: T.Tensor((P,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((P,), "float32")
            y_ub = T.alloc_shared((P,), "float32")
            T.copy(X, x_ub)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(E):
                    for _t in T.serial(4):
                        y_ub[i] = x_ub[i]
            T.copy(y_ub, Y)

    return main


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("E,lanes,tail", [(256, 64, False), (150, 128, True)])
def test_inside_serial_shell_is_preserved(E, lanes, tail):
    """The shell survives and still updates its carrier in place.

    The seed store outside the loop and the in-shell update must target the
    same buffer, so the carrier keeps round-tripping through UB instead of
    being promoted to a register. A non-divisible extent adds a per-chunk mask
    counter around both.
    """
    stages, error = _lower_capture(_k_newton_inside(E, lanes))
    assert error is None, f"the inside-serial form must lower, got: {error}"
    body = _body_of(stages["vectorize"])

    shells = _serial_shells(body)
    assert len(shells) == 1, f"expected exactly one preserved serial shell, got {len(shells)}"
    shell = shells[0]

    in_shell_stores = _vstores(shell.body)
    assert in_shell_stores, "the in-shell update must stay a store"
    carrier = _vstore_destination(in_shell_stores[0])
    assert carrier is not None, "the in-shell store must name its destination"
    assert any(read.same_as(carrier) for read in _vload_buffers(shell.body)), (
        "the shell must read the same buffer it writes (the carrier round-trips through UB)"
    )

    outside_stores = [store for store in _vstores(body) if not _contains_node(shell.body, store)]
    assert any(destination is not None and destination.same_as(carrier) for destination in map(_vstore_destination, outside_stores)), (
        "the seed store outside the shell must initialize the same carrier"
    )

    tail_masks = [call for call in _vmi_calls(body, "create_mask") if isinstance(call.args[0], tvm.tirx.BufferLoad)]
    if tail:
        assert len(tail_masks) == 1, f"expected one tail mask driven by the remaining counter, got {len(tail_masks)}"
        counter = tail_masks[0].args[0].buffer
        assert _collect(body, lambda node: isinstance(node, tvm.tirx.BufferStore) and node.buffer.same_as(counter)), (
            "the per-chunk tail mask must be driven by a stored remaining counter"
        )
        chunk_loops = [loop for loop in _serial_loops(body) if _contains_node(loop.body, tail_masks[0])]
        assert len(chunk_loops) == 1 and _contains_node(chunk_loops[0].body, shell), (
            "the shell must live inside the chunk loop that binds the tail mask"
        )
    else:
        assert not tail_masks, "a divisible extent must use the full mask, not a remaining counter"


def _assert_runtime_shell_structure(mod):
    """Inspect the same Vectorize artifact used by the runtime device test."""
    body = _body_of(mod)

    shells = [loop for loop in _serial_shells(body) if not isinstance(loop.extent, tvm.tirx.IntImm)]
    assert len(shells) == 2, f"both runtime shells must survive vectorization, got {len(shells)}"
    for shell in shells:
        assert not isinstance(shell.extent, tvm.tirx.IntImm), f"the trip count must stay a runtime expression, got {shell.extent}"
        assert _vstores(shell.body), "the shell body must keep its converted store"

    carried = [shell for shell in shells if _carries_a_buffer(shell.body)]
    plain = [shell for shell in shells if not _carries_a_buffer(shell.body)]
    assert len(carried) == 1 and len(plain) == 1, (
        f"one shell must carry UB state and one must not, got carried={len(carried)} plain={len(plain)}"
    )


def _with_shell_dependent_index(mod):
    """Rewrite the shell's store index to the unsimplified ``i * (1 + k // 4)``.

    The frontend and the pre-Verify Simplify fold that expression to ``i`` once
    the shell range is known, so the rewrite is applied to the module captured
    at the Verify boundary. Both passes then have to bind ``k in [0, 4)`` to
    prove the address lane-continuous.
    """
    func = next(iter(mod.functions.values()))
    shells = [loop for loop in _serial_loops(func.body) if _buffer_stores(loop.body)]
    assert len(shells) == 1, f"the serial shell must be present at the Verify boundary, got {len(shells)}"
    shell = shells[0]
    stores = _buffer_stores(shell.body)
    assert len(stores) == 1, f"the shell must have exactly one destination store, got {len(stores)}"
    target_store = stores[0]
    destination = target_store.buffer
    rewritten = []

    def rewrite(node):
        if (
            isinstance(node, tvm.tirx.BufferStore)
            and node.buffer.same_as(destination)
            and tvm.ir.structural_equal(node.indices[0], target_store.indices[0])
        ):
            rewritten.append(node)
            index = tvm.tirx.Mul(node.indices[0], 1 + shell.loop_var // 4)
            return tvm.tirx.BufferStore(node.buffer, node.value, [index])
        return None

    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, rewrite)
    assert rewritten, "the shell destination store must be rewritten"
    return tvm.IRModule({"main": func.with_body(body)}), destination


def test_verify_and_vectorize_bind_the_same_shell_range_before_proving_an_address():
    """Verify and Vectorize must bind the shell IV range before the body.

    ``i * (1 + k // 4)`` is lane-continuous only while ``k in [0, 4)`` is
    known. The unsimplified address is injected after the pre-Verify
    simplification, then the same module runs Verify -> Vectorize with no
    Simplify in between: a Vectorize that forgets the shell range rejects an
    address Verify admitted. Ported from PR #4523's
    ``test_vectorize_binds_the_shell_range_before_proving_an_address``.
    """
    stages, error = _lower_capture(_k_shell_carried_store(256, 64))
    assert error is None, f"the shell must lower, got: {error}"

    mutated, destination = _with_shell_dependent_index(stages["verify_input"])
    assert any(isinstance(store.indices[0], tvm.tirx.Mul) for store in _buffer_stores(_body_of(mutated))), (
        "the injected address must reach Verify unsimplified"
    )

    target = normalize_pto_target("pto")
    with target:
        try:
            verified = ascend_transform.VerifyParallelToPTO()(mutated)
        except Exception as exc:  # noqa: BLE001 - name the failing pass in the report
            raise AssertionError(f"Verify must admit the shell-range-dependent address, got: {exc}") from exc
        # Verify is read-only: Vectorize must still face the unsimplified
        # address, otherwise the range proof would not be exercised at all.
        assert any(isinstance(store.indices[0], tvm.tirx.Mul) for store in _buffer_stores(_body_of(verified))), (
            "Verify must not simplify the address it admitted"
        )
        try:
            vectorized = ascend_transform.VectorizeParallelToPTO()(verified)
        except Exception as exc:  # noqa: BLE001 - name the failing pass in the report
            raise AssertionError(f"Vectorize must bind the same shell range Verify used, got: {exc}") from exc

    shells = _serial_shells(_body_of(vectorized))
    assert len(shells) == 1, f"the shell must survive vectorization, got {len(shells)}"
    stores = _vstores(shells[0].body)
    assert len(stores) == 1, f"the shell body must keep exactly one destination store, got {len(stores)}"
    vectorized_destination = _vstore_destination(stores[0])
    assert vectorized_destination is not None and vectorized_destination.same_as(destination), (
        f"the vstore must still target the rewritten destination, got {vectorized_destination}"
    )


@contextmanager
def _opaque_extent_hook():
    """Replace the admitted serial shell's extent with an opaque extern call.

    The frontend cannot express such a bound, so the hook rewrites the module
    right before ``VerifyParallelToPTO`` runs. Everything else is untouched.
    """
    opaque = tvm.tirx.call_extern("int32", "pr11_trip_count")
    original = ascend_transform.VerifyParallelToPTO

    def factory():
        real = original()

        def run(mod):
            def post(node):
                if isinstance(node, tvm.tirx.For) and node.kind == tvm.tirx.ForKind.SERIAL:
                    return tvm.tirx.For(
                        node.loop_var,
                        node.min,
                        opaque,
                        node.kind,
                        node.body,
                        node.thread_binding,
                        node.annotations,
                    )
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


def test_opaque_call_in_shell_bounds_is_rejected():
    """A bound that mentions no lane variable is not automatically supported.

    The shell is copied into the vectorized loop header, so an opaque call would
    run once per chunk instead of once per source iteration and neither its
    result nor its side effects are proven.
    """
    E, lanes = 256, 64
    with _opaque_extent_hook():
        _, error = _lower_capture(_k_shell_no_carry(E, lanes), expect_error=True)
    assert error is not None, "an opaque call as a shell bound must be rejected"
    assert "lane-uniform scalar" in str(error), f"expected the lane-uniform bound diagnostic, got: {error}"
