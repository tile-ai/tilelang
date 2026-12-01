"""Device numeric and same-compile structure tests for PTO Parallel mask control flow.

One device compile per kernel pins a whole scenario family; the runtime inputs
are varied within the same compiled kernel.  Every kernel is compiled through
the real ``tilelang.compile(target="pto")`` pipeline while a TVM pass
instrument captures the module handed to ``tl.VerifyParallelToPTO`` and
``tl.VectorizeParallelToPTO`` and the module returned by Vectorize.  The
structure assertions therefore consume the *actual* artifact of the same
compile that the numeric checks run, instead of re-lowering a copy.

* ``_build_1d_shapes``: then-only / if-else / divergent destinations / nested
  If (inner write row plus the write after the inner If) / condition-source
  overwrite / branch Bind snapshot / explicit vector Select / scalar-bool
  Select (``Select(flag, a, b)``) / direct ``&`` and ``|`` compound If
  entries / nested If with an outer else / bare scalar-bool branch / mask vs
  scalar-bool EQ and NE / infinity.  Outputs are pre-initialised so a lane
  that must not be written keeps a visible sentinel.
* ``_build_serial_nests``: runtime ``T.serial`` inside an ``if`` (K=0/1/4),
  alternating thresholds that let a lane skip and later write again
  (``S_IF_SERIAL``), a UB state that stops updating at its threshold (``S_STATE``), the
  two scalar/varying nesting directions, and an outer ``T.serial`` whose body
  contains ``T.Parallel`` with a conditional one-sided update (the
  ``Serial -> Parallel -> if`` order, distinct from ``Parallel -> Serial``).
* ``_build_tail``: a compact ``E = LANES + 1`` region with a tail chunk whose
  condition is all-false and has an else arm, a plain chunk, and a
  ``T.Parallel(32)`` unit shorter than one VL.  Four units exercise a fresh
  per-unit root mask; sentinels outside each unit's extent must stay
  untouched.
* ``_build_2d``: two-dimensional multi-row unit with a non-divisible selected
  extent, a conditional and a following unconditional write; per-row
  ``remaining`` and the restored parent mask are exercised.
* ``_build_vl256``: a 256-lane branch mask with a short tail and an else arm;
  its padded output keeps an independent sentinel.
* ``_build_mixed_width_stores``: f32 conditions write f16/i8 and f16 conditions
  write f32, including a tail and inactive-lane sentinels.  The same branch
  mask is shared by b16/b8/b32 stores; the shared-mask granularity fix is
  tracked in https://github.com/hw-native-sys/PTOAS/issues/1766.
* ``_build_same_address_writeback``: the two-row complementary-mask kernel from
  the https://github.com/hw-native-sys/PTOAS/issues/1762 regression.  Both
  output rows are pre-filled in UB with 777 and the GM result starts at -333,
  so dropping either downstream masked store is visible.
* ``_build_predicate_kernel``: a small kernel whose real unit loads/stores get
  an explicit ``True`` access predicate injected immediately before Verify by
  the compile's pass instrument.  The test proves the field reaches Vectorize,
  is not carried into the converted access, and the full compile still works.
"""

import contextlib
import math
import os
import sys
from functools import lru_cache

import numpy as np
import pytest
import torch

with contextlib.suppress(ImportError):
    # The CPU wheel has no `torch.npu`; the device image registers it here.
    import torch_npu  # noqa: F401

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tilelang
import tilelang.ascend.language as T
import tvm
from tilelang.instrumentation import PassInstrumentationTool, compile_pass_instrumentation
from tvm.ir.instrument import pass_instrument

pytestmark = pytest.mark.pto

E, LANES = 256, 64
K_MAX = 4
SENTINEL = np.float32(-5.0)
RTOL, ATOL = 1e-5, 1e-6
# Scoped to this file's compiles: the race check is disabled through the pass
# config instead of a process-wide environment variable.
_PASS_CONFIGS = {tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True}


def _npu_available():
    if not hasattr(torch, "npu"):
        return False
    try:
        torch.randn(1, device=torch.device("npu"))
        torch.npu.synchronize()
        return True
    except Exception:  # noqa: BLE001
        return False


_NPU = _npu_available()
requires_npu = pytest.mark.skipif(not _NPU, reason="NPU runtime is unavailable")


def _dev():
    return torch.device("npu")


def _tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array)).to(_dev())


def _check(got, want, tag):
    bad_mask = ~np.isclose(got, want, rtol=RTOL, atol=ATOL, equal_nan=True)
    bad = int(bad_mask.sum())
    assert bad == 0, f"{tag}: {bad}/{want.size} mismatched; first: {np.flatnonzero(bad_mask)[:5]}"


# ---------------------------------------------------------------------------
# Same-compile pass instrumentation
# ---------------------------------------------------------------------------


class _StageArtifact:
    """Modules captured around Verify/Vectorize in one product compile."""

    def __init__(self):
        self.verify_input = None
        self.vectorize_input = None
        self.vectorize = None
        self.injected_predicates = 0

    def require_vectorize(self):
        assert self.vectorize is not None, (
            "the device compile never exposed tl.VectorizeParallelToPTO; the kernel cache may have skipped the lowering"
        )
        return self.vectorize


class _StageCaptureTool(PassInstrumentationTool):
    """Attach one capture instrument to the real JIT lowering PassContext."""

    def __init__(self, inject_true_predicates=False):
        self.inject_true_predicates = inject_true_predicates
        self.artifact = _StageArtifact()

    def create_pass_instrument(self):
        return _StageInstrument(self)


@pass_instrument
class _StageInstrument:
    """Capture Verify/Vectorize modules and optionally inject true predicates."""

    def __init__(self, tool):
        self.tool = tool

    def run_before_pass(self, mod, info):
        name = str(info.name)
        if name == "tl.VerifyParallelToPTO":
            if not _module_has_simdvf(mod):
                return
            artifact = self.tool.artifact
            if self.tool.inject_true_predicates and artifact.verify_input is None:
                artifact.injected_predicates += _install_true_predicates(mod)
            artifact.verify_input = mod.clone()
        elif name == "tl.VectorizeParallelToPTO" and _module_has_simdvf(mod):
            self.tool.artifact.vectorize_input = mod.clone()

    def run_after_pass(self, mod, info):
        if str(info.name) == "tl.VectorizeParallelToPTO" and _module_has_simdvf(mod):
            self.tool.artifact.vectorize = mod.clone()


def _module_has_simdvf(mod):
    for _, func in mod.functions_items():
        if not isinstance(func, tvm.tirx.PrimFunc):
            continue
        for node in _post_order(func.body):
            if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
                return True
    return False


def _simdvf_body(mod):
    for node in _post_order(_body_of(mod)):
        if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
            return node.body
    return None


def _install_true_predicates(mod):
    """Give every unit load/store an explicit constant-true access predicate.

    The mutation is applied in ``run_before_pass`` of Verify on the exact module
    the pass will consume, so the field provably reaches Verify and Vectorize
    rather than being erased by an earlier pass.
    """

    def predicate_postorder(node):
        if isinstance(node, tvm.tirx.BufferLoad) and node.predicate is None:
            return tvm.tirx.BufferLoad(node.buffer, node.indices, tvm.tirx.const(True, "bool"))
        if isinstance(node, tvm.tirx.BufferStore) and node.predicate is None:
            return tvm.tirx.BufferStore(node.buffer, node.value, node.indices, tvm.tirx.const(True, "bool"))
        return None

    def noop(node):
        return None

    def simdvf_preorder(node):
        if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
            return tvm.tirx.SBlock(
                node.iter_vars,
                node.reads,
                node.writes,
                node.name_hint,
                tvm.tirx.stmt_functor.ir_transform(node.body, noop, predicate_postorder),
                node.init,
                node.alloc_buffers,
                node.match_buffers,
                node.annotations,
            )
        return None

    updates = []
    injected = 0
    for global_var, func in list(mod.functions_items()):
        if not isinstance(func, tvm.tirx.PrimFunc):
            continue
        body = tvm.tirx.stmt_functor.ir_transform(func.body, simdvf_preorder, noop)
        if not body.same_as(func.body):
            updates.append((global_var, func.with_body(body)))
            injected += _unit_predicate_count(_simdvf_body_from_body(body))
    for global_var, new_func in updates:
        mod.update_func(global_var, new_func)
    return injected


def _simdvf_body_from_body(body):
    for node in _post_order(body):
        if isinstance(node, tvm.tirx.SBlock) and node.name_hint == "SIMD_VF":
            return node.body
    return None


def _predicate_count(module_body):
    count = 0
    for node in _post_order(module_body):
        if isinstance(node, (tvm.tirx.BufferLoad, tvm.tirx.BufferStore)) and node.predicate is not None:
            count += 1
    return count


def _unit_predicate_count(unit_body):
    if unit_body is None:
        return 0
    return _predicate_count(unit_body)


def _unpredicated_unit_accesses(unit_body):
    return [
        node for node in _post_order(unit_body) if isinstance(node, (tvm.tirx.BufferLoad, tvm.tirx.BufferStore)) and node.predicate is None
    ]


class _Compiled:
    def __init__(self, kernel, artifact):
        self.kernel = kernel
        self.artifact = artifact


def _compile_instrumented(builder, *, inject_true_predicates=False):
    tool = _StageCaptureTool(inject_true_predicates=inject_true_predicates)
    cache_was_enabled = tilelang.env.is_cache_enabled()
    # The captured artifact must come from a real lowering of this compile, so
    # an on-disk kernel cache hit (which skips the pipeline) is not acceptable.
    tilelang.env.disable_cache()
    try:
        with compile_pass_instrumentation(name=f"pto-device-{builder.__name__}", tools=[tool]):
            kernel = tilelang.compile(builder(), target="pto", pass_configs=_PASS_CONFIGS)
    finally:
        if cache_was_enabled:
            tilelang.env.enable_cache()
    tool.artifact.require_vectorize()
    return _Compiled(kernel, tool.artifact)


@lru_cache(maxsize=None)
def _compile_builder(builder):
    """Compile each builder once: a device compile dominates the test cost."""
    return _compile_instrumented(builder)


# ---------------------------------------------------------------------------
# TIR structure helpers (module produced by VectorizeParallelToPTO)
# ---------------------------------------------------------------------------


def _body_of(mod):
    assert len(mod.functions) == 1, f"expected a single function, got {list(mod.functions)}"
    return next(iter(mod.functions.values())).body


def _post_order(node):
    nodes = []
    tvm.tirx.stmt_functor.post_order_visit(node, nodes.append)
    return nodes


def _collect(mod, predicate):
    return [node for node in _post_order(_body_of(mod)) if predicate(node)]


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


def _bind_of(var, mod):
    for bind in _binds_in_order(mod):
        if bind.var.same_as(var):
            return bind
    return None


def _resolve_var(expr, mod, limit=8):
    """Follow a chain of Bind-defined Vars to its defining expression."""
    for _ in range(limit):
        if not isinstance(expr, tvm.tirx.Var):
            break
        value = _bind_value(expr, mod)
        if value is None:
            break
        expr = value
    return expr


def _dependency_nodes(expr, mod, limit=512):
    """Nodes reachable from *expr* through Bind definitions (SSA closure)."""
    nodes = []
    resolved = []
    pending = [expr]
    while pending and len(resolved) < limit:
        current = pending.pop()
        for node in _post_order(current):
            nodes.append(node)
            if isinstance(node, tvm.tirx.Var) and not any(node.same_as(var) for var in resolved):
                resolved.append(node)
                value = _bind_value(node, mod)
                if value is not None:
                    pending.append(value)
    return nodes


def _dependency_calls(expr, mod, *names):
    return [node for node in _dependency_nodes(expr, mod) if _call_name(node) in names]


def _ordered_statements(mod):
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


def _first_index(nodes, predicate):
    for index, node in enumerate(nodes):
        if predicate(node):
            return index
    return None


def _contains(outer, target):
    return any(node.same_as(target) for node in _post_order(outer))


def _expr_buffer_loads(expr):
    return [node.buffer.name for node in _post_order(expr) if isinstance(node, tvm.tirx.BufferLoad)]


def _operand_buffers(expr, mod):
    """Buffers read by *expr*, following the Bind definitions of nested Vars."""
    return [node.buffer.name for node in _dependency_nodes(expr, mod) if isinstance(node, tvm.tirx.BufferLoad)]


def _access_load(expr):
    loads = [node for node in _post_order(expr) if isinstance(node, tvm.tirx.BufferLoad)]
    assert loads, f"no BufferLoad in access descriptor: {expr}"
    return loads[0]


def _vstores(mod):
    return _collect(mod, lambda node: _is_vmi_call(node, "vstore"))


def _vstore_value(store):
    return store.args[0]


def _vstore_access(store):
    return store.args[1]


def _vstore_mask(store):
    return store.args[3]


def _access_buffer_name(access):
    return _access_load(access).buffer.name


def _access_row(access):
    load = _access_load(access)
    if len(load.indices) >= 2 and isinstance(load.indices[0], tvm.tirx.IntImm):
        return int(load.indices[0].value)
    return None


def _stores_to(mod, buffer_name):
    return [store for store in _vstores(mod) if _access_buffer_name(_vstore_access(store)) == buffer_name]


def _row_stores(mod, buffer_name):
    rows = {}
    for store in _stores_to(mod, buffer_name):
        row = _access_row(_vstore_access(store))
        if row is not None:
            rows.setdefault(row, []).append(store)
    return rows


def _vloads(mod):
    return _collect(mod, lambda node: _is_vmi_call(node, "vload"))


def _vload_buffer(call):
    return _access_load(call.args[0]).buffer.name


def _vload_rows(mod, buffer_name):
    rows = []
    for call in _vloads(mod):
        if _vload_buffer(call) != buffer_name:
            continue
        row = _access_row(call.args[0])
        if row is not None:
            rows.append((call, row))
    return rows


def _vload_buffers(mod):
    return [_vload_buffer(call) for call in _vloads(mod)]


def _assert_no_read_back(mod, buffer_name):
    assert buffer_name not in _vload_buffers(mod), f"a read-back vload of `{buffer_name}` must not be emitted; got {_vload_buffers(mod)}"


def _root_mask_binds(mod, lanes):
    """Binds of the unit root create_mask (shared full or remaining prefix)."""
    roots = []
    for bind in _binds_in_order(mod):
        value = bind.value
        if not _is_vmi_call(value, "create_mask"):
            continue
        arg = value.args[0]
        is_shared = isinstance(arg, tvm.tirx.IntImm) and int(arg.value) == lanes
        is_tail = isinstance(arg, tvm.tirx.BufferLoad) and arg.buffer.name.startswith("remaining")
        if is_shared or is_tail:
            roots.append(bind)
    return roots


def _single_root_mask(mod, lanes):
    roots = _root_mask_binds(mod, lanes)
    assert len(roots) == 1, f"expected exactly one root mask, got {roots}"
    return roots[0].var


def _mask_and_parts(var, mod):
    """(parent, condition) of a mask bound as ``vand(parent, condition)``."""
    value = _bind_value(var, mod)
    assert _is_vmi_call(value, "vand"), f"mask {var} is not bound by vand: {value}"
    assert len(value.args) == 2, value
    return value.args[0], value.args[1]


def _mask_complement_parts(var, mod):
    """(parent, then_mask) of a mask bound as ``vand(parent, vnot(then))``."""
    parent, complement = _mask_and_parts(var, mod)
    resolved = _resolve_var(complement, mod)
    assert _is_vmi_call(resolved, "vnot"), f"expected vnot in {resolved}"
    return parent, resolved.args[0]


def _enclosing_fors(mod, target):
    """For nodes (innermost first) whose body contains *target*."""
    return [loop for loop in _collect(mod, lambda node: isinstance(node, tvm.tirx.For)) if _contains(loop.body, target)]


def _for_containing(mod, target, var_name):
    matches = [loop for loop in _enclosing_fors(mod, target) if loop.loop_var.name == var_name]
    return matches[0] if matches else None


def _for_extent(loop):
    extent = loop.extent
    assert isinstance(extent, tvm.tirx.IntImm), f"expected a constant trip count, got {extent}"
    return int(extent.value)


def _distinct(items):
    unique = []
    for item in items:
        assert item is not None, "expected a resolved loop/mask node, got None"
        if not any(item.same_as(other) for other in unique):
            unique.append(item)
    return unique


def _then_mask_and_parent(store, mod):
    mask = _vstore_mask(store)
    parent, condition = _mask_and_parts(mask, mod)
    return mask, parent, condition


def _assert_root_threshold(compare, root, buffer_name, mod):
    assert _call_name(compare) in ("tl.vmi.vcmp", "tl.vmi.vcmps"), f"expected a vector compare, got {compare}"
    assert any(buffer_name in _operand_buffers(arg, mod) for arg in compare.args[:2]), f"the compare must read `{buffer_name}`"
    assert compare.args[2].same_as(root), "the compare must be seeded with the current execution mask"


# ---------------------------------------------------------------------------
# Kernel 1: 1D branch shapes
# ---------------------------------------------------------------------------

R_THEN, R_ELSE, R_DIV_Y, R_DIV_Z = 0, 1, 2, 3
R_NESTED_INNER, R_NESTED_AFTER = 4, 5
R_CO, R_BIND, R_SELECT, R_SEL_FLAG = 6, 7, 8, 9
R_BOOL_SEL, R_BOOL_IF, R_OR, R_NESTED_ELSE = 10, 11, 12, 13
R_SCALAR_BOOL, R_EQ, R_NE, R_INF = 14, 15, 16, 17
ROWS = 18


def _build_1d_shapes():
    @T.prim_func
    def main(
        X: T.Tensor((E,), "float32"),
        Z: T.Tensor((E,), "float32"),
        A: T.Tensor((E,), "float32"),
        B: T.Tensor((E,), "float32"),
        XC: T.Tensor((E,), "float32"),
        AB: T.Tensor((E,), "float32"),
        YINIT: T.Tensor((ROWS, E), "float32"),
        flag: T.bool,
        Y: T.Tensor((ROWS, E), "float32"),
        XOUT: T.Tensor((E,), "float32"),
        ABOUT: T.Tensor((E,), "float32"),
    ):
        with T.Kernel(1):
            x_ub = T.alloc_shared((E,), "float32")
            z_ub = T.alloc_shared((E,), "float32")
            a_ub = T.alloc_shared((E,), "float32")
            b_ub = T.alloc_shared((E,), "float32")
            xc_ub = T.alloc_shared((E,), "float32")
            ab_ub = T.alloc_shared((E,), "float32")
            y_ub = T.alloc_shared((ROWS, E), "float32")
            T.copy(X, x_ub)
            T.copy(Z, z_ub)
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            T.copy(XC, xc_ub)
            T.copy(AB, ab_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(E):
                    # then-only: false lanes keep the sentinel.
                    if x_ub[i] > T.float32(0.0):
                        y_ub[R_THEN, i] = T.float32(1.0)
                    # if-else.
                    if x_ub[i] > T.float32(0.0):
                        y_ub[R_ELSE, i] = T.float32(1.0)
                    else:
                        y_ub[R_ELSE, i] = T.float32(2.0)
                    # divergent destinations from the same condition.
                    if x_ub[i] > T.float32(0.0):
                        y_ub[R_DIV_Y, i] = T.float32(3.0)
                    else:
                        y_ub[R_DIV_Z, i] = T.float32(4.0)
                    # Nested If: the inner write keeps its own row, and the
                    # write after the inner If (still inside the outer arm)
                    # restores the outer branch mask.
                    if x_ub[i] > T.float32(0.0):
                        if z_ub[i] > T.float32(0.0):  # noqa: SIM102 - the nesting is under test
                            y_ub[R_NESTED_INNER, i] = T.float32(5.0)
                        y_ub[R_NESTED_AFTER, i] = T.float32(6.0)
                    # The condition source is overwritten in both arms: both
                    # writes must use the entry condition.
                    if xc_ub[i] > T.float32(0.0):
                        xc_ub[i] = T.float32(0.0)
                        y_ub[R_CO, i] = T.float32(1.0)
                    else:
                        xc_ub[i] = T.float32(-1.0)
                        y_ub[R_CO, i] = T.float32(2.0)
                    # A Bind inside each arm snapshots the source before the
                    # arm's own write; the two arms have independent scopes.
                    if x_ub[i] > T.float32(0.0):
                        t = ab_ub[i]
                        ab_ub[i] = T.float32(0.0)
                        y_ub[R_BIND, i] = t
                    else:
                        t = ab_ub[i]
                        ab_ub[i] = T.float32(-1.0)
                        y_ub[R_BIND, i] = t
                    # Explicit Select with a vector condition and a scalar-bool
                    # condition (the latter needs the bool->mask path).
                    y_ub[R_SELECT, i] = tvm.tirx.Select(x_ub[i] > T.float32(0.0), a_ub[i], b_ub[i])
                    y_ub[R_SEL_FLAG, i] = tvm.tirx.Select(flag, a_ub[i], b_ub[i])
                    y_ub[R_BOOL_SEL, i] = tvm.tirx.Select(
                        (x_ub[i] > T.float32(0.0)) & (z_ub[i] > T.float32(0.0)),
                        a_ub[i],
                        b_ub[i],
                    )
                    # Direct compound-condition If entries (not nested Ifs and
                    # not Selects): `&` with both arms, `|` then-only.
                    if (a_ub[i] > T.float32(0.0)) & (b_ub[i] > T.float32(0.0)):
                        y_ub[R_BOOL_IF, i] = T.float32(1.0)
                    else:
                        y_ub[R_BOOL_IF, i] = T.float32(2.0)
                    if (x_ub[i] > T.float32(0.0)) | (z_ub[i] > T.float32(0.0)):
                        y_ub[R_OR, i] = T.float32(1.0)
                    # Nested If with an outer else: outer-true/inner-false
                    # keeps the sentinel, outer-false writes the else value.
                    if a_ub[i] > T.float32(0.0):
                        if b_ub[i] > T.float32(0.0):  # noqa: SIM102 - the nesting is under test
                            y_ub[R_NESTED_ELSE, i] = T.float32(1.0)
                    else:
                        y_ub[R_NESTED_ELSE, i] = T.float32(2.0)
                    # Bare scalar-bool branch (both flag values are run).
                    if flag:
                        y_ub[R_SCALAR_BOOL, i] = a_ub[i]
                    else:
                        y_ub[R_SCALAR_BOOL, i] = b_ub[i]
                    # Mask vs scalar-bool EQ/NE inside an outer varying branch.
                    # Both the inner vector compare and the final store use the
                    # outer execution mask; a false selected value still writes
                    # 0 on an outer-active lane.
                    if z_ub[i] > T.float32(0.0):
                        y_ub[R_EQ, i] = tvm.tirx.Select((a_ub[i] > T.float32(0.0)) == flag, T.float32(1.0), T.float32(0.0))
                        y_ub[R_NE, i] = tvm.tirx.Select((a_ub[i] > T.float32(0.0)) != flag, T.float32(1.0), T.float32(0.0))
                    # The infinity sentinel becomes a FloatImm constant.
                    y_ub[R_INF, i] = tvm.tirx.Select(
                        x_ub[i] > T.float32(0.0),
                        a_ub[i],
                        -T.infinity("float32"),
                    )
            T.copy(y_ub, Y)
            T.copy(xc_ub, XOUT)
            T.copy(ab_ub, ABOUT)

    return main


def _inputs_1d(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    z = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    a = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    b = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    return x, z, a, b


def _gold_1d(x, z, a, b, flag):
    yinit = np.full((ROWS, E), 7.0, dtype=np.float32)
    y = yinit.copy()
    y[R_THEN] = np.where(x > 0, 1.0, 7.0)
    y[R_ELSE] = np.where(x > 0, 1.0, 2.0)
    y[R_DIV_Y] = np.where(x > 0, 3.0, 7.0)
    y[R_DIV_Z] = np.where(x > 0, 7.0, 4.0)
    y[R_NESTED_INNER] = np.where((x > 0) & (z > 0), 5.0, 7.0)
    y[R_NESTED_AFTER] = np.where(x > 0, 6.0, 7.0)
    y[R_CO] = np.where(x > 0, 1.0, 2.0)
    y[R_BIND] = a  # the entry values of `ab`, which is a copy of `a`
    y[R_SELECT] = np.where(x > 0, a, b)
    y[R_SEL_FLAG] = np.where(flag, a, b)
    y[R_BOOL_SEL] = np.where((x > 0) & (z > 0), a, b)
    y[R_BOOL_IF] = np.where((a > 0) & (b > 0), 1.0, 2.0)
    y[R_OR] = np.where((x > 0) | (z > 0), 1.0, 7.0)
    y[R_NESTED_ELSE] = np.where(a > 0, np.where(b > 0, 1.0, 7.0), 2.0)
    y[R_SCALAR_BOOL] = np.where(flag, a, b)
    y[R_EQ] = np.where(z > 0, np.where((a > 0) == flag, 1.0, 0.0), 7.0)
    y[R_NE] = np.where(z > 0, np.where((a > 0) != flag, 1.0, 0.0), 7.0)
    y[R_INF] = np.where(x > 0, a, np.float32(-np.inf))
    xout = np.where(x > 0, np.float32(0.0), np.float32(-1.0))
    about = np.where(x > 0, np.float32(0.0), np.float32(-1.0))
    return y.astype(np.float32), xout.astype(np.float32), about.astype(np.float32)


def _run_1d(x, z, a, b, flag):
    kernel = _compile_builder(_build_1d_shapes).kernel
    yinit = np.full((ROWS, E), 7.0, dtype=np.float32)
    y = np.zeros((ROWS, E), dtype=np.float32)
    xout = np.zeros(E, dtype=np.float32)
    about = np.zeros(E, dtype=np.float32)
    dev_y, dev_xout, dev_about = _tensor(y), _tensor(xout), _tensor(about)
    kernel(
        _tensor(x),
        _tensor(z),
        _tensor(a),
        _tensor(b),
        _tensor(x.copy()),
        _tensor(a.copy()),
        _tensor(yinit),
        bool(flag),
        dev_y,
        dev_xout,
        dev_about,
    )
    return dev_y.cpu().numpy(), dev_xout.cpu().numpy(), dev_about.cpu().numpy()


def _assert_interleaved_coverage(x, z, a, b):
    """The migrated shapes need every branch combination to actually occur."""
    assert np.any((x > 0) & (z > 0)), "no lane with parent-true/child-true"
    assert np.any((x > 0) & ~(z > 0)), "no lane with parent-true/child-false"
    assert np.any(~(x > 0) & (z > 0)), "no lane with parent-false/child-true"
    assert np.any((x > 0) & ~(z > 0)), "no OR left-only lane"
    assert np.any(~(x > 0) & (z > 0)), "no OR right-only lane"
    assert np.any(~(x > 0) & ~(z > 0)), "no OR both-false lane"
    assert np.any((a > 0) & (b > 0)), "no nested-else both-true lane"
    assert np.any((a > 0) & ~(b > 0)), "no nested-else outer-true/inner-false lane"
    assert np.any(~(a > 0)), "no nested-else outer-false lane"


@requires_npu
@pytest.mark.parametrize("variant", ["interleaved", "all_true", "all_false"])
def test_1d_branch_shapes_numeric(variant):
    x, z, a, b = _inputs_1d(1)
    if variant == "all_true":
        x = np.abs(x) + 0.5
    elif variant == "all_false":
        x = -np.abs(x) - 0.5
    else:
        _assert_interleaved_coverage(x, z, a, b)
    for flag in (True, False):
        got_y, got_xout, got_about = _run_1d(x, z, a, b, flag)
        want_y, want_xout, want_about = _gold_1d(x, z, a, b, flag)
        tag = f"{variant} flag={flag}"
        for row in range(ROWS):
            _check(got_y[row], want_y[row], f"{tag} row {row}")
        _check(got_xout, want_xout, f"{tag} condition-overwrite x")
        _check(got_about, want_about, f"{tag} branch-bind source")


@requires_npu
def test_1d_branch_mask_structure():
    """Branch masks of the 1D kernel, from the device compile's Vectorize output."""
    mod = _compile_builder(_build_1d_shapes).artifact.require_vectorize()
    rows = _row_stores(mod, "y_ub")
    assert set(rows) == set(range(ROWS)), f"missing 1D rows: {sorted(set(range(ROWS)) - set(rows))}"
    root = _single_root_mask(mod, LANES)
    _assert_no_read_back(mod, "y_ub")

    # 01: then-only uses one branch mask intersected with the root, no complement.
    then_store = rows[R_THEN][0]
    assert len(rows[R_THEN]) == 1
    then_mask, parent, condition = _then_mask_and_parent(then_store, mod)
    assert parent.same_as(root)
    _assert_root_threshold(_resolve_var(condition, mod), root, "x_ub", mod)

    # 01: if-else builds the complement from the same entry condition, before
    # any branch store.
    assert len(rows[R_ELSE]) == 2
    else_then, else_else = (rows[R_ELSE][0], rows[R_ELSE][1])
    then_mask = _vstore_mask(else_then)
    else_mask = _vstore_mask(else_else)
    assert not then_mask.same_as(else_mask)
    assert _mask_and_parts(then_mask, mod)[0].same_as(root)
    else_parent, else_then_operand = _mask_complement_parts(else_mask, mod)
    assert else_parent.same_as(root)
    assert else_then_operand.same_as(then_mask), "the else mask must complement the companion then mask"
    ordered = _ordered_statements(mod)
    mask_indices = [
        index
        for index, node in enumerate(ordered)
        if isinstance(node, tvm.tirx.Bind) and (node.var.same_as(then_mask) or node.var.same_as(else_mask))
    ]
    store_indices = [
        index
        for index, node in enumerate(ordered)
        if isinstance(node, tvm.tirx.Evaluate) and any(node.value.same_as(store) for store in (else_then, else_else))
    ]
    assert len(mask_indices) == 2 and len(store_indices) == 2
    assert max(mask_indices) < min(store_indices), "both branch masks must dominate every branch store"

    # 01: divergent destinations keep their own arm mask and no read-back.
    div_stores = rows[R_DIV_Y][0], rows[R_DIV_Z][0]
    div_then = _vstore_mask(div_stores[0])
    div_else = _vstore_mask(div_stores[1])
    assert not div_then.same_as(div_else)
    assert _mask_and_parts(div_then, mod)[0].same_as(root)
    div_else_parent, div_else_then = _mask_complement_parts(div_else, mod)
    assert div_else_parent.same_as(root)
    assert div_else_then.same_as(div_then)

    # 05: the inner mask intersects the outer branch mask; the write after the
    # inner If restores the outer mask (and follows the root).
    inner_mask = _vstore_mask(rows[R_NESTED_INNER][0])
    after_mask = _vstore_mask(rows[R_NESTED_AFTER][0])
    inner_parent, inner_condition = _mask_and_parts(inner_mask, mod)
    assert inner_parent.same_as(after_mask), "the nested mask must intersect the outer branch mask"
    after_parent, _ = _mask_and_parts(after_mask, mod)
    assert after_parent.same_as(root)
    inner_compare = _resolve_var(inner_condition, mod)
    _assert_root_threshold(inner_compare, after_mask, "z_ub", mod)

    # 16: direct `&` If entry combines the two vector compares, then intersects
    # the root; the else arm complements the combined mask.
    assert len(rows[R_BOOL_IF]) == 2
    and_mask = _vstore_mask(rows[R_BOOL_IF][0])
    and_parent, and_condition = _mask_and_parts(and_mask, mod)
    assert and_parent.same_as(root)
    combined = _resolve_var(and_condition, mod)
    assert _call_name(combined) == "tl.vmi.vand", f"expected a direct `&` combine, got {combined}"
    for operand, buffer_name in zip(combined.args, ("a_ub", "b_ub")):
        compare = _resolve_var(operand, mod)
        _assert_root_threshold(compare, root, buffer_name, mod)
    and_else_parent, and_else_then = _mask_complement_parts(_vstore_mask(rows[R_BOOL_IF][1]), mod)
    assert and_else_parent.same_as(root) and and_else_then.same_as(and_mask)

    # 16: direct `|` If entry (then-only) combines the two compares with vor.
    assert len(rows[R_OR]) == 1
    or_mask = _vstore_mask(rows[R_OR][0])
    or_parent, or_condition = _mask_and_parts(or_mask, mod)
    assert or_parent.same_as(root)
    combined = _resolve_var(or_condition, mod)
    assert _call_name(combined) == "tl.vmi.vor", f"expected a direct `|` combine, got {combined}"
    for operand, buffer_name in zip(combined.args, ("x_ub", "z_ub")):
        compare = _resolve_var(operand, mod)
        _assert_root_threshold(compare, root, buffer_name, mod)

    # Outer-else nesting: outer-true/inner-false keeps the sentinel (no store),
    # the inner store intersects the outer mask and the outer else complements
    # the outer mask.
    nested_else_stores = rows[R_NESTED_ELSE]
    assert len(nested_else_stores) == 2
    inner_store, outer_else_store = nested_else_stores
    inner_mask = _vstore_mask(inner_store)
    outer_mask, inner_condition = _mask_and_parts(inner_mask, mod)
    assert _mask_and_parts(outer_mask, mod)[0].same_as(root)
    _assert_root_threshold(_resolve_var(inner_condition, mod), outer_mask, "b_ub", mod)
    outer_parent, outer_condition = _mask_and_parts(outer_mask, mod)
    assert outer_parent.same_as(root)
    _assert_root_threshold(_resolve_var(outer_condition, mod), root, "a_ub", mod)
    outer_else_parent, outer_else_then = _mask_complement_parts(_vstore_mask(outer_else_store), mod)
    assert outer_else_parent.same_as(root) and outer_else_then.same_as(outer_mask)

    # 09/16: a bare scalar-bool branch survives as a scalar If; both arms run
    # under the enclosing root mask.
    scalar_stores = rows[R_SCALAR_BOOL]
    assert len(scalar_stores) == 2
    branches = _collect(mod, lambda node: isinstance(node, tvm.tirx.IfThenElse))
    assert len(branches) == 1, "the bare scalar-bool branch must stay the only scalar If"
    branch = branches[0]
    assert isinstance(branch.condition, tvm.tirx.Var) and branch.condition.dtype == tvm.DataType("bool")
    assert _contains(branch.then_case, scalar_stores[0])
    assert _contains(branch.else_case, scalar_stores[1])
    for store in scalar_stores:
        assert _vstore_mask(store).same_as(root), "a scalar If's arms run under the enclosing mask"

    # 17: mask vs scalar-bool EQ/NE. The outer z>0 mask is the store mask; the
    # inner a>0 vector compare that feeds *this row's* selected value is seeded
    # with that same outer mask.
    eq_store, ne_store = rows[R_EQ][0], rows[R_NE][0]
    outer_mask = _vstore_mask(eq_store)
    assert _vstore_mask(ne_store).same_as(outer_mask), "both rows share the outer execution mask"
    outer_parent, outer_condition = _mask_and_parts(outer_mask, mod)
    assert outer_parent.same_as(root)
    _assert_root_threshold(_resolve_var(outer_condition, mod), root, "z_ub", mod)
    inner_compares = {}
    for name, store in (("eq", eq_store), ("ne", ne_store)):
        compares = [
            call
            for call in _dependency_calls(_vstore_value(store), mod, "tl.vmi.vcmp", "tl.vmi.vcmps")
            if call.args[2].same_as(outer_mask) and any("a_ub" in _operand_buffers(arg, mod) for arg in call.args[:2])
        ]
        assert len(compares) == 1, f"row {name} must consume exactly one inner a>0 compare seeded by the outer mask"
        inner_compares[name] = compares[0]
        # The EQ/NE truth table itself is built from mask logic, not vcmp on bool.
        assert _dependency_calls(_vstore_value(store), mod, "tl.vmi.vor"), f"row {name} needs a mask truth table"
    assert not inner_compares["eq"].same_as(inner_compares["ne"]), "each row evaluates its own comparison"


@requires_npu
def test_1d_expression_structure():
    """Condition snapshot, Bind, Select, infinity and no-read-back structure."""
    mod = _compile_builder(_build_1d_shapes).artifact.require_vectorize()
    rows = _row_stores(mod, "y_ub")
    root = _single_root_mask(mod, LANES)
    _assert_no_read_back(mod, "y_ub")

    # 03: the condition source is read once at the If entry, before either arm
    # writes it or the branch destination.
    assert len(rows[R_CO]) == 2
    co_stores = rows[R_CO]
    xb_stores = _stores_to(mod, "xc_ub")
    assert len(xb_stores) == 2, f"each arm overwrites the condition source once, got {len(xb_stores)}"
    assert _vload_buffers(mod).count("xc_ub") == 1, "the condition source must be read exactly once"
    ordered = _ordered_statements(mod)
    condition_load = _first_index(
        ordered,
        lambda node: isinstance(node, tvm.tirx.Bind) and _is_vmi_call(node.value, "vload") and "xc_ub" in _expr_buffer_loads(node.value),
    )
    first_branch_store = _first_index(
        ordered,
        lambda node: isinstance(node, tvm.tirx.Evaluate) and any(node.value.same_as(store) for store in co_stores + xb_stores),
    )
    assert condition_load is not None and first_branch_store is not None
    assert condition_load < first_branch_store, "both arms must use the entry condition, not a re-read after a write"
    co_then_mask = _vstore_mask(co_stores[0])
    co_else_mask = _vstore_mask(co_stores[1])
    assert _mask_complement_parts(co_else_mask, mod)[1].same_as(co_then_mask)
    assert _vstore_mask(xb_stores[0]).same_as(co_then_mask)
    assert _vstore_mask(xb_stores[1]).same_as(co_else_mask)

    # 04: each arm's Bind reads the source once and the y write consumes that
    # snapshot (not the overwritten value).
    bind_stores = rows[R_BIND]
    assert len(bind_stores) == 2
    ab_stores = _stores_to(mod, "ab_ub")
    assert len(ab_stores) == 2
    ab_loads = [call for call in _vloads(mod) if _vload_buffer(call) == "ab_ub"]
    assert len(ab_loads) == 2, "each arm snapshots the source exactly once"
    for index, store in enumerate(bind_stores):
        dependencies = _dependency_nodes(_vstore_value(store), mod)
        assert any(_is_vmi_call(node, "vload") and "ab_ub" in _expr_buffer_loads(node) for node in dependencies), (
            "the y store must consume its arm's snapshot Bind"
        )
        assert any(call.same_as(ab_loads[index]) for call in dependencies if _is_vmi_call(call, "vload")), (
            "each arm's y store must consume its own arm read, not the sibling's"
        )
    assert _vstore_mask(bind_stores[0]).same_as(_vstore_mask(ab_stores[0]))
    assert _vstore_mask(bind_stores[1]).same_as(_vstore_mask(ab_stores[1]))
    assert _mask_complement_parts(_vstore_mask(bind_stores[1]), mod)[1].same_as(_vstore_mask(bind_stores[0]))

    # 16: a vector-condition Select keeps the root store mask and compares
    # under it.
    select_store = rows[R_SELECT][0]
    assert _vstore_mask(select_store).same_as(root)
    selects = _dependency_calls(_vstore_value(select_store), mod, "tl.vmi.vsel")
    assert len(selects) == 1
    select_compare = _resolve_var(selects[0].args[0], mod)
    _assert_root_threshold(select_compare, root, "x_ub", mod)

    # 16: Select(flag, a, b) needs an explicit scalar-bool -> full-mask path.
    flag_store = rows[R_SEL_FLAG][0]
    assert _vstore_mask(flag_store).same_as(root)
    selects = _dependency_calls(_vstore_value(flag_store), mod, "tl.vmi.vsel")
    assert len(selects) == 1
    flag_mask = _resolve_var(selects[0].args[0], mod)
    assert _is_vmi_call(flag_mask, "create_mask"), f"expected a bool->mask create_mask, got {flag_mask}"
    assert not flag_mask.same_as(root), "the scalar-bool Select mask must not reuse the root mask"
    active_count = _resolve_var(flag_mask.args[0], mod)
    assert isinstance(active_count, tvm.tirx.Select), f"expected a scalar active-count Select, got {active_count}"
    assert isinstance(active_count.condition, tvm.tirx.Var) and active_count.condition.dtype == tvm.DataType("bool")

    # 16: the boolean Select combines its compares with mask logic under root.
    bool_select_store = rows[R_BOOL_SEL][0]
    assert _vstore_mask(bool_select_store).same_as(root)
    assert _dependency_calls(_vstore_value(bool_select_store), mod, "tl.vmi.vand", "tl.vmi.vsel")
    bool_compares = _dependency_calls(_vstore_value(bool_select_store), mod, "tl.vmi.vcmp", "tl.vmi.vcmps")
    seeded = [call for call in bool_compares if call.args[2].same_as(root)]
    assert len(seeded) == 2, "both operands of the boolean Select compare under the root mask"

    # 19: infinity becomes a target-dtype FloatImm and the frontend call is
    # gone; the guarded store survives.
    inf_store = rows[R_INF][0]
    assert _vstore_mask(inf_store).same_as(root)
    body = _body_of(mod)
    assert "infinity" not in str(body), "the frontend infinity op must not survive Vectorize"
    inf_calls = [node for node in _post_order(body) if _call_name(node) in ("tl.infinity", "tir.infinity")]
    assert not inf_calls, f"frontend infinity calls remain: {inf_calls}"
    inf_constants = [node for node in _post_order(body) if isinstance(node, tvm.tirx.FloatImm) and math.isinf(node.value)]
    assert inf_constants, "infinity must become a FloatImm"
    assert all(constant.dtype == tvm.DataType("float32") for constant in inf_constants), [constant.dtype for constant in inf_constants]
    assert any(
        isinstance(node, tvm.tirx.FloatImm) and math.isinf(node.value) for node in _dependency_nodes(_vstore_value(inf_store), mod)
    ), "the R_INF store value must consume the infinity constant"


# ---------------------------------------------------------------------------
# Kernel 2: serial / If nesting
# ---------------------------------------------------------------------------

S_SERIAL_IF, S_FIXED_COND, S_IF_SERIAL, S_STATE = 0, 1, 2, 3
S_SCALAR_OUTER, S_SCALAR_INNER, S_SERIAL_ACC = 4, 5, 6
SERIAL_ROWS = 7
# Thresholds alternate so a lane with x == 0 is false/true/false/true; with
# K = 0/1/4 its count is 0/0/2.
THRESHOLDS = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
ZERO_LANE = 0


def _build_serial_nests():
    @T.prim_func
    def main(
        X: T.Tensor((E,), "float32"),
        Thresh: T.Tensor((K_MAX,), "float32"),
        YINIT: T.Tensor((SERIAL_ROWS, E), "float32"),
        iters: T.int32,
        flag: T.bool,
        Y: T.Tensor((SERIAL_ROWS, E), "float32"),
        XB: T.Tensor((E,), "float32"),
    ):
        with T.Kernel(1):
            x_ub = T.alloc_shared((E,), "float32")
            thr_ub = T.alloc_shared((K_MAX,), "float32")
            y_ub = T.alloc_shared((SERIAL_ROWS, E), "float32")
            xb_ub = T.alloc_shared((E,), "float32")
            T.copy(X, x_ub)
            T.copy(Thresh, thr_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(E):
                    # Runtime serial inside an If: the outer condition is fixed.
                    y_ub[S_SERIAL_IF, i] = T.float32(0.0)
                    if x_ub[i] > T.float32(0.0):
                        for _k in T.serial(iters):
                            y_ub[S_SERIAL_IF, i] = y_ub[S_SERIAL_IF, i] + T.float32(1.0)
                    # Same shape, but the loop body overwrites the condition
                    # source. The entry mask must stay fixed: iters updates,
                    # then the source is zero for the remaining iterations.
                    xb_ub[i] = x_ub[i]
                    y_ub[S_FIXED_COND, i] = T.float32(0.0)
                    if xb_ub[i] > T.float32(0.0):
                        for _k in T.serial(iters):
                            y_ub[S_FIXED_COND, i] = y_ub[S_FIXED_COND, i] + T.float32(1.0)
                            xb_ub[i] = T.float32(0.0)
                    # If inside a runtime serial: the condition (over UB and the
                    # induction variable) is re-evaluated every iteration.
                    y_ub[S_IF_SERIAL, i] = T.float32(0.0)
                    for k in T.serial(iters):
                        if x_ub[i] > thr_ub[k]:
                            y_ub[S_IF_SERIAL, i] = y_ub[S_IF_SERIAL, i] + T.float32(1.0)
                    # The state changes until the lane stops satisfying the condition.
                    y_ub[S_STATE, i] = T.float32(0.0)
                    for _k in T.serial(iters):
                        if y_ub[S_STATE, i] < x_ub[i]:
                            y_ub[S_STATE, i] = y_ub[S_STATE, i] + T.float32(1.0)
                    # scalar/varying nesting, both directions.
                    if flag:  # noqa: SIM102 - the nesting is under test
                        if x_ub[i] > T.float32(0.0):
                            y_ub[S_SCALAR_OUTER, i] = T.float32(1.0)
                    if x_ub[i] > T.float32(0.0):  # noqa: SIM102 - the nesting is under test
                        if flag:
                            y_ub[S_SCALAR_INNER, i] = T.float32(2.0)
                # Serial -> Parallel -> if: the outer shell keeps a runtime
                # trip count, the inner unit is converted per iteration, and
                # the accumulator row is pre-initialised from YINIT.
                for kk in T.serial(iters):
                    for i in T.Parallel(E):
                        if x_ub[i] > thr_ub[kk]:
                            y_ub[S_SERIAL_ACC, i] = y_ub[S_SERIAL_ACC, i] + T.float32(1.0)
            T.copy(y_ub, Y)
            T.copy(xb_ub, XB)

    return main


def _gold_serial(x, thr, iters, flag):
    yinit = np.full((SERIAL_ROWS, E), 7.0, dtype=np.float32)
    y = yinit.copy()
    y[S_SERIAL_IF] = np.where(x > 0, np.float32(iters), 0.0)
    y[S_FIXED_COND] = np.where(x > 0, np.float32(iters), 0.0)
    counts = np.zeros(E, dtype=np.float32)
    for k in range(iters):
        counts += (x > thr[k]).astype(np.float32)
    y[S_IF_SERIAL] = counts
    state = np.zeros(E, dtype=np.float32)
    for _ in range(iters):
        state = np.where(state < x, state + 1.0, state)
    y[S_STATE] = state
    y[S_SCALAR_OUTER] = np.where((x > 0) & flag, 1.0, 7.0)
    y[S_SCALAR_INNER] = np.where((x > 0) & flag, 2.0, 7.0)
    # Serial -> Parallel -> if: start from the YINIT seed (7), one masked
    # increment per qualifying iteration.
    accumulated = yinit[S_SERIAL_ACC].copy()
    for k in range(iters):
        accumulated = np.where(x > thr[k], accumulated + np.float32(1.0), accumulated).astype(np.float32)
    y[S_SERIAL_ACC] = accumulated
    xb = np.where((x > 0) & (iters > 0), np.float32(0.0), x)
    return y.astype(np.float32), xb.astype(np.float32)


def _run_serial(x, thr, iters, flag):
    kernel = _compile_builder(_build_serial_nests).kernel
    yinit = np.full((SERIAL_ROWS, E), 7.0, dtype=np.float32)
    y = np.zeros((SERIAL_ROWS, E), dtype=np.float32)
    xb = np.zeros(E, dtype=np.float32)
    dev_y, dev_xb = _tensor(y), _tensor(xb)
    kernel(_tensor(x), _tensor(thr), _tensor(yinit), int(iters), bool(flag), dev_y, dev_xb)
    return dev_y.cpu().numpy(), dev_xb.cpu().numpy()


@requires_npu
@pytest.mark.parametrize("iters", [0, 1, 4])
def test_serial_if_nesting_numeric(iters):
    rng = np.random.default_rng(3)
    x = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    x[ZERO_LANE] = np.float32(0.0)  # deterministic lane for the alternating thresholds
    thr = THRESHOLDS.copy()
    expected_zero_count = {0: 0, 1: 0, 4: 2}[iters]
    for flag in (True, False):
        got_y, got_xb = _run_serial(x, thr, iters, flag)
        want_y, want_xb = _gold_serial(x, thr, iters, flag)
        tag = f"iters={iters} flag={flag}"
        for row in range(SERIAL_ROWS):
            _check(got_y[row], want_y[row], f"{tag} row {row}")
        _check(got_xb, want_xb, f"{tag} fixed condition source")
        # 07: explicit per-lane truth for the fixed x == 0 lane.
        assert int(got_y[S_IF_SERIAL, ZERO_LANE]) == expected_zero_count, (
            f"{tag}: x==0 lane must count {expected_zero_count} serial-If iterations, got {got_y[S_IF_SERIAL, ZERO_LANE]}"
        )
        assert int(got_y[S_SERIAL_ACC, ZERO_LANE]) == 7 + expected_zero_count, (
            f"{tag}: the outer-serial accumulator must keep its seed and count "
            f"{expected_zero_count} increments, got {got_y[S_SERIAL_ACC, ZERO_LANE]}"
        )


@requires_npu
def test_serial_nesting_structure():
    """Both If/Serial orders, carried state and scalar/varying masks in one artifact."""
    mod = _compile_builder(_build_serial_nests).artifact.require_vectorize()
    rows = _row_stores(mod, "y_ub")
    assert set(rows) == set(range(SERIAL_ROWS)), f"missing rows: {sorted(set(range(SERIAL_ROWS)) - set(rows))}"
    root = _single_root_mask(mod, LANES)

    # 06: If -> Serial. The branch mask is defined before the preserved shell;
    # the shell body keeps its masked carry update.
    serial_if_stores = rows[S_SERIAL_IF]
    assert len(serial_if_stores) == 2
    init_store, update_store = serial_if_stores
    assert _vstore_mask(init_store).same_as(root)
    update_mask, update_parent, update_condition = _then_mask_and_parent(update_store, mod)
    assert update_parent.same_as(root)
    _assert_root_threshold(_resolve_var(update_condition, mod), root, "x_ub", mod)
    if_shell = _for_containing(mod, update_store, "_k")
    assert if_shell is not None, "the serial shell inside the If must survive"
    assert _contains(if_shell, update_store)
    mask_bind = _bind_of(update_mask, mod)
    assert mask_bind is not None and not _contains(if_shell, mask_bind), (
        "the outer condition mask must dominate the shell, not be recomputed inside it"
    )
    carry_loads = [call for call, row in _vload_rows(mod, "y_ub") if row == S_SERIAL_IF]
    assert carry_loads and all(_contains(if_shell, call) for call in carry_loads), "the carried y read must stay inside the shell"

    # 06: the arm overwrites the condition source, but the condition snapshot
    # itself stays outside the shell.
    fixed_stores = rows[S_FIXED_COND]
    assert len(fixed_stores) == 2
    fixed_shell = _for_containing(mod, fixed_stores[1], "_k")
    assert fixed_shell is not None
    fixed_mask, fixed_parent, fixed_condition = _then_mask_and_parent(fixed_stores[1], mod)
    assert fixed_parent.same_as(root)
    _assert_root_threshold(_resolve_var(fixed_condition, mod), root, "xb_ub", mod)
    xb_loads = [call for call in _vloads(mod) if _vload_buffer(call) == "xb_ub"]
    assert len(xb_loads) == 1, "the entry condition source must be read exactly once"
    assert not _contains(fixed_shell, xb_loads[0]), "the fixed entry condition must be evaluated before the serial shell"
    xb_stores = _stores_to(mod, "xb_ub")
    assert len(xb_stores) == 2
    arm_writes = [store for store in xb_stores if _contains(fixed_shell, store)]
    assert len(arm_writes) == 1, "the arm's condition-source reset stays inside the shell"
    assert _vstore_mask(arm_writes[0]).same_as(fixed_mask)

    # 07: Serial -> If. The mask and the vector compare are rebuilt inside the
    # serial shell, so every iteration re-evaluates the condition.
    serial_if_stores = rows[S_IF_SERIAL]
    assert len(serial_if_stores) == 2
    inner_mask, inner_parent, inner_condition = _then_mask_and_parent(serial_if_stores[1], mod)
    assert inner_parent.same_as(root)
    compare = _resolve_var(inner_condition, mod)
    _assert_root_threshold(compare, root, "x_ub", mod)
    serial_shell = _for_containing(mod, serial_if_stores[1], "k")
    assert serial_shell is not None, "the source serial shell must survive"
    inner_mask_bind = _bind_of(inner_mask, mod)
    assert inner_mask_bind is not None and _contains(serial_shell, inner_mask_bind), (
        "the If-inside-Serial mask must be rebuilt inside the loop"
    )
    assert _contains(serial_shell, compare), "the If condition must be recomputed inside the loop"
    thr_loads = [node for node in _post_order(serial_shell) if isinstance(node, tvm.tirx.BufferLoad) and node.buffer.name == "thr_ub"]
    assert thr_loads, "the per-iteration threshold read must stay inside the serial shell"

    # S_STATE rereads its UB state each iteration. Once the state reaches
    # x[i], the lane stops writing for the rest of the loop.
    state_stores = rows[S_STATE]
    assert len(state_stores) == 2
    state_mask, state_parent, _ = _then_mask_and_parent(state_stores[1], mod)
    assert state_parent.same_as(root)
    state_shell = _for_containing(mod, state_stores[1], "_k")
    assert state_shell is not None
    state_loads = [call for call, row in _vload_rows(mod, "y_ub") if row == S_STATE]
    assert state_loads and all(_contains(state_shell, call) for call in state_loads)
    assert _contains(state_shell, _bind_of(state_mask, mod))

    # 09: both scalar/varying nestings survive as scalar Ifs; the varying
    # masks stay under the root and inside the correct scalar arm.
    branches = _collect(mod, lambda node: isinstance(node, tvm.tirx.IfThenElse))
    assert len(branches) == 2, "both scalar/varying nesting directions keep one scalar If each"
    for branch in branches:
        assert isinstance(branch.condition, tvm.tirx.Var) and branch.condition.dtype == tvm.DataType("bool")

    def branch_containing(store):
        for branch in branches:
            if _contains(branch.then_case, store) or (branch.else_case is not None and _contains(branch.else_case, store)):
                return branch
        return None

    outer_store = rows[S_SCALAR_OUTER][0]
    outer_mask, outer_parent, outer_condition = _then_mask_and_parent(outer_store, mod)
    assert outer_parent.same_as(root)
    _assert_root_threshold(_resolve_var(outer_condition, mod), root, "x_ub", mod)
    assert branch_containing(outer_store) is not None, "the varying If must sit inside the scalar If"

    inner_store = rows[S_SCALAR_INNER][0]
    inner_mask, inner_parent, inner_condition = _then_mask_and_parent(inner_store, mod)
    assert inner_parent.same_as(root), "the varying branch inherits the current execution mask"
    assert not inner_mask.same_as(root)
    assert branch_containing(inner_store) is not None, "the scalar If must sit inside the varying branch"

    # Serial -> Parallel -> if: the outer shell keeps its runtime trip count
    # and the unit's compare/mask are rebuilt inside it every iteration.
    acc_store = rows[S_SERIAL_ACC][0]
    acc_mask, acc_parent, acc_condition = _then_mask_and_parent(acc_store, mod)
    assert acc_parent.same_as(root)
    acc_compare = _resolve_var(acc_condition, mod)
    _assert_root_threshold(acc_compare, root, "x_ub", mod)
    outer_shell = _for_containing(mod, acc_store, "kk")
    assert outer_shell is not None, "the outer Serial -> Parallel shell must survive"
    assert _contains(outer_shell, _bind_of(acc_mask, mod))
    assert _contains(outer_shell, acc_compare)
    chunk = _for_containing(mod, acc_store, "q")
    assert chunk is not None and _contains(outer_shell, chunk), "the converted unit keeps its chunk loop inside the shell"
    outer_thr = [node for node in _post_order(outer_shell) if isinstance(node, tvm.tirx.BufferLoad) and node.buffer.name == "thr_ub"]
    assert outer_thr, "the threshold read must stay inside the outer serial shell"
    acc_loads = [call for call, row in _vload_rows(mod, "y_ub") if row == S_SERIAL_ACC]
    assert acc_loads and all(_contains(outer_shell, call) for call in acc_loads)


# ---------------------------------------------------------------------------
# Kernel 3: E = LANES + 1 tail, sub-VL unit, sentinel outside E
# ---------------------------------------------------------------------------

TAIL_E, TAIL_LANES = 65, 64
TAIL_SHORT_E = 32
TAIL_P = 128
T_ALL_FALSE, T_INTERLEAVED, T_PLAIN, T_SHORT = 0, 1, 2, 3
TAIL_ROWS = 4


def _build_tail():
    @T.prim_func
    def main(
        A: T.Tensor((TAIL_P,), "float32"),
        YINIT: T.Tensor((TAIL_ROWS, TAIL_P), "float32"),
        Y: T.Tensor((TAIL_ROWS, TAIL_P), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((TAIL_P,), "float32")
            y_ub = T.alloc_shared((TAIL_ROWS, TAIL_P), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=TAIL_LANES):
                # All-false condition with an else: the tail chunk must write
                # only the last valid element.
                for i in T.Parallel(TAIL_E):
                    if a_ub[i] > T.float32(1000.0):
                        y_ub[T_ALL_FALSE, i] = T.float32(1.0)
                    else:
                        y_ub[T_ALL_FALSE, i] = T.float32(2.0)
                for i in T.Parallel(TAIL_E):
                    if a_ub[i] > T.float32(0.0):
                        y_ub[T_INTERLEAVED, i] = T.float32(3.0)
                    else:
                        y_ub[T_INTERLEAVED, i] = T.float32(4.0)
                for i in T.Parallel(TAIL_E):
                    y_ub[T_PLAIN, i] = a_ub[i] * T.float32(2.0)
                # Extent shorter than one VL: only lanes 0..31 may be written.
                for i in T.Parallel(TAIL_SHORT_E):
                    if a_ub[i] > T.float32(0.0):
                        y_ub[T_SHORT, i] = T.float32(3.0)
                    else:
                        y_ub[T_SHORT, i] = T.float32(4.0)
            T.copy(y_ub, Y)

    return main


def _run_tail():
    rng = np.random.default_rng(4)
    a = rng.uniform(-2.0, 2.0, TAIL_P).astype(np.float32)
    a[TAIL_E:] = np.float32(9999.0)  # tail padding is a legal full read range
    yinit = np.full((TAIL_ROWS, TAIL_P), SENTINEL, dtype=np.float32)
    kernel = _compile_builder(_build_tail).kernel
    y = np.zeros((TAIL_ROWS, TAIL_P), dtype=np.float32)
    dev_y = _tensor(y)
    kernel(_tensor(a), _tensor(yinit), dev_y)
    return a, dev_y.cpu().numpy()


@requires_npu
def test_tail_all_false_else_writes_only_the_last_valid_element():
    a, got = _run_tail()
    want = np.full((TAIL_ROWS, TAIL_P), SENTINEL, dtype=np.float32)
    want[T_ALL_FALSE, :TAIL_E] = 2.0
    want[T_INTERLEAVED, :TAIL_E] = np.where(a[:TAIL_E] > 0, 3.0, 4.0)
    want[T_PLAIN, :TAIL_E] = a[:TAIL_E] * np.float32(2.0)
    want[T_SHORT, :TAIL_SHORT_E] = np.where(a[:TAIL_SHORT_E] > 0, 3.0, 4.0)
    for row in range(TAIL_ROWS):
        _check(got[row], want[row], f"tail row {row}")
    assert got[T_ALL_FALSE, TAIL_E] == SENTINEL, "the tail sentinel past E must stay untouched"
    assert got[T_ALL_FALSE, TAIL_E - 1] == np.float32(2.0), "the last valid element must be written"
    assert np.all(got[T_SHORT, TAIL_SHORT_E:] == SENTINEL), "a sub-VL unit must not write past its extent"


@requires_npu
def test_tail_unit_masks_structure():
    """Fresh per-unit root masks and tail-only complements in the tail kernel."""
    mod = _compile_builder(_build_tail).artifact.require_vectorize()
    rows = _row_stores(mod, "y_ub")
    assert set(rows) == {T_ALL_FALSE, T_INTERLEAVED, T_PLAIN, T_SHORT}
    _assert_no_read_back(mod, "y_ub")

    roots = _root_mask_binds(mod, TAIL_LANES)
    assert len(roots) == 4, f"each unit must take its own root mask, got {len(roots)}"
    remaining_buffers = _distinct([bind.value.args[0].buffer for bind in roots])
    assert len(remaining_buffers) == 4, "each unit must own an independent remaining counter"
    for bind in roots:
        arg = bind.value.args[0]
        assert isinstance(arg, tvm.tirx.BufferLoad), "every unit's root mask must come from remaining"
        assert arg.buffer.name.startswith("remaining")

    # Pair each row with the root used by its store and assert the per-unit
    # chunk count (65 -> 2 chunks, 32 -> 1 chunk) and root isolation.
    (plain_store,) = rows[T_PLAIN]
    row_roots = {T_PLAIN: _vstore_mask(plain_store)}
    for row in (T_ALL_FALSE, T_INTERLEAVED, T_SHORT):
        then_store, else_store = rows[row]
        then_mask = _vstore_mask(then_store)
        else_mask = _vstore_mask(else_store)
        parent, _ = _mask_and_parts(then_mask, mod)
        else_parent, else_then = _mask_complement_parts(else_mask, mod)
        assert parent.same_as(else_parent), "the tail else mask must intersect the same root"
        assert else_then.same_as(then_mask), "the tail else mask must complement the then mask"
        row_roots[row] = parent
    assert len(_distinct(list(row_roots.values()))) == 4, "the four units' stores must use distinct roots"
    for row, root in row_roots.items():
        root_bind = _bind_of(root, mod)
        assert root_bind is not None and any(root_bind.same_as(bind) for bind in roots)
        chunk = _for_containing(mod, root_bind, "q")
        assert chunk is not None, "the root mask must be rebuilt inside the unit's chunk loop"
        assert _for_extent(chunk) == (1 if row == T_SHORT else 2)
        for store in rows[row]:
            store_chunk = _for_containing(mod, store, "q")
            assert store_chunk is not None and store_chunk.same_as(chunk), f"row {row} must use the root defined in its own chunk loop"
    assert len(_distinct([_for_containing(mod, bind, "q") for bind in roots])) == 4


# ---------------------------------------------------------------------------
# Kernel 4: 2D multi-row unit with a non-divisible selected extent
# ---------------------------------------------------------------------------

M2, N2, LANES2 = 4, 150, 128
P2 = 256


def _build_2d():
    @T.prim_func
    def main(
        A: T.Tensor((M2, P2), "float32"),
        YINIT: T.Tensor((M2, P2), "float32"),
        Y1: T.Tensor((M2, P2), "float32"),
        Y2: T.Tensor((M2, P2), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((M2, P2), "float32")
            y1_ub = T.alloc_shared((M2, P2), "float32")
            y2_ub = T.alloc_shared((M2, P2), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y1_ub)
            T.copy(YINIT, y2_ub)
            with T.SimdVF(lanes=LANES2), T.Parallel(M2, N2) as (i, j):
                t = a_ub[i, j]
                if t > T.float32(0.0):
                    y1_ub[i, j] = t
                else:
                    y1_ub[i, j] = -t
                y2_ub[i, j] = t + T.float32(1.0)
            T.copy(y1_ub, Y1)
            T.copy(y2_ub, Y2)

    return main


@requires_npu
def test_2d_multrow_conditional_and_restored_mask_numeric():
    rng = np.random.default_rng(5)
    a = rng.uniform(-2.0, 2.0, (M2, P2)).astype(np.float32)
    a[:, N2:] = np.float32(9999.0)  # legal full read range for the padded tail
    yinit = np.full((M2, P2), SENTINEL, dtype=np.float32)
    kernel = _compile_builder(_build_2d).kernel
    y1 = np.zeros((M2, P2), dtype=np.float32)
    y2 = np.zeros((M2, P2), dtype=np.float32)
    dev_y1, dev_y2 = _tensor(y1), _tensor(y2)
    kernel(_tensor(a), _tensor(yinit), dev_y1, dev_y2)
    got1 = dev_y1.cpu().numpy()
    got2 = dev_y2.cpu().numpy()

    want1 = yinit.copy()
    want2 = yinit.copy()
    want1[:, :N2] = np.abs(a[:, :N2])
    want2[:, :N2] = a[:, :N2] + np.float32(1.0)
    _check(got1, want1, "2d masked conditional")
    _check(got2, want2, "2d write after the If")
    assert np.all(got1[:, N2:] == SENTINEL), "the per-row tail sentinel must stay untouched"


@requires_npu
def test_2d_structure_restores_root_and_resets_per_row():
    mod = _compile_builder(_build_2d).artifact.require_vectorize()
    root_bind = _root_mask_binds(mod, LANES2)
    assert len(root_bind) == 1, f"a 2D unit owns one remaining-based root, got {len(root_bind)}"
    root_bind = root_bind[0]
    root = root_bind.var
    assert isinstance(root_bind.value.args[0], tvm.tirx.BufferLoad)
    remaining_buffer = root_bind.value.args[0].buffer

    y1_stores = _stores_to(mod, "y1_ub")
    y2_stores = _stores_to(mod, "y2_ub")
    assert len(y1_stores) == 2 and len(y2_stores) == 1, "the 2D unit writes two conditional and one plain store"
    then_mask = _vstore_mask(y1_stores[0])
    else_mask = _vstore_mask(y1_stores[1])
    assert _mask_and_parts(then_mask, mod)[0].same_as(root)
    else_parent, else_then = _mask_complement_parts(else_mask, mod)
    assert else_parent.same_as(root) and else_then.same_as(then_mask)
    assert _vstore_mask(y2_stores[0]).same_as(root), "the write after the If must restore the root mask"
    _assert_no_read_back(mod, "y1_ub")
    _assert_no_read_back(mod, "y2_ub")

    q_loops = _collect(mod, lambda node: isinstance(node, tvm.tirx.For) and node.loop_var.name == "q")
    kept_loops = _collect(mod, lambda node: isinstance(node, tvm.tirx.For) and node.loop_var.name != "q")
    assert len(q_loops) == 1 and len(kept_loops) == 1, "expected one kept coordinate loop around one chunk loop"
    assert _contains(kept_loops[0], q_loops[0]), "the chunk loop must stay inside the kept coordinate loop"
    assert _for_extent(q_loops[0]) == 2, "150 selected columns with VL=128 need two chunks"
    assert _contains(q_loops[0], root_bind), "the tail root mask must be rebuilt for every chunk"

    init_stores = [
        node
        for node in _post_order(kept_loops[0].body)
        if isinstance(node, tvm.tirx.BufferStore) and node.buffer.same_as(remaining_buffer) and isinstance(node.value, tvm.tirx.IntImm)
    ]
    assert len(init_stores) == 1 and int(init_stores[0].value.value) == N2, "each row must reset remaining to E"
    assert _contains(kept_loops[0], init_stores[0]) and not _contains(q_loops[0], init_stores[0]), (
        "remaining must reset per row, outside the chunk loop"
    )


# ---------------------------------------------------------------------------
# Kernel 5: VL=256 branch mask with a short tail
# ---------------------------------------------------------------------------

VL256, E256, P256 = 256, 257, 512


def _build_vl256():
    @T.prim_func
    def main(
        A: T.Tensor((P256,), "float32"),
        YINIT: T.Tensor((P256,), "float32"),
        Y: T.Tensor((P256,), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((P256,), "float32")
            y_ub = T.alloc_shared((P256,), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=VL256):
                for i in T.Parallel(E256):
                    if a_ub[i] > T.float32(0.0):
                        y_ub[i] = T.float32(3.0)
                    else:
                        y_ub[i] = T.float32(4.0)
            T.copy(y_ub, Y)

    return main


@requires_npu
def test_vl256_branch_mask_and_tail_sentinel_numeric():
    rng = np.random.default_rng(6)
    a = rng.uniform(-2.0, 2.0, P256).astype(np.float32)
    a[E256:] = np.float32(9999.0)  # padded full-width load remains legal
    yinit = np.full(P256, SENTINEL, dtype=np.float32)
    kernel = _compile_builder(_build_vl256).kernel
    dev_y = _tensor(np.zeros(P256, dtype=np.float32))
    kernel(_tensor(a), _tensor(yinit), dev_y)
    got = dev_y.cpu().numpy()
    want = yinit.copy()
    want[:E256] = np.where(a[:E256] > 0, np.float32(3.0), np.float32(4.0))
    _check(got, want, "VL=256 branch mask and tail")
    assert np.all(got[E256:] == SENTINEL), "the second chunk must not write past E"


@requires_npu
def test_vl256_chunk_structure():
    mod = _compile_builder(_build_vl256).artifact.require_vectorize()
    roots = _root_mask_binds(mod, VL256)
    assert len(roots) == 1, f"a single non-divisible unit owns one root, got {len(roots)}"
    root_bind = roots[0]
    assert isinstance(root_bind.value.args[0], tvm.tirx.BufferLoad)
    stores = _vstores(mod)
    assert len(stores) == 2
    then_mask = _vstore_mask(stores[0])
    else_mask = _vstore_mask(stores[1])
    assert _mask_and_parts(then_mask, mod)[0].same_as(root_bind.var)
    else_parent, else_then = _mask_complement_parts(else_mask, mod)
    assert else_parent.same_as(root_bind.var) and else_then.same_as(then_mask)
    _assert_no_read_back(mod, "y_ub")
    chunk = _for_containing(mod, root_bind, "q")
    assert chunk is not None and _for_extent(chunk) == 2, "257 lanes with VL=256 need two chunks"
    assert _contains(chunk, root_bind), "the tail root mask must be rebuilt per chunk"


# ---------------------------------------------------------------------------
# Kernel 6: branch masks shared by stores with different element widths
# ---------------------------------------------------------------------------

MIXED_E, MIXED_LANES, MIXED_P = 150, 128, 256


def _build_mixed_width_stores():
    @T.prim_func
    def main(
        A: T.Tensor((MIXED_P,), "float32"),
        B: T.Tensor((MIXED_P,), "float16"),
        INIT16: T.Tensor((MIXED_P,), "float16"),
        INIT8: T.Tensor((MIXED_P,), "int8"),
        INIT32: T.Tensor((MIXED_P,), "float32"),
        Y16: T.Tensor((MIXED_P,), "float16"),
        Y8: T.Tensor((MIXED_P,), "int8"),
        Y32: T.Tensor((MIXED_P,), "float32"),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((MIXED_P,), "float32")
            b = T.alloc_shared((MIXED_P,), "float16")
            y16 = T.alloc_shared((MIXED_P,), "float16")
            y8 = T.alloc_shared((MIXED_P,), "int8")
            y32 = T.alloc_shared((MIXED_P,), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.copy(INIT16, y16)
            T.copy(INIT8, y8)
            T.copy(INIT32, y32)
            with T.SimdVF(lanes=MIXED_LANES):
                for i in T.Parallel(MIXED_E):
                    if a[i] > T.float32(0.0):
                        y16[i] = T.float16(3.0)
                        y8[i] = T.int8(5)
                    else:
                        y16[i] = T.float16(4.0)
                    if b[i] > T.float16(0.0):
                        y32[i] = T.float32(6.0)
                    else:
                        y32[i] = T.float32(7.0)
            T.copy(y16, Y16)
            T.copy(y8, Y8)
            T.copy(y32, Y32)

    return main


def _mixed_width_structure(mod):
    roots = _root_mask_binds(mod, MIXED_LANES)
    assert len(roots) == 1, f"the shared f32 branch plan owns one tail root, got {len(roots)}"
    root_bind = roots[0]
    root = root_bind.var
    assert isinstance(root_bind.value.args[0], tvm.tirx.BufferLoad), "150 < 2 * 128 makes this a tail root"

    y16_stores = _stores_to(mod, "y16")
    y8_stores = _stores_to(mod, "y8")
    y32_stores = _stores_to(mod, "y32")
    assert len(y16_stores) == 2 and len(y8_stores) == 1 and len(y32_stores) == 2
    f32_then = _vstore_mask(y16_stores[0])
    f32_else = _vstore_mask(y16_stores[1])
    assert _mask_and_parts(f32_then, mod)[0].same_as(root)
    else_parent, else_then = _mask_complement_parts(f32_else, mod)
    assert else_parent.same_as(root) and else_then.same_as(f32_then)
    # The b8 store must reuse the f32 branch's then mask, not carry its own.
    assert _vstore_mask(y8_stores[0]).same_as(f32_then), "b16 and b8 stores must share the same branch mask"
    f16_then = _vstore_mask(y32_stores[0])
    f16_else = _vstore_mask(y32_stores[1])
    assert _mask_and_parts(f16_then, mod)[0].same_as(root)
    f16_else_parent, f16_else_then = _mask_complement_parts(f16_else, mod)
    assert f16_else_parent.same_as(root) and f16_else_then.same_as(f16_then)
    assert not f16_then.same_as(f32_then), "the two source conditions own distinct masks"
    _assert_no_read_back(mod, "y16")
    _assert_no_read_back(mod, "y8")
    _assert_no_read_back(mod, "y32")
    chunk = _for_containing(mod, root_bind, "q")
    assert chunk is not None and _for_extent(chunk) == 2


@requires_npu
def test_mixed_width_branch_stores_keep_inactive_and_tail_lanes():
    # Different lane patterns expose incorrect B8/B16/B32 predicate conversion,
    # including both halves of a logical VL128 and the second chunk's tail.
    indices = np.arange(MIXED_P)
    a = np.where(indices % 3 == 0, 1.0, -1.0).astype(np.float32)
    b = np.where(indices % 5 < 2, 1.0, -1.0).astype(np.float16)
    initial = [np.full(MIXED_P, -5, dtype=dtype) for dtype in (np.float16, np.int8, np.float32)]
    outputs = [_tensor(np.zeros_like(values)) for values in initial]
    compiled = _compile_builder(_build_mixed_width_stores)
    # Structure and numeric checks come from the same compile.
    _mixed_width_structure(compiled.artifact.require_vectorize())
    compiled.kernel(_tensor(a), _tensor(b), *[_tensor(values) for values in initial], *outputs)
    expected = [values.copy() for values in initial]
    expected[0][:MIXED_E] = np.where(a[:MIXED_E] > 0, 3, 4)
    expected[1][:MIXED_E] = np.where(a[:MIXED_E] > 0, 5, -5)
    expected[2][:MIXED_E] = np.where(b[:MIXED_E] > 0, 6, 7)
    for output, want in zip(outputs, expected):
        np.testing.assert_array_equal(output.cpu().numpy(), want)


# ---------------------------------------------------------------------------
# Kernel 7: complementary masks writing two rows at the same address (#1762)
# ---------------------------------------------------------------------------

SAME_E = 256


def _build_same_address_writeback():
    @T.prim_func
    def main(
        A: T.Tensor((SAME_E,), "float32"),
        Seed: T.Tensor((2, SAME_E), "float32"),
        Y: T.Tensor((2, SAME_E), "float32"),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((SAME_E,), "float32")
            y = T.alloc_shared((2, SAME_E), "float32")
            T.copy(A, a)
            T.copy(Seed, y)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(SAME_E):
                    if a[i] > T.float32(0.0):
                        y[0, i] = a[i]
                        y[1, i] = y[0, i] * T.float32(2.0)
                    else:
                        y[1, i] = a[i]
                        y[0, i] = y[1, i] * T.float32(3.0)
            T.copy(y, Y)

    return main


def _same_address_structure(mod):
    rows = _row_stores(mod, "y")
    assert set(rows) == {0, 1}
    # Source order: then row0, then row1, else row1, else row0.
    ordered = [store for store in _vstores(mod) if _access_buffer_name(_vstore_access(store)) == "y"]
    ordered_rows = [_access_row(_vstore_access(store)) for store in ordered]
    assert ordered_rows == [0, 1, 1, 0], f"both rows must keep all source-order stores, got {ordered_rows}"
    then_mask = _vstore_mask(ordered[0])
    assert _vstore_mask(ordered[1]).same_as(then_mask), "both then stores share the then mask"
    else_mask = _vstore_mask(ordered[2])
    assert _vstore_mask(ordered[3]).same_as(else_mask), "both else stores share the else mask"
    else_parent, else_then = _mask_complement_parts(else_mask, mod)
    assert else_then.same_as(then_mask), "the else mask complements the then mask"
    root = _single_root_mask(mod, LANES)
    assert _mask_and_parts(then_mask, mod)[0].same_as(root)
    assert else_parent.same_as(root)
    loads = _vload_rows(mod, "y")
    assert [row for _, row in loads] == [0, 1], f"each arm reads only its own row once, got {loads}"
    then_dependencies = [node for node in _dependency_nodes(_vstore_value(ordered[1]), mod) if _is_vmi_call(node, "vload")]
    assert any(call.same_as(loads[0][0]) for call in then_dependencies), "the then row1 value must consume the then row0 read"
    else_dependencies = [node for node in _dependency_nodes(_vstore_value(ordered[3]), mod) if _is_vmi_call(node, "vload")]
    assert any(call.same_as(loads[1][0]) for call in else_dependencies), "the else row0 value must consume the else row1 read"


def _same_address_input():
    """Fixed input from the #1762 reproduction."""
    a = np.random.default_rng(4).uniform(-2.0, 2.0, SAME_E).astype(np.float32)
    assert int((a > 0).sum()) == 143
    return a


@requires_npu
def test_complementary_masks_preserve_both_output_rows():
    """#1762: both complementary-mask rows must survive to the device output."""
    a = _same_address_input()
    seed = np.full((2, SAME_E), 777.0, dtype=np.float32)
    compiled = _compile_builder(_build_same_address_writeback)
    _same_address_structure(compiled.artifact.require_vectorize())

    out = torch.full((2, SAME_E), -333.0, dtype=torch.float32, device=_dev())
    compiled.kernel(_tensor(a), _tensor(seed), out)
    got = out.cpu().numpy()
    want = np.stack((np.where(a > 0, a, a * 3.0), np.where(a > 0, a * 2.0, a))).astype(np.float32)
    np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------------------
# Explicit true access predicates: injected immediately before Verify
# ---------------------------------------------------------------------------

PRED_E, PRED_LANES = 256, 64


def _build_predicate_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((PRED_E,), "float32"),
        YINIT: T.Tensor((PRED_E,), "float32"),
        Y: T.Tensor((PRED_E,), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((PRED_E,), "float32")
            y_ub = T.alloc_shared((PRED_E,), "float32")
            T.copy(A, a_ub)
            T.copy(YINIT, y_ub)
            with T.SimdVF(lanes=PRED_LANES):
                for i in T.Parallel(PRED_E):
                    if a_ub[i] > T.float32(0.0):
                        y_ub[i] = a_ub[i] + T.float32(1.0)
            T.copy(y_ub, Y)

    return main


@requires_npu
def test_true_access_predicates_reach_vectorize_and_are_dropped():
    """A unit-internal explicit True predicate is admitted, survives Vectorize,
    and the converted access carries no predicate field (the branch store still
    uses the outer branch mask)."""
    compiled = _compile_instrumented(_build_predicate_kernel, inject_true_predicates=True)
    artifact = compiled.artifact
    assert artifact.injected_predicates > 0, "the pass instrument must actually inject predicates"

    verify_body = _simdvf_body(artifact.verify_input)
    assert verify_body is not None
    assert _predicate_count(verify_body) == artifact.injected_predicates
    assert not _unpredicated_unit_accesses(verify_body), "every real unit load/store must carry the injected field"
    for node in _post_order(verify_body):
        if isinstance(node, (tvm.tirx.BufferLoad, tvm.tirx.BufferStore)):
            assert node.predicate is not None
            assert isinstance(node.predicate, tvm.tirx.IntImm) and int(node.predicate.value) == 1
            assert node.predicate.dtype == tvm.DataType("bool")

    vectorize_body = _simdvf_body(artifact.vectorize_input)
    assert _predicate_count(vectorize_body) == artifact.injected_predicates, (
        "the true predicate must still be present on the module handed to Vectorize"
    )
    assert _predicate_count(_simdvf_body(artifact.vectorize)) == 0, (
        "Vectorize must not carry the admitted predicate into the converted access"
    )

    mod = artifact.require_vectorize()
    stores = _vstores(mod)
    assert len(stores) == 1
    _mask, parent, condition = _then_mask_and_parent(stores[0], mod)
    assert parent.same_as(_single_root_mask(mod, PRED_LANES)), "the branch store keeps the outer branch mask"
    _assert_root_threshold(_resolve_var(condition, mod), _single_root_mask(mod, PRED_LANES), "a_ub", mod)

    rng = np.random.default_rng(8)
    a = rng.uniform(-2.0, 2.0, PRED_E).astype(np.float32)
    yinit = np.full(PRED_E, 777.0, dtype=np.float32)
    out = torch.zeros(PRED_E, dtype=torch.float32, device=_dev())
    compiled.kernel(_tensor(a), _tensor(yinit), out)
    want = np.where(a > 0, a + np.float32(1.0), yinit)
    _check(out.cpu().numpy(), want, "true-predicate full compile")
