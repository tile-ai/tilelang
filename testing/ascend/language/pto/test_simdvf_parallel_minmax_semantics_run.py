"""Combined numeric and Vectorize-structure acceptance for T.Parallel Min/Max.

The file pins the whole Min/Max contract of the PTO Parallel path, for the
configurations the design requires:

* ``tl.pto.relaxed_minmax`` omitted, explicitly ``True`` and explicitly
  ``False``.  Omitted and ``True`` must use the direct VMI instruction;
  ``False`` must use the ordered comparison plus value select.
* Floating-point ``float16``/``bfloat16``/``float32`` with a vector/vector,
  vector/scalar and scalar/vector operand pair.
* Signed and unsigned ``int8``/``int16``/``int32`` / ``uint8``/``uint16``/
  ``uint32`` operands, including the per-type boundary values.  Integer
  Min/Max uses the direct instruction under every configuration.
* Nested ``max(min(a, b), c)`` and the compound operands ``min(a + 1, b)`` /
  ``max(a, b + 1)``: every source operand is read once, and the inner result
  or the addition result feeds both the comparison and the value selection.

Instruction selection and the numeric result come from the *same* compiled
kernel: :func:`_compiled` captures the module returned by
``VectorizeParallelToPTO`` while compiling, and the device run then executes
that kernel.  Each distinct ``(dtype, configuration)`` pair is compiled once
and every runtime input reuses it.

Numeric references are computed on raw element bit patterns.  The ordered
Select form is ``Select(a < b, a, b)`` / ``Select(a > b, a, b)``: an unordered
or equal comparison selects the original right operand, so strict mode is
checked bit-exactly, including NaN payloads and the sign of zero.  Relaxed
mode may assume no NaN and ignores signed-zero differences, so only finite
values are checked there.  The direct integer instruction is exact, so its
boundary inputs are checked exactly as well.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from functools import lru_cache
import os
import sys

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
from tilelang.instrumentation import PassInstrumentationTool, compile_pass_instrumentation
import tvm
from tvm.ir.instrument import pass_instrument

pytestmark = pytest.mark.pto

# ``E`` is a whole number of 64-lane chunks, so the unit has no tail: the root
# mask is the shared full mask and every expression statement is unconditional.
E = 256
LANES = 64

# Row layout of the floating-point kernel.  The first six rows are the operand
# forms of the checklist; the last three are the compound/nested dataflow rows.
R_MIN_VV = 0
R_MAX_VV = 1
R_MIN_VS = 2
R_MAX_VS = 3
R_MIN_SV = 4
R_MAX_SV = 5
R_MIN_ADD = 6
R_MAX_ADD = 7
R_NESTED = 8
FLOAT_ROWS = 9

# The integer kernel keeps the six operand-form rows; it does not add rows
# because a boundary value plus one would wrap in the source dtype.
INT_ROWS = 6

# ``mode`` is the minmax config value; this sentinel means "omit the key".
OMITTED = "omitted"

FLOAT_DTYPES = ("float16", "bfloat16", "float32")
INT_DTYPES = ("int8", "uint8", "int16", "uint16", "int32", "uint32")
# The two configurations that could divert the integer path if it were wrongly
# keyed on the floating-point setting; the omitted form is covered separately.
INT_CONFIG_CHECK_DTYPES = ("int8", "uint8")

_SCALAR_TYPE = {
    "float16": T.float16,
    "bfloat16": T.bfloat16,
    "float32": T.float32,
    "int8": T.int8,
    "uint8": T.uint8,
    "int16": T.int16,
    "uint16": T.uint16,
    "int32": T.int32,
    "uint32": T.uint32,
}

_BITS_NP = {
    "float16": np.uint16,
    "bfloat16": np.uint16,
    "float32": np.uint32,
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
}

_INT_NP = {
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
}

# Per-type boundary values.  Rows 0-5 only compare, so the full range is safe.
_INT_BOUNDS = {
    "int8": [-128, 127, -1, 0, 1, -127, 126, 2],
    "uint8": [0, 255, 1, 254, 128, 127, 2, 3],
    "int16": [-32768, 32767, -1, 0, 1, -32767, 32766, 2],
    "uint16": [0, 65535, 1, 65534, 32768, 32767, 2, 3],
    "int32": [-(2**31), 2**31 - 1, -1, 0, 1, -(2**31) + 1, 2**31 - 2, 2],
    "uint32": [0, 2**32 - 1, 1, 2**32 - 2, 2**31, 2**31 - 1, 2, 3],
}


# ---------------------------------------------------------------------------
# Runtime availability and kernel compilation
# ---------------------------------------------------------------------------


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


class _VectorizeArtifact:
    """The module returned by ``tl.VectorizeParallelToPTO`` in one compile."""

    def __init__(self):
        self.module = None


class _VectorizeCaptureTool(PassInstrumentationTool):
    """Capture the real JIT lowering's Vectorize output, not a re-lowering."""

    def __init__(self):
        self.artifact = _VectorizeArtifact()

    def create_pass_instrument(self):
        return _VectorizeCaptureInstrument(self)


@pass_instrument
class _VectorizeCaptureInstrument:
    def __init__(self, tool):
        self.tool = tool

    def run_after_pass(self, mod, info):
        if str(info.name) == "tl.VectorizeParallelToPTO":
            self.tool.artifact.module = mod.clone()


def _pass_configs(mode):
    """Pass configs for one compiled configuration.

    The race check is disabled through this compile's ``pass_configs`` only;
    it is never set at import time, so the setting cannot leak into other test
    modules or override a caller's explicit value.  ``OMITTED`` leaves the
    Min/Max key out entirely, which is a different compile from explicit True.
    """
    configs = {tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True}
    if mode != OMITTED:
        configs[tilelang.PassConfigKey.TL_PTO_RELAXED_MINMAX] = bool(mode)
    return configs


@lru_cache(maxsize=None)
def _compiled(kind, dtype, mode, extent, lanes):
    """Compile one kernel and capture the Vectorize module of that compile.

    The cache key carries the dtype, the code-shape extras (extent and lane
    count) and the compile configuration.  The disk cache is disabled for this
    compile so the pass actually runs and the captured module is the one that
    produced the kernel; numeric and structure assertions share both.
    """
    builder = _build_float if kind == "float" else _build_int
    tool = _VectorizeCaptureTool()
    cache_was_enabled = tilelang.env.is_cache_enabled()
    tilelang.env.disable_cache()
    try:
        with compile_pass_instrumentation(name=f"pto-minmax-{kind}-{dtype}-{mode}", tools=[tool]):
            kernel = tilelang.compile(
                builder(dtype, extent, lanes),
                target="pto",
                pass_configs=_pass_configs(mode),
            )
    finally:
        if cache_was_enabled:
            tilelang.env.enable_cache()
    module = tool.artifact.module
    assert module is not None, (
        "VectorizeParallelToPTO did not expose its output while compiling "
        f"{kind}/{dtype}/{mode}; the kernel cache may have skipped the lowering"
    )
    return kernel, module


def _build_float(dtype, extent=E, lanes=LANES):
    """One kernel with every floating-point Min/Max operand form and row."""

    @T.prim_func
    def main(
        A: T.Tensor((extent,), dtype),
        B: T.Tensor((extent,), dtype),
        C: T.Tensor((extent,), dtype),
        THR: T.Tensor((extent,), dtype),
        INIT: T.Tensor((FLOAT_ROWS, extent), dtype),
        Y: T.Tensor((FLOAT_ROWS, extent), dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((extent,), dtype)
            b = T.alloc_shared((extent,), dtype)
            c = T.alloc_shared((extent,), dtype)
            thr = T.alloc_shared((extent,), dtype)
            y = T.alloc_shared((FLOAT_ROWS, extent), dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(C, c)
            T.copy(THR, thr)
            T.copy(INIT, y)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    y[R_MIN_VV, i] = T.min(a[i], b[i])
                    y[R_MAX_VV, i] = T.max(a[i], b[i])
                    y[R_MIN_VS, i] = T.min(a[i], thr[0])
                    y[R_MAX_VS, i] = T.max(a[i], thr[0])
                    y[R_MIN_SV, i] = T.min(thr[0], b[i])
                    y[R_MAX_SV, i] = T.max(thr[0], b[i])
                    y[R_MIN_ADD, i] = T.min(a[i] + _SCALAR_TYPE[dtype](1.0), b[i])
                    y[R_MAX_ADD, i] = T.max(a[i], b[i] + _SCALAR_TYPE[dtype](1.0))
                    y[R_NESTED, i] = T.max(T.min(a[i], b[i]), c[i])
            T.copy(y, Y)

    return main


def _build_int(dtype, extent=E, lanes=LANES):
    """One kernel with the integer vector/vector and vector/scalar forms."""

    @T.prim_func
    def main(
        A: T.Tensor((extent,), dtype),
        B: T.Tensor((extent,), dtype),
        THR: T.Tensor((extent,), dtype),
        INIT: T.Tensor((INT_ROWS, extent), dtype),
        Y: T.Tensor((INT_ROWS, extent), dtype),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((extent,), dtype)
            b = T.alloc_shared((extent,), dtype)
            thr = T.alloc_shared((extent,), dtype)
            y = T.alloc_shared((INT_ROWS, extent), dtype)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(THR, thr)
            T.copy(INIT, y)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    y[R_MIN_VV, i] = T.min(a[i], b[i])
                    y[R_MAX_VV, i] = T.max(a[i], b[i])
                    y[R_MIN_VS, i] = T.min(a[i], thr[0])
                    y[R_MAX_VS, i] = T.max(a[i], thr[0])
                    y[R_MIN_SV, i] = T.min(thr[0], b[i])
                    y[R_MAX_SV, i] = T.max(thr[0], b[i])
            T.copy(y, Y)

    return main


# ---------------------------------------------------------------------------
# Raw-bit references
# ---------------------------------------------------------------------------


def _float_bits_from_values(values, dtype):
    """Encode exactly representable floating-point values as raw bits."""
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    if dtype == "float32":
        return array.astype(np.float32).view(np.uint32)
    if dtype == "float16":
        return array.astype(np.float16).view(np.uint16)
    # bfloat16 is the top half of the float32 pattern.  The inputs are small
    # integers, so truncation is exact.
    return (array.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _float_values_from_bits(bits, dtype):
    bits = np.ascontiguousarray(bits)
    if dtype == "float32":
        return bits.view(np.float32)
    if dtype == "float16":
        return bits.view(np.float16)
    # A bfloat16 bit pattern converted to float32 is exact for comparisons.
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _select_bits(a_bits, b_bits, dtype, ordered):
    """``Select(a ordered b, a, b)`` over raw bits.

    ``ordered`` is ``"<"`` (Min) or ``">"`` (Max).  Numpy comparisons are false
    for NaN and true-for-equal is false, so the original right operand wins on
    an unordered or equal comparison, exactly like the ordered select form.
    """
    a_values = _float_values_from_bits(a_bits, dtype)
    b_values = _float_values_from_bits(b_bits, dtype)
    choose_a = a_values < b_values if ordered == "<" else a_values > b_values
    return np.where(choose_a, a_bits, b_bits).astype(_BITS_NP[dtype])


def _min_bits(a_bits, b_bits, dtype):
    return _select_bits(a_bits, b_bits, dtype, "<")


def _max_bits(a_bits, b_bits, dtype):
    return _select_bits(a_bits, b_bits, dtype, ">")


def _add_one_bits(bits, dtype):
    values = _float_values_from_bits(bits, dtype).astype(np.float32) + np.float32(1.0)
    return _float_bits_from_values(values, dtype)


def _finite_expected(a_bits, b_bits, c_bits, thr_bits, dtype, extent):
    """Bit-exact expected rows for the finite run (all operand forms)."""
    thr = np.full(extent, thr_bits, dtype=_BITS_NP[dtype])
    inner = _min_bits(a_bits, b_bits, dtype)
    return {
        R_MIN_VV: _min_bits(a_bits, b_bits, dtype),
        R_MAX_VV: _max_bits(a_bits, b_bits, dtype),
        R_MIN_VS: _select_bits(a_bits, thr, dtype, "<"),
        R_MAX_VS: _select_bits(a_bits, thr, dtype, ">"),
        R_MIN_SV: _select_bits(thr, b_bits, dtype, "<"),
        R_MAX_SV: _select_bits(thr, b_bits, dtype, ">"),
        R_MIN_ADD: _min_bits(_add_one_bits(a_bits, dtype), b_bits, dtype),
        R_MAX_ADD: _max_bits(a_bits, _add_one_bits(b_bits, dtype), dtype),
        R_NESTED: _max_bits(inner, c_bits, dtype),
    }


def _special_pattern(dtype, extent):
    """Raw-bit inputs that exercise NaN payloads, infinities and signed zero."""
    bits_np = _BITS_NP[dtype]
    if dtype == "float32":
        nan_a, nan_b = 0x7FC00001, 0x7FC00002
        pos_zero, neg_zero = 0x00000000, 0x80000000
        pos_inf, neg_inf = 0x7F800000, 0xFF800000
    elif dtype == "float16":
        nan_a, nan_b = 0x7E01, 0x7E02
        pos_zero, neg_zero = 0x0000, 0x8000
        pos_inf, neg_inf = 0x7C00, 0xFC00
    else:  # bfloat16
        nan_a, nan_b = 0x7FC1, 0x7FC2
        pos_zero, neg_zero = 0x0000, 0x8000
        pos_inf, neg_inf = 0x7F80, 0xFF80
    one = int(_float_bits_from_values([1.0], dtype)[0])
    two = int(_float_bits_from_values([2.0], dtype)[0])
    # Index 0: NaN on the left is dropped by the ordered compare.
    # Index 1: NaN on the right survives (the payload must stay exact).
    # Index 2: both sides NaN, the right payload wins.
    # Indices 3/4: +0/-0 both orders; the right operand wins.
    # Indices 5/6: infinities with an ordered finite operand.
    # Index 7: an ordinary ordered pair.
    a_pattern = np.array([nan_a, one, nan_a, pos_zero, neg_zero, pos_inf, neg_inf, two], dtype=bits_np)
    b_pattern = np.array([one, nan_b, nan_b, neg_zero, pos_zero, one, one, one], dtype=bits_np)
    c_pattern = np.array([one, two, one, one, two, one, two, one], dtype=bits_np)
    a_bits = np.resize(a_pattern, extent)
    b_bits = np.resize(b_pattern, extent)
    c_bits = np.resize(c_pattern, extent)
    return a_bits, b_bits, c_bits, neg_zero


def _special_expected(a_bits, b_bits, c_bits, thr_bits, dtype, extent):
    """Bit-exact expected rows for the strict special-value run.

    The two replacement rows (``a + 1`` / ``b + 1``) are excluded: NaN
    propagation through an arithmetic instruction is not part of the pinned
    contract here, while every checked row is a pure comparison plus select.
    """
    thr = np.full(extent, thr_bits, dtype=_BITS_NP[dtype])
    inner = _min_bits(a_bits, b_bits, dtype)
    return {
        R_MIN_VV: _min_bits(a_bits, b_bits, dtype),
        R_MAX_VV: _max_bits(a_bits, b_bits, dtype),
        R_MIN_VS: _select_bits(a_bits, thr, dtype, "<"),
        R_MAX_VS: _select_bits(a_bits, thr, dtype, ">"),
        R_MIN_SV: _select_bits(thr, b_bits, dtype, "<"),
        R_MAX_SV: _select_bits(thr, b_bits, dtype, ">"),
        R_NESTED: _max_bits(inner, c_bits, dtype),
    }


# ---------------------------------------------------------------------------
# Device tensors and bit extraction
# ---------------------------------------------------------------------------


def _to_device(bits, dtype, rows=1):
    """Build a device tensor from raw floating-point bit patterns."""
    bits = np.ascontiguousarray(bits)
    if dtype == "float32":
        host = torch.from_numpy(bits.view(np.float32).copy())
    elif dtype == "float16":
        host = torch.from_numpy(bits.view(np.float16).copy())
    else:
        # Torch has no bfloat16 numpy dtype: reinterpret the 16-bit pattern
        # (a numeric uint16 -> int16 cast could wrap in principle; a view is
        # exactly the bit-preserving operation wanted here).
        host = torch.from_numpy(bits.view(np.int16).copy()).view(torch.bfloat16)
    expected_shape = (rows, E) if rows > 1 else (E,)
    assert host.shape == expected_shape, host.shape
    return host.to(_dev())


def _tensor_to_bits(tensor, dtype):
    tensor = tensor.detach().cpu().contiguous()
    if dtype == "float32":
        return tensor.numpy().view(np.uint32)
    if dtype == "float16":
        return tensor.numpy().view(np.uint16)
    return tensor.view(torch.int16).numpy().view(np.uint16)


def _int_tensor(values, dtype):
    array = np.ascontiguousarray(values, dtype=_INT_NP[dtype])
    if dtype in ("uint16", "uint32"):
        # Build through the same-width signed dtype: it avoids depending on
        # torch's numpy bridge for unsigned 16/32-bit arrays.
        signed_np = np.int16 if dtype == "uint16" else np.int32
        unsigned_torch = torch.uint16 if dtype == "uint16" else torch.uint32
        return torch.from_numpy(array.view(signed_np)).view(unsigned_torch).to(_dev())
    return torch.from_numpy(array).to(_dev())


def _int_pattern(dtype):
    bounds = np.array(_INT_BOUNDS[dtype], dtype=_INT_NP[dtype])
    a = np.resize(bounds, E)
    b = np.resize(np.roll(bounds, 3), E)
    return a, b


def _int_expected(a, b, thr_value):
    thr = np.full(E, thr_value, dtype=a.dtype)
    return {
        R_MIN_VV: np.minimum(a, b),
        R_MAX_VV: np.maximum(a, b),
        R_MIN_VS: np.where(a < thr, a, thr),
        R_MAX_VS: np.where(a > thr, a, thr),
        R_MIN_SV: np.where(thr < b, thr, b),
        R_MAX_SV: np.where(thr > b, thr, b),
    }


def _run_float(kernel, dtype, a_bits, b_bits, c_bits, thr_bits):
    """Execute one float kernel; return the output as raw per-row bits."""
    # The UB seed is absent from every expected row, so a store the unit failed
    # to emit stays visible.  A different GM sentinel makes a missing UB->GM
    # copy observable too.  Both values are exact in all three dtypes.
    init = _float_bits_from_values(np.full((FLOAT_ROWS, E), -77.0, dtype=np.float32), dtype)
    out = _float_bits_from_values(np.full((FLOAT_ROWS, E), -256.0, dtype=np.float32), dtype)
    thr = np.full(E, thr_bits, dtype=_BITS_NP[dtype])
    thr[1:] = _float_bits_from_values([3.0], dtype)[0]
    y = _to_device(out, dtype, rows=FLOAT_ROWS)
    kernel(
        _to_device(a_bits, dtype),
        _to_device(b_bits, dtype),
        _to_device(c_bits, dtype),
        _to_device(thr, dtype),
        _to_device(init, dtype, rows=FLOAT_ROWS),
        y,
    )
    return _tensor_to_bits(y, dtype)


def _run_int(kernel, dtype, a, b, thr_value):
    unsigned = dtype.startswith("uint")
    # Unsigned types cannot hold a negative sentinel; use a positive,
    # still-distinct one.  The UB seed and the GM seed differ so a missing
    # store and a missing UB->GM copy are both visible.
    init = np.full((INT_ROWS, E), 99 if unsigned else -99, dtype=_INT_NP[dtype])
    out = np.full((INT_ROWS, E), 123 if unsigned else -123, dtype=_INT_NP[dtype])
    thr = np.full(E, thr_value, dtype=_INT_NP[dtype])
    thr[1:] = 3
    y = _int_tensor(out, dtype)
    kernel(_int_tensor(a, dtype), _int_tensor(b, dtype), _int_tensor(thr, dtype), _int_tensor(init, dtype), y)
    y = y.detach().cpu().contiguous()
    if dtype in ("uint16", "uint32"):
        # Reinterpret through the same-width signed dtype so the host copy does
        # not depend on torch's unsigned-int numpy bridge.
        signed = torch.int16 if dtype == "uint16" else torch.int32
        return y.view(signed).numpy().view(_INT_NP[dtype])
    return y.numpy()


def _assert_bits_equal(got, want, tag):
    got = np.asarray(got)
    want = np.asarray(want)
    assert got.shape == want.shape, f"{tag}: shape {got.shape} != {want.shape}"
    if np.array_equal(got, want):
        return
    bad = np.flatnonzero(got.reshape(-1) != want.reshape(-1))
    first = int(bad[0])
    raise AssertionError(
        f"{tag}: {bad.size}/{want.size} elements differ; first index {first} is "
        f"0x{int(got.reshape(-1)[first]):x}, expected 0x{int(want.reshape(-1)[first]):x}"
    )


# ---------------------------------------------------------------------------
# Captured Vectorize structure helpers
# ---------------------------------------------------------------------------


def _body_of(module):
    assert len(module.functions) == 1, f"expected one function, got {list(module.functions)}"
    return next(iter(module.functions.values())).body


def _vmi_name(node):
    if not isinstance(node, tvm.tirx.Call):
        return None
    name = getattr(node.op, "name", None)
    if isinstance(name, str) and name.startswith("tl.vmi."):
        return name[len("tl.vmi.") :]
    return None


def _all_calls(module):
    calls = []

    def visit(node):
        if isinstance(node, tvm.tirx.Call):
            calls.append(node)

    tvm.tirx.stmt_functor.post_order_visit(_body_of(module), visit)
    return calls


def _vmi_calls(module, name):
    return [call for call in _all_calls(module) if _vmi_name(call) == name]


def _binds(module):
    """Every ``(Bind.var, Bind.value)`` pair of the unit, in visit order.

    TVM builds a fresh Python wrapper each time it hands out a Var or Call, so
    node identity is compared with ``same_as``; ``id()`` would not match the
    wrapper used to define a value with the wrapper used to read it.
    """
    pairs = []

    def visit(node):
        if isinstance(node, tvm.tirx.Bind):
            pairs.append((node.var, node.value))

    tvm.tirx.stmt_functor.post_order_visit(_body_of(module), visit)
    return pairs


def _bound_value(var, binds):
    for bound_var, value in binds:
        if bound_var.same_as(var):
            return value
    return None


def _call_result_var(call, binds):
    """The Var a Bind defines for ``call``, or ``None``."""
    for bound_var, value in binds:
        if isinstance(value, tvm.tirx.Call) and value.same_as(call):
            return bound_var
    return None


def _single_root_mask(module, lanes):
    """The unit's shared full mask; a divisible extent creates exactly one."""
    roots = []
    for node in _all_calls(module):
        if _vmi_name(node) != "create_mask":
            continue
        arg = node.args[0]
        if isinstance(arg, tvm.tirx.IntImm) and int(arg.value) == lanes:
            roots.append(node)

    roots_var = []

    def visit(node):
        if isinstance(node, tvm.tirx.Bind) and any(node.value.same_as(root) for root in roots):
            roots_var.append(node.var)

    tvm.tirx.stmt_functor.post_order_visit(_body_of(module), visit)
    assert len(roots) == 1 and len(roots_var) == 1, f"expected one root mask, got {len(roots)}/{len(roots_var)}"
    return roots_var[0]


def _store_row(store):
    loads = []

    def visit(node):
        if isinstance(node, tvm.tirx.BufferLoad):
            loads.append(node)

    tvm.tirx.stmt_functor.post_order_visit(store.args[1], visit)
    assert loads, f"a vstore destination must carry an access_ptr BufferLoad: {store}"
    index = loads[0].indices[0]
    assert isinstance(index, tvm.tirx.IntImm), f"the output row index must be static, got {index}"
    return int(index.value)


def _store_map(module):
    rows = {}
    for store in _vmi_calls(module, "vstore"):
        row = _store_row(store)
        assert row not in rows, f"two stores write output row {row}"
        rows[row] = store
    return rows


def _resolve_value(expr, binds, limit=32):
    """Follow a Bind chain until the value is no longer a bound Var."""
    for _ in range(limit):
        if not isinstance(expr, tvm.tirx.Var):
            return expr
        value = _bound_value(expr, binds)
        if value is None:
            return expr
        expr = value
    return expr


def _access_ptr_buffer(call):
    loads = []

    def visit(node):
        if isinstance(node, tvm.tirx.BufferLoad):
            loads.append(node)

    tvm.tirx.stmt_functor.post_order_visit(call.args[0], visit)
    assert loads, f"the access_ptr call carries no BufferLoad: {call}"
    return loads[0].buffer.name


def _vload_buffer(var, binds):
    value = _resolve_value(var, binds)
    if _vmi_name(value) != "vload":
        return None
    return _access_ptr_buffer(value)


def _row_graph(store, binds):
    """Expand the store value through its Bind chain.

    Returns the reachable VMI calls (each call node once) and the buffer names
    of scalar loads, i.e. Binds whose value is a plain ``BufferLoad``.  This is
    the per-expression dataflow the checklist asks for: loads repeated for a
    different row do not participate in this row's counts.
    """
    calls = []
    scalar_loads = []
    expanded_vars = []
    nested_vars = []

    def visit(node):
        if isinstance(node, tvm.tirx.Call):
            if _vmi_name(node) is not None and not any(call.same_as(node) for call in calls):
                calls.append(node)
        elif isinstance(node, tvm.tirx.Var):
            nested_vars.append(node)

    stack = [store.args[0]]
    while stack:
        expr = stack.pop()
        if isinstance(expr, tvm.tirx.Var):
            # The same node can arrive as several Python wrappers; expand each
            # logical Var once by node identity.
            if any(var.same_as(expr) for var in expanded_vars):
                continue
            expanded_vars.append(expr)
            bound = _bound_value(expr, binds)
            if bound is None:
                continue
            if isinstance(bound, tvm.tirx.BufferLoad):
                scalar_loads.append(bound.buffer.name)
                continue
            if isinstance(bound, tvm.tirx.Call) and _vmi_name(bound) in _EXECUTION_MASK_OPS:
                continue
            stack.append(bound)
            continue
        nested_vars.clear()
        tvm.tirx.stmt_functor.post_order_visit(expr, visit)
        stack.extend(nested_vars)
    return calls, scalar_loads


def _names(calls):
    return Counter(_vmi_name(call) for call in calls if _vmi_name(call) is not None)


def _vload_buffers(calls):
    return Counter(_access_ptr_buffer(call) for call in calls if _vmi_name(call) == "vload")


def _one(calls, name):
    matches = [call for call in calls if _vmi_name(call) == name]
    assert len(matches) == 1, f"expected exactly one {name}, got {len(matches)} in {_names(calls)}"
    return matches[0]


def _cmp_name(call):
    assert isinstance(call.args[3], tvm.tirx.StringImm), f"compare kind must be static, got {call.args[3]}"
    return call.args[3].value


# VMI calls that produce an *execution* mask rather than a value operand.  A
# row graph expands value Vars only: following the mask argument of a vmin or
# a vcmp would otherwise pull the unit's shared create_mask into the graph.
_EXECUTION_MASK_OPS = {"create_mask"}


def _assert_no_read_back(loads, row):
    assert "y" not in loads, f"row {row}: Min/Max must not read the destination back, got {dict(loads)}"


def _assert_direct_rows(module, nrows):
    """Direct-instruction contract, shared by integers and relaxed floats."""
    stores = _store_map(module)
    binds = _binds(module)
    root = _single_root_mask(module, LANES)
    assert sorted(stores) == list(range(nrows)), f"expected rows 0..{nrows - 1}, got {sorted(stores)}"

    expected = {
        R_MIN_VV: ("vmin", "a", "b"),
        R_MAX_VV: ("vmax", "a", "b"),
        R_MIN_VS: ("vmins", "a", None),
        R_MAX_VS: ("vmaxs", "a", None),
        R_MIN_SV: ("vmins", "b", None),
        R_MAX_SV: ("vmaxs", "b", None),
        R_MIN_ADD: ("vmin", "a", "b"),
        R_MAX_ADD: ("vmax", "a", "b"),
        R_NESTED: ("vmax", "a", "b"),
    }

    for row in range(nrows):
        calls, scalar_loads = _row_graph(stores[row], binds)
        names = _names(calls)
        op_name, left_buffer, right_buffer = expected[row]
        op = _one(calls, op_name)
        forbidden = {"vsel", "vcmp", "vcmps"}
        if row not in (R_MIN_ADD, R_MAX_ADD):
            # The `+ 1` rows legitimately broadcast their scalar constant into
            # the vector add; every other row has no scalar operand to lift.
            forbidden.add("vbrc")
        assert not forbidden & set(names), f"row {row}: the direct form must not compare/select/broadcast, got {dict(names)}"
        allowed = {"vload", op_name}
        if row in (R_MIN_ADD, R_MAX_ADD):
            allowed |= {"vadd", "vbrc"}
        if row == R_NESTED:
            allowed |= {"vmin"}
        assert set(names) <= allowed, f"row {row}: unexpected operations {set(names) - allowed}"
        assert op.args[2].same_as(root), f"row {row}: the direct instruction must use the root mask"
        assert op.args[0].dtype.lanes > 1, f"row {row}: the vector operand must stay first"

        loads = _vload_buffers(calls)
        _assert_no_read_back(loads, row)

        if row in (R_MIN_VS, R_MAX_VS, R_MIN_SV, R_MAX_SV):
            # Vector/scalar form: the scalar side is the lane-uniform `thr[0]`
            # load, never a broadcast of it.
            assert op.args[1].dtype.lanes == 1, f"row {row}: the scalar operand must stay scalar"
            assert scalar_loads == ["thr"], f"row {row}: expected the thr scalar load, got {scalar_loads}"
            assert loads == Counter({left_buffer: 1}), f"row {row}: expected one {left_buffer} load, got {dict(loads)}"
        elif row in (R_MIN_ADD, R_MAX_ADD):
            add = _one(calls, "vadd")
            add_var = _call_result_var(add, binds)
            assert add_var is not None, f"row {row}: the addition result must be a Bind"
            operand = op.args[0] if row == R_MIN_ADD else op.args[1]
            assert operand.same_as(add_var), f"row {row}: the direct instruction must reuse the addition result"
            assert loads == Counter({"a": 1, "b": 1}), f"row {row}: each source must be loaded once, got {dict(loads)}"
        elif row == R_NESTED:
            assert names["vmin"] == 1 and names["vmax"] == 1, f"row {row}: expected two direct instructions, got {dict(names)}"
            inner = _one([call for call in calls if _vmi_name(call) == "vmin"], "vmin")
            inner_var = _call_result_var(inner, binds)
            assert inner_var is not None and op.args[0].same_as(inner_var), f"row {row}: the outer instruction must reuse the inner result"
            assert loads == Counter({"a": 1, "b": 1, "c": 1}), f"row {row}: each source must be loaded once, got {dict(loads)}"
        else:
            assert loads == Counter({"a": 1, "b": 1}), f"row {row}: each source must be loaded once, got {dict(loads)}"
            assert _vload_buffer(op.args[0], binds) == left_buffer, f"row {row}: left operand must come from {left_buffer}"
            assert _vload_buffer(op.args[1], binds) == right_buffer, f"row {row}: right operand must come from {right_buffer}"


def _assert_strict_rows(module, nrows):
    """Ordered-compare plus Select contract for floating-point mode False."""
    stores = _store_map(module)
    binds = _binds(module)
    root = _single_root_mask(module, LANES)
    assert sorted(stores) == list(range(nrows)), f"expected rows 0..{nrows - 1}, got {sorted(stores)}"

    def only_row_calls(row, allowed):
        calls, scalar_loads = _row_graph(stores[row], binds)
        names = _names(calls)
        assert not {"vmin", "vmax", "vmins", "vmaxs"} & set(names), (
            f"row {row}: strict mode must not use a direct instruction, got {dict(names)}"
        )
        assert set(names) <= allowed, f"row {row}: unexpected operations {set(names) - allowed}"
        loads = _vload_buffers(calls)
        _assert_no_read_back(loads, row)
        return calls, scalar_loads, loads

    # Vector/vector rows: the comparison and the select share the same vars,
    # in source operand order.
    for row, cmp_name, left, right in (
        (R_MIN_VV, "lt", "a", "b"),
        (R_MAX_VV, "gt", "a", "b"),
    ):
        calls, scalar_loads, loads = only_row_calls(row, {"vload", "vcmp", "vsel"})
        compare = _one(calls, "vcmp")
        select = _one(calls, "vsel")
        assert _cmp_name(compare) == cmp_name, f"row {row}: expected ordered {cmp_name}, got {_cmp_name(compare)}"
        assert compare.args[2].same_as(root), f"row {row}: the comparison must use the root mask"
        assert select.args[1].same_as(compare.args[0]) and select.args[2].same_as(compare.args[1]), (
            f"row {row}: the select must reuse the compared operands in source order"
        )
        assert _vload_buffer(compare.args[0], binds) == left
        assert _vload_buffer(compare.args[1], binds) == right
        assert scalar_loads == [] and loads == Counter({"a": 1, "b": 1})

    # Vector/scalar rows: the scalar side stays the source scalar (broadcast
    # only as the ordered-compare/select instruction requires) and the source
    # order is preserved.
    for row, cmp_name, op_name, left in (
        (R_MIN_VS, "lt", "vcmps", "a"),
        (R_MAX_VS, "gt", "vcmps", "a"),
        (R_MIN_SV, "lt", "vcmp", "b"),
        (R_MAX_SV, "gt", "vcmp", "b"),
    ):
        calls, scalar_loads, loads = only_row_calls(row, {"vload", op_name, "vsel", "vbrc"})
        compare = _one(calls, op_name)
        select = _one(calls, "vsel")
        assert _cmp_name(compare) == cmp_name, f"row {row}: expected ordered {cmp_name}, got {_cmp_name(compare)}"
        assert compare.args[2].same_as(root), f"row {row}: the comparison must use the root mask"
        assert scalar_loads == ["thr"], f"row {row}: expected the thr scalar load, got {scalar_loads}"

        if left == "a":
            # Vector on the left: the scalar is the right operand of vcmps and
            # the false value of the select.
            assert _vload_buffer(select.args[1], binds) == "a"
            false_value = _resolve_value(select.args[2], binds)
            assert _vmi_name(false_value) == "vbrc" and false_value.args[0].dtype.lanes == 1
            assert compare.args[0].same_as(select.args[1])
            compare_scalar = _resolve_value(compare.args[1], binds)
            select_scalar = _resolve_value(false_value.args[0], binds)
            assert compare_scalar.same_as(select_scalar), f"row {row}: vcmps and vsel must use the same threshold"
        else:
            # Scalar on the left: the comparison broadcasts it (vcmp, not
            # vcmps) and the select keeps it as the true value.
            true_value = _resolve_value(select.args[1], binds)
            assert _vmi_name(true_value) == "vbrc" and true_value.args[0].dtype.lanes == 1
            assert _vload_buffer(select.args[2], binds) == "b"
            assert compare.args[1].same_as(select.args[2])
            compare_lhs = _resolve_value(compare.args[0], binds)
            assert _vmi_name(compare_lhs) == "vbrc" and compare_lhs.args[0].same_as(true_value.args[0])
        assert loads == Counter({left: 1})

    # Compound operands: one addition, reused by the compare and the select.
    for row, cmp_name, add_side in ((R_MIN_ADD, "lt", "a"), (R_MAX_ADD, "gt", "b")):
        calls, _, loads = only_row_calls(row, {"vload", "vadd", "vbrc", "vcmp", "vsel"})
        add = _one(calls, "vadd")
        add_var = _call_result_var(add, binds)
        assert add_var is not None, f"row {row}: the addition result must be a Bind"
        compare = _one(calls, "vcmp")
        select = _one(calls, "vsel")
        assert _cmp_name(compare) == cmp_name
        assert compare.args[2].same_as(root)
        if add_side == "a":
            assert compare.args[0].same_as(add_var) and select.args[1].same_as(add_var)
        else:
            assert compare.args[1].same_as(add_var) and select.args[2].same_as(add_var)
        assert loads == Counter({"a": 1, "b": 1}), f"row {row}: each source must be loaded once, got {dict(loads)}"

    # Nested form: a, b, c are each read once; the inner select result feeds
    # both the outer comparison and the outer select.
    calls, _, loads = only_row_calls(R_NESTED, {"vload", "vcmp", "vsel"})
    compares = [call for call in calls if _vmi_name(call) in ("vcmp", "vcmps")]
    selects = [call for call in calls if _vmi_name(call) == "vsel"]
    assert len(compares) == 2 and len(selects) == 2, f"nested row: got {_names(calls)}"
    inner_select = next(
        select for select in selects if _vload_buffer(select.args[1], binds) == "a" and _vload_buffer(select.args[2], binds) == "b"
    )
    outer_select = next(select for select in selects if not select.same_as(inner_select))
    inner_var = _call_result_var(inner_select, binds)
    assert inner_var is not None, "nested row: the inner select result must be a Bind"
    assert outer_select.args[1].same_as(inner_var), "nested row: the outer select must reuse the inner result"
    assert _vload_buffer(outer_select.args[2], binds) == "c"
    outer_compare = next(
        compare for compare in compares if _cmp_name(compare) == "gt" and any(arg.same_as(inner_var) for arg in compare.args)
    )
    assert outer_compare.args[2].same_as(root)
    inner_compare = _resolve_value(inner_select.args[0], binds)
    assert _vmi_name(inner_compare) == "vcmp" and _cmp_name(inner_compare) == "lt"
    assert inner_compare.args[0].same_as(inner_select.args[1]) and inner_compare.args[1].same_as(inner_select.args[2]), (
        "nested row: the inner comparison must use the select's true and false values in order"
    )
    assert loads == Counter({"a": 1, "b": 1, "c": 1}), f"nested row: got {dict(loads)}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("mode", [OMITTED, True, False], ids=["omitted", "true", "false"])
@requires_npu
def test_minmax_numeric_and_lowering(dtype, mode):
    """Floating-point Min/Max: numeric result and captured Vectorize agree.

    Omitted and explicit True use the direct VMI instruction; explicit False
    uses the ordered LT/GT comparison plus a select.  Both the finite operand
    forms and (strict mode only) the special-value bit patterns are pinned on
    the same compiled kernel that supplies the captured module.
    """
    kernel, module = _compiled("float", dtype, mode, E, LANES)

    if mode is False:
        _assert_strict_rows(module, FLOAT_ROWS)
    else:
        _assert_direct_rows(module, FLOAT_ROWS)

    base = np.array([-9, -5, -3, -2, -1, 0, 1, 2, 3, 4, 7, 11], dtype=np.float32)
    a_bits = _float_bits_from_values(np.resize(base, E), dtype)
    b_bits = _float_bits_from_values(np.resize(np.roll(base, 5), E), dtype)
    c_bits = _float_bits_from_values(np.resize(np.roll(base, 7), E), dtype)
    thr_bits = int(_float_bits_from_values([2.0], dtype)[0])
    got = _run_float(kernel, dtype, a_bits, b_bits, c_bits, thr_bits)
    expected = _finite_expected(a_bits, b_bits, c_bits, thr_bits, dtype, E)
    for row, want in expected.items():
        actual = got[row]
        if mode is not False:
            negative_zero = 0x80000000 if dtype == "float32" else 0x8000
            actual = np.where(actual == negative_zero, 0, actual)
            want = np.where(want == negative_zero, 0, want)
        _assert_bits_equal(actual, want, f"{dtype} mode={mode} finite row {row}")

    if mode is False:
        # Check the selected operand's NaN payload and zero sign in strict mode.
        a_bits, b_bits, c_bits, thr_bits = _special_pattern(dtype, E)
        got = _run_float(kernel, dtype, a_bits, b_bits, c_bits, thr_bits)
        expected = _special_expected(a_bits, b_bits, c_bits, thr_bits, dtype, E)
        for row, want in expected.items():
            _assert_bits_equal(got[row], want, f"{dtype} strict special row {row}")


@pytest.mark.parametrize("dtype", INT_DTYPES)
@requires_npu
def test_integer_minmax_numeric_and_lowering(dtype):
    """Signed/unsigned boundary Min/Max uses the direct instruction exactly."""
    kernel, module = _compiled("int", dtype, OMITTED, E, LANES)
    _assert_direct_rows(module, INT_ROWS)

    a, b = _int_pattern(dtype)
    thr_value = 2
    got = _run_int(kernel, dtype, a, b, thr_value)
    for row, want in _int_expected(a, b, thr_value).items():
        _assert_bits_equal(got[row], want, f"{dtype} integer boundary row {row}")


@pytest.mark.parametrize("dtype", INT_CONFIG_CHECK_DTYPES)
@pytest.mark.parametrize("mode", [True, False], ids=["true", "false"])
@requires_npu
def test_integer_minmax_ignores_relaxed_config(dtype, mode):
    """The floating-point configuration must not divert the integer path.

    Both explicit settings are compiled separately; each keeps the direct
    instruction and produces the same boundary results.
    """
    kernel, module = _compiled("int", dtype, mode, E, LANES)
    _assert_direct_rows(module, INT_ROWS)

    a, b = _int_pattern(dtype)
    thr_value = 2
    got = _run_int(kernel, dtype, a, b, thr_value)
    for row, want in _int_expected(a, b, thr_value).items():
        _assert_bits_equal(got[row], want, f"{dtype} mode={mode} integer boundary row {row}")
