"""Device numeric tests for runtime trip counts in a preserved loop shell.

A ``T.serial`` loop inside ``T.Parallel`` is copied through as a scalar shell,
so its trip count does not have to be known at compile time. One kernel holds
both shapes (row 0 is the carried shell, row 1 the plain one), so one device
compile pins both:

* ``iters == 0``: neither shell body runs. Row 0 keeps its carried seed 0 and
  row 1 keeps its own seed -7. The GM output starts from a *different* sentinel
  so a missing final copy-back is still visible;
* ``iters > 0``: the carrier stays in UB and every serial iteration reads and
  writes it through load/store; the passes preserve the shell and convert its
  body only (no carry-promotion), so per-iteration ordering relies on the
  backend's vecscope mem_bar.

``test_step_two_shell_uses_indices_zero_and_two`` checks the induction
variable by adding an extra copy of the input when the index reaches two.
"""

import contextlib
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
from pto_parallel_test_utils import capture_parallel_stages
from test_simdvf_parallel_loop_shell import _assert_runtime_shell_structure

pytestmark = pytest.mark.pto

E, LANES = 256, 64
# Scoped to this file's compiles: the race check is disabled through the pass
# config instead of a process-wide environment variable.
_PASS_CONFIGS = {tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True}
# Differs from both UB seeds (0 for row 0, -7 for row 1).
GM_SENTINEL = 123.0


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


@lru_cache(maxsize=None)
def _compile_builder(builder):
    """Compile each builder once: a device compile dominates the test cost."""
    cache_enabled = tilelang.env.is_cache_enabled()
    tilelang.env.disable_cache()
    try:
        with capture_parallel_stages() as stages:
            kernel = tilelang.compile(builder(), target="pto", pass_configs=_PASS_CONFIGS)
    finally:
        if cache_enabled:
            tilelang.env.enable_cache()
    if builder is _build_runtime_shells:
        _assert_runtime_shell_structure(stages["vectorize"])
    return kernel


def _build_runtime_shells():
    """Row 0: seed 0 + runtime-bound accumulate (``y = iters * x``).

    Row 1: no carry — the shell only writes ``2 * x``, and with ``iters == 0``
    the output stays at the seed (-7).
    """

    @T.prim_func
    def main(X: T.Tensor((E,), "float32"), Y: T.Tensor((2, E), "float32"), iters: T.int32):
        with T.Kernel(1):
            x_ub = T.alloc_shared((E,), "float32")
            y_ub = T.alloc_shared((2, E), "float32")
            T.copy(X, x_ub)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(E):
                    y_ub[0, i] = T.float32(0.0)
                    for _t in T.serial(iters):
                        y_ub[0, i] = y_ub[0, i] + x_ub[i]
                # Seed the plain row first: with ``iters == 0`` the output must
                # be this seed (the loop body is not a carry, so nothing else
                # can produce a value).
                for i in T.Parallel(E):
                    y_ub[1, i] = T.float32(-7.0)
                for i in T.Parallel(E):
                    for _t in T.serial(iters):
                        y_ub[1, i] = x_ub[i] * T.float32(2.0)
            T.copy(y_ub, Y)

    return main


def _build_step_two_shell():
    """Add x at t=0 and twice at t=2, giving y = 3*x."""

    @T.prim_func
    def main(X: T.Tensor((E,), "float32"), Y: T.Tensor((E,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((E,), "float32")
            y_ub = T.alloc_shared((E,), "float32")
            T.copy(X, x_ub)
            with T.SimdVF(lanes=LANES):
                for i in T.Parallel(E):
                    y_ub[i] = T.float32(0.0)
                    for t in T.serial(0, 4, 2):
                        y_ub[i] = y_ub[i] + x_ub[i]
                        if t == 2:
                            y_ub[i] = y_ub[i] + x_ub[i]
            T.copy(y_ub, Y)

    return main


@requires_npu
@pytest.mark.parametrize("iters", [0, 1, 4])
def test_runtime_shell_numeric(iters):
    """One run checks both rows of the shared runtime-shell kernel."""
    rng = np.random.default_rng(11)
    x = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    kernel = _compile_builder(_build_runtime_shells)
    # GM starts from a sentinel that differs from both UB seeds: with
    # ``iters == 0`` the expected values come from the seeds alone, so a
    # missing copy-back cannot hide behind a matching initial value.
    out = torch.full((2, E), GM_SENTINEL, dtype=torch.float32, device=_dev())
    kernel(torch.from_numpy(x).to(_dev()), out, iters)
    got = out.cpu().numpy().astype(np.float32)

    # Row 0: seed 0, then one accumulate per iteration.
    want_carried = (x * np.float32(iters)).astype(np.float32)
    # Row 1: seed -7; the shell overwrites with 2*x whenever it runs.
    want_plain = (x * np.float32(2.0)).astype(np.float32) if iters else np.full(E, np.float32(-7.0), dtype=np.float32)
    for row, want in ((0, want_carried), (1, want_plain)):
        bad_mask = ~np.isclose(got[row], want, rtol=1e-5, atol=1e-6)
        bad = int(bad_mask.sum())
        assert bad == 0, f"iters={iters} row={row}: {bad}/{E} mismatched; first: {np.flatnonzero(bad_mask)[:5]}"


@requires_npu
def test_step_two_shell_uses_indices_zero_and_two():
    rng = np.random.default_rng(13)
    x = rng.uniform(-2.0, 2.0, E).astype(np.float32)
    kernel = _compile_builder(_build_step_two_shell)
    out = torch.full((E,), GM_SENTINEL, dtype=torch.float32, device=_dev())
    kernel(torch.from_numpy(x).to(_dev()), out)
    got = out.cpu().numpy().astype(np.float32)
    want = x * np.float32(3.0)
    bad = int((~np.isclose(got, want, rtol=1e-5, atol=1e-6)).sum())
    assert bad == 0, f"T.serial(0, 4, 2) must produce 3*x for indices 0 and 2: {bad}/{E} mismatched"
