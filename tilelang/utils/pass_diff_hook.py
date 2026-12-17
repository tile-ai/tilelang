"""Framework-level pass diff hook backed by TVM ``PassInstrument``.

When the ``TILELANG_PASS_DIFF`` environment variable is enabled, this module
registers a :class:`~tilelang.instrumentation.PassInstrumentationTool` that
captures IR before/after every pass inside TileLang compilation pipelines and
generates diff reports.

Usage (no code changes needed)::

    TILELANG_PASS_DIFF=terminal python3 my_script.py   # colored terminal diff
    TILELANG_PASS_DIFF=html python3 my_script.py       # HTML report
    TILELANG_PASS_DIFF=both python3 my_script.py       # both
    python3 my_script.py                               # off (zero overhead)
"""

from __future__ import annotations

import atexit
import os
import time

import tvm_ffi

from tilelang.instrumentation import (
    PassInstrumentationTool,
    register_pass_instrumentation_tool,
    unregister_pass_instrumentation_tool,
)

_TOOL_NAME = "pass_diff"

_installed = False
_pass_counter = 0
_html_steps: list[dict] = []
_html_path: str | None = None
_mode: str | None = None
_atexit_registered = False

# Preloaded at install time for performance (avoid per-pass imports)
_diff_utils = None


class _PassDiffState:
    """Mutable callback state for one TVM PassContext."""

    def __init__(self) -> None:
        self._before_stack: list[tuple[str, str]] = []

    def enter_pass_ctx(self) -> None:
        self._before_stack.clear()

    def exit_pass_ctx(self) -> None:
        self._before_stack.clear()

    def run_before_pass(self, mod, info) -> None:
        pass_name = str(getattr(info, "name", "") or "Pass")
        try:
            before_script = mod.script()
        except Exception:
            before_script = "<failed to capture>"
        self._before_stack.append((pass_name, before_script))

    def run_after_pass(self, mod, info) -> None:
        global _pass_counter

        if not self._before_stack or _diff_utils is None:
            return

        pass_name, before_script = self._before_stack.pop()
        if not pass_name:
            pass_name = str(getattr(info, "name", "") or "Pass")

        _pass_counter += 1

        compute_diff = _diff_utils["compute_diff"]
        count_changes = _diff_utils["count_changes"]
        print_colored = _diff_utils["print_colored"]
        print_header = _diff_utils["print_header"]
        generate_html = _diff_utils["generate_html"]
        dim = _diff_utils["dim"]
        reset = _diff_utils["reset"]

        mode = _mode or "terminal"

        try:
            after_script = mod.script()
        except Exception:
            after_script = "<failed to capture>"

        diff_lines = compute_diff(before_script.splitlines(), after_script.splitlines(), context=3)
        insertions, deletions = count_changes(diff_lines)
        changed = insertions > 0 or deletions > 0

        step = {
            "name": f"Pass {_pass_counter}: {pass_name}",
            "before_script": before_script,
            "after_script": after_script,
            "diff_lines": diff_lines,
            "insertions": insertions,
            "deletions": deletions,
            "changed": changed,
        }

        if mode in ("terminal", "both"):
            print_header(_pass_counter, "∞", pass_name)
            print_colored(diff_lines)
            if changed:
                print(f"\n  {dim}>>> +{insertions} insertion(s), -{deletions} deletion(s){reset}")
            else:
                print(f"\n  {dim}>>> (no changes){reset}")

        if mode in ("html", "both"):
            _html_steps.append(step)
            if _html_path is not None:
                try:
                    generate_html(_html_steps, _html_path)
                except Exception as e:
                    print(f"\n[pass_diff] HTML flush error: {e}")


class _PassDiffTool(PassInstrumentationTool):
    """PassInstrumentationTool emitting terminal/HTML diffs for each pass."""

    def create_pass_instrument(self):
        state = _PassDiffState()
        return tvm_ffi.get_global_func("transform.PassInstrument")(
            "TileLangPassDiffInstrument",
            state.enter_pass_ctx,
            state.exit_pass_ctx,
            None,
            state.run_before_pass,
            state.run_after_pass,
        )


def is_pass_diff_hook_installed() -> bool:
    """Return whether the pass diff instrumentation tool is installed."""
    return _installed


def install_pass_diff_hook() -> None:
    """Install the pass diff instrumentation tool if TILELANG_PASS_DIFF is enabled.

    Called automatically from ``tilelang/__init__.py``. Safe to call
    multiple times — only the first call has effect.
    """
    global _installed, _html_path, _diff_utils, _mode, _atexit_registered

    from tilelang.env import env

    mode = env.get_pass_diff_mode()
    if mode is None:
        return  # disabled — zero overhead from here on

    if _installed:
        return

    _mode = mode

    # Preload diff utilities once at install time
    from tilelang.utils.pass_diff import (
        _compute_diff,
        _count_changes,
        _generate_html,
        _print_colored_diff,
        _print_step_header,
        _DIM,
        _RESET,
    )

    _diff_utils = {
        "compute_diff": _compute_diff,
        "count_changes": _count_changes,
        "generate_html": _generate_html,
        "print_colored": _print_colored_diff,
        "print_header": _print_step_header,
        "dim": _DIM,
        "reset": _RESET,
    }

    register_pass_instrumentation_tool(_TOOL_NAME, _PassDiffTool)
    _installed = True

    if mode in ("html", "both"):
        diff_dir = str(env.TILELANG_PASS_DIFF_OUTPUT)
        os.makedirs(diff_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        _html_path = os.path.join(diff_dir, f"pass_diff_{timestamp}.html")

    def _flush_html():
        if _html_path and _html_steps and _diff_utils is not None:
            generate_html = _diff_utils["generate_html"]
            try:
                generate_html(_html_steps, _html_path)
                print(f"\n[pass_diff] HTML report: {_html_path}")
            except Exception as e:
                print(f"\n[pass_diff] Error generating HTML: {e}")

    if not _atexit_registered:
        atexit.register(_flush_html)
        _atexit_registered = True


def uninstall_pass_diff_hook() -> None:
    """Unregister the pass diff instrumentation tool and reset state."""
    global _installed, _html_steps, _pass_counter, _diff_utils, _html_path, _mode

    if not _installed:
        return

    unregister_pass_instrumentation_tool(_TOOL_NAME)
    _installed = False
    _html_steps.clear()
    _pass_counter = 0
    _diff_utils = None
    _html_path = None
    _mode = None
