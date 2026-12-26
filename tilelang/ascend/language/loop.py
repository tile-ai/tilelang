"""Ascend dialect of the loop constructs: the common ops plus Ascend knobs."""

from __future__ import annotations

from typing import Any

from tvm import tirx
from tvm.tirx.script.builder import frame

from tilelang.language.loop import unroll as _common_unroll

__all__ = ["unroll"]


def unroll(
    start: tirx.PrimExpr,
    stop: tirx.PrimExpr | None = None,
    step: tirx.PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """The unrolled For statement, with the Ascend unroll-factor pragma.

    Same semantics as the common :func:`tilelang.language.loop.unroll`.
    ``unroll_factor`` is lowered as the ``"pragma_unroll_factor"`` annotation,
    which the Ascend codegen emits as ``#pragma unroll N``.

    Parameters
    ----------
    start, stop, step : PrimExpr
        Iteration range.
    explicit : bool
        Whether to explicitly unroll the loop at compile time.
    unroll_factor : Optional[int]
        Partial unroll factor, lowered as the ``"pragma_unroll_factor"``
        annotation.
    annotations : Optional[Dict[str, Any]]
        Additional loop annotations; values in it take precedence.

    Raises
    ------
    TypeError
        If ``explicit`` is not a Python ``bool``. Non-bool values such as
        ``"False"`` would otherwise be treated as true by the common unroll.
    """
    # Reject non-bool values before forwarding: the common unroll uses
    # truthiness, so a string like "False" would enable explicit unrolling.
    if not isinstance(explicit, bool):
        raise TypeError(f"T.unroll() argument 'explicit' must be a bool, got {explicit!r}")
    ann: dict[str, Any] = dict(annotations) if annotations is not None else {}
    if unroll_factor is not None:
        ann.setdefault("pragma_unroll_factor", unroll_factor)
    return _common_unroll(start, stop, step, explicit=explicit, annotations=ann or None)
