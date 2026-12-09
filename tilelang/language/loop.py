"""Loop related language interfaces in TileLang."""

from __future__ import annotations

from typing import Any

from tvm_tirx import ir
from tvm_tirx.ir import Expr, IntImm
from tvm_tirx.script.ir_builder import frame
import tvm_tirx.script.ir_builder.tirx as tb_tir

from tilelang import _ffi_api
from .dtypes import expr_dtype
from .eager.builder import SerialForWithStep, UnrollForWithStep


def _zero_like(value: Any) -> Any:
    if isinstance(value, Expr):
        return IntImm(expr_dtype(value), 0)
    return 0


def _is_step_one(step: Any) -> bool:
    return (isinstance(step, int) and step == 1) or (isinstance(step, IntImm) and int(step.value) == 1)


def Parallel(
    *extents: int | Expr,
    coalesced_width: int | None = None,
    loop_layout: Any | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Tools to construct nested parallel for loop.
       This can be used to create element-wise tensor expression.

    Parameters
    ----------
    extents : Expr
        The extents of the iteration.

    coalesced_width : Optional[int]
        The coalesced width of the parallel loop.

    loop_layout : Optional[Fragment]
        A layout annotation for the parallel loop nest, expressed as a
        ``T.Fragment``. When provided, it is attached as the
        ``"parallel_loop_layout"`` annotation on the outermost parallel loop.
        For a k-dimensional ``T.Parallel(...)`` nest, the fragment's
        ``InputDim`` must equal ``k``.

    annotations : Optional[Dict[str, Any]]
        Optional user-provided loop annotations attached to the outermost
        generated parallel loop. Backend hints ride through this dict; the
        CUDA dialect (``tilelang.cuda.language.Parallel``) exposes
        ``prefer_async`` (PTX cp.async rewrite) as a typed keyword instead.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    merged_annotations: dict[str, Any] = dict(annotations) if annotations is not None else {}
    coalesced_width = coalesced_width if coalesced_width is not None else merged_annotations.get("coalesced_width")
    if coalesced_width is not None:
        merged_annotations["coalesced_width"] = ir.const(coalesced_width) if isinstance(coalesced_width, int) else coalesced_width
    if loop_layout is not None:
        # Pass through to C++ as the standard parallel loop layout key.
        # The builder will attach it only on the outermost parallel loop.
        merged_annotations["parallel_loop_layout"] = loop_layout
    return _ffi_api.Parallel(extents, merged_annotations)  # type: ignore[attr-defined] # pylint: disable=no-member


def Persistent(
    domain: list[Expr],
    wave_size: Expr,
    index: Expr,
    group_size: Expr | int | None = 8,
    num_stages: int = 0,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Tools to construct persistent for loop.

    Parameters
    ----------
    domain : List[Expr]
        The list of dominators.
    wave_size : int
        The wave size.
    index : int
        The tile index in one wave.
    group_size : Expr
        The group size.
    num_stages : int
        The number of pipeline stages for double buffering.
        If 0, pipeline is disabled.
    """
    if annotations is None:
        annotations = {}
    return _ffi_api.Persistent(domain, wave_size, index, group_size, num_stages, annotations)


def Pipelined(
    start: Expr,
    stop: Expr | None = None,
    num_stages: int = 0,
    order: list[int] | None = None,
    stage: list[int] | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Tools to construct pipelined for loop.

    Parameters
    ----------
    start : Expr
        The minimum value of iteration.
    stop : Expr
        The maximum value of iteration.
    num_stages : int
        The max number of buffer used between pipeline producers and consumers.
        For compiler-inferred pipelines, if ``num_stages`` is 0, pipeline will
        not be enabled. For manually scheduled pipelines, prefer specifying
        ``order`` and ``stage`` without ``num_stages``; the pipeline depth is
        inferred as ``max(stage) + 1``.
    order : Optional[List[int]]
        Optional manual emission order for scheduled statements in the loop
        body. This list should describe executable pipeline statements such as
        copies, fills, GEMMs, reductions, stores, waits, or commits.
    stage : Optional[List[int]]
        Optional manual pipeline stage for each scheduled statement in the loop
        body. The list is aligned with ``order`` and follows the same statement
        counting rule.
    annotations : Optional[Dict[str, Any]]
        Additional loop annotations.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    if stop is None:
        stop = start
        start = _zero_like(start)
    if order is None:
        order = []
    if stage is None:
        stage = []
    if annotations is None:
        annotations = {}
    return _ffi_api.Pipelined(start, stop, num_stages, order, stage, annotations)  # type: ignore[attr-defined] # pylint: disable=no-member


def serial(
    start: Expr,
    stop: Expr | None = None,
    step: Expr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """The serial For statement.

    Parameters
    ----------
    start : Expr
        The minimum value of iteration.

    stop : Expr
        The maximum value of iteration.

    step : Expr
        The step size of the iteration.

    annotations : Dict[str, Any]
        The optional annotations of the For statement.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    if step is None or _is_step_one(step):
        return tb_tir.serial(start, stop, annotations=annotations)
    else:
        if stop is None:
            stop = start
            start = _zero_like(start)
        return SerialForWithStep(start, stop, step, annotations=annotations)


def unroll(
    start: Expr,
    stop: Expr | None = None,
    step: Expr | None = None,
    *,
    explicit: bool = False,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """The unrolled For statement.

    Parameters
    ----------
    start : Expr
        The minimum value of iteration.

    stop : Expr
        The maximum value of iteration.

    step : Expr
        The step size of the iteration.

    explicit : bool
        Whether to explicitly unroll the loop.

    annotations : Dict[str, Any]
        The optional annotations of the For statement. The CUDA dialect
        (``tilelang.cuda.language.unroll``) additionally exposes
        ``unroll_factor`` (``#pragma unroll N``, honored by CUDA codegen only).

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    if stop is None:
        stop = start
        start = _zero_like(start)

    if annotations is None:
        annotations = {}
    else:
        annotations = dict(annotations)

    if explicit:
        annotations["pragma_unroll_explicit"] = True
    else:
        explicit = annotations.get("pragma_unroll_explicit", False)

    unroll_factor = annotations.get("pragma_unroll_factor")

    if explicit and unroll_factor is not None:
        raise ValueError("T.unroll's explicit and unroll_factor params are mutually exclusive.")

    if step is None or _is_step_one(step):
        return tb_tir.unroll(start, stop, annotations=annotations)
    else:
        return UnrollForWithStep(start, stop, step, annotations=annotations)


# "Serial" and "Unroll" are aliases of "T.serial" and "T.unroll". We use uppercase to emphasize that they are tile-level loops.


def Serial(
    start: Expr,
    stop: Expr | None = None,
    step: Expr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Alias of T.serial."""
    return serial(start, stop, step, annotations=annotations)


def Unroll(
    start: Expr,
    stop: Expr | None = None,
    step: Expr | None = None,
    *,
    explicit: bool = False,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Alias of T.unroll."""
    return unroll(start, stop, step, explicit=explicit, annotations=annotations)


def vectorized(
    start: Expr,
    stop: Expr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """The vectorized For statement.

    Parameters
    ----------
    start : Expr
        The minimum value of iteration.

    stop : Expr
        The maximum value of iteration.

    annotations : Dict[str, Any]
        The optional annotations of the For statement.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    return tb_tir.vectorized(start, stop, annotations=annotations)


def Vectorized(
    start: Expr,
    stop: Expr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Alias of T.vectorized."""
    return vectorized(start, stop, annotations=annotations)
