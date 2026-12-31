"""Expose short unrolled global-local copy loops to the CUDA vectorization planner."""

from __future__ import annotations

from tvm import tirx
from tvm.tirx.stmt_functor import ir_transform
from tvm.tirx.transform import prim_func_pass

from tilelang.ir import get_prim_func_span, get_stmt_span

_COPY_SCOPE_PAIRS = frozenset({("local", "global"), ("global", "local")})


def _is_small_copy_group(loop: tirx.For) -> bool:
    """Match a short, unannotated unrolled loop performing a plain global<->local copy."""
    if loop.kind != tirx.ForKind.UNROLLED or loop.annotations or loop.thread_binding is not None:
        return False
    if not isinstance(loop.min, tirx.IntImm) or not isinstance(loop.extent, tirx.IntImm) or not 1 < loop.extent.value <= 8:
        return False
    if loop.step is not None and (not isinstance(loop.step, tirx.IntImm) or loop.step.value != 1):
        return False
    store = loop.body
    if (
        not isinstance(store, tirx.BufferStore)
        or store.predicate is not None
        or not isinstance(store.value, tirx.BufferLoad)
        or store.value.predicate is not None
    ):
        return False
    return (store.buffer.scope(), store.value.buffer.scope()) in _COPY_SCOPE_PAIRS


def ExposeVectorLoads():
    """Expand short unrolled copy loops inside ``T.vectorized`` before vectorization.

    When a ``T.vectorized`` loop wraps a short inner ``T.unroll`` global<->local copy
    loop, the vectorization planner sees the unrolled loop as innermost and can fail to
    vectorize the enclosing unit-stride lanes. Marking the inner unrolled copy loop with
    ``pragma_unroll_explicit`` allows the pre-vectorization ``UnrollLoop`` pass to expand
    it first while leaving legality and vector-width selection to ``VectorizeLoop``.

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass.
    """

    def transform(func, mod, ctx):
        parents: list[tirx.ForKind] = []

        def enter(loop):
            parents.append(loop.kind)

        def leave(loop):
            parents.pop()
            if parents and parents[-1] == tirx.ForKind.VECTORIZED and _is_small_copy_group(loop):
                return tirx.For(
                    loop.loop_var,
                    loop.min,
                    loop.extent,
                    loop.kind,
                    loop.body,
                    annotations={"pragma_unroll_explicit": True},
                    step=loop.step,
                    span=get_stmt_span(loop),
                )
            return None

        body = ir_transform(func.body, enter, leave, ["tirx.For"])
        return func if body.same_as(func.body) else func.with_body(body, span=get_prim_func_span(func))

    return prim_func_pass(transform, opt_level=0, name="tl.cuda.ExposeVectorLoads")
