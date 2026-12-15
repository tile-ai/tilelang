"""Copy operations exposed on the TileLang language surface."""

from __future__ import annotations
from typing import Literal, Any

from tilelang._typing import BufferLikeType
from tilelang.utils.language import to_buffer_region
from tilelang.utils import side_effect
from tilelang.utils.deprecated import deprecated
from tilelang.language.frame import get_let_value, has_let_value
from tilelang.language.utils import get_extent, buffer_region_to_tile_region, _normalize_annotations
import tvm
from tvm import ir, tirx


def _bind_let_vars(expr, analyzer, bound: set) -> None:
    """Teach ``analyzer`` the values behind the let-bound Vars in ``expr``.

    When we write local aliases, e.g. ``p = n`` and then
    ``q = p + 1``. Inside a kernel those assignments become TIR Vars with a
    recorded value, so one extent of a copy may be the Var ``q`` while the
    other side is written ``n + 1``. But the analyzer cannot prove ``q == n + 1``
    on its own, because ``q`` is just an opaque symbol, even though we know its
    value is `n+1`. This function walks ``expr``, finds those Vars, and calls
    ``analyzer.bind(var, value)`` so ``can_prove_equal`` can later unfold them.

    Example::

        p = n          # Var(p), value = n
        q = p + 1      # Var(q), value = p + 1
        # extent Var(q) vs n + 1:
        #   bind p -> n, then bind q -> p + 1 (which resolves to n + 1)
        #   now the analyzer can prove q == n + 1
    """
    if not isinstance(expr, tirx.PrimExpr):
        return
    vars_ = []

    def collect(node):
        if isinstance(node, tirx.Var):
            vars_.append(node)

    tirx.stmt_functor.post_order_visit(expr, collect)
    for var in vars_:
        if var in bound or not has_let_value(var):
            continue
        bound.add(var)
        value = get_let_value(var)
        if isinstance(value, tirx.PrimExpr) and side_effect(value) <= tirx.CallEffectKind.Pure.value:
            # Bind the let vars recursively.
            _bind_let_vars(value, analyzer, bound)
            analyzer.bind(var, value)


def _simplified_extents(extents: list, analyzer) -> list:
    """Extents with all known let bindings substituted, for diagnostics."""
    return [analyzer.simplify(extent) if isinstance(extent, tirx.PrimExpr) else extent for extent in extents]


def _extents_equal(x, y, analyzer, bound: set) -> bool:
    """Return whether ``x == y`` is provable, binding pure let values if needed."""
    if analyzer.can_prove_equal(x, y):
        return True
    _bind_let_vars(x, analyzer, bound)
    _bind_let_vars(y, analyzer, bound)
    return analyzer.can_prove_equal(x, y)


def _logical_shapes_equal(lhs: list, rhs: list, analyzer, bound: set) -> bool:
    """Provable per-axis equality of two logical-shape extent lists."""
    return len(lhs) == len(rhs) and all(_extents_equal(x, y, analyzer, bound) for x, y in zip(lhs, rhs))


def _canonicalize_unit_extents(extents: list, analyzer, bound: set) -> list:
    """Replace extents provably equal to one with a literal one.

    Lowering classifies copy axes with a syntactic unit check. A let-bound
    extent such as ``u = T.int64(1)`` exists when let inlining is disabled,
    so it must be emitted as ``1`` to match the shape that was proven here.
    """
    return [
        tirx.IntImm(extent.dtype, 1)
        if isinstance(extent, tirx.PrimExpr)
        and not (isinstance(extent, tirx.IntImm) and extent.value == 1)
        and _extents_equal(extent, 1, analyzer, bound)
        else extent
        for extent in extents
    ]


def _normalize_copy_regions(
    src: BufferLikeType, dst: BufferLikeType
) -> tuple[
    tirx.BufferRegion | tirx.BufferLoad | tirx.Buffer,
    tirx.BufferRegion | tirx.BufferLoad | tirx.Buffer,
]:
    # If both side are buffers, we should make sure their shapes are equal
    if isinstance(src, tirx.Buffer) and isinstance(dst, tirx.Buffer):
        ir.assert_structural_equal(src.shape, dst.shape)

    src_extent = get_extent(src)
    dst_extent = get_extent(dst)

    src_is_scalar_load = src_extent is None and isinstance(src, tirx.BufferLoad)
    dst_is_scalar_load = dst_extent is None and isinstance(dst, tirx.BufferLoad)

    # copy(buffer_a[i], buffer_b[i]) where both are BufferLoad nodes
    # In this case, lower it to a simple BufferStore: buffer_b[i] = buffer_a[i]
    if src_is_scalar_load and dst_is_scalar_load:
        return src, dst

    assert src_extent or dst_extent, "Can't deduce copy extents from args. Both src and dst miss extents info."

    def resolve_let_operand(operand: BufferLikeType | tirx.Var) -> BufferLikeType:
        """Unwrap a let-bound region alias (e.g. ``tile = A[0:8]``)."""
        if isinstance(operand, tirx.Var) and has_let_value(operand):
            value = get_let_value(operand)
            operand = value
        return operand

    def logical_shape(operand: BufferLikeType, extent):
        if extent is None:
            return None
        if isinstance(operand, tirx.BufferLoad):
            return [size for index, size in zip(operand.indices, extent) if isinstance(index, tirx.Ramp)]
        # Get the slice axes
        axes = getattr(operand, "_slice_axes", range(len(extent)))
        return [extent[i] for i in axes]

    src = resolve_let_operand(src)
    dst = resolve_let_operand(dst)

    src_shape = logical_shape(src, src_extent)
    dst_shape = logical_shape(dst, dst_extent)

    analyzer = tvm.arith.Analyzer()
    bound: set = set()
    if src_shape is None:
        src_extent = list(dst_shape)
    elif dst_shape is None:
        dst_extent = list(src_shape)
    elif not _logical_shapes_equal(src_shape, dst_shape, analyzer, bound):
        for extent in [*src_shape, *dst_shape]:
            _bind_let_vars(extent, analyzer, bound)
        resolved_src_shape = _simplified_extents(src_shape, analyzer)
        resolved_dst_shape = _simplified_extents(dst_shape, analyzer)
        raise ValueError(f"T.copy requires equal logical shapes, got source {resolved_src_shape} and destination {resolved_dst_shape}. ")

    src_extent = _canonicalize_unit_extents(src_extent, analyzer, bound)
    dst_extent = _canonicalize_unit_extents(dst_extent, analyzer, bound)

    def with_extents(operand: BufferLikeType, extent: list) -> BufferLikeType:
        # to_buffer_region clamps a region's own extents with ``extents``; rebuild
        # canonicalized regions so that clamp cannot reintroduce ``min(u, 1)``.
        if isinstance(operand, tirx.BufferRegion) and any(not e.same_as(r.extent) for r, e in zip(operand.region, extent)):
            return tirx.BufferRegion(operand.buffer, [ir.Range.from_min_extent(r.min, e) for r, e in zip(operand.region, extent)])
        return operand

    src = with_extents(src, src_extent)
    dst = with_extents(dst, dst_extent)

    for operand, extent in ((src, src_extent), (dst, dst_extent)):
        if isinstance(operand, tirx.BufferLoad) and len(extent) > len(operand.indices):
            raise ValueError(f"T.copy cannot infer a rank-{len(extent)} tile at a rank-{len(operand.indices)} start address")

    src = to_buffer_region(src, access_type="r", extents=src_extent)
    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)
    return src, dst


# Cache eviction priority names -> integer ids used in the tile-op call
# protocol (consumed by CUDA codegen; see the CUDA dialect's copy/im2col).
EVICTION_POLICY_IDS = {"evict_normal": 0, "evict_first": 1, "evict_last": 2}


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Copy data between memory regions.

    Args:
        src (Union[tirx.Buffer, tirx.BufferLoad, tirx.BufferRegion]): Source memory region
        dst (Union[tirx.Buffer, tirx.BufferLoad, tirx.BufferRegion]): Destination memory region
        coalesced_width (Optional[int], keyword-only): Width for coalesced memory access. Defaults to None.
        annotations (Optional[dict], keyword-only): Additional annotations dict. If provided,
            coalesced_width can also be specified here. Values in annotations take precedence
            over individual arguments. Backend-specific copy hints ride through this dict;
            the backend dialects expose them as typed keywords instead
            (``tilelang.cuda.language.copy`` adds ``disable_tma``, ``eviction_policy`` and
            ``prefer_instruction``). Hints a target does not understand are ignored.
        loop_layout (Optional[Fragment], keyword-only): A parallel loop layout hint for the SIMT copy
            (only valid for normal SIMT copy; incompatible with TMA/LDSM/STSM/TMem). When provided,
            it is attached to the outermost parallel loop generated by this copy.

    Raises:
        ValueError: If the logical shapes differ or the tile cannot be inferred

    Returns:
        tirx.Call: A handle to the copy operation

    Bare buffers supply their full shape. Explicit slices, including length-one
    slices, must have provably equal logical extents after fixed indices are
    removed. A point address infers trailing tile extents from the other operand.
    Two point addresses copy one element. Logical tiles can cross allocation
    boundaries and retain the backend's boundary handling.
    """
    src, dst = _normalize_copy_regions(src, dst)
    return _emit_copy_op(src, dst, coalesced_width, annotations, loop_layout)


def _emit_copy_op(src, dst, coalesced_width, annotations, loop_layout):
    # Build annotations dict before selecting the scalar fast path: a scalar
    # copy with metadata must remain a tile op so the metadata is preserved.
    ann = _normalize_annotations(annotations)

    # Individual arguments take lower precedence than annotations
    if "coalesced_width" not in ann and coalesced_width is not None:
        ann["coalesced_width"] = coalesced_width

    # Parallel loop layout hint (Fragment). Mirrors T.Parallel(loop_layout=...)
    if loop_layout is not None and "parallel_loop_layout" not in ann:
        ann["parallel_loop_layout"] = loop_layout

    if isinstance(src, tirx.BufferLoad) and isinstance(dst, tirx.BufferLoad) and not ann:
        # Scalar fast path. Mirror the dtype conversion the region path applies
        # in copy.cc; cast to the load dtype, which is what BufferStore checks
        # once index lanes are folded in.
        value = src
        if src.dtype != dst.dtype:
            value = tirx.Cast(dst.dtype, src)
        return tirx.BufferStore(dst.buffer, value, dst.indices)

    return tirx.call_intrin("handle", tirx.op.Op.get("tl.tileop.copy"), src, dst, annotations=ann)


def copy_cluster(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    dst_block: int | tirx.PrimExpr | None = None,
    cluster_mask: int | None = None,
    remote_barrier: tirx.BufferLoad | None = None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    coalesced_width: int | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Cluster-aware copy for TMA multicast or SM-to-SM shared-memory copy.

    Args:
        src: Source memory region.
        dst: Destination memory region.
        dst_block: Destination CTA rank in the cluster for SM-to-SM copy.
        cluster_mask: Bitmask of CTAs that participate in TMA multicast.
        remote_barrier: Shared-memory mbarrier for asynchronous SM-to-SM copy
            completion signalling.  The destination CTA should wait on its
            local copy of this barrier.
        eviction_policy: Cache eviction hint passed to the TMA instruction.
            Only relevant for the TMA multicast path (``cluster_mask`` set).
        coalesced_width: Vectorization width (in elements) for the SIMT loop
            used on the SM-to-SM fallback path (``dst_block`` set, no fast
            bulk-async route available).
        annotations: Additional annotations dict. Values in annotations take
            precedence over individual arguments.
        loop_layout: Parallel loop layout hint (Fragment) for the SIMT loop on
            the SM-to-SM fallback path. Incompatible with the TMA multicast
            path (``cluster_mask`` set).

    Returns:
        tirx.Call: A handle to the copy operation.
    """
    src, dst = _normalize_copy_regions(src, dst)

    ann = _normalize_annotations(annotations)
    if "dst_block" not in ann and dst_block is not None:
        ann["dst_block"] = dst_block
    if "cluster_mask" not in ann and cluster_mask is not None:
        ann["cluster_mask"] = cluster_mask
    if "barrier" not in ann and remote_barrier is not None:
        ann["barrier"] = remote_barrier
    if "eviction_policy" not in ann and eviction_policy is not None:
        ann["eviction_policy"] = EVICTION_POLICY_IDS[eviction_policy]
    if "coalesced_width" not in ann and coalesced_width is not None:
        ann["coalesced_width"] = coalesced_width
    if loop_layout is not None and "parallel_loop_layout" not in ann:
        ann["parallel_loop_layout"] = loop_layout

    return tirx.call_intrin("handle", tirx.op.Op.get("tl.tileop.copy"), src, dst, annotations=ann)


def async_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """Asynchronous copy primitive lowered through cp.async.

    This operator is intended for explicitly asynchronous global->shared copy.
    The backend enforces cp.async constraints and emits:
      `ptx_cp_async(...)` + `ptx_commit_group()`.
    No wait is auto-inserted for `T.async_copy`; synchronization is explicit.

    Args:
        src (Union[tirx.Buffer, tirx.BufferLoad, tirx.BufferRegion]): Source memory region
        dst (Union[tirx.Buffer, tirx.BufferLoad, tirx.BufferRegion]): Destination memory region
        coalesced_width (Optional[int], keyword-only): Width for coalesced memory access. Defaults to None.
        annotations (Optional[dict], keyword-only): Additional annotations dict.
        loop_layout (Optional[Fragment], keyword-only): A parallel loop layout hint for the SIMT copy loop.

    Returns:
        tirx.Call: A handle to the async copy operation
    """
    src, dst = _normalize_copy_regions(src, dst)
    ann = _normalize_annotations(annotations)
    if "coalesced_width" not in ann and coalesced_width is not None:
        ann["coalesced_width"] = coalesced_width
    if loop_layout is not None and "parallel_loop_layout" not in ann:
        ann["parallel_loop_layout"] = loop_layout

    if isinstance(src, tirx.BufferLoad) and isinstance(dst, tirx.BufferLoad) and not ann:
        return tirx.BufferStore(dst.buffer, src, dst.indices)

    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.async_copy"),
        src,
        dst,
        annotations=ann,
    )


def tma_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    barrier=None,
    cluster_mask: int | None = None,
    leader_scope_threads: int | None = None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr | tirx.Stmt:
    """TMA copy with user-managed synchronization.

    For **loads** (global -> shared): issues expect_tx + tma_load (no wait).
    Unlike T.copy() which emits a full synchronous TMA sequence (arrive + load + wait),
    T.tma_copy() emits only the producer part (expect_tx + tma_load).
    The user manages synchronization explicitly via T.barrier_arrive() and
    T.mbarrier_wait_parity(). ``barrier`` is required for loads.

    ``cluster_mask`` turns a load into a TMA **multicast** within the thread-block
    cluster while keeping that same split-phase contract, unlike T.copy_cluster()
    whose multicast path also emits the wait. The lowest-ranked CTA in the mask
    issues the multicast and the other in-mask CTAs issue nothing; a CTA *outside*
    the mask falls back to its own unicast load. Every CTA runs its own expect_tx
    against its local copy of ``barrier``, so each one waits on its own arrival.

    For **stores** (shared -> global): issues tma_store + tma_store_arrive (no wait).
    Unlike T.copy() which emits tma_store + tma_store_arrive + tma_store_wait,
    T.tma_copy() omits the wait so the user can batch multiple stores before
    calling T.tma_store_wait() explicitly. ``barrier`` is not needed for stores.
    FP4 unpacked shared-memory storage is load-only for TMA: packed global
    ``float4_e2m1fn`` may be loaded into unpacked shared
    ``float4_e2m1_unpacked``, but the reverse TMA store is not supported.

    Args:
        src: Source memory region (global or shared)
        dst: Destination memory region (shared or global)
        barrier: Mbarrier (from T.alloc_barrier()) for TMA load synchronization.
            Required for loads (global -> shared). Not needed for stores.
            The TMA load will arrive at this barrier with expected byte count.
            The user must wait on the same barrier via T.mbarrier_wait_parity().
        cluster_mask: Bitmask of the CTAs in the thread-block cluster that receive
            a multicast load, e.g. ``0b11`` for the first two ranks. Loads only;
            ``None`` issues an ordinary unicast load.
        leader_scope_threads: Number of threads in each TMA leader-election scope
            (e.g., 32 for per-warp). Defaults to the thread extend in the current context if not specified.
        eviction_policy: Cache eviction policy. Defaults to None.
        annotations: Additional annotations dict. Values in annotations take
            precedence over individual arguments.

    Returns:
        tirx.Call: A handle to the tma_copy operation
    """
    src, dst = _normalize_copy_regions(src, dst)

    ann = _normalize_annotations(annotations)

    if barrier is not None:
        from .builtin import _mbar_to_buffer_load

        ann["barrier"] = _mbar_to_buffer_load(barrier)

    if cluster_mask is not None:
        if not isinstance(cluster_mask, int) or cluster_mask <= 0:
            raise ValueError(f"cluster_mask must be a positive int bitmask, got {cluster_mask}")
        if "cluster_mask" not in ann:
            ann["cluster_mask"] = cluster_mask

    if leader_scope_threads is not None:
        if not isinstance(leader_scope_threads, int) or leader_scope_threads <= 0:
            raise ValueError(f"leader_scope_threads must be a positive int, got {leader_scope_threads}")
        if leader_scope_threads % 32 != 0:
            raise ValueError(f"leader_scope_threads must be a multiple of warp size (32), got {leader_scope_threads}")
        if "leader_scope_threads" not in ann:
            ann["leader_scope_threads"] = leader_scope_threads

    if "eviction_policy" not in ann and eviction_policy is not None:
        ann["eviction_policy"] = EVICTION_POLICY_IDS[eviction_policy]

    return tirx.call_intrin("handle", tirx.op.Op.get("tl.tileop.tma_copy"), src, dst, annotations=ann)


_TMA_SUPPORTED_DTYPES = frozenset(
    {
        "uint8",
        "uint16",
        "uint32",
        "int32",
        "uint64",
        "int64",
        "float16",
        "float32",
        "float64",
        "bfloat16",
    }
)


def tma_gather4(
    src: tirx.Buffer,
    dst: tirx.Buffer,
    col: tirx.PrimExpr,
    rows,
    *,
    barrier,
    swizzle=None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
):
    """Issue a TMA tile::gather4 load (sm_100a, Blackwell).

    Loads four arbitrary rows of a 2D global tensor ``src`` into a 2D shared
    tile ``dst`` of shape ``(4, K_box)``. The CUtensorMap descriptor (dtype +
    swizzle) is built by the compiler from buffer + layout info.

    Caller must wrap this with ``T.shuffle_elect`` and pair it with
    ``T.mbarrier_expect_tx`` (use :func:`tma_gather4_bytes`) before, and
    ``barrier_arrive`` / ``mbarrier_wait_parity`` after.

    The ``swizzle`` kwarg is deprecated; mark the shared tile via
    ``T.annotate_layout`` for non-default swizzle.

    ``annotations`` is an additional annotations dict, merged before the
    internal gather4 encoding keys.
    """
    if not isinstance(src, tirx.Buffer):
        raise TypeError("tma_gather4 src must be a tirx.Buffer (global)")
    if not isinstance(dst, tirx.Buffer):
        raise TypeError("tma_gather4 dst must be a tirx.Buffer (shared)")
    if src.scope() != "global":
        raise ValueError(f"tma_gather4 src must be a global buffer, got scope={src.scope()}")
    if dst.scope() not in ("shared", "shared.dyn"):
        raise ValueError(f"tma_gather4 dst must be a shared buffer, got scope={dst.scope()}")
    if len(src.shape) != 2:
        raise ValueError(f"tma_gather4 expects rank-2 global buffer, got {len(src.shape)}")
    if len(dst.shape) != 2:
        raise ValueError(f"tma_gather4 expects rank-2 shared buffer (4 x K_box), got {len(dst.shape)}")
    if src.dtype != dst.dtype:
        raise ValueError(f"tma_gather4 dtype mismatch: src={src.dtype}, dst={dst.dtype}")
    if not (isinstance(dst.shape[0], int) and dst.shape[0] == 4) and not (hasattr(dst.shape[0], "value") and int(dst.shape[0].value) == 4):
        raise ValueError(f"tma_gather4 shared tile leading dim must be 4, got {dst.shape[0]}")
    if src.strides:
        inner = src.strides[1]
        if not ((isinstance(inner, int) and inner == 1) or (hasattr(inner, "value") and int(inner.value) == 1)):
            raise ValueError(f"tma_gather4 requires unit innermost global stride, got {inner}")
    rows = [tirx.const(row, dtype="int32") if isinstance(row, int) else row for row in rows]
    if len(rows) != 4:
        raise ValueError(f"tma_gather4 expects exactly 4 row indices, got {len(rows)}")
    if swizzle not in (None, "none", 0):
        import warnings

        warnings.warn(
            f"tma_gather4 swizzle={swizzle!r} is deprecated; use T.annotate_layout.",
            DeprecationWarning,
            stacklevel=2,
        )

    from .builtin import _mbar_to_buffer_load

    bar_load = _mbar_to_buffer_load(barrier)

    eviction_policy_map = {"evict_normal": 0, "evict_first": 1, "evict_last": 2}
    ep = 0 if eviction_policy is None else eviction_policy_map[eviction_policy]

    # Matching (4, K_box) extents satisfy CopyNode's shape check; the actual
    # access pattern lives in the gather4_rows / gather4_col annotations.
    K_box = dst.shape[1]
    src_region = to_buffer_region(src, access_type="r", extents=[4, K_box])
    dst_region = to_buffer_region(dst, access_type="w", extents=[4, K_box])

    ann = _normalize_annotations(annotations)
    ann.update(
        {
            "is_gather4": True,
            "gather4_rows": rows,
            "gather4_col": col,
            "barrier": bar_load,
            "eviction_policy": ep,
        }
    )
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.copy"),
        src_region,
        dst_region,
        annotations=ann,
    )


def tma_gather4_bytes(K_box, dtype: str) -> int:
    """Transaction byte count for a 4-row gather4 of width ``K_box``. Pass
    to ``T.mbarrier_expect_tx`` immediately before ``T.tma_gather4``.
    """
    if dtype not in _TMA_SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype: {dtype}")
    dt = tvm.DataType(dtype)
    if dt.is_float4_e2m1_unpacked():
        elem_bits = 4
    else:
        elem_bits = dt.bits
    return (4 * K_box * elem_bits + 7) // 8


def tma_scatter4(
    src: tirx.Buffer,
    dst: tirx.Buffer,
    col: tirx.PrimExpr,
    rows,
    *,
    swizzle=None,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
):
    """Issue a TMA tile::scatter4 store (sm_100a, Blackwell).

    Stores a 2D shared tile of shape ``(4, K_box)`` to four arbitrary rows of
    a 2D global tensor ``dst``. Caller is responsible for ``tma_store_arrive``
    / ``tma_store_wait`` and the ``T.shuffle_elect`` guard. See
    :func:`tma_gather4` for descriptor / swizzle inference details.

    ``annotations`` is an additional annotations dict, merged before the
    internal scatter4 encoding keys.
    """
    if not isinstance(src, tirx.Buffer):
        raise TypeError("tma_scatter4 src must be a tirx.Buffer (shared)")
    if not isinstance(dst, tirx.Buffer):
        raise TypeError("tma_scatter4 dst must be a tirx.Buffer (global)")
    if src.scope() not in ("shared", "shared.dyn"):
        raise ValueError(f"tma_scatter4 src must be a shared buffer, got scope={src.scope()}")
    if dst.scope() != "global":
        raise ValueError(f"tma_scatter4 dst must be a global buffer, got scope={dst.scope()}")
    if len(src.shape) != 2:
        raise ValueError(f"tma_scatter4 expects rank-2 shared buffer (4 x K_box), got {len(src.shape)}")
    if len(dst.shape) != 2:
        raise ValueError(f"tma_scatter4 expects rank-2 global buffer, got {len(dst.shape)}")
    if src.dtype != dst.dtype:
        raise ValueError(f"tma_scatter4 dtype mismatch: src={src.dtype}, dst={dst.dtype}")
    if not (isinstance(src.shape[0], int) and src.shape[0] == 4) and not (hasattr(src.shape[0], "value") and int(src.shape[0].value) == 4):
        raise ValueError(f"tma_scatter4 shared tile leading dim must be 4, got {src.shape[0]}")
    if dst.strides:
        inner = dst.strides[1]
        if not ((isinstance(inner, int) and inner == 1) or (hasattr(inner, "value") and int(inner.value) == 1)):
            raise ValueError(f"tma_scatter4 requires unit innermost global stride, got {inner}")
    rows = [tirx.const(row, dtype="int32") if isinstance(row, int) else row for row in rows]
    if len(rows) != 4:
        raise ValueError(f"tma_scatter4 expects exactly 4 row indices, got {len(rows)}")
    if swizzle not in (None, "none", 0):
        import warnings

        warnings.warn(
            f"tma_scatter4 swizzle={swizzle!r} is deprecated; use T.annotate_layout.",
            DeprecationWarning,
            stacklevel=2,
        )

    eviction_policy_map = {"evict_normal": 0, "evict_first": 1, "evict_last": 2}
    ep = 0 if eviction_policy is None else eviction_policy_map[eviction_policy]

    K_box = src.shape[1]
    src_region = to_buffer_region(src, access_type="r", extents=[4, K_box])
    dst_region = to_buffer_region(dst, access_type="w", extents=[4, K_box])

    ann = _normalize_annotations(annotations)
    ann.update(
        {
            "is_scatter4": True,
            "gather4_rows": rows,
            "gather4_col": col,
            "eviction_policy": ep,
        }
    )
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.copy"),
        src_region,
        dst_region,
        annotations=ann,
    )


def transpose(
    src: BufferLikeType,
    dst: BufferLikeType,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Transpose a 2D buffer in shared memory: dst[j, i] = src[i, j].

    Both src and dst should be shared memory buffers.
    If src has shape (M, N), dst should have shape (N, M).

    Args:
        src: Source buffer or region of shape (..., M, N).
        dst: Destination buffer or region of shape (..., N, M).
        annotations: Optional annotations to attach to the call.

    Returns:
        tirx.Call: A handle to the transpose operation.
    """
    src_extent = get_extent(src)
    dst_extent = get_extent(dst)

    assert src_extent is not None, "Cannot deduce extent for transpose src."
    assert dst_extent is not None, "Cannot deduce extent for transpose dst."
    assert len(src_extent) >= 2, "Transpose requires at least 2D buffers."
    assert len(dst_extent) >= 2, "Transpose requires at least 2D buffers."

    src_region = to_buffer_region(src)
    dst_region = to_buffer_region(dst)
    src = buffer_region_to_tile_region(src_region, "r", list(src_extent))
    dst = buffer_region_to_tile_region(dst_region, "w", list(dst_extent))

    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.transpose"),
        src,
        dst,
        annotations=_normalize_annotations(annotations),
    )


def im2col_impl(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: tirx.PrimExpr,
    c_step: tirx.PrimExpr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Shared im2col implementation behind the common and dialect wrappers.

    ``eviction_policy`` rides in the tile-op annotations; only the CUDA TMA
    lowering reads it, so only the CUDA dialect exposes it.
    """
    ann = _normalize_annotations(annotations)
    if eviction_policy is not None and "eviction_policy" not in ann:
        ann["eviction_policy"] = EVICTION_POLICY_IDS[eviction_policy]
    img_region = to_buffer_region(img)
    col_region = to_buffer_region(col)
    img_extents = [r.extent for r in img_region.region]
    col_extents = [r.extent for r in col_region.region]
    img_region = buffer_region_to_tile_region(img_region, "r", img_extents)
    col_region = buffer_region_to_tile_region(col_region, "w", col_extents)
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.tileop.im2col"),
        img_region,
        col_region,
        nhw_step,
        c_step,
        kernel,
        stride,
        dilation,
        pad,
        annotations=ann,
    )


def im2col(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: tirx.PrimExpr,
    c_step: tirx.PrimExpr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Perform im2col transformation for 2D convolution.

    Args:
        img (tirx.Buffer): Input image buffer
        col (tirx.Buffer): Output column buffer
        nhw_step (tirx.PrimExpr): Step size for batch and spatial dimensions
        c_step (tirx.PrimExpr): Step size for channel dimension
        kernel (int): Kernel size
        stride (int): Stride of the convolution
        dilation (int): Dilation rate
        pad (int): Padding size
        annotations: Optional annotations to attach to the call

    The CUDA dialect (``tilelang.cuda.language.im2col``) additionally accepts
    ``eviction_policy``, a cache hint for the TMA lowering.

    Returns:
        tirx.Call: A handle to the im2col operation
    """
    return im2col_impl(img, col, nhw_step, c_step, kernel, stride, dilation, pad, annotations=annotations)


@deprecated("T.c2d_im2col", "T.im2col", "0.14.0")
def c2d_im2col(
    img: BufferLikeType,
    col: BufferLikeType,
    nhw_step: tirx.PrimExpr,
    c_step: tirx.PrimExpr,
    kernel: int,
    stride: int,
    dilation: int,
    pad: int,
    eviction_policy: Literal["evict_normal", "evict_first", "evict_last"] | None = None,
    annotations: dict | None = None,
) -> tirx.PrimExpr:
    """Deprecated alias for :func:`im2col`.

    Deprecated:
        Use :func:`im2col` instead. This alias is scheduled for removal in
        TileLang 0.14.0.
    """
    return im2col_impl(
        img,
        col,
        nhw_step,
        c_step,
        kernel,
        stride,
        dilation,
        pad,
        eviction_policy,
        annotations=annotations,
    )
