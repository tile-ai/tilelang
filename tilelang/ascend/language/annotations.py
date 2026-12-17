"""Ascend storage placement, multi-buffer versions and scheduling capacity annotations."""

import tvm_ffi
from tvm_tirx import ir
from tvm_tirx.ir import IntImm, Var
from tvm_tirx.script.ir_builder import IRBuilder

from tilelang.language.annotations import _normalize_layout_map, annotate_region

_VALID_MEMORY_SCOPES = ("shared", "shared.l1", "shared.l0c", "shared.l0a", "shared.l0b")

__all__ = [
    "annotate_layout",
    "annotate_buffer_versions",
    "annotate_buffer_addresses",
    "annotate_manual_multi_buffer",
    "annotate_unlimit_memory",
]


_VALID_BUFFER_VERSION_MODES = ("auto", "iteration", "counter", "write_counter")


# Physical pools on dav-3510: (base alignment, physical capacity), in bytes.
# UB checks against the full 256 KiB hardware capacity at script-build time;
# effective UB reserves (248 KiB default, +6/+2 KiB via compile flags, -32 KiB
# for SIMT_VF) are enforced during C++ lowering once PassContext is active.
_BUFFER_PLACEMENT_SCOPES = {
    "shared.dyn": (32, 256 * 1024),
    "shared.l1": (512, 512 * 1024),
    "shared.l0a": (512, 64 * 1024),
    "shared.l0b": (512, 64 * 1024),
    "shared.l0c": (1024, 256 * 1024),
    "shared.ss": (32, 3 * 1024),
}

_DECL_TENSOR_UNWRAP_OPS = frozenset(
    {
        "tirx.tensor_data_ptr",
        "tirx.reinterpret",
        "tirx.ptr_byte_offset",
        "tirx.handle_add_byte_offset",
        "tl.access_ptr",
    }
)


def _collect_ir_builder_storage_roots() -> dict[Var, Var]:
    """Collect alias-to-storage-root mappings from active IRBuilder frames.

    Mirrors C++ ``CollectTensorStorageRoots`` / ``ResolveDeclTensorPointerRoot``
    in ``ir_structure.h`` so frontend annotations resolve ``tirx.decl_tensor``
    views (from ``T.reshape``, ``T.view``, ``T.StridedTensor``, ``T.match_buffer``)
    to their backing ``tirx.alloc_tensor`` storage ``TensorVar``.
    """
    if not IRBuilder.is_in_scope():
        return {}
    roots: dict[Var, Var] = {}

    def _visit(node: ir.Bind) -> None:
        val = node.value
        if not isinstance(val, ir.Call) or not isinstance(val.op, ir.Op):
            return
        op_name = val.op.name
        if op_name == "tirx.alloc_tensor":
            roots[node.var] = node.var
        elif op_name == "tirx.decl_tensor" and val.args:
            cur = val.args[0]
            while True:
                if isinstance(cur, ir.TensorLoad):
                    cur = cur.source
                elif isinstance(cur, ir.Call) and isinstance(cur.op, ir.Op) and cur.args and cur.op.name in _DECL_TENSOR_UNWRAP_OPS:
                    cur = cur.args[0]
                else:
                    break
            if isinstance(cur, Var):
                roots[node.var] = roots.get(cur, cur)

    for frame in IRBuilder.current().frames:
        for attr_name in ("stmts", "then_stmts", "else_stmts"):
            stmts = getattr(frame, attr_name, None)
            if stmts is not None:
                for stmt in stmts:
                    tvm_ffi.structural_walk(stmt, (ir.Bind, _visit), order="pre")
    return roots


def _resolve_storage_root(buffer: Var, roots: dict[Var, Var] | None = None) -> Var:
    """Resolve *buffer* to its backing storage root ``Var`` if aliased."""
    if roots is None:
        roots = _collect_ir_builder_storage_roots()
    return roots.get(buffer, buffer)


def annotate_layout(layout_map: dict):
    """Annotate each Buffer view, preserving aliases with distinct Cube layouts.

    Views share storage, not a layout conversion. A producer must write the
    representation consumed through each view; annotating a view never moves
    or transposes existing values. Canonical Cube views sharing storage must
    have the same dtype and padded physical size.

    Each memory view keeps its explicit or operation-required layout. Layouts
    never propagate to other memory views sharing the same storage; annotate
    every view that needs a non-default interpretation. Unannotated views use
    normal inference or their ordinary dense/strided addressing. Fragment
    aliases must always agree on thread ownership.
    """
    return annotate_region({"layout_map": _normalize_layout_map(layout_map)})


def annotate_buffer_addresses(buffer_addresses: dict):
    """Place on-chip buffers at exact byte addresses within their memory pools.

    Supports UB, L1, L0A, L0B, L0C and SS in the Ascend scheduled pipeline.
    Each placed storage must also have an explicit positive version count in
    :func:`annotate_buffer_versions`, including ``1`` for unversioned storage.
    A mode without a count, inferred versions, and manual multi-buffer metadata
    alone do not satisfy this requirement. Annotation order does not matter.

    Addresses are non-negative Python integers, aligned to 32 bytes for UB/SS,
    512 for L1/L0A/L0B, and 1024 for L0C. A placement includes all physical
    versions and layout padding; views of one storage share the same base.
    Bound L0 scale-factor handles follow their data buffer's placement.

    Partial maps are allowed. Other allocations in a placed pool use the first
    aligned free interval, without storage reuse. Overlap is rejected even for
    disjoint lifetimes or positive conflict hints. Different pools and private
    AIV UBs have independent addresses; common UB storage reserves both UBs.
    Placement does not change synchronization or ownership.

    Every allocation in a placed pool must have a positive static physical size
    and fit its hardware capacity, including the 32 KiB UB reservation for SIMT.
    Pools without placements retain their ordinary allocation behavior.

    Example
    -------
    >>> T.annotate_buffer_versions({left: 2, accum: 1})
    >>> T.annotate_buffer_addresses({left: 262144, accum: 1024})
    """
    if not buffer_addresses:
        raise ValueError("annotate_buffer_addresses requires a non-empty placement map")
    roots = _collect_ir_builder_storage_roots()
    addresses = {}
    for buffer, address in buffer_addresses.items():
        scope = str(buffer.scope())
        if scope not in _BUFFER_PLACEMENT_SCOPES:
            raise ValueError(
                f"annotate_buffer_addresses does not support storage scope {scope!r}; "
                "expected UB, L1, L0A, L0B, L0C or SS. Place bound L0 scale-factor handles through their data buffer."
            )
        alignment, capacity = _BUFFER_PLACEMENT_SCOPES[scope]
        if isinstance(address, bool) or not isinstance(address, int) or address < 0 or address % alignment:
            raise ValueError(f"{scope} byte address must be a non-negative integer divisible by {alignment}, got {address!r}")
        if address >= capacity:
            raise ValueError(f"{scope} byte address must be below the {capacity}-byte capacity, got {address}")
        data = _resolve_storage_root(buffer, roots)
        if data in addresses and int(addresses[data]) != address:
            raise ValueError(f"Aliases of one storage require the same byte address: {buffer}")
        addresses[data] = IntImm("int64", address)
    return annotate_region({"tl.ascend_buffer_addresses": addresses})


def annotate_buffer_versions(buffer_versions_map: dict):
    """Control automatic multi-buffer version counts and indexing modes.

    When using T.Persistent with num_stages > 1, the Z3 auto-scheduler computes
    optimal buffer version counts for each on-chip buffer. Each mapping value
    may be one of:

    - ``1``: opt out of multi-buffer eligibility, including explicit owner claims;
    - ``num_versions >= 2``: use a fixed version count and automatic mode;
    - ``(num_versions, mode)``: use a fixed count and explicit mode;
    - ``mode``: select a mode while leaving the version count to the scheduler.

    ``mode`` is ``"auto"``, ``"iteration"``, ``"counter"``, or ``"write_counter"``.
    ``"iteration"`` uses the affine flattened-loop index. ``"counter"`` uses
    a monotonic local counter that advances after a completed active buffer
    epoch. ``"auto"`` keeps the affine fast path when safe and selects a
    counter for conditionally executed or non-affine epochs.

    ``"write_counter"`` requires an explicit version count and advances on the
    first executed writing Task in each owner-loop iteration; later writes use
    the same version, and iterations without writes retain the preceding value.
    Users guarantee initialized reads and that each update writes the new value
    before reading it; use ``multi_buffer_eligible`` to override inferred owners
    when needed.

    A fixed count is useful when you want to guarantee double-buffering for a
    critical buffer regardless of the Z3 solver's choice.

    ``{buf: 1}`` removes the storage (including aliases) from multi-buffer
    eligibility, overriding inferred or explicit owner claims and preserving
    ordinary dependencies instead of owner-exclusion dependencies. Overriding
    explicit ``multi_buffer_eligible`` claims emits a warning once per storage.
    Use this when the eligibility heuristic misses reads of previous data. To keep
    eligibility with one version, explicitly specify a mode: ``{buf: (1, "auto")}``.

    AutoSchedule consumes this map and replaces it with the selected version
    counts, including versions chosen automatically by the solver.

    Example
    -------
    >>> @T.prim_func
    ... def my_kernel(x: T.Tensor((M, K), T.float16),
    ...               w: T.Tensor((N, K), T.float16),
    ...               y: T.Tensor((M, N), T.float16)):
    ...     with T.Kernel(T.ceildiv(N, block_N), threads=128) as bx:
    ...         fixed = T.alloc_shared((block_M, block_K), T.float16)
    ...         inferred = T.alloc_shared((block_M, block_K), T.float16)
    ...         T.annotate_buffer_versions({
    ...             fixed: (2, "counter"),
    ...             inferred: "iteration",
    ...         })
    ...         with T.Persistent(T.ceildiv(M, block_M), num_stages=4) as i:
    ...             ...
    """
    roots = _collect_ir_builder_storage_roots()
    versions = {}
    modes = {}
    for buffer, specification in buffer_versions_map.items():
        if isinstance(specification, tuple):
            if len(specification) != 2:
                raise ValueError(f"buffer version tuple must be (num_versions, mode), got {specification!r} for buffer {buffer}")
            num_versions, mode = specification
            has_num_versions = True
            has_mode = True
        elif isinstance(specification, str):
            num_versions, mode = None, specification
            has_num_versions = False
            has_mode = True
        else:
            num_versions, mode = specification, None
            has_num_versions = True
            has_mode = False

        data = _resolve_storage_root(buffer, roots)
        if has_num_versions:
            if isinstance(num_versions, bool) or not isinstance(num_versions, int) or num_versions < 1:
                raise ValueError(f"num_versions must be a positive integer, got {num_versions} for buffer {buffer}")
            if data in versions and versions[data] != num_versions:
                raise ValueError(f"aliases of one buffer storage must use the same version count, got {versions[data]} and {num_versions}")
            versions[data] = num_versions

        if has_mode:
            if mode not in _VALID_BUFFER_VERSION_MODES:
                raise ValueError(f"buffer version mode must be one of {_VALID_BUFFER_VERSION_MODES}, got {mode!r} for buffer {buffer}")
            if mode == "write_counter" and not has_num_versions:
                raise ValueError(f'write_counter requires an explicit version count; use (2, "write_counter") for buffer {buffer}')
            if data in modes and modes[data] != mode:
                raise ValueError(f"aliases of one buffer storage must use the same version mode, got {modes[data]!r} and {mode!r}")
            modes[data] = mode

    annotations = {}
    if versions:
        annotations["tl.buffer_versions_map"] = versions
    if modes:
        annotations["tl.buffer_version_mode"] = modes
    return annotate_region(annotations)


def annotate_manual_multi_buffer(*items):
    """Declare buffers that the user has *manually* multi-buffered.

    Unlike :func:`annotate_buffer_versions` (which asks the Z3 auto-scheduler to
    version a buffer for you), this annotation tells AutoSchedule that the buffer
    is *already* multi-buffered by hand: the user writes the version index into
    every access themselves (e.g. ``buf[l % 2]`` / ``buf[(l + 1) % 2]``
    ping-pong), and the pass only needs to analyze dependencies and emit the
    ``set_flag`` / ``wait_flag`` synchronization.

    The per-buffer version count ``N`` is used as the ring size / the upper bound
    on the cross-iteration distance the analysis searches for — it does NOT
    reshape or reallocate the buffer and does NOT assume the version index lives
    in dimension 0. Each positional argument is either:

    - a bare buffer: ``N`` defaults to its leading dimension ``buffer.shape[0]``
      (which must then be a compile-time constant) — the common
      ``T.alloc_shared((N, ...))`` ping-pong case; or
    - a ``{buffer: N}`` dict: gives ``N`` explicitly, decoupled from the shape.
      Use this when the buffer has no dedicated leading version dim — e.g. a
      flattened buffer multi-buffered by disjoint sub-ranges — or when you want a
      version count that differs from ``shape[0]``.

    Example
    -------
    >>> @T.prim_func
    ... def my_kernel(...):
    ...     with T.Kernel(...) as core_id:
    ...         buf = T.alloc_shared((2, N), T.bfloat16)     # leading version dim
    ...         flat = T.alloc_shared((3 * N,), T.bfloat16)  # flat, sub-ranges
    ...         T.annotate_manual_multi_buffer(buf, {flat: 3})
    ...         for l in T.serial(L):
    ...             ...  # buf[l % 2] ping-pong; flat[(l % 3) * N : ...] triple-buffer
    """

    def _as_count(n, buffer):
        n = int(n.value if isinstance(n, IntImm) else n)
        if n < 1:
            raise ValueError(f"manual multi-buffer version count must be >= 1, got {n} for buffer {buffer}")
        return n

    roots = _collect_ir_builder_storage_roots()
    _buffer_versions_map = {}
    for item in items:
        if isinstance(item, dict):
            for buffer, num_versions in item.items():
                data = _resolve_storage_root(buffer, roots)
                count = _as_count(num_versions, buffer)
                if data in _buffer_versions_map and _buffer_versions_map[data] != count:
                    raise ValueError(
                        f"aliases of one buffer storage must use the same manual multi-buffer version count, "
                        f"got {_buffer_versions_map[data]} and {count}"
                    )
                _buffer_versions_map[data] = count
            continue
        buffer = item
        shape0 = buffer.shape[0]
        if not isinstance(shape0, (int, IntImm)):
            raise ValueError(
                f"annotate_manual_multi_buffer needs a constant leading (version) dimension "
                f"to infer N for buffer {buffer}; pass {{buffer: N}} to specify it explicitly"
            )
        data = _resolve_storage_root(buffer, roots)
        count = _as_count(shape0, buffer)
        if data in _buffer_versions_map and _buffer_versions_map[data] != count:
            raise ValueError(
                f"aliases of one buffer storage must use the same manual multi-buffer version count, "
                f"got {_buffer_versions_map[data]} and {count}"
            )
        _buffer_versions_map[data] = count
    return annotate_region({"tl.manual_multi_buffer": _buffer_versions_map})


def annotate_unlimit_memory(*scopes: str):
    """Remove the memory capacity limit for the given scopes during auto-scheduling.

    When unlimit'd, a scope's capacity is effectively unbounded so Z3 will not
    constrain multi-buffer versions based on that memory pool. Use this when you
    know a particular scope has spare headroom.

    Valid scopes: ``"shared"``, ``"shared.l1"``, ``"shared.l0c"``, ``"shared.l0a"``, ``"shared.l0b"``.

    Example
    -------
    >>> @T.prim_func
    ... def my_kernel(x: T.Tensor((M, K), T.float16),
    ...               w: T.Tensor((N, K), T.float16),
    ...               y: T.Tensor((M, N), T.float16)):
    ...     with T.Kernel(T.ceildiv(N, block_N), threads=128) as bx:
    ...         T.annotate_unlimit_memory("shared")
    ...         ...
    """
    valid = _VALID_MEMORY_SCOPES
    for scope in scopes:
        if scope not in valid:
            raise ValueError(f"Invalid memory scope {scope!r}, must be one of {valid}")
    return annotate_region({"tl.unlimit_memory_scopes": list(scopes)})
