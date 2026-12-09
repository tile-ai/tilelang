"""Annotation helpers exposed on the TileLang language surface."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import tvm_ffi
from tvm_tirx import ir, tirx
from tvm_tirx.ir import FloatImm, IntImm
from tvm_tirx.script.ir_builder import IRBuilder, frame as ib_frame, tirx as T_ib

from tilelang.language.dtypes import get_storage_dtype
from tilelang.layout import Fragment, Layout, PartialFragment
from tilelang.utils.language import is_fragment, is_reducer
from .tir.op import tvm_tuple

__all__ = [
    "WSID",
    "annotate_region",
    "use_swizzle",
    "annotate_layout",
    "annotate_safe_value",
    "annotate_l2_hit_ratio",
    "annotate_restrict_buffers",
    "annotate_host_mapped_buffers",
    "annotate_min_blocks_per_sm",
    "annotate_ws_pipeline_depth",
    "annotate_ws_schedule",
    "ws_op",
]

# Annotation key carrying a statement's stable warp-specialization op id
# (kWSOpIdKey in src/transform/common/warp_specialize.h). Shorthand so kernels
# write ``annotations={T.WSID: "copy_A"}`` on tile ops and loops.
WSID = "tl.ws_op_id"


def _find_enclosing_kernel_root() -> ib_frame.RegionFrame | None:
    """Return the innermost open ``tl.kernel_root`` RegionFrame, or None."""
    if not IRBuilder.is_in_scope():
        return None
    ib = IRBuilder.current()
    for f in reversed(ib.frames):
        if isinstance(f, ib_frame.RegionFrame) and f.op.name == "tl.kernel_root":
            return f
    return None


def annotate_region(attrs: dict[str, Any]):
    """Attach annotations to the innermost ``tl.kernel_root`` region.

    Uses ``tl.RegionAttr`` if registered by C++, and otherwise accumulates the
    annotations onto the active TileLang :class:`Builder` so they are merged
    into the enclosing ``tl.kernel_root`` ``RegionStmt`` (or a host root
    region if called outside ``T.Kernel``) when ``Builder.get()`` finalizes
    the function.
    """
    region_attr_fn = tvm_ffi.get_global_func("tl.RegionAttr", allow_missing=True)
    if region_attr_fn is not None:
        return region_attr_fn(attrs)

    from tilelang.language.eager.builder import Builder
    from tilelang.jit.exceptions import JITNoBuilderError

    builder = Builder.current()
    if builder is None:
        raise JITNoBuilderError("Region annotations require @T.prim_func or @tilelang.jit context.")
    builder.add_region_attrs(_find_enclosing_kernel_root(), attrs)
    return None


def use_swizzle(panel_size: int, order: str = "row", enable: bool = True):
    """Annotate a kernel to use a specific threadblock swizzle pattern."""
    if order == "row":
        device_func = "rasterization2DRow"
    elif order == "column":
        device_func = "rasterization2DColumn"
    elif order == "mlx":
        device_func = "rasterization2DMLX"
    else:
        raise ValueError(f"Unsupported swizzle order: {order}")
    if not enable:
        return None
    return annotate_region({"threadblock_swizzle_pattern": tvm_tuple(device_func, panel_size)})


def _normalize_layout_map(layout_map: dict):
    _layout_map = {}
    for buffer, layout in layout_map.items():
        if is_reducer(buffer):
            # The reducer's replicas are addends awaiting the finalize
            # collective, not equal copies: plain Fragment semantics would
            # silently misdescribe them.
            assert isinstance(layout, PartialFragment), (
                f"for reducer {buffer} (T.alloc_reducer), the layout must be a "
                f"PartialFragment describing the per-thread partials, but got {type(layout)}"
            )
        elif is_fragment(buffer):
            assert isinstance(layout, Fragment), f"for Fragment {buffer}, layout must be a Fragment, but got {type(layout)}"
        if isinstance(layout, Layout):
            _layout_map[buffer] = layout
        elif isinstance(layout, Callable):
            _layout_map[buffer] = Layout(buffer.shape, layout)
        else:
            raise ValueError(f"Invalid layout: {layout}")

    return _layout_map


def annotate_layout(layout_map: dict):
    """Annotate the layout of tensor variables."""
    return annotate_region({"layout_map": _normalize_layout_map(layout_map)})


def annotate_safe_value(safe_value_map: dict):
    """Annotate the safe value of tensor variables."""
    _safe_value_map = {}
    for buffer, safe_value in safe_value_map.items():
        if isinstance(safe_value, (bool, int, float)):
            if tirx.is_tensor_var(buffer) or hasattr(buffer, "dtype"):
                safe_value = ir.const(safe_value, get_storage_dtype(buffer.dtype))
            else:
                safe_value = ir.const(safe_value)
        _safe_value_map[buffer] = safe_value
    return annotate_region({"safe_value_map": _safe_value_map})


def annotate_l2_hit_ratio(l2_hit_ratio_map: dict):
    """Annotate the L2 hit ratio of global tensor variables."""
    _l2_hit_ratio_map = {}
    for buffer, hit_ratio in l2_hit_ratio_map.items():
        assert tirx.is_tensor_var(buffer) and str(buffer.scope()) == "global", (
            "persistent L2 can only be applied to global buffers"
        )
        _l2_hit_ratio_map[buffer] = FloatImm("float32", float(hit_ratio))
    return annotate_region({"l2_hit_ratio_map": _l2_hit_ratio_map})


def annotate_min_blocks_per_sm(n: int):
    """Annotate the minimum number of thread blocks per SM (multiprocessor).

    When set, this value is passed as the second argument of
    ``__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)`` in
    the generated CUDA kernel. A larger value hints the compiler to limit
    register usage so that more blocks can reside on each SM simultaneously,
    which can improve occupancy at the cost of potentially more register
    spilling.

    Example
    -------
    >>> @T.prim_func
    ... def my_kernel(...):
    ...     with T.Kernel(...):
    ...         T.annotate_min_blocks_per_sm(2)
    ...         ...
    """
    assert isinstance(n, int) and n > 0, "n must be a positive integer"
    return annotate_region({"tl.min_blocks_per_sm": IntImm("int32", n)})


def annotate_host_mapped_buffers(*buffers):
    """Declare tensor parameters backed by device-accessible mapped host memory.

    Example::

        @T.prim_func
        def kernel(src: T.Tensor((N,), T.float32), dst: T.Tensor((N,), T.float32)):
            T.annotate_host_mapped_buffers(dst)
            with T.Kernel(T.ceildiv(N, 128), threads=128) as block:
                ...

    Supported by the CUDA and Ascend Cython and TVM-FFI launchers. Annotated
    buffers must be supplied explicitly as CPU tensors with registered/mapped
    storage. On Ascend, ``pin_memory=True`` additionally requires host mapping,
    e.g. ``PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True`` before torch_npu
    initialization, or explicit registration with the runtime.
    Other tensor checks remain enabled. This annotation does not allocate,
    register, copy, or synchronize memory. The caller must keep the storage
    and mapping alive until device work completes, and throughout graph replay,
    and synchronize before accessing or reusing that storage on the CPU.

    The contract applies to the whole function, even when this declaration is
    inside a kernel block. Repeated declarations are merged.
    """
    from tilelang.language.eager.builder import Builder
    from tilelang.jit.exceptions import JITNoBuilderError

    builder = Builder.current()
    if builder is None:
        raise JITNoBuilderError("T.annotate_host_mapped_buffers() requires @T.prim_func or @tilelang.jit")
    if builder.eager_jit == "phase1":
        return
    for buf in buffers:
        if not tirx.is_tensor_var(buf):
            raise TypeError(f"annotate_host_mapped_buffers expects tensor arguments, got {type(buf)}")
        if str(buf.scope()) != "global":
            raise ValueError("Host-mapped parameters must be global buffers")
        builder.host_mapped_buffers.append(buf)


def annotate_restrict_buffers(*buffers):
    """Mark the given tensor parameters as non-restrict.

    This annotation tells codegen to omit the `__restrict__` qualifier for the
    specified kernel tensor parameters. Use this when two (or more) buffers may
    alias, for example overlapping slices from the same base tensor.

    Example
    -------
    >>> @T.prim_func
    ... def buggy_kernel(x: T.Tensor((N,), T.float32),
    ...                  y: T.Tensor((N,), T.float32)):
    ...     T.annotate_restrict_buffers(x, y)
    ...     with T.Kernel(N, threads=32) as pid:
    ...         y[pid] = x[pid] + 1
    """
    if not buffers:
        return None
    tensor_vars = []
    for buf in buffers:
        if not tirx.is_tensor_var(buf):
            raise TypeError(f"annotate_restrict_buffers expects tensor arguments, got {type(buf)}")
        tensor_vars.append(buf)
    return annotate_region({"tl.non_restrict_params": tensor_vars})


def annotate_ws_pipeline_depth(depth_map: dict):
    """Declare the depth of the pipelines the automatic scheduler hosts at
    the ENCLOSING scope for the given tensors, asserting each recurrence
    resets per version — otherwise the depth derives from the loop's
    ``num_stages``, and accumulators pin single-buffered.

    ``depth_map`` maps each tensor variable to its pipeline depth at this scope.
    """
    _map = {}
    for buffer, depth in depth_map.items():
        assert isinstance(depth, int) and depth >= 1, f"pipeline depth must be a positive int, got {depth!r}"
        _map[buffer] = IntImm("int32", depth)
    return T_ib.region("tl.pipeline_exec_scope", [], attrs={"tl.ws_pipeline_depth": _map})


def annotate_ws_schedule(schedule):
    """Attach a warp-specialization schedule to the kernel.

    ``schedule`` is a typed :class:`~tilelang.language.warp_specialize.WSSchedule`
    object describing how to transform the straight-line kernel into a
    warp-specialized one: warp roles, pipelines (full/empty barrier pairs
    protecting multi-versioned buffers), and per-role instruction sequences
    per loop scope. It is materialized by the ``MaterializeWSSchedule`` pass;
    see ``examples/aws/gemm.py`` for a complete example.
    """
    from tilelang.language.warp_specialize import WSSchedule

    assert isinstance(schedule, WSSchedule), f"annotate_ws_schedule expects a T.WSSchedule object, got {type(schedule)}"
    return annotate_region({"tl.ws_schedule": schedule})


def ws_op(op_id: str):
    """Manually annotate the enclosed statement(s) with a stable
    warp-specialization op or scope id.

    Wraps the body in a ``tl.warp_specialize`` ``RegionStmt`` carrying
    :data:`WSID`. This is the annotation of last resort, for statement forms
    that cannot carry ``annotations=`` themselves. The enclosed statements — a
    scalar Bind, or several statements such as an inlined scheduler method —
    become ONE opaque op:

    >>> with T.ws_op("rescale_vote"):
    ...     should_rescale = T.any_sync(scale_shared[tid] < 1.0)
    >>> with T.ws_op("sched_next"):
    ...     sched.next_tile()

    With a scope id the wrapper encloses a ``while`` loop and opens that
    scope (serial scope loops carry the id in their own annotations):

    >>> with T.ws_op("loop_wave"):
    ...     while sched.valid():
    ...         ...

    Tile ops and loops pass ``annotations={T.WSID: ...}`` directly
    instead.
    """
    assert isinstance(op_id, str) and op_id, "ws_op id must be a non-empty string"
    return T_ib.region("tl.warp_specialize", [], attrs={WSID: op_id})
