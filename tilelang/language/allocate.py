"""Memory allocation utilities for Tile-AI programs.

This module provides a set of functions for allocating different types of memory buffers
in Tile-AI programs. It wraps TIRx's tensor allocation functionality with convenient
interfaces for different memory scopes.

Available allocation functions:
    - allocate: Allocates a tensor variable in the specified scope
    - alloc_shared: Allocates shared memory buffers for inter-thread communication
    - alloc_local: Allocates local memory buffers for thread-private storage
    - alloc_fragment: Allocates fragment memory buffers for specialized operations
    - alloc_var: Allocates single-element variable buffers
    - alloc_global: Allocates global memory buffers as workspace

Each function takes shape and dtype parameters and returns a TIRx TensorVar
with the appropriate memory scope.
"""

from __future__ import annotations

from typing import Literal, overload

from tvm_tirx import ir, tirx
from tvm_tirx.ir import Expr, FloatImm, IntImm, Var
from tvm_tirx.script.ir_builder import tirx as T_ib
from tvm_tirx.script.ir_builder.base import AlreadyEmitted

from tilelang._typing import DType, ShapeType
from . import dtypes as _dtypes
from .annotations import annotate_region
from .dtypes import (
    TaggedDType,
    dtype as tl_dtype,
    record_tensor_dtype_tag,
    split_storage_dtype_and_tag,
)
from .eager.builder import OutTensor
from .proxy import Tensor, ptr as _ptr_sentinel


def _with_span(buffer: Var) -> Var:
    """Stamp the tensor variable with the current user source location.

    The span lets compiler diagnostics (e.g. layout inference failures) and
    tools (LSP, visualizers) point back to the `T.alloc_*` line. It is a no-op
    outside eager parsing or when TILELANG_ENABLE_IR_SPAN is disabled.
    """
    from .eager.builder import Builder

    builder = Builder.current()
    if builder is not None:
        builder.with_buffer_span(buffer)
    return buffer


def _alloc_tensor_var(
    shape: ShapeType,
    dtype: DType,
    scope: str,
    *,
    annotations: dict | None = None,
) -> Var:
    """Allocate a TIRx TensorVar with logical dtype tag recording."""
    storage_dtype, tag = split_storage_dtype_and_tag(dtype)
    res = T_ib.alloc_tensor(
        ty_args=[tirx.TensorType(shape, storage_dtype, scope=scope)],
        annotations=annotations,
    )
    tensor = res.value if isinstance(res, AlreadyEmitted) else res
    record_tensor_dtype_tag(tensor, tag)
    return _with_span(tensor)


def allocate(shape: ShapeType, dtype: DType, scope: str = "global") -> Var:
    """Allocate a tensor variable in the given memory scope."""
    return _alloc_tensor_var(shape, dtype, scope=scope)


def alloc_shared(shape: ShapeType, dtype: DType, scope: str = "shared.dyn") -> Var:
    """Allocate a shared memory buffer for inter-thread communication.

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (DType): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "shared.dyn"

    Returns:
        Var: A TIRx TensorVar allocated in shared memory
    """
    if dtype == "bool" or str(dtype) == "bool":
        # lei: This is a hack to handle bool type.
        # Because tilelang's merge smem pass cannot merge bool type currently.
        scope = "shared"
    return _alloc_tensor_var(shape, dtype, scope=scope)


def alloc_local(shape: ShapeType, dtype: DType, scope: str = "local", *, annotations: dict | None = None) -> Var:
    """Allocate a local memory buffer for thread-private storage.

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (DType): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "local"
        annotations (dict, optional): Optional ``tirx.alloc_tensor`` annotations.

    Returns:
        Var: A TIRx TensorVar allocated in local memory
    """
    return _alloc_tensor_var(shape, dtype, scope=scope, annotations=annotations)


def alloc_fragment(shape: ShapeType, dtype: DType, scope: str = "local.fragment") -> Var:
    """Allocate a fragment memory buffer for specialized operations.

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (DType): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "local.fragment"

    Returns:
        Var: A TIRx TensorVar allocated in fragment memory
    """
    return _alloc_tensor_var(shape, dtype, scope=scope)


def alloc_var(dtype: DType, init: Expr | int | float | None = None, *, annotations: dict | None = None) -> Var:
    """Allocate a single-element variable buffer in ``local.var`` scope.

    Args:
        dtype (DType): The data type of the buffer (e.g., ``'float32'``, ``'int32'``).
        init (Expr | int | float, optional): Optional initializer value.
            When provided, the generated code initializes the variable with
            this value instead of defaulting to zero.

    Examples:
        a = T.alloc_var("int32")          # uninitialized scalar var
        a = T.alloc_var("int32", 1)       # scalar var initialized to 1
        a = T.alloc_var("int32", init=1)  # scalar var initialized to 1

    Returns:
        Var: A TIRx TensorVar allocated as a single-element ``local.var``.
    """
    if isinstance(init, str):
        raise TypeError(
            f"T.alloc_var does not accept a string initializer or scope ({init!r}); "
            "it always allocates in 'local.var'. Use T.alloc_shared, T.alloc_local, "
            "or T.alloc_fragment for other memory scopes."
        )

    if dtype is _ptr_sentinel:
        dtype = _dtypes.int64

    is_handle = dtype == "handle" or str(dtype) == "handle"
    if is_handle:
        dtype = _dtypes.uint64

    buffer = _alloc_tensor_var([1], dtype, scope="local.var", annotations=annotations)
    if is_handle:
        record_tensor_dtype_tag(buffer, "handle")
    if init is not None:
        # Always emit an explicit TensorStore for reliable initialisation across
        # all backends (e.g. HIP codegen silently dropped literal metadata attrs).
        storage_dtype, _ = split_storage_dtype_and_tag(dtype)
        if is_handle and isinstance(getattr(init, "ty", None), ir.PtrType):
            init = tirx.reinterpret(init, ty="uint64")
        elif isinstance(init, (bool, int, float)):
            init = ir.const(init, storage_dtype)
        elif isinstance(init, (IntImm, FloatImm)):
            init = tl_dtype(dtype)(init)
        T_ib.tensor_store(buffer, [IntImm("int32", 0)], init)
    return buffer


def alloc_global(shape: ShapeType, dtype: DType, scope: str = "global") -> Var:
    """Allocate a global memory buffer as a global workspace.

    NOTE(chaofan): Memory allocated in this way doesn't go through torch allocator. Instead,
    it's allocated directly by the corresponding backend APIs, like cudaMalloc. We
    recommend allocating workspace in Torch side and pass it to the kernel via arguments,
    which is managed under the hood by the framework. This API is mainly for testing
    purposes and some specific purposes. The CuTeDSL backend allocates it per call through
    the Torch caching allocator instead.

    Args:
        shape (tuple): The shape of the buffer to allocate
        dtype (DType): The data type of the buffer (e.g., 'float32', 'int32')
        scope (str, optional): The memory scope. Defaults to "global"

    Returns:
        Var: A TIRx TensorVar allocated in global memory
    """
    return _alloc_tensor_var(shape, dtype, scope=scope)


def alloc_barrier(arrive_count: int | list[int]) -> Var:
    """Allocate a barrier buffer.

    Args:
        arrive_count (int | list[int]): The number of threads that need to arrive at each barrier.
            Every count must be at least 1: an mbarrier arrive count of 0 has no defined meaning,
            and a negative count would be reinterpreted as a garbage unsigned value at init.

    Returns:
        Var: A TIRx TensorVar allocated as a barrier

    Examples
    --------
    >>> mbar = alloc_barrier(128)  # allocate a barrier with arrive count 128
    >>> mbars = alloc_barrier([128] * n)  # allocate n barriers with the same arrive count 128
    """
    counts = [arrive_count] if isinstance(arrive_count, int) else list(arrive_count)
    if any(count <= 0 for count in counts):
        raise ValueError(f"alloc_barrier: arrive_count must be at least 1, got {counts}")
    buffer = _alloc_tensor_var((len(counts),), _dtypes.uint64, scope="shared.barrier")
    # Convert to TIRx IntImm expressions for C++ pass to consume as Map<Var, Array<PrimExpr>>
    # Key by the TensorVar itself (not buffer.data, which is a Call in tvm-tirx).
    arrive_count_exprs = [IntImm("int32", c) for c in counts]
    annotate_region({"barrier_init": {buffer: arrive_count_exprs}})

    return buffer


def alloc_cluster_barrier(arrive_count: int | list[int]) -> Var:
    """Allocate a cluster barrier buffer.

    Args:
        arrive_count (int | list[int]): The number of threads that need to arrive at each barrier.
            Every count must be at least 1, as for `alloc_barrier`.

    Returns:
        Var: A TIRx TensorVar allocated as a cluster barrier
    """
    counts = [arrive_count] if isinstance(arrive_count, int) else list(arrive_count)
    if any(count <= 0 for count in counts):
        raise ValueError(f"alloc_cluster_barrier: arrive_count must be at least 1, got {counts}")
    buffer = _alloc_tensor_var((len(counts),), _dtypes.uint64, scope="shared.cluster_barrier")
    arrive_count_exprs = [IntImm("int32", c) for c in counts]
    annotate_region({"barrier_init": {buffer: arrive_count_exprs}})

    return buffer


def alloc_tmem(shape: ShapeType, dtype: DType) -> Var:
    """
    Allocate a Tensor Memory (TMEM) buffer for use with 5th generation Tensor Core operations (e.g., TCGEN5.MMA).

    TMEM is a dedicated on-chip memory introduced in Blackwell GPUs, designed to reduce register pressure and enable asynchronous, single-threaded MMA operations. It is organized as a 2D array of 512 columns by 128 rows (lanes), with each cell being 32 bits. Allocation is performed in units of columns, and every lane of a column is allocated together.

    Key properties and requirements:
        - The number of columns allocated must be a power of 2 and at least 32.
        - TMEM allocations are dynamic. TileLang deallocates them automatically at
          the end of the allocation block unless you call ``T.deallocate_tmem`` to
          take manual control of the lifetime.
        - Both allocation and deallocation must be performed by the same warp.
        - The base address of the TMEM allocation is stored in shared memory and used as the offset for TCGEN5.MMA accumulator tensors.
        - Only TCGEN5.MMA and specific TMEM load/store instructions can access TMEM; all pre-processing must occur before data is loaded into TMEM, and all post-processing after data is retrieved.
        - The number of columns allocated should not increase between any two allocations in the execution order within the CTA.

    Args:
        shape (ShapeType): Logical buffer shape.  The last two modes are the
            matrix modes; any leading modes are batch dimensions that repeat
            the buffer along TMEM columns.
        dtype (DType): Element data type.

    Returns:
        Var: A TIRx TensorVar allocated in TMEM scope, suitable for use as an accumulator or operand in TCGEN5.MMA operations.

    Note:
        - TMEM is only available on supported architectures (e.g., Blackwell and later).
        - The buffer returned should be used according to TMEM access restrictions.
          Use ``T.deallocate_tmem`` only when you need an earlier, explicit release.
    """
    # The last two modes are the matrix modes; leading modes are batch
    # dimensions (for example a software-pipeline stage) that repeat the
    # accumulator along TMEM columns.
    assert len(shape) >= 2, "shape must be a 2D or higher tensor for TMEM allocation"
    return _alloc_tensor_var(shape, dtype, scope="tmem")


ReducerOp = Literal["sum", "max", "min", "bitand", "bitor", "bitxor"]
_BITWISE_REDUCER_OPS = ("bitand", "bitor", "bitxor")


def alloc_reducer(shape: ShapeType, dtype: DType, op: ReducerOp = "sum", replication=None) -> Var:
    """
    Allocate a reducer: a first-class deferred reduction epoch handle.

    The reducer lives in the virtual ``local.reducer`` scope and may only be
    accessed through the epoch operations::

        acc = T.alloc_reducer(shape, dtype, op="sum")
        T.reducer_init(acc)          # or T.reducer_init(acc, init_value)
        for ...:
            T.reducer_update(acc[indices], contribution)
        dst = T.alloc_fragment(shape, dtype)
        T.finalize_reducer(acc, dst)

    Ordinary reads/writes, ``T.clear``/``T.fill``, aliasing, and in-place
    finalize are rejected at compile time. Physical storage and the
    cross-thread communication plan are chosen by the compiler; the physical
    layout can never change how many times a logical contribution is combined.

    Args:
        shape (tuple): Logical shape of the reduction result.
        dtype (DType): Accumulator data type (e.g., 'float32', 'int32'). Sub-byte
            numeric dtypes (such as FP4/int4) are unsupported; use float16/float32
            or an integer dtype of at least 8 bits. Boolean reductions are allowed.
        op (str): Combine op: "sum", "max", "min", "bitand", "bitor" or
            "bitxor" (the bitwise ops require an integer dtype).
        replication (str | None): Deprecated legacy (v1) knob. Passing "all"
            or "none" selects the legacy fragment-based reducer for backward
            compatibility; it will be removed together with the v1 lowering.

    Returns:
        Var: The reducer TensorVar handle.
    """
    assert op in ["sum", "max", "min", "bitand", "bitor", "bitxor"]
    if op in _BITWISE_REDUCER_OPS:
        dtype_str = str(dtype)
        assert dtype_str.startswith(("int", "uint")) or dtype_str == "bool", (
            f"bitwise reducer op '{op}' requires an integer dtype, got {dtype_str}"
        )
        assert replication is None, "the legacy v1 reducer only supports sum/max/min"

    if replication is not None:
        # Legacy v1 reducer path (fragment buffer + reducer_info annotation).
        import warnings

        warnings.warn(
            "alloc_reducer(replication=...) selects the deprecated v1 reducer; "
            "migrate to reducer_init/reducer_update/finalize_reducer(acc, dst).",
            DeprecationWarning,
            stacklevel=2,
        )
        assert replication in ["all", "none"]
        reducer = _alloc_tensor_var(shape, dtype, scope="local.fragment")
        annotate_region({"reducer_info": {reducer: {"rep": replication, "op": op}}})
        return reducer

    reducer = _alloc_tensor_var(shape, dtype, scope="local.reducer")
    annotate_region({"reducer_info_v2": {reducer: {"op": op}}})

    return reducer


DescKind = Literal["wgmma", "tcgen05_smem", "tcgen05_instr"]


def alloc_descriptor(
    kind: DescKind = "wgmma",
    dtype: DType = _dtypes.uint64,
) -> Var:
    """Allocate a descriptor buffer for WGMMA and TCGEN5.MMA.

    Args:
        kind: The descriptor kind, one of "wgmma", "tcgen05_smem", "tcgen05_instr".

    Returns:
        Var: A TIRx TensorVar allocated as a descriptor
    """
    scope = "local.descriptor." + kind
    return _alloc_tensor_var([1], dtype, scope=scope)


def alloc_wgmma_desc(dtype: DType = _dtypes.uint64) -> Var:
    return alloc_descriptor("wgmma", dtype=dtype)


def alloc_tcgen05_smem_desc(dtype: DType = _dtypes.uint64) -> Var:
    return alloc_descriptor("tcgen05_smem", dtype=dtype)


def alloc_tcgen05_instruction_desc(dtype: DType = _dtypes.uint32) -> Var:
    return alloc_descriptor("tcgen05_instr", dtype=dtype)


# Alias: short name consistent with imports
def alloc_tcgen05_instr_desc(dtype: DType = _dtypes.uint32) -> Var:
    return alloc_tcgen05_instruction_desc(dtype)


@overload
def empty(shape, dtype: DType = _dtypes.float32) -> Tensor: ...


def empty(*shape, dtype: DType = _dtypes.float32) -> Tensor:
    """Declare the output tensor used in eager-style JIT.

    Tensors allocated in this way should be returned as the output of the function.

    Args:
        shape (tuple): The shape of the tensor to allocate
        dtype (DType): The data type of the tensor (e.g., 'float32', 'int32')

    Returns:
        Tensor: The declared OutTensor object.
    """
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return OutTensor(shape[0], dtype)
    elif len(shape) == 2 and isinstance(shape[0], (tuple, list)) and isinstance(shape[1], (str, tl_dtype, TaggedDType)):
        return OutTensor(shape[0], shape[1])
    elif all(isinstance(x, (int, Expr)) for x in shape):
        return OutTensor(shape, dtype)
    else:
        raise TypeError(f"Invalid shape {shape}")
