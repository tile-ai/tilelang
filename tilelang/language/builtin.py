"""Builtin operations exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import DataTypeCode, ir, prim, tirx
from tvm_tirx.ir import Call, Expr, IntImm, TensorLoad, TensorRegion, Var
from tvm_tirx.script.ir_builder import tirx as T_ib

from tilelang._typing import BarrierType, BufferLikeType, DType, is_buffer_like
from tilelang.language.dtypes import dtype as tl_dtype, expr_dtype
from tilelang.language.eager.builder import macro
from tilelang.language.tir.op import call_intrin, ptx_arrive_barrier
from tilelang.language.utils import get_tensor_strides
from tilelang.utils.language import get_buffer_region_from_load, retrieve_buffer_and_offset, retrieve_ptr, tensor_access_ptr


def _normalize_index_arg(value: int | Expr | None) -> Expr | None:
    """Normalize warp sizing arguments so both Python ints and Expr values are accepted uniformly."""
    if value is None:
        return None
    if isinstance(value, Expr):
        return value
    if isinstance(value, int):
        return IntImm("int32", value)
    raise TypeError(f"Expect warp sizing argument to be int or Expr, but got {type(value)}.")


def _mbar_to_buffer_load(mbar: BarrierType) -> TensorLoad:
    """Convert a memory barrier to a TensorLoad."""
    if isinstance(mbar, TensorLoad):
        return mbar
    elif tirx.is_tensor_var(mbar):
        assert len(mbar.shape) == 1, f"mbarrier must be a single element buffer, but got {mbar.shape}"
        return TensorLoad(mbar, [IntImm("int32", 0)])
    else:
        raise TypeError(f"mbarrier must be a TensorLoad or a TensorVar, but got {type(mbar)}")


def __ldg(load_or_buf: TensorLoad | Var, index: Expr | int | None = None) -> Expr:
    """Explicitly load via CUDA read-only data cache.

    Prefer calling with a TensorLoad: ``T.__ldg(x[i])`` emits ``__ldg(&x[i])`` on CUDA.
    On non-CUDA backends, falls back to a regular load.
    """
    if isinstance(load_or_buf, TensorLoad):
        dt = expr_dtype(load_or_buf)
        return call_intrin(str(dt), ir.Op.get("tl.__ldg"), load_or_buf)
    if tirx.is_tensor_var(load_or_buf):
        if index is None:
            raise ValueError("T.__ldg(Buffer, index) requires an index when passing a Buffer.")
        idx = index
        if isinstance(index, (list, tuple)):
            if len(index) != 1:
                raise ValueError("T.__ldg currently supports 1D flattened indices.")
            idx = index[0]
        bl = TensorLoad(load_or_buf, [idx])
        return call_intrin(str(load_or_buf.dtype), ir.Op.get("tl.__ldg"), bl)
    raise TypeError("T.__ldg expects a TensorLoad or a TensorVar.")


def __ffs(value: int | Expr) -> Expr:
    """Find the position of the least significant set bit.

    Lowers to CUDA ``__ffs`` for 32-bit integer inputs and ``__ffsll`` for
    64-bit integer inputs. The return value follows CUDA semantics: one-based
    bit position, or 0 when ``value`` is zero.
    """
    value = prim.convert(value)
    return call_intrin("int32", ir.Op.get("tl.__ffs"), value)


def __fns(mask: int | Expr, base: int | Expr, offset: int | Expr) -> Expr:
    """Find the position of the nth set bit in a bitmask.

    Lowers to CUDA ``__fns``. Returns a zero-based bit position (0-31), or
    ``0xFFFFFFFF`` when not found. ``mask`` is a 32-bit bitmask; ``base`` is
    the starting bit (0-31); ``offset`` selects the nth set bit (1-based).
    """
    mask = prim.convert(mask)
    base = prim.convert(base)
    offset = prim.convert(offset)
    return call_intrin("uint32", ir.Op.get("tl.__fns"), mask, base, offset)


def access_ptr(
    base: BufferLikeType,
    access_type: str | int = "r",
    *extents: Expr | int | tuple[Expr | int, ...] | list[Expr | int],
    offset: Expr | int = 0,
    extent: Expr | int | None = None,
    ignore_last_ndim: int = 0,
) -> Expr:
    """Create a TileLang ``tl.access_ptr`` from a buffer-like base location.

    Keeps a ``TensorLoad`` argument in the resulting call so downstream passes
    can recover the referenced ``TensorVar`` (including layout/storage scope)
    *and* the ``rw_mask`` (read/write intent) required by synchronization and
    safety checks.
    """
    from tilelang.language.frame import get_let_value, has_let_value
    from tilelang.language.utils import get_buffer_region_from_load as _get_region_from_load

    if isinstance(base, Var) and not tirx.is_tensor_var(base) and has_let_value(base):
        base = get_let_value(base)

    # Allow passing a single list/tuple as the extents argument.
    if len(extents) == 1 and isinstance(extents[0], (list, tuple)):
        extents = tuple(extents[0])

    def _rw_mask(acc_type: str | int) -> int:
        if isinstance(acc_type, int):
            return int(acc_type)
        if isinstance(acc_type, str):
            table = {"r": 1, "w": 2, "rw": 3}
            if acc_type not in table:
                raise ValueError(f'Invalid access_type="{acc_type}", expected one of {sorted(table.keys())}.')
            return table[acc_type]
        raise TypeError(f"T.access_ptr access_type must be str or int, but got {type(acc_type)}.")

    def _index_dtype(buf: Var) -> str:
        if len(buf.shape) > 0:
            return str(expr_dtype(buf.shape[0]))
        return "int32"

    # Extract underlying TensorVar and per-axis minima (indices).
    inferred_region_extents: list[Expr] | None = None
    is_buffer_load_base = False
    if isinstance(base, TensorLoad):
        is_buffer_load_base = True
        buf = base.source
        region = _get_region_from_load(base)
        if region is not None:
            mins = [r.begin for r in region.region]
            inferred_region_extents = [r.extent for r in region.region]
        else:
            mins = list(base.indices)
    elif isinstance(base, TensorRegion):
        buf = base.source
        mins = [r.begin for r in base.region]
        inferred_region_extents = [r.extent for r in base.region]
    elif tirx.is_tensor_var(base):
        buf = base
        idx_dtype = _index_dtype(buf)
        mins = [IntImm(idx_dtype, 0) for _ in buf.shape]
    else:
        raise TypeError(f"T.access_ptr expects a TensorVar, TensorLoad, TensorRegion, or a Var bound to one of them, but got {type(base)}.")

    # Apply ignore_last_ndim by zeroing-out the ignored tail indices.
    idx_dtype = _index_dtype(buf)
    ignore_last_ndim = int(ignore_last_ndim)
    if ignore_last_ndim != 0:
        upto = max(0, len(mins) - ignore_last_ndim)
        mins = list(mins[:upto]) + [IntImm(idx_dtype, 0) for _ in range(len(mins) - upto)]

    # Support non-zero `offset` only for 1D buffers in the frontend meta-op.
    if isinstance(offset, int):
        if offset != 0:
            if len(mins) != 1:
                raise ValueError(
                    "T.access_ptr(offset!=0) is only supported for 1D buffers when emitting tl.access_ptr. "
                    "Use explicit indexing (e.g. A[i + off]) for N-D buffers."
                )
            mins = [mins[0] + IntImm(idx_dtype, offset)]
    elif isinstance(offset, Expr):
        if not (isinstance(offset, IntImm) and int(offset.value) == 0):
            if len(mins) != 1:
                raise ValueError(
                    "T.access_ptr(offset!=0) is only supported for 1D buffers when emitting tl.access_ptr. "
                    "Use explicit indexing (e.g. A[i + off]) for N-D buffers."
                )
            mins = [mins[0] + offset]
    else:
        raise TypeError(f"T.access_ptr offset must be int or Expr, but got {type(offset)}.")

    base_load = TensorLoad(buf, mins)

    # Compute 1D extent (in elements).
    extent_1d: Expr
    if extent is not None:
        extent_1d = prim.convert(extent)
    elif len(extents) > 0:
        exts = [prim.convert(e) for e in extents]
        if len(exts) > len(buf.shape):
            raise ValueError(f"T.access_ptr got {len(exts)} extents for a buffer with ndim={len(buf.shape)}.")
        if len(exts) < len(buf.shape):
            pad = [IntImm(idx_dtype, 1) for _ in range(len(buf.shape) - len(exts))]
            exts = pad + exts
        extent_1d = IntImm(idx_dtype, 1)
        for e in exts:
            extent_1d = extent_1d * e
    else:
        # Match legacy Buffer.access_ptr defaults:
        # - TensorLoad base: element pointer (extent=1)
        # - TensorRegion base: product of region extents
        # - TensorVar base: full buffer size (product of shape)
        if is_buffer_load_base:
            extent_1d = IntImm(idx_dtype, 1)
        elif inferred_region_extents is not None:
            extent_1d = IntImm(idx_dtype, 1)
            for e in inferred_region_extents:
                extent_1d = extent_1d * prim.convert(e)
        else:
            extent_1d = IntImm(idx_dtype, 1)
            for dim in buf.shape:
                extent_1d = extent_1d * prim.convert(dim)

    return call_intrin(
        buf.data.ty,
        ir.Op.get("tl.access_ptr"),
        base_load,
        extent_1d,
        IntImm("int32", _rw_mask(access_type)),
    )


def deallocate_tmem(tmem: Var) -> None:
    """Explicitly deallocate a TMEM buffer allocated by ``T.alloc_tmem``.

    By default, TileLang inserts a TMEM deallocation automatically at the end
    of the allocation block. Calling ``T.deallocate_tmem(buf)`` suppresses that
    automatic tail deallocation for ``buf`` and lowers an explicit deallocation
    at the call site instead.
    """
    if not tirx.is_tensor_var(tmem):
        raise TypeError(f"T.deallocate_tmem expects a TIRx TensorVar, but got {type(tmem)}.")
    if str(tmem.scope()) != "shared.tmem":
        raise ValueError(f"T.deallocate_tmem expects a shared.tmem buffer, but got scope={tmem.scope()}.")

    return T_ib.evaluate(call_intrin("handle", ir.Op.get("tl.deallocate_tmem"), tmem))


def create_tma_descriptor(*args):
    """Create a Tensor Memory Access (TMA) descriptor."""
    return call_intrin("handle", ir.Op.get("tl.create_tma_descriptor"), *args)


def tma_load(*args):
    """Perform a Tensor Memory Access (TMA) load operation."""
    return call_intrin("handle", ir.Op.get("tl.tma_load"), *args)


def tma_load_2sm(*args):
    """Perform a TMA load with 2SM (two Streaming Multiprocessors) on Blackwell."""
    return call_intrin("handle", ir.Op.get("tl.tma_load"), *args, annotations={"use_2cta": 1})


def fence_proxy_async():
    """Issue a shared memory fence for asynchronous proxy operations."""
    return call_intrin("void", ir.Op.get("tl.fence_proxy_async"))


def tma_store_arrive():
    """Signal the arrival of a TMA store operation."""
    return call_intrin("handle", ir.Op.get("tl.tma_store_arrive"))


def tma_store_wait(count: int = 0, read: bool = True):
    """Wait for completion of TMA store operations."""
    return call_intrin("handle", ir.Op.get("tl.tma_store_wait"), count, read)


def set_max_nreg(reg_count: int, is_inc: int):
    """Set the maximum number of registers to use."""
    return call_intrin("handle", ir.Op.get("tl.set_max_nreg"), reg_count, is_inc)


def inc_max_nreg(reg_count: int):
    """Increment the maximum number of registers to use."""
    return set_max_nreg(reg_count, 1)


def dec_max_nreg(reg_count: int):
    """Decrement the maximum number of registers to use."""
    return set_max_nreg(reg_count, 0)


def annotate_producer_reg_dealloc(reg_count: int = 24):
    """Annotate the producer reg dealloc."""
    return call_intrin("handle", ir.Op.get("tl.annotate_producer_reg_dealloc"), reg_count)


def annotate_consumer_reg_alloc(reg_count: int = 240):
    """Annotate the consumer reg alloc."""
    return call_intrin("handle", ir.Op.get("tl.annotate_consumer_reg_alloc"), reg_count)


def no_set_max_nreg():
    """Disable the maximum register limit setting."""
    return call_intrin("handle", ir.Op.get("tl.no_set_max_nreg"))


def disable_warp_group_reg_alloc():
    """Disable the warp group reg alloc."""
    return no_set_max_nreg()


def ptx_arrive_cluster_barrier(mbarrier: BarrierType, cta_id: int | Var):
    """Arrive at a shared barrier in cluster."""
    return call_intrin("handle", ir.Op.get("tl.ptx_arrive_cluster_barrier"), mbarrier, cta_id)


def mbarrier_wait_parity(mbarrier: BarrierType, parity: int | Var):
    """Wait for memory barrier parity condition."""
    mbarrier = _mbar_to_buffer_load(mbarrier)
    return call_intrin("handle", ir.Op.get("tl.mbarrier_wait_parity"), mbarrier, parity)


def mbarrier_arrive(mbarrier: BarrierType, cta_id: int | Var | None = None):
    """Arrive at memory barrier."""
    mbarrier = _mbar_to_buffer_load(mbarrier)
    if cta_id is not None:
        assert str(mbarrier.source.scope()) == "shared.cluster_barrier", (
            f"mbarrier must be a cluster barrier, but got {mbarrier.source.scope()}"
        )
        return ptx_arrive_cluster_barrier(mbarrier, cta_id)
    else:
        return ptx_arrive_barrier(mbarrier)


def mbarrier_expect_tx(mbarrier: BarrierType, tx: int):
    """Set expected transaction count for memory barrier."""
    mbarrier = _mbar_to_buffer_load(mbarrier)
    return call_intrin("handle", ir.Op.get("tl.mbarrier_expect_tx"), mbarrier, tx)


def mbarrier_arrive_expect_tx(mbarrier: BarrierType, tx: int):
    """Arrive at a memory barrier and expect completion of async transactions."""
    from tilelang.language.tir.op import ptx_arrive_barrier_expect_tx

    mbarrier = _mbar_to_buffer_load(mbarrier)
    return ptx_arrive_barrier_expect_tx(mbarrier, tx)


def warpgroup_arrive():
    """Signal warpgroup readiness for subsequent WGMMA operations."""
    return call_intrin("handle", ir.Op.get("tl.warpgroup_arrive"))


def warpgroup_commit_batch():
    """Commit the current warpgroup batch for WGMMA operations."""
    return call_intrin("handle", ir.Op.get("tl.warpgroup_commit_batch"))


def warpgroup_wait(num_mma: int):
    """Wait for completion of the specified warpgroup batch."""
    return call_intrin("handle", ir.Op.get("tl.warpgroup_wait"), num_mma)


def get_lane_idx(warp_size: int | Expr | None = None) -> Expr:
    """Return the logical lane index of the calling thread within a warp."""
    warp_size_expr = _normalize_index_arg(warp_size)
    if warp_size_expr is None:
        return call_intrin("int32", ir.Op.get("tl.get_lane_idx"))
    return call_intrin("int32", ir.Op.get("tl.get_lane_idx"), warp_size_expr)


def get_warp_idx_sync(warp_size: int | Expr | None = None) -> Expr:
    """Return the canonical warp index, assuming the warp's threads are converged."""
    warp_size_expr = _normalize_index_arg(warp_size)
    if warp_size_expr is None:
        return call_intrin("int32", ir.Op.get("tl.get_warp_idx_sync"))
    return call_intrin("int32", ir.Op.get("tl.get_warp_idx_sync"), warp_size_expr)


def get_warp_idx(warp_size: int | Expr | None = None) -> Expr:
    """Return the canonical warp index without synchronizing the warp."""
    warp_size_expr = _normalize_index_arg(warp_size)
    if warp_size_expr is None:
        return call_intrin("int32", ir.Op.get("tl.get_warp_idx"))
    return call_intrin("int32", ir.Op.get("tl.get_warp_idx"), warp_size_expr)


def get_warp_group_idx(
    warp_size: int | Expr | None = None,
    warps_per_group: int | Expr | None = None,
) -> Expr:
    """Return the canonical warp group index for the calling thread."""
    warp_size_expr = _normalize_index_arg(warp_size)
    warps_per_group_expr = _normalize_index_arg(warps_per_group)
    args = []
    if warp_size_expr is not None:
        args.append(warp_size_expr)
    if warps_per_group_expr is not None:
        if warp_size_expr is None:
            raise ValueError("get_warp_group_idx expects `warp_size` when specifying `warps_per_group`.")
        args.append(warps_per_group_expr)
    return call_intrin("int32", ir.Op.get("tl.get_warp_group_idx"), *args)


def shuffle_elect(thread_extent: int) -> Expr:
    """Elect exactly one lane within a logical thread group."""
    return call_intrin("bool", ir.Op.get("tl.tl_shuffle_elect"), thread_extent)


def warpgroup_fence_operand(
    buffer_or_ptr: BufferLikeType | Expr,
    offset: int | Expr = 0,
    num_regs: int | Expr | None = None,
    dtype: DType | None = None,
):
    """Insert a warpgroup fence for the destination accumulator registers."""
    if isinstance(buffer_or_ptr, TensorLoad):
        buf = buffer_or_ptr.source
        data_ptr = buf.data
        inferred_dtype = buf.dtype
        if dtype is not None and dtype != inferred_dtype:
            raise ValueError(f"dtype mismatch: provided {dtype}, buffer uses {inferred_dtype}.")
        dtype = inferred_dtype
        strides = get_tensor_strides(buf)
        if len(strides) == len(buf.shape) and len(strides) > 0:
            elem_off = 0
            for idx, stride in zip(buffer_or_ptr.indices, strides):
                elem_off = elem_off + idx * stride
        else:
            elem_off = 0
            stride_acc = 1
            for idx, dim in zip(reversed(buffer_or_ptr.indices), reversed(buf.shape)):
                elem_off = elem_off + idx * stride_acc
                stride_acc = stride_acc * dim
        offset = elem_off + prim.convert(offset)
        if num_regs is None:
            raise ValueError("num_regs must be provided when passing a TensorLoad.")
        return T_ib.evaluate(
            call_intrin(
                "handle",
                ir.Op.get("tl.warpgroup_fence_operand"),
                str(dtype),
                data_ptr,
                prim.convert(offset),
                prim.convert(num_regs),
            )
        )

    if tirx.is_tensor_var(buffer_or_ptr):
        data_ptr = buffer_or_ptr.data
        inferred_dtype = buffer_or_ptr.dtype
        if dtype is not None and dtype != inferred_dtype:
            raise ValueError(f"dtype mismatch: provided {dtype}, buffer uses {inferred_dtype}.")
        dtype = inferred_dtype
        if num_regs is None:
            total_elems = 1
            for dim in buffer_or_ptr.shape:
                if isinstance(dim, IntImm):
                    total_elems *= int(dim.value)
                elif isinstance(dim, int):
                    total_elems *= dim
                else:
                    raise ValueError("warpgroup_fence_operand requires num_regs when buffer shape is symbolic.")
            bits_per_elem = tl_dtype(dtype).bits
            num_regs = (total_elems * bits_per_elem + 31) // 32
    elif isinstance(buffer_or_ptr, TensorRegion):
        buf = buffer_or_ptr.source
        data_ptr = buf.data
        inferred_dtype = buf.dtype
        if dtype is not None and dtype != inferred_dtype:
            raise ValueError(f"dtype mismatch: provided {dtype}, buffer uses {inferred_dtype}.")
        dtype = inferred_dtype
        strides = get_tensor_strides(buf)
        if len(strides) == len(buf.shape) and len(strides) > 0:
            elem_off = 0
            for r, stride in zip(buffer_or_ptr.region, strides):
                elem_off = elem_off + r.begin * stride
        else:
            elem_off = 0
            stride_acc = 1
            for r, dim in zip(reversed(buffer_or_ptr.region), reversed(buf.shape)):
                elem_off = elem_off + r.begin * stride_acc
                stride_acc = stride_acc * dim
        offset = elem_off + prim.convert(offset)
        if num_regs is None:
            total_elems = 1
            static = True
            for r in buffer_or_ptr.region:
                if isinstance(r.extent, IntImm):
                    total_elems *= int(r.extent.value)
                elif isinstance(r.extent, int):
                    total_elems *= r.extent
                else:
                    static = False
                    break
            if static:
                bits_per_elem = tl_dtype(dtype).bits
                num_regs = (total_elems * bits_per_elem + 31) // 32
            else:
                raise ValueError("warpgroup_fence_operand requires num_regs when TensorRegion extent is symbolic.")
        return T_ib.evaluate(
            call_intrin(
                "handle",
                ir.Op.get("tl.warpgroup_fence_operand"),
                str(dtype),
                data_ptr,
                prim.convert(offset),
                prim.convert(num_regs),
            )
        )
    else:
        data_ptr = buffer_or_ptr
        if dtype is None:
            inferred = None
            if (
                isinstance(data_ptr, Call)
                and isinstance(data_ptr.op, ir.Op)
                and data_ptr.op.name
                in (
                    "tl.access_ptr",
                    "tirx.address_of",
                )
            ):
                if len(data_ptr.args) > 0:
                    try:
                        inferred = str(expr_dtype(data_ptr.args[0]))
                    except TypeError:
                        inferred = None
            elif isinstance(getattr(data_ptr, "ty", None), ir.PtrType):
                elem_ty = data_ptr.ty.element_type
                if isinstance(elem_ty, ir.PrimType):
                    inferred = str(elem_ty.dtype)
            if inferred is None:
                raise ValueError("dtype must be provided when passing a pointer expression and cannot be inferred.")
            dtype = inferred
        if num_regs is None:
            raise ValueError("num_regs must be provided when passing a pointer expression.")

    return T_ib.evaluate(
        call_intrin(
            "handle",
            ir.Op.get("tl.warpgroup_fence_operand"),
            str(dtype),
            data_ptr,
            prim.convert(offset),
            prim.convert(num_regs),
        )
    )


def wait_wgmma(id: int):
    """Wait for WGMMA (Warp Group Matrix Multiply-Accumulate) operations to complete."""
    return call_intrin("handle", ir.Op.get("tl.wait_wgmma"), id)


def barrier_wait(mbarrier: BarrierType, parity: int | Var):
    """Wait for a memory barrier to complete."""
    return mbarrier_wait_parity(mbarrier, parity)


def barrier_arrive(mbarrier: BarrierType):
    """Arrive at a memory barrier."""
    return mbarrier_arrive(mbarrier)


# Full-warp mask as a proper uint32 TIRx constant so the emitted C/C++ source
# prints as `0xFFFFFFFFu` instead of `(int64_t)4294967295` after widening.
_FULL_WARP_MASK = ir.const(0xFFFFFFFF, "uint32")
_DEFAULT_SHFL_WIDTH = 32


def _as_uint32_mask(mask: int | Expr) -> Expr:
    """Normalize a warp lane mask to a uint32 TIRx expression."""
    if isinstance(mask, int):
        return ir.const(mask, "uint32")
    return mask


def shfl_xor(
    value: int | Expr | Call,
    delta: int | Expr | Call,
    width: int | Expr = _DEFAULT_SHFL_WIDTH,
    mask: int | Expr = _FULL_WARP_MASK,
):
    """XOR-swap ``value`` across lanes (``__shfl_xor_sync`` on CUDA,
    ``__shfl_xor`` on HIP — mask ignored on HIP).
    """
    return call_intrin(expr_dtype(value), ir.Op.get("tl.shfl_xor_sync"), _as_uint32_mask(mask), value, delta, width)


def shfl_down(
    value: int | Expr | Call,
    delta: int | Expr | Call,
    width: int | Expr = _DEFAULT_SHFL_WIDTH,
    mask: int | Expr = _FULL_WARP_MASK,
):
    """Shift ``value`` down by ``delta`` lanes (``__shfl_down_sync`` on CUDA,
    ``__shfl_down`` on HIP).
    """
    return call_intrin(expr_dtype(value), ir.Op.get("tl.shfl_down_sync"), _as_uint32_mask(mask), value, delta, width)


def shfl_up(
    value: int | Expr | Call,
    delta: int | Expr | Call,
    width: int | Expr = _DEFAULT_SHFL_WIDTH,
    mask: int | Expr = _FULL_WARP_MASK,
):
    """Shift ``value`` up by ``delta`` lanes (``__shfl_up_sync`` on CUDA,
    ``__shfl_up`` on HIP).
    """
    return call_intrin(expr_dtype(value), ir.Op.get("tl.shfl_up_sync"), _as_uint32_mask(mask), value, delta, width)


def sync_threads(barrier_id: int | None = None, arrive_count: int | None = None):
    """Synchronize all threads in a block."""
    args = []
    if barrier_id is not None:
        args.append(barrier_id)
    if arrive_count is not None:
        args.append(arrive_count)
    if args:
        return call_intrin("void", "tl.sync_thread_partial", "shared", *args)
    return call_intrin("void", "tirx.gpu_storage_sync", "shared")


def named_barrier_arrive(barrier_id, thread_count):
    """CTA named barrier one-sided arrive (bar.arrive)."""
    return call_intrin("handle", ir.Op.get("tl.named_barrier_arrive"), barrier_id, thread_count)


def sync_warp(mask: int | None = None):
    """Synchronize all threads in a warp."""
    if mask is not None:
        return call_intrin("void", ir.Op.get("tl.sync_warp"), mask)
    return call_intrin("void", ir.Op.get("tl.sync_warp"))


def shfl_sync(
    value: int | Expr,
    srcLane: int | Expr,
    width: int | Expr = _DEFAULT_SHFL_WIDTH,
    mask: int | Expr = _FULL_WARP_MASK,
):
    """Broadcast ``value`` from ``srcLane`` to all lanes in the subgroup of
    ``width`` lanes (``__shfl_sync`` on CUDA, ``__shfl`` on HIP — mask ignored
    on HIP).
    """
    return call_intrin(expr_dtype(value), ir.Op.get("tl.shfl_sync"), _as_uint32_mask(mask), value, srcLane, width)


# ---------------------------------------------------------------------------
# Warp-vote / warp-ballot intrinsics
# ---------------------------------------------------------------------------


def _validate_predicate(predicate: int | Expr, intrinsic: str) -> Expr:
    """Normalize an intrinsic predicate and reject lossy float-to-int coercion."""
    predicate = prim.convert(predicate)
    dt = expr_dtype(predicate)
    if dt.type_code not in (
        DataTypeCode.INT,
        DataTypeCode.UINT,
        DataTypeCode.BOOL,
    ):
        raise TypeError(f"T.{intrinsic} requires an integer or boolean predicate, but got {dt}.")
    if dt.bits > 32:
        return prim.NE(predicate, ir.const(0, dt))
    return predicate


def any_sync(predicate: int | Expr, mask: int | Expr = _FULL_WARP_MASK) -> Expr:
    """Non-zero if ANY active lane in ``mask`` has a non-zero ``predicate``."""
    predicate = _validate_predicate(predicate, "any_sync")
    return call_intrin("int32", ir.Op.get("tl.any_sync"), _as_uint32_mask(mask), predicate)


def all_sync(predicate: int | Expr, mask: int | Expr = _FULL_WARP_MASK) -> Expr:
    """Non-zero only if ALL active lanes in ``mask`` have a non-zero ``predicate``."""
    predicate = _validate_predicate(predicate, "all_sync")
    return call_intrin("int32", ir.Op.get("tl.all_sync"), _as_uint32_mask(mask), predicate)


def ballot_sync(predicate: int | Expr, mask: int | Expr = _FULL_WARP_MASK) -> Expr:
    """Return a ``uint64`` bitmask of lanes in ``mask`` whose predicate is set."""
    predicate = _validate_predicate(predicate, "ballot_sync")
    return call_intrin("uint64", ir.Op.get("tl.ballot_sync"), _as_uint32_mask(mask), predicate)


def ballot(predicate: int | Expr) -> Expr:
    """Full-warp / full-wavefront ballot."""
    predicate = _validate_predicate(predicate, "ballot")
    return call_intrin("uint64", ir.Op.get("tl.ballot"), predicate)


def activemask() -> Expr:
    """Return a ``uint64`` bitmask of currently active (non-exited) lanes."""
    return call_intrin("uint64", ir.Op.get("tl.activemask"))


# ---------------------------------------------------------------------------
# Thread-block synchronization with predicate (shared across CUDA & HIP)
# ---------------------------------------------------------------------------


def syncthreads_count(predicate: int | Expr) -> Expr:
    """Block barrier that returns the number of threads whose ``predicate`` is non-zero."""
    predicate = _validate_predicate(predicate, "syncthreads_count")
    return call_intrin("int32", ir.Op.get("tl.syncthreads_count"), predicate)


def syncthreads_and(predicate: int | Expr) -> Expr:
    """Block barrier that returns non-zero only if ALL threads have a non-zero ``predicate``."""
    predicate = _validate_predicate(predicate, "syncthreads_and")
    return call_intrin("int32", ir.Op.get("tl.syncthreads_and"), predicate)


def syncthreads_or(predicate: int | Expr) -> Expr:
    """Block barrier that returns non-zero if ANY thread has a non-zero ``predicate``."""
    predicate = _validate_predicate(predicate, "syncthreads_or")
    return call_intrin("int32", ir.Op.get("tl.syncthreads_or"), predicate)


# ---------------------------------------------------------------------------
# Warp match intrinsics (CUDA sm_70+; unsupported on HIP)
# ---------------------------------------------------------------------------


def match_any_sync(value: int | Expr, mask: int | Expr = _FULL_WARP_MASK) -> Expr:
    """Return a ``uint32`` bitmask of lanes in ``mask`` whose ``value`` equals the calling lane's value."""
    return call_intrin("uint32", ir.Op.get("tl.match_any_sync"), _as_uint32_mask(mask), value)


def match_all_sync(value: int | Expr, mask: int | Expr = _FULL_WARP_MASK) -> Expr:
    """Return ``mask`` if all lanes in ``mask`` agree on ``value``, else 0."""
    return call_intrin("uint32", ir.Op.get("tl.match_all_sync"), _as_uint32_mask(mask), value)


def sync_grid():
    """Synchronize all threads in a grid."""
    return call_intrin("handle", ir.Op.get("tl.sync_grid"))


def _check_descriptor(descriptor) -> TensorLoad:
    if isinstance(descriptor, TensorLoad):
        return descriptor
    if tirx.is_tensor_var(descriptor):
        dim0 = descriptor.shape[0] if len(descriptor.shape) == 1 else None
        dim0_val = int(dim0.value) if isinstance(dim0, IntImm) else dim0
        if len(descriptor.shape) != 1 or dim0_val != 1:
            raise ValueError("Descriptor must be a 1D buffer of size 1.")
        return TensorLoad(descriptor, [IntImm("int32", 0)])
    raise TypeError("Descriptor must be a TIRx TensorVar or TensorLoad.")


def initialize_wgmma_descriptor(
    descriptor: Var | TensorLoad,
    start_address: Expr,
    layout_type_: int = 0,
    leading_byte_offset: int = 0,
    stride_byte_offset: int = 0,
) -> Expr:
    """Initialize a WGMMA/UTCMMA shared-memory descriptor."""
    descriptor = _check_descriptor(descriptor)
    return T_ib.evaluate(
        call_intrin(
            "handle",
            ir.Op.get("tl.initialize_wgmma_descriptor"),
            descriptor,
            start_address,
            layout_type_,
            int(leading_byte_offset),
            int(stride_byte_offset),
        )
    )


def initialize_tcgen05_descriptor(
    descriptor: Var | TensorLoad,
    start_address: Expr,
    leading_byte_offset: int,
    stride_byte_offset: int,
    base_offset: int = 0,
    leading_is_absolute: bool = False,
    swizzle_mode: int = 0,
) -> Expr:
    """Initialize a TCGEN05 shared-memory descriptor."""
    descriptor = _check_descriptor(descriptor)
    return T_ib.evaluate(
        call_intrin(
            "handle",
            ir.Op.get("tl.initialize_tcgen05_descriptor"),
            descriptor,
            start_address,
            int(leading_byte_offset),
            int(stride_byte_offset),
            int(base_offset),
            IntImm("int32", 1 if leading_is_absolute else 0),
            int(swizzle_mode),
        )
    )


def increase_descriptor_offset(descriptor: Expr, offset: Expr) -> Expr:
    """Increase the offset of a memory descriptor."""
    descriptor = _check_descriptor(descriptor)
    return T_ib.evaluate(call_intrin("handle", ir.Op.get("tl.increase_descriptor_offset"), descriptor, offset))


def cooperative_tensor_fill(data, idx, value, rows: int, cols: int):
    return T_ib.evaluate(
        call_intrin(
            "void",
            ir.Op.get("tirx.metal.cooperative_tensor_fill"),
            data,
            idx,
            value,
            rows,
            cols,
        )
    )


def cooperative_tensor_load(
    data,
    idx,
    ptr,
    stride,
    rows: int,
    cols: int,
    transposed,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    operand_role: int,
):
    return T_ib.evaluate(
        call_intrin(
            "void",
            ir.Op.get("tirx.metal.cooperative_tensor_load"),
            data,
            idx,
            ptr,
            stride,
            rows,
            cols,
            transposed,
            tile_m,
            tile_n,
            tile_k,
            operand_role,
        )
    )


def cooperative_tensor_store(
    data,
    idx,
    ptr,
    stride,
    rows: int,
    cols: int,
    transposed,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    operand_role: int,
):
    return T_ib.evaluate(
        call_intrin(
            "void",
            ir.Op.get("tirx.metal.cooperative_tensor_store"),
            data,
            idx,
            ptr,
            stride,
            rows,
            cols,
            transposed,
            tile_m,
            tile_n,
            tile_k,
            operand_role,
        )
    )


def cooperative_tensor_multiply_accumulate(
    c_data,
    c_idx,
    a_data,
    a_idx,
    b_data,
    b_idx,
    d_data,
    d_idx,
    m: int,
    n: int,
    k: int,
    trans_a,
    trans_b,
):
    return T_ib.evaluate(
        call_intrin(
            "void",
            ir.Op.get("tirx.metal.cooperative_tensor_multiply_accumulate"),
            c_data,
            c_idx,
            a_data,
            a_idx,
            b_data,
            b_idx,
            d_data,
            d_idx,
            m,
            n,
            k,
            trans_a,
            trans_b,
        )
    )


def cp_async_barrier_noinc(barrier: BarrierType):
    """Perform a ptx async copy barrier using cp.async.mbarrier.arrive.noinc."""
    barrier = _mbar_to_buffer_load(barrier)
    return call_intrin("handle", ir.Op.get("tl.ptx_cp_async_barrier_noinc"), barrier)


def tcgen05_mma_arrive(mbar: Var | TensorLoad | Expr, arrive_2cta: bool = False):
    """Signal UMMA (TCGEN05) barrier arrival for a shared-memory mbarrier pointer."""
    if tirx.is_tensor_var(mbar) or isinstance(mbar, TensorLoad):
        mbar = retrieve_ptr(mbar, access_type="rw")
    ann = {"use_2cta": 1} if arrive_2cta else {}
    return call_intrin("void", ir.Op.get("tl.tcgen05_mma_arrive"), mbar, annotations=ann)


def tcgen05_before_thread_sync():
    return call_intrin("void", ir.Op.get("tl.tcgen05_before_thread_sync"))


def tcgen05_after_thread_sync():
    return call_intrin("void", ir.Op.get("tl.tcgen05_after_thread_sync"))


def _tcgen05_num_smem_chunks(smem_src, chunk_elems: int):
    if tirx.is_tensor_var(smem_src):
        shape = list(smem_src.shape)
    elif isinstance(smem_src, TensorRegion):
        shape = [r.extent for r in smem_src.region]
    elif isinstance(smem_src, TensorLoad):
        region = get_buffer_region_from_load(smem_src)
        if region is None:
            raise TypeError("T.tcgen05_cp_warpx4 requires TensorVar/TensorRegion-like scale-factor sources.")
        shape = [r.extent for r in region.region]
    else:
        raise TypeError(f"Unsupported scale-factor buffer type: {type(smem_src)}")

    total_elems = 1
    for extent in shape:
        if isinstance(extent, IntImm):
            total_elems *= int(extent.value)
        elif isinstance(extent, int):
            total_elems *= extent
        else:
            raise ValueError("Packed scale-factor helpers require a static extent.")
    if total_elems % chunk_elems != 0:
        raise ValueError(f"Packed scale-factor helpers require total extent to be a multiple of {chunk_elems}, got {total_elems}.")
    return total_elems // chunk_elems


def tcgen05_cp_warpx4(smem_src, tmem_dst, tmem_col_offset=0, *, use_2cta: bool = False):
    """Copy one or more packed scale-factor chunks from shared memory to tensor memory."""
    num_chunks = _tcgen05_num_smem_chunks(smem_src, 128)
    if tirx.is_tensor_var(tmem_dst):
        tmem_ptr = tmem_dst.data
    elif isinstance(tmem_dst, (TensorLoad, TensorRegion)):
        tmem_ptr = tmem_dst.source.data
    else:
        tmem_ptr = tmem_dst
    ann = {"use_2cta": 1} if use_2cta else None
    buffer, base_offset = retrieve_buffer_and_offset(smem_src)

    @macro
    def _tcgen05_cp_warpx4_chunked(buffer, tmem_ptr, tmem_col_offset, base_offset):
        for i in T_ib.unroll(num_chunks):
            chunk_ptr = tensor_access_ptr(buffer, "r", offset=base_offset + i * 128)
            call_intrin(
                "void",
                ir.Op.get("tl.ptx_tcgen05_cp_warpx4"),
                chunk_ptr,
                tmem_ptr,
                tmem_col_offset + i * 4,
                annotations=ann,
            )

    return _tcgen05_cp_warpx4_chunked(buffer, tmem_ptr, tmem_col_offset, base_offset)


def tcgen05_sf_warp_transpose(smem_src):
    """Warp-level transpose for one or more packed scale-factor chunks in shared memory."""
    num_chunks = _tcgen05_num_smem_chunks(smem_src, 128)

    buffer, base_offset = retrieve_buffer_and_offset(smem_src)

    @macro
    def _tcgen05_sf_warp_transpose_chunked(buffer, base_offset):
        for i in T_ib.unroll(num_chunks):
            chunk_ptr = tensor_access_ptr(buffer, "rw", offset=base_offset + i * 128)
            call_intrin("void", ir.Op.get("tl.ptx_tcgen05_sf_warp_transpose"), chunk_ptr)

    return _tcgen05_sf_warp_transpose_chunked(buffer, base_offset)


def ptx_mma_sm70(
    shape,
    A_layout,
    B_layout,
    A_dtype,
    B_dtype,
    C_dtype,
    multiplicand_a,
    a_index,
    multiplicand_b,
    b_index,
    accumulator,
    c_index,
):
    """Intrinsic for ptx tensor core mma instructions on SM70 (Volta)."""
    return call_intrin(
        "handle",
        ir.Op.get("tl.ptx_mma_sm70"),
        shape,
        A_layout,
        B_layout,
        A_dtype,
        B_dtype,
        C_dtype,
        multiplicand_a,
        a_index,
        multiplicand_b,
        b_index,
        accumulator,
        c_index,
    )


def ds_read_tr16_b64(src: BufferLikeType) -> Expr:
    """LDS transpose read, 64-bit, 16-element transpose (gfx950 only)."""
    if not is_buffer_like(src):
        raise TypeError(f"T.ds_read_tr16_b64 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    return call_intrin("uint32x2", ir.Op.get("tl.ds_read_tr16_b64"), ptr)


def ds_read_tr8_b64(src: BufferLikeType) -> Expr:
    """LDS transpose read, 64-bit, 8-element transpose (gfx950 only)."""
    if not is_buffer_like(src):
        raise TypeError(f"T.ds_read_tr8_b64 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    return call_intrin("uint32x2", ir.Op.get("tl.ds_read_tr8_b64"), ptr)


def ldg32(src: BufferLikeType, pred: Expr | None = None) -> Expr:
    """Load 32 bits (4 bytes) from global memory using explicit PTX instructions."""
    if not is_buffer_like(src):
        raise TypeError(f"T.ldg32 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    if pred is None:
        return call_intrin("uint32", ir.Op.get("tl.ldg32"), ptr)
    return call_intrin("uint32", ir.Op.get("tl.ldg32"), ptr, pred)


def ldg64(src: BufferLikeType, pred: Expr | None = None) -> Expr:
    """Load 64 bits (8 bytes) from global memory using explicit PTX instructions."""
    if not is_buffer_like(src):
        raise TypeError(f"T.ldg64 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    if pred is None:
        return call_intrin("uint32x2", ir.Op.get("tl.ldg64"), ptr)
    return call_intrin("uint32x2", ir.Op.get("tl.ldg64"), ptr, pred)


def ldg128(src: BufferLikeType, pred: Expr | None = None) -> Expr:
    """Load 128 bits (16 bytes) from global memory using explicit PTX instructions."""
    if not is_buffer_like(src):
        raise TypeError(f"T.ldg128 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    if pred is None:
        return call_intrin("uint32x4", ir.Op.get("tl.ldg128"), ptr)
    return call_intrin("uint32x4", ir.Op.get("tl.ldg128"), ptr, pred)


def lds32(src: BufferLikeType) -> Expr:
    """Load 32 bits (4 bytes) from shared memory and return a uint32."""
    if not is_buffer_like(src):
        raise TypeError(f"T.lds32 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    return call_intrin("uint32", ir.Op.get("tl.lds32"), ptr)


def lds64(src: BufferLikeType) -> Expr:
    """Load 64 bits (8 bytes) from shared memory and return a uint32x2."""
    if not is_buffer_like(src):
        raise TypeError(f"T.lds64 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    return call_intrin("uint32x2", ir.Op.get("tl.lds64"), ptr)


def lds128(src: BufferLikeType) -> Expr:
    """Load 128 bits (16 bytes) from shared memory and return a uint32x4."""
    if not is_buffer_like(src):
        raise TypeError(f"T.lds128 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    return call_intrin("uint32x4", ir.Op.get("tl.lds128"), ptr)


def ldg256(src: BufferLikeType, pred: Expr | None = None) -> Expr:
    """Load 256 bits (32 bytes) from global memory using explicit PTX instructions."""
    if not is_buffer_like(src):
        raise TypeError(f"T.ldg256 expects TensorVar, TensorRegion, or TensorLoad. Got {type(src)}: {src}")
    ptr = retrieve_ptr(src, access_type="r")
    if pred is None:
        return call_intrin("uint32x8", ir.Op.get("tl.ldg256"), ptr)
    return call_intrin("uint32x8", ir.Op.get("tl.ldg256"), ptr, pred)


def stg32(dst: BufferLikeType, value: Expr, pred: Expr | None = None) -> Expr:
    """Store 32 bits (4 bytes) to global memory using explicit PTX instructions."""
    if not is_buffer_like(dst):
        raise TypeError(f"T.stg32 expects TensorVar, TensorRegion, or TensorLoad. Got {type(dst)}: {dst}")
    ptr = retrieve_ptr(dst, access_type="w")
    if pred is None:
        return call_intrin("handle", ir.Op.get("tl.stg32"), ptr, value)
    return call_intrin("handle", ir.Op.get("tl.stg32"), ptr, value, pred)


def stg64(dst: BufferLikeType, value: Expr, pred: Expr | None = None) -> Expr:
    """Store 64 bits (8 bytes) to global memory using explicit PTX instructions."""
    if not is_buffer_like(dst):
        raise TypeError(f"T.stg64 expects TensorVar, TensorRegion, or TensorLoad. Got {type(dst)}: {dst}")
    ptr = retrieve_ptr(dst, access_type="w")
    if pred is None:
        return call_intrin("handle", ir.Op.get("tl.stg64"), ptr, value)
    return call_intrin("handle", ir.Op.get("tl.stg64"), ptr, value, pred)


def stg128(dst: BufferLikeType, value: Expr, pred: Expr | None = None) -> Expr:
    """Store 128 bits (16 bytes) to global memory using explicit PTX instructions."""
    if not is_buffer_like(dst):
        raise TypeError(f"T.stg128 expects TensorVar, TensorRegion, or TensorLoad. Got {type(dst)}: {dst}")
    ptr = retrieve_ptr(dst, access_type="w")
    if pred is None:
        return call_intrin("handle", ir.Op.get("tl.stg128"), ptr, value)
    return call_intrin("handle", ir.Op.get("tl.stg128"), ptr, value, pred)


def sts32(dst: BufferLikeType, value: Expr) -> Expr:
    """Store a uint32 value to shared memory as 32 bits (4 bytes)."""
    if not is_buffer_like(dst):
        raise TypeError(f"T.sts32 expects TensorVar, TensorRegion, or TensorLoad. Got {type(dst)}: {dst}")
    ptr = retrieve_ptr(dst, access_type="w")
    return call_intrin("handle", ir.Op.get("tl.sts32"), ptr, value)


def sts64(dst: BufferLikeType, value: Expr) -> Expr:
    """Store a uint32x2 value to shared memory as 64 bits (8 bytes)."""
    if not is_buffer_like(dst):
        raise TypeError(f"T.sts64 expects TensorVar, TensorRegion, or TensorLoad. Got {type(dst)}: {dst}")
    ptr = retrieve_ptr(dst, access_type="w")
    return call_intrin("handle", ir.Op.get("tl.sts64"), ptr, value)


def sts128(dst: BufferLikeType, value: Expr) -> Expr:
    """Store a uint32x4 value to shared memory as 128 bits (16 bytes)."""
    if not is_buffer_like(dst):
        raise TypeError(f"T.sts128 expects TensorVar, TensorRegion, or TensorLoad. Got {type(dst)}: {dst}")
    ptr = retrieve_ptr(dst, access_type="w")
    return call_intrin("handle", ir.Op.get("tl.sts128"), ptr, value)


def stg256(dst: BufferLikeType, value: Expr, pred: Expr | None = None) -> Expr:
    """Store 256 bits (32 bytes) to global memory using explicit PTX instructions."""
    if not is_buffer_like(dst):
        raise TypeError(f"T.stg256 expects TensorVar, TensorRegion, or TensorLoad. Got {type(dst)}: {dst}")
    ptr = retrieve_ptr(dst, access_type="w")
    if pred is None:
        return call_intrin("handle", ir.Op.get("tl.stg256"), ptr, value)
    return call_intrin("handle", ir.Op.get("tl.stg256"), ptr, value, pred)
