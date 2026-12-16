from __future__ import annotations

from functools import reduce

import tvm_ffi
from tvm_tirx import IRModule, ir, prim, sym, tirx
from tvm_tirx.ir import CallEffectKind, Expr as PrimExpr, SeqStmt, Stmt, TensorLoad, TensorRegion, Var
from tvm_tirx.tirx import Function

from tilelang._typing import BufferLikeType
from tilelang.language.dtypes import expr_dtype, get_tvm_dtype
from tilelang.language.utils import buffer_region_to_tile_region
from tilelang.language.utils import get_buffer_region_from_load
from tilelang.language.utils import region as _make_region_call


# Scope Checkers for TIRx TensorVars
# These utility functions check the memory scope of a given TIRx TensorVar.


def _get_buffer(buffer_or_load_or_region: BufferLikeType) -> Var:
    """
    Extract TensorVar from TensorVar, TensorLoad, or TensorRegion.

    Args:
        buffer_or_load_or_region: Can be TensorVar, TensorLoad, or TensorRegion

    Returns:
        Var: The underlying TensorVar object
    """
    if tirx.is_tensor_var(buffer_or_load_or_region):
        return buffer_or_load_or_region
    elif isinstance(buffer_or_load_or_region, (TensorLoad, TensorRegion)):
        return buffer_or_load_or_region.source
    else:
        raise TypeError(f"Expected TensorVar, TensorLoad, or TensorRegion, got {type(buffer_or_load_or_region)}")


def is_global(buffer: BufferLikeType) -> bool:
    """Check if the buffer is in the global memory scope."""
    buffer = _get_buffer(buffer)
    return str(buffer.scope()) == "global"


def is_shared(buffer: BufferLikeType, allow_dynamic: bool = True) -> bool:
    """Check if the buffer is in the shared memory scope."""
    buffer = _get_buffer(buffer)
    scope = str(buffer.scope())
    if scope == "shared":
        return True
    return bool(allow_dynamic and scope == "shared.dyn")


def is_shared_dynamic(buffer: BufferLikeType) -> bool:
    """Check if the buffer is in the dynamic shared memory scope."""
    buffer = _get_buffer(buffer)
    return str(buffer.scope()) == "shared.dyn"


def is_tensor_memory(buffer: BufferLikeType) -> bool:
    """Check if the buffer is in tensor memory scope (e.g., shared.tmem)."""
    buffer = _get_buffer(buffer)
    return str(buffer.scope()).startswith("shared.tmem")


def is_local(buffer: BufferLikeType) -> bool:
    """Check if the buffer is in the local memory scope."""
    buffer = _get_buffer(buffer)
    return str(buffer.scope()) == "local"


def is_fragment(buffer: BufferLikeType) -> bool:
    """Check if the buffer is a fragment (e.g., for matrix multiplication operations)."""
    buffer = _get_buffer(buffer)
    return str(buffer.scope()).startswith("local.fragment")


def is_reducer(buffer: BufferLikeType) -> bool:
    """Check if the buffer is a reducer v2 accumulator (scope local.reducer)."""
    buffer = _get_buffer(buffer)
    return str(buffer.scope()) == "local.reducer"


def is_local_var(buffer: BufferLikeType) -> bool:
    """Check if the buffer is in the local.var memory scope."""
    buffer = _get_buffer(buffer)
    return str(buffer.scope()) == "local.var"


def get_buffer_elems(buffer: Var) -> int:
    """Get the number of elements in the buffer."""
    return reduce(lambda x, y: x * y, buffer.shape)


def array_reduce(array: list[int]) -> int:
    """Reduce an array of integers to a single integer."""
    return reduce(lambda x, y: x * y, array)


def retrieve_func_from_module(ir_module: IRModule) -> Function:
    """Retrieve the single Function from an IRModule."""
    if not isinstance(ir_module, IRModule):
        raise ValueError("Not supported type: ", type(ir_module))
    assert len(ir_module.get_global_vars()) == 1, "The optimized module should only have one global variable for default schedule."
    func = list(ir_module.functions.values())[0]
    return func


def _normalize_rw_mask(access_type: str | int) -> int:
    if isinstance(access_type, str):
        return {"r": 1, "w": 2, "rw": 3}[access_type]
    return int(access_type)


def _is_const_zero(value: PrimExpr | int) -> bool:
    return (isinstance(value, int) and value == 0) or (isinstance(value, ir.IntImm) and int(value.value) == 0)


def _buffer_total_elems(buffer: Var) -> PrimExpr:
    return reduce(lambda x, y: x * y, buffer.shape, ir.IntImm("int32", 1)) if len(buffer.shape) > 0 else ir.IntImm("int32", 1)


def _elem_offset_to_byte_offset(offset: PrimExpr | int, dtype) -> PrimExpr:
    offset_expr = prim.convert(offset) if isinstance(offset, int) else offset
    dt = get_tvm_dtype(dtype)
    bits = dt.bits * dt.lanes
    if bits % 8 == 0:
        elem_bytes = bits // 8
        if elem_bytes == 1:
            return offset_expr
        return offset_expr * ir.IntImm(expr_dtype(offset_expr), elem_bytes)
    assert 8 % bits == 0, f"Sub-byte element width must divide 8, got {dtype}"
    return prim.floordiv(offset_expr, ir.IntImm(expr_dtype(offset_expr), 8 // bits))


def _tensor_access_ptr_from_indices(
    buffer: Var,
    indices: list[PrimExpr],
    access_type: str | int,
    offset: PrimExpr | int,
) -> PrimExpr:
    rw_mask = _normalize_rw_mask(access_type)
    extent = _buffer_total_elems(buffer)
    if not _is_const_zero(offset):
        extent = extent - offset
    return ir.Call(
        ir.Op.get("tl.access_ptr"),
        [TensorLoad(buffer, indices), extent, ir.IntImm("int32", rw_mask)],
        ty=buffer.data.ty,
    )


def tensor_access_ptr(
    buffer: Var,
    access_type: str | int = "r",
    offset: PrimExpr | int = 0,
    extent: PrimExpr | int | None = None,
) -> PrimExpr:
    """Build a ``tl.access_ptr`` call for a TIRx ``TensorVar``."""
    rw_mask = _normalize_rw_mask(access_type)
    is_zero = _is_const_zero(offset)
    if extent is None:
        extent = _buffer_total_elems(buffer)
        if not is_zero:
            extent = extent - offset
    elif isinstance(extent, int):
        extent = prim.convert(extent)

    ptr_ty = buffer.data.ty
    if len(buffer.shape) == 1:
        idx_dtype = expr_dtype(buffer.shape[0])
        if is_zero:
            idx = ir.IntImm(idx_dtype, 0)
        elif isinstance(offset, int):
            idx = ir.IntImm(idx_dtype, offset)
        else:
            idx = offset
        base = TensorLoad(buffer, [idx])
    elif is_zero and len(buffer.shape) > 1:
        base = TensorLoad(buffer, [ir.IntImm(expr_dtype(dim), 0) for dim in buffer.shape])
    else:
        byte_offset = _elem_offset_to_byte_offset(offset, buffer.dtype)
        base = ir.Call(ir.Op.get("tirx.ptr_byte_offset"), [buffer.data, byte_offset], ty=ptr_ty)

    return ir.Call(ir.Op.get("tl.access_ptr"), [base, extent, ir.IntImm("int32", rw_mask)], ty=ptr_ty)


def to_buffer_region(obj: BufferLikeType, access_type: str = "rw", extents: list[PrimExpr] | None = None) -> PrimExpr | TensorRegion:
    """
    Normalize a buffer-like object to TensorRegion, or encode a tl.region call.

    - TensorVar/TensorLoad/TensorRegion -> returns TensorRegion when extents is None
    - TensorVar/TensorLoad/TensorRegion -> returns a tl.region call when extents is provided
    """
    from tilelang.language.frame import has_let_value, get_let_value

    if isinstance(obj, Var) and has_let_value(obj):
        obj = get_let_value(obj)
    # Encode into tl.region call (when extents is provided), otherwise return TensorRegion for analysis
    if isinstance(obj, TensorRegion):
        if extents is None:
            return obj
        mins = [r.begin for r in obj.region]
        exts = [r.extent for r in obj.region]
        assert len(extents) == len(exts)
        exts = [tirx.min(exts[i], extents[i]) for i in range(len(exts))]
        return _make_region_call(TensorLoad(obj.source, mins), access_type, *exts)
    if tirx.is_tensor_var(obj):
        mins = [ir.IntImm("int32", 0) for _ in obj.shape]
        if extents is None:
            ranges = [ir.Range.from_min_extent(m, e) for m, e in zip(mins, obj.shape)]
            return TensorRegion(obj, ranges, ir.TensorRegionType())
        exts = list(extents)
        return _make_region_call(TensorLoad(obj, mins), access_type, *exts)
    if isinstance(obj, TensorLoad):
        if extents is None:
            region = get_buffer_region_from_load(obj)
            if region is not None:
                return region
            mins = [idx for idx in obj.indices]
            ones = [ir.IntImm("int32", 1) for _ in obj.indices]
            ranges = [ir.Range.from_min_extent(m, e) for m, e in zip(mins, ones)]
            return TensorRegion(obj.source, ranges, ir.TensorRegionType())
        exts = list(extents)
        if len(obj.indices) > len(exts):
            exts = [ir.IntImm("int32", 1) for _ in range(len(obj.indices) - len(exts))] + exts
        assert len(obj.indices) == len(exts)
        return _make_region_call(obj, access_type, *exts)
    raise ValueError(f"Unsupported argument type for to_buffer_region: {type(obj)}")


def to_tile_region(obj: BufferLikeType, access_type: str = "rw", extents: list[PrimExpr] | None = None) -> PrimExpr:
    """Encode a buffer-like object as a tl.region call for tile-op arguments."""
    buffer_region = to_buffer_region(obj)
    if not isinstance(buffer_region, TensorRegion):
        raise ValueError(f"Expected TensorRegion from to_buffer_region, got {type(buffer_region)}")
    if extents is None:
        extents = [r.extent for r in buffer_region.region]
    return buffer_region_to_tile_region(buffer_region, access_type, extents)


def retrieve_shape(obj: BufferLikeType) -> list:
    """
    Retrieve shape-like extents for a buffer-like object.

    - TensorVar -> its `shape`
    - TensorRegion -> list of each range's `extent`
    - TensorLoad -> extents from `get_buffer_region_from_load(obj)`
    """
    if tirx.is_tensor_var(obj):
        return obj.shape
    if isinstance(obj, TensorRegion):
        return [r.extent for r in obj.region]
    if isinstance(obj, TensorLoad):
        region = get_buffer_region_from_load(obj)
        if region is None:
            raise ValueError("Cannot retrieve shape from scalar TensorLoad without region")
        return [r.extent for r in region.region]
    raise ValueError(f"Unsupported retrieve_shape argument type: {type(obj)} for object {obj}")


def retrieve_stride(obj: BufferLikeType) -> list:
    """
    Retrieve strides for a buffer-like object.

    For TensorRegion and TensorLoad, uses the underlying TensorVar. Declared
    strides take precedence, with compact row-major strides as the fallback.
    """
    # Imported lazily to avoid a cycle: `tilelang.language` imports this module.
    from tilelang.language.utils import get_tensor_strides
    from tilelang.language.eager.utils import construct_strides

    if tirx.is_tensor_var(obj):
        buffer = obj
    elif isinstance(obj, (TensorRegion, TensorLoad)):
        buffer = obj.source
    else:
        raise ValueError(f"Unsupported retrieve_stride argument type: {type(obj)} for object {obj}")

    strides = get_tensor_strides(buffer)
    if strides and len(strides) == len(buffer.shape):
        return list(strides)

    return list(construct_strides(buffer.shape))


def retrieve_ptr(
    obj: BufferLikeType,
    access_type: str = "r",
    ignore_last_ndim: int = 0,
) -> PrimExpr:
    """
    Retrieve a pointer to the start of a (possibly sliced) buffer region.

    - TensorVar -> base pointer
    - TensorRegion -> Form 1 ``tl.access_ptr`` from region begins
    - TensorLoad -> Form 1 ``tl.access_ptr`` from indices or derived region
    """
    if tirx.is_tensor_var(obj):
        return tensor_access_ptr(obj, access_type)

    if isinstance(obj, TensorRegion):
        buffer, region = obj.source, obj.region
        strides = retrieve_stride(obj)
        # offset only over the leading dims, optionally ignoring the tail dims
        upto = max(0, len(region) - int(ignore_last_ndim))
        offset = 0
        for i in range(upto):
            offset += region[i].begin * strides[i]
        indices = [region[i].begin if i < upto else ir.IntImm(expr_dtype(buffer.shape[i]), 0) for i in range(len(region))]
        return _tensor_access_ptr_from_indices(buffer, indices, access_type, offset)

    if isinstance(obj, TensorLoad):
        buffer = obj.source
        region = get_buffer_region_from_load(obj)
        if region is not None:
            mins = [r.begin for r in region.region]
        else:
            mins = [
                idx.base if isinstance(idx, prim.Ramp) else (idx.value if isinstance(idx, prim.Broadcast) else idx) for idx in obj.indices
            ]
        strides = retrieve_stride(obj)
        upto = max(0, len(mins) - int(ignore_last_ndim))
        offset = 0
        for i in range(upto):
            offset += mins[i] * strides[i]
        indices = [mins[i] if i < upto else ir.IntImm(expr_dtype(buffer.shape[i]), 0) for i in range(len(mins))]
        return _tensor_access_ptr_from_indices(buffer, indices, access_type, offset)

    raise ValueError(f"Unsupported retrieve_ptr argument type: {type(obj)} for object {obj}")


def retrieve_buffer_and_offset(obj: BufferLikeType) -> tuple[Var, PrimExpr | int]:
    """
    Retrieve the underlying TensorVar together with its logical element offset.

    - TensorVar -> (buffer, 0)
    - TensorRegion -> (buffer, offset from region begins)
    - TensorLoad -> (buffer, offset from indices or derived region begins)
    """
    if tirx.is_tensor_var(obj):
        return obj, 0

    if isinstance(obj, TensorRegion):
        buffer, region = obj.source, obj.region
        strides = retrieve_stride(obj)
        offset = 0
        for i, r in enumerate(region):
            offset += r.begin * strides[i]
        return buffer, offset

    if isinstance(obj, TensorLoad):
        region = get_buffer_region_from_load(obj)
        if region is not None:
            return retrieve_buffer_and_offset(region)

        buffer = obj.source
        strides = retrieve_stride(obj)
        offset = 0
        for i, idx in enumerate(obj.indices):
            offset += idx * strides[i]
        return buffer, offset

    raise ValueError(f"Unsupported retrieve_buffer_and_offset argument type: {type(obj)} for object {obj}")


def retrieve_offset(obj: BufferLikeType) -> list:
    """
    Retrieve per-dimension begin offsets.

    - TensorVar -> [0, 0, ...]
    - TensorRegion -> [r.begin for r in region]
    - TensorLoad -> indices (or derived region begins)
    """
    if tirx.is_tensor_var(obj):
        return [0] * len(obj.shape)
    if isinstance(obj, TensorRegion):
        return [r.begin for r in obj.region]
    if isinstance(obj, TensorLoad):
        region = get_buffer_region_from_load(obj)
        if region is not None:
            return [r.begin for r in region.region]
        return list(obj.indices)
    raise ValueError(f"Unsupported retrieve_offset argument type: {type(obj)} for object {obj}")


def retrieve_dtype(obj: BufferLikeType) -> str:
    """
    Retrieve the dtype of a buffer-like object.

    - TensorVar -> buffer.dtype
    - TensorRegion -> element dtype with lanes from non-unit extents
    - TensorLoad -> load dtype
    """
    if tirx.is_tensor_var(obj):
        return str(obj.dtype)
    if isinstance(obj, TensorRegion):
        # Convert region ranges to indices, using Ramp for vector access
        indices = []
        for r in obj.region:
            extent = r.extent
            if isinstance(extent, ir.IntImm) and extent.value == 1:
                indices.append(r.begin)
            else:
                # Use Ramp for vector access: Ramp(base, stride=1, lanes=extent)
                indices.append(prim.Ramp(r.begin, ir.IntImm("int32", 1), extent))
        load = TensorLoad(obj.source, indices)
        return str(expr_dtype(load))
    if isinstance(obj, TensorLoad):
        return str(expr_dtype(obj))
    raise ValueError(f"Unsupported retrieve_dtype argument type: {type(obj)} for object {obj}")


def bits_product(shape: list[PrimExpr], dtype: str) -> PrimExpr:
    """
    Compute the number of bits in a TensorVar (shape with dtype).

    For vector types (e.g. ``bfloat16x2``) ``dtype.bits`` returns the
    per-lane width, not the full element width.  Multiply by ``lanes`` so
    that the total bit count is correct.
    """
    result = ir.IntImm("int32", 1) if len(shape) == 0 else shape[0]
    for i in range(1, len(shape)):
        result = result * shape[i]
    dt = get_tvm_dtype(dtype)
    return result * dt.bits * dt.lanes


def prim_expr_equal(lhs, rhs) -> bool:
    """
    Robust equality for PrimExpr shapes/extents.

    Tries structural_equal first, then falls back to sym.Analyzer().can_prove_equal.
    Python ints are converted to IntImm for comparison.
    """
    if isinstance(lhs, int) and isinstance(rhs, int):
        return lhs == rhs
    if isinstance(lhs, int):
        lhs = ir.IntImm("int32", lhs)
    if isinstance(rhs, int):
        rhs = ir.IntImm("int32", rhs)
    if tvm_ffi.structural_equal(lhs, rhs):
        return True
    return bool(sym.Analyzer().can_prove_equal(lhs, rhs))


def legalize_pairwise_extents(src_extents: list, dst_extents: list) -> tuple[list, list]:
    """
    Right-align and broadcast two extent lists to be mutually compatible.

    Early-exit rule:
    - If the number of non-1 dimensions in `src_extents` equals that in `dst_extents`,
      no adjustment is made; the original extents are returned unchanged. This
      preserves the per-dimension iteration mapping (one loop var per non-1 dim)
      and avoids creating extra varying axes on either side.

    Otherwise, for each pair of tail-aligned dimensions (x, y):
      - if x == y: keep both
      - elif x == 1: set x = y
      - elif y == 1: set y = x
      - else: promote both to tirx.max(x, y) to handle dynamic-vs-static safely

    Leading unmatched dimensions are kept as-is.

    Returns a tuple of new lists (src_new, dst_new).
    """
    a = list(src_extents)
    b = list(dst_extents)

    # If both sides have the same number of non-1 extents, don't re-broadcast.
    def _num_non_one(exts: list) -> int:
        return sum(0 if prim_expr_equal(x, 1) else 1 for x in exts)

    if _num_non_one(a) == _num_non_one(b):
        return a, b
    k = min(len(a), len(b))
    for i in range(1, k + 1):
        x, y = a[-i], b[-i]
        if prim_expr_equal(x, y):
            continue
        elif prim_expr_equal(x, 1):
            a[-i] = y
        elif prim_expr_equal(y, 1):
            b[-i] = x
        else:
            # Dynamic mismatch: promote to max so downstream clamping/predicates remain safe
            m = tirx.max(x, y)
            a[-i] = m
            b[-i] = m
    return a, b


def is_full_region(buffer_region: TensorRegion) -> bool:
    """
    Check whether a TensorRegion covers the full buffer region.

    A full region means each dimension has start 0 and extent equal to
    the corresponding dimension in the buffer's shape.
    """
    if not isinstance(buffer_region, TensorRegion):
        raise TypeError(f"Expected TensorRegion, got {type(buffer_region)}")

    buf = buffer_region.source
    ranges = buffer_region.region

    if len(buf.shape) != len(ranges):
        return False

    for dim, r in zip(buf.shape, ranges):
        # start == 0 and extent == shape
        if not prim_expr_equal(r.begin, 0):
            return False
        if not prim_expr_equal(r.extent, dim):
            return False
    return True


def get_prim_func_name(func: Function | None, default: str | None = None) -> str | None:
    """
    Extract a human-readable function name from a TIRx Function.

    Prefer the `global_symbol` attribute set on the Function. If it is missing
    (e.g., private Function without a global symbol), return the provided
    `default` value.
    """
    if func is None:
        return default
    try:
        name = func.attrs["global_symbol"]
        return str(name) if name is not None else default
    except Exception:
        return default


def side_effect(expr: PrimExpr) -> CallEffectKind:
    from tilelang import _ffi_api

    return _ffi_api.SideEffect(expr)


def unwrap_single_seq(stmt: Stmt) -> Stmt:
    """Unwrap single-element SeqStmt wrappers."""
    while isinstance(stmt, SeqStmt) and len(stmt.seq) == 1:
        stmt = stmt.seq[0]
    return stmt


def var_used_in_expr(expr, var: Var) -> bool:
    """Check whether *expr* references *var*."""
    used = False

    def visit(node):
        nonlocal used
        if isinstance(node, Var) and node.same_as(var):
            used = True
            return tvm_ffi.VisitInterrupt(True)
        return None

    tvm_ffi.structural_walk(expr, visit)
    return used


def substitute_vars(node, var_map: dict[Var, PrimExpr]):
    """Substitute occurrences of Vars in *node* using *var_map*."""
    if not var_map:
        return node
    return tvm_ffi.structural_map(node, (Var, lambda v: var_map.get(v, v)))
