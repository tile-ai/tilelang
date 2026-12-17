"""Utils in TileLang operators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tvm_tirx import ir, prim, tirx
from tvm_tirx.ir import Expr, IntImm, StringImm, TensorLoad, TensorRegion, TensorRegionType, Var
from tvm_tirx.tirx.layout import Axis, Iter, TileLayout

from tilelang._typing import BufferLikeType, ShapeType
from tilelang.language.frame import get_let_value, has_let_value


def make_tile_layout(
    shape: Sequence[Any],
    strides: Sequence[Any] | None = None,
    elem_offset: Any = None,
) -> TileLayout | None:
    """Build a TIRx TileLayout from shape, optional strides, and optional elem_offset."""
    if len(shape) == 0:
        return None
    if not strides and elem_offset is None:
        return None
    if not strides:
        from tilelang.language.eager.utils import construct_strides

        strides = construct_strides(shape)
    if len(shape) != len(strides):
        raise ValueError(f"shape length ({len(shape)}) must match strides length ({len(strides)})")
    iters = [Iter(ext, st, Axis.m) for ext, st in zip(shape, strides)]
    offset = {Axis.m: elem_offset} if elem_offset is not None else None
    return TileLayout.from_iters(iters, [], offset)


def get_tensor_strides(tensor_var: Var) -> list[Any]:
    """Extract explicit strides from a TensorVar's TileLayout, or [] if implicit."""
    ty = getattr(tensor_var, "ty", None)
    layout = getattr(ty, "layout", None) if ty is not None else None
    if isinstance(layout, TileLayout) and len(layout.shard) == len(ty.shape):
        return [it.stride for it in layout.shard]
    return []


def get_tensor_elem_offset(tensor_var: Var) -> Expr:
    """Extract the element offset from a TensorVar's TileLayout, or 0 if implicit."""
    ty = getattr(tensor_var, "ty", None)
    layout = getattr(ty, "layout", None) if ty is not None else None
    if isinstance(layout, TileLayout) and layout.offset and Axis.m in layout.offset:
        return layout.offset[Axis.m]
    return IntImm("int32", 0)


def _normalize_annotations(annotations: dict | None) -> dict:
    """Copy a tile-op annotations dict, lifting plain str values to StringImm.

    Keeping string annotation values as ``StringImm`` preserves uniformity with
    C++ passes that inspect ``Call::attrs`` for ``StringImm`` or ``ffi::String``.
    """
    return {k: StringImm(v) if isinstance(v, str) else v for k, v in (annotations or {}).items()}


def region(buffer: TensorLoad, access_type: str, *args: Expr) -> Expr:
    """Create a ``tl.region`` call for a TensorLoad and extents."""
    from tilelang.language.tir.op import call_intrin

    access_mask = {"r": 1, "w": 2, "rw": 3}[access_type]
    return call_intrin("handle", ir.Op.get("tl.region"), buffer, access_mask, *args)


def buffer_region_to_tile_region(buffer_region: TensorRegion, access_type: str, extents: list[Expr]) -> Expr:
    """Clamp extents and return a ``tl.region`` call."""
    mins = [r.begin for r in buffer_region.region]
    region_extents = [r.extent for r in buffer_region.region]
    assert len(region_extents) >= len(extents), f"region_extents must be >= extents, region_extents = {region_extents}, extents = {extents}"
    clamped_extents = [
        prim.min(region_extents[i], extents[i]) if i < len(extents) else region_extents[i] for i in range(len(region_extents))
    ]
    return region(TensorLoad(buffer_region.source, mins), access_type, *clamped_extents)


def index_to_coordinates(index, shape) -> list[Expr]:
    """
    Convert a flat (linear) index into multi-dimensional coordinates for a given shape.

    Given a linear index and a shape (sequence of dimension extents), returns a list of coordinates (one per dimension) such that converting those coordinates back to a linear index using the usual row-major / C-order formula yields the original index. The computation iterates from the last dimension to the first using modulo and integer division, then reverses the collected coordinates.

    Parameters:
        index (int or Expr): The flat index to convert.
        shape (Sequence[int]): The extents of each dimension (length >= 1).

    Returns:
        List[Expr]: Coordinates for each dimension in the same order as `shape`.
    """
    coordinates = []
    dims = len(shape)
    for i in range(dims):
        coordinates.append(index % shape[dims - i - 1])
        index = index // shape[dims - i - 1]
    coordinates.reverse()
    return coordinates


def linear_index(*args: Expr) -> Expr:
    """
    Compute a flat (linear) index from multi-dimensional coordinates and strides.

    The function accepts a sequence of Expr arguments where the first portion are coordinates
    and the trailing portion are the corresponding strides. The number of strides must equal
    (number of coordinates - 1). The linear index is computed as:

        linear = coords[0]
        for each (coord, stride) in zip(coords[1:], strides):
            linear = linear * stride + coord

    Raises:
        ValueError: If called with no arguments, or if the number of strides is not one less than
                    the number of coordinates.

    Returns:
        Expr: The computed linear index expression.
    """
    n = len(args)
    if n == 0:
        raise ValueError("At least one index is required")

    if n == 1:
        return args[0]

    num_coords = (n + 1) // 2
    coords = args[:num_coords]
    strides = args[num_coords:]

    if len(strides) != len(coords) - 1:
        raise ValueError("Stride count must be one less than coordinate count")

    linear = coords[0]
    for idx, stride in zip(coords[1:], strides):
        linear = linear * stride + idx
    return linear


def get_buffer_region_from_load(buffer_load: TensorLoad, extents: list[Expr] | None = None) -> TensorRegion | None:
    """
    Get the TensorRegion from a TensorLoad.

    If the tensor load has ramp indices, uses the ramp's base and lanes to
    create the region. Otherwise returns None unless explicit *extents* are
    supplied.
    """
    source, indices = buffer_load.source, buffer_load.indices
    regions = []
    found_ramp: bool = False

    if extents is not None:
        assert len(extents) == len(indices), "extents should have the same length as indices"
    for i, indice in enumerate(indices):
        if isinstance(indice, prim.Ramp):
            assert extents is None, "extents should not be provided for TensorLoad with Ramp indices"
            regions.append(ir.Range.from_min_extent(indice.base, indice.lanes))
            found_ramp = True
        elif isinstance(indice, int) or ir.is_prim_expr(indice):
            if extents is not None:
                regions.append(ir.Range.from_min_extent(indice, extents[i]))
                found_ramp = True
            else:
                regions.append(ir.Range.from_min_extent(indice, 1))
        else:
            raise ValueError(f"Unsupported type: {type(indice)} for index {i}")
    if found_ramp:
        return TensorRegion(source, regions, TensorRegionType())
    else:
        return None


def get_extent(data: BufferLikeType) -> ShapeType | None:
    """Return the inferred extent (shape) of a buffer-like object.

    If `data` is a Var bound to a let value, the let value is resolved before inspection.

    Parameters:
        data: A TensorVar, TensorLoad, TensorRegion, or let-bound Var to inspect.

    Returns:
        The shape/extents as a sequence of Expr (TensorVar.shape or list of region extents),
        or None if the extent cannot be determined.
    """
    if isinstance(data, Var) and not tirx.is_tensor_var(data) and has_let_value(data):
        data = get_let_value(data)
    if tirx.is_tensor_var(data):
        return data.shape
    elif isinstance(data, TensorRegion):
        return [x.extent for x in data.region]
    elif isinstance(data, TensorLoad):
        reg = get_buffer_region_from_load(data)
        if reg is None:
            return None
        return [x.extent for x in reg.region]
    else:
        return None
