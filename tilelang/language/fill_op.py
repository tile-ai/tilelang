"""Fill operations exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import ir, tirx
from tvm_tirx.ir import Expr, IntImm, TensorLoad, TensorRegion, Var

from tilelang._typing import BufferLikeType
from tilelang.language.frame import get_let_value, has_let_value
from tilelang.language.tir.op import call_intrin
from tilelang.language.utils import _normalize_annotations
from tilelang.utils.language import get_buffer_region_from_load, to_buffer_region


def fill(buffer: BufferLikeType, value: Expr, annotations: dict | None = None) -> Expr:
    """Fill a tensor or tensor region with a specified value."""
    if isinstance(buffer, Var) and not tirx.is_tensor_var(buffer) and has_let_value(buffer):
        buffer = get_let_value(buffer)

    if tirx.is_tensor_var(buffer):
        extents = list(buffer.shape)
    elif isinstance(buffer, TensorRegion):
        extents = [r.extent for r in buffer.region]
    elif isinstance(buffer, TensorLoad):
        region = get_buffer_region_from_load(buffer)
        if region is not None:
            extents = [r.extent for r in region.region]
        else:
            extents = [IntImm("int32", 1) for _ in buffer.indices]
    else:
        extents = []
    return call_intrin(
        "handle",
        ir.Op.get("tl.tileop.fill"),
        to_buffer_region(buffer, access_type="w", extents=extents),
        value,
        annotations=_normalize_annotations(annotations),
    )


def clear(buffer: BufferLikeType, annotations: dict | None = None) -> Expr:
    """Clear a tensor by filling it with zeros."""
    if isinstance(buffer, Var) and not tirx.is_tensor_var(buffer) and has_let_value(buffer):
        buffer_region = get_let_value(buffer)
        if isinstance(buffer_region, TensorRegion):
            return fill(buffer_region, 0, annotations=annotations)
        elif isinstance(buffer_region, TensorLoad):
            region = get_buffer_region_from_load(buffer_region)
            if region is None:
                raise ValueError(f"Invalid buffer region: {buffer_region}, type: {type(buffer_region)}")
            return fill(region, 0, annotations=annotations)
        else:
            raise ValueError(f"Invalid buffer region: {buffer_region}, type: {type(buffer_region)}")
    return fill(buffer, 0, annotations=annotations)
