"""Logical operations exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import ir, tirx
from tvm_tirx.ir import Expr, TensorLoad, TensorRegion

from tilelang._typing import BufferLikeType
from tilelang.language.builtin import access_ptr
from tilelang.language.tir.op import call_intrin
from tilelang.utils.language import get_buffer_elems


def any_of(buffer: BufferLikeType) -> Expr:
    """Check if any element in the buffer is true."""
    return_type: str = "bool"
    if tirx.is_tensor_var(buffer):
        elems = get_buffer_elems(buffer)
        return call_intrin(return_type, ir.Op.get("tl.any_of"), access_ptr(buffer, "r"), elems)
    elif isinstance(buffer, TensorRegion):
        buf, region = buffer.source, buffer.region
        new_region = []
        extent = 1
        for i, r in enumerate(region):
            extent = r.extent
            if extent == 1:
                new_region.append(r.begin)
            else:
                if i != len(region) - 1:
                    raise ValueError(
                        "Only support the last dimension to be for T.any currently, please contact us if you need this feature"
                    )
                new_region.append(r.begin)
        buffer_load = TensorLoad(buf, new_region)
        return call_intrin(
            return_type,
            ir.Op.get("tl.any_of"),
            access_ptr(buffer_load, "r", extent=extent),
            extent,
        )
    else:
        raise ValueError(f"Invalid buffer type: {type(buffer)}")


def all_of(buffer: BufferLikeType) -> Expr:
    """Check if all elements in the buffer are true."""
    return_type: str = "bool"
    if tirx.is_tensor_var(buffer):
        elems = get_buffer_elems(buffer)
        return call_intrin(return_type, ir.Op.get("tl.all_of"), access_ptr(buffer, "r"), elems)
    elif isinstance(buffer, TensorRegion):
        buf, region = buffer.source, buffer.region
        new_region = []
        extent = 1
        for i, r in enumerate(region):
            extent = r.extent
            if extent == 1:
                new_region.append(r.begin)
            else:
                if i != len(region) - 1:
                    raise ValueError(
                        "Only support the last dimension to be for T.any currently, please contact us if you need this feature"
                    )
                new_region.append(r.begin)
        buffer_load = TensorLoad(buf, new_region)
        return call_intrin(
            return_type,
            ir.Op.get("tl.all_of"),
            access_ptr(buffer_load, "r", extent=extent),
            extent,
        )
    else:
        raise ValueError(f"Invalid buffer type: {type(buffer)}")
