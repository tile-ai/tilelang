"""Metal-specific low-level TIR language operators."""

from __future__ import annotations

from tvm_tirx import ir
from tvm_tirx.script.ir_builder import tirx as T_ib

from tilelang.language.tir.exports import METAL_ONLY_TIR_EXPORTS
from tilelang.language.tir.ir import _op_wrapper
from tilelang.language.tir.op import call_intrin as _call_intrin


@_op_wrapper
def make_filled_simdgroup_matrix(d, index, value, col=8, row=8):
    """Metal simdgroup matrix fill intrinsic."""
    return T_ib.evaluate(
        _call_intrin(
            "void",
            ir.Op.get("tirx.metal.make_filled_simdgroup_matrix"),
            d,
            index,
            value,
            col,
            row,
        )
    )


@_op_wrapper
def simdgroup_load(d, index, ptr, stride, col=8, row=8, transpose_matrix=False):
    """Metal simdgroup matrix load intrinsic."""
    return T_ib.evaluate(
        _call_intrin(
            "void",
            ir.Op.get("tirx.metal.simdgroup_load"),
            d,
            index,
            ptr,
            stride,
            col,
            row,
            transpose_matrix,
        )
    )


@_op_wrapper
def simdgroup_store(d, index, ptr, stride, col=8, row=8, transpose_matrix=False):
    """Metal simdgroup matrix store intrinsic."""
    return T_ib.evaluate(
        _call_intrin(
            "void",
            ir.Op.get("tirx.metal.simdgroup_store"),
            d,
            index,
            ptr,
            stride,
            col,
            row,
            transpose_matrix,
        )
    )


@_op_wrapper
def simdgroup_multiply_accumulate(d, index_d, a, index_a, b, index_b, c, index_c):
    """Metal simdgroup matrix multiply-accumulate intrinsic."""
    return T_ib.evaluate(
        _call_intrin(
            "void",
            ir.Op.get("tirx.metal.simdgroup_multiply_accumulate"),
            d,
            index_d,
            a,
            index_a,
            b,
            index_b,
            c,
            index_c,
        )
    )


__all__ = tuple(sorted(METAL_ONLY_TIR_EXPORTS))
