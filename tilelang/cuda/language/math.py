"""CUDA-specific floating-point arithmetic intrinsics."""

from __future__ import annotations

import tvm_ffi
from tvm_tirx import ir, prim, tirx
from tvm_tirx.ir import Expr as PrimExpr

from tilelang.language.dtypes import expr_dtype
from tilelang.language.tir.op import call_intrin

_FLOAT_TYPE_CODES = (
    tvm_ffi.dtype("float32").type_code,
    tvm_ffi.dtype("bfloat16").type_code,
)


def _prepare_float_args(intrinsic: str, *args: PrimExpr) -> tuple[PrimExpr, ...]:
    converted = tuple(tirx.convert(arg) for arg in args)
    dtype = expr_dtype(converted[0])
    if dtype.type_code not in _FLOAT_TYPE_CODES:
        raise TypeError(f"T.{intrinsic} only supports floating-point inputs, but got {dtype}")
    if any(expr_dtype(arg) != dtype for arg in converted[1:]):
        raise ValueError(f"T.{intrinsic} expects all inputs to have the same dtype, but got {[expr_dtype(arg) for arg in converted]}")
    return converted


def fmul(x: PrimExpr, y: PrimExpr) -> PrimExpr:
    """Multiply with CUDA round-to-nearest semantics.

    Unlike the ``*`` operator, this intrinsic preserves an explicit multiply
    boundary during CUDA lowering. Vectorized loops may lower it to packed
    multiply instructions when the target supports them.
    """
    x, y = _prepare_float_args("fmul", x, y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.fmul"), x, y)


def fma(x: PrimExpr, y: PrimExpr, z: PrimExpr) -> PrimExpr:
    """Compute ``x * y + z`` as one CUDA fused multiply-add operation.

    The result uses round-to-nearest semantics. Vectorized loops may lower the
    operation to packed FMA instructions when the target supports them.
    """
    x, y, z = _prepare_float_args("fma", x, y, z)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.fma"), x, y, z)


def clamp_symmetric(x: PrimExpr, limit: PrimExpr) -> PrimExpr:
    """Symmetric clipping using CUDA ``min.NaN.xorsign.abs`` (SM86+)."""
    x = tirx.convert(x)
    x_dtype = expr_dtype(x)
    limit = ir.const(limit, x_dtype.with_lanes(1)) if isinstance(limit, (int, float)) else tirx.convert(limit)
    limit_dtype = expr_dtype(limit)
    element_dtype = x_dtype.with_lanes(1)
    if element_dtype not in (tvm_ffi.dtype("float16"), tvm_ffi.dtype("bfloat16"), tvm_ffi.dtype("float32")):
        raise TypeError("T.clamp_symmetric requires float16, bfloat16, or float32 operands")
    if limit_dtype.with_lanes(1) != element_dtype:
        raise TypeError("T.clamp_symmetric requires matching operand dtypes")
    if limit_dtype.lanes == 1 and x_dtype.lanes != 1:
        limit = prim.Broadcast(limit, x_dtype.lanes)
    elif limit_dtype.lanes != x_dtype.lanes:
        raise ValueError("T.clamp_symmetric requires matching lanes or a scalar limit")
    return call_intrin(x_dtype, ir.Op.get("tl.clamp_symmetric"), x, limit)


__all__ = ["fma", "fmul", "clamp_symmetric"]
