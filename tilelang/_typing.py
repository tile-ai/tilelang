"""Type annotations for TileLang."""

# NOTE(chaofan): We should name it "_typing.py" to avoid module shadowing with standard library "typing"
# NOTE: `from __future__ import annotations` does not affect value expressions used for type aliases.

from typing import TypeAlias

from tvm_tirx import ir, tirx
from tvm_tirx.ir import Expr, TensorLoad, TensorRegion, Var
from tilelang.dtypes import TaggedDType, dtype

# Compatibility alias for primitive expression annotations.
PrimExpr: TypeAlias = Expr

# Barrier can be a TensorVar (Var with TensorType) or a TensorLoad.
BarrierType: TypeAlias = Var | TensorLoad

# BufferLikeType can be a TensorVar, a TensorLoad, or a TensorRegion.
BufferLikeType: TypeAlias = Var | TensorLoad | TensorRegion

# Runtime checks use tuple form for compatibility with isinstance().
# NOTE: Because TensorVar is a Var with TensorType, callers distinguishing
# TensorVars from scalar PrimVars should also use `is_buffer_like(obj)` or
# `tirx.is_tensor_var(obj)`.
BufferLikeTypeTuple = (Var, TensorLoad, TensorRegion)


def is_buffer_like(obj: object) -> bool:
    """Return True if *obj* is a TensorVar, TensorLoad, or TensorRegion."""
    return tirx.is_tensor_var(obj) or isinstance(obj, (TensorLoad, TensorRegion))


# Difference between "AnyDType" and "DType":
# - AnyDType is a union of all possible types that can represent a data type, including torch.dtype
# - DType is a more specific type alias that represents a data type in the context of TileLang.
DType: TypeAlias = dtype | TaggedDType | ir.Type | str | type
ShapeType: TypeAlias = list[Expr | int] | tuple[Expr | int, ...]

# PrimExpr with adaptation to Python basic data types.
PyPrimExpr: TypeAlias = Expr | int | float | bool
