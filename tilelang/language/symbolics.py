"""Symbolic variable helpers exposed on the TileLang language surface."""

from __future__ import annotations

import re

from tvm_tirx import ir

from tilelang._typing import DType
from tilelang.utils import deprecated
from .dtypes import get_storage_dtype

__all__ = ["dynamic", "symbolic"]


def dynamic(name: str, dtype: DType = "int32") -> tuple[ir.Var, ...] | ir.Var:
    """
    Create a TIRx dynamic symbolic variable.

    Parameters:
        name (str): Identifier for the variable in generated TIRx.
        dtype (DType): Data type for the variable (e.g., "int32"). Defaults to "int32".

    Returns:
        ir.Var: A TIRx variable with the given name and dtype for use in TileLang kernels.
    """
    storage_dtype = get_storage_dtype(dtype)
    if "," in name:
        names = re.split(r"\s*,\s*", name)
        return tuple(ir.Var(n, storage_dtype) for n in names)
    if " " in name:
        names = re.split(r"\s+", name)
        return tuple(ir.Var(n, storage_dtype) for n in names)
    return ir.Var(name, storage_dtype)


@deprecated("T.symbolic(...)", "T.dynamic(...)", "v0.1.15")
def symbolic(name: str, dtype: DType = "int32") -> tuple[ir.Var, ...] | ir.Var:
    """Deprecated alias for `T.dynamic`."""
    return dynamic(name, dtype)
