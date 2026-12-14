"""Ascend scalar math expressed with common TIR operations."""

from tvm_tirx import ir

from tilelang.language.common import rsqrt as _common_rsqrt, sqrt as _common_sqrt
from tilelang.language.dtypes import expr_dtype
from tilelang.language.kernel import KernelLaunchFrame

from .frame import inside_simdvf
from .kernel import _get_current_simtvf

__all__ = ["rsqrt"]


def rsqrt(x) -> ir.Expr:
    """Compose scalar float32 reciprocal sqrt, preserving existing VF intrinsics."""
    if KernelLaunchFrame.Current() is None or _get_current_simtvf() is not None or inside_simdvf():
        return _common_rsqrt(x)

    root = _common_sqrt(x)
    root_dtype = expr_dtype(root)
    if str(root_dtype) != "float32":
        return _common_rsqrt(x)
    return ir.const(1, root_dtype) / root
