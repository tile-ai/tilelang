"""Common math intrinsics exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import DataTypeCode, ir, prim
from tvm_tirx.ir import Expr, StringImm

from .dtypes import expr_dtype
from .tir.op import call_intrin


def _validate_fast_math_arg(x: Expr, intrinsic: str) -> Expr:
    """Normalize a fast-math argument and reject unsupported dtypes."""
    x = prim.convert(x)
    dt = expr_dtype(x)
    if dt.type_code not in (DataTypeCode.FLOAT, DataTypeCode.BFLOAT):
        raise TypeError(f"T.{intrinsic} only supports floating-point inputs, but got {dt}")
    return x


def _validate_rounding_mode(rounding_mode: str) -> None:
    """Validate that the rounding mode is one of the supported IEEE modes."""
    valid_modes = {"rn", "rz", "ru", "rd"}
    if isinstance(rounding_mode, str) and rounding_mode in valid_modes:
        return
    raise ValueError(f"Invalid rounding mode '{rounding_mode}'. Must be one of: {valid_modes}")


def __log(x: Expr) -> Expr:
    """Calculate log(x) with fast math."""
    x = _validate_fast_math_arg(x, "__log")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__log"), x)


def __log2(x: Expr) -> Expr:
    """Calculate log2(x) with fast math."""
    x = _validate_fast_math_arg(x, "__log2")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__log2"), x)


def __log10(x: Expr) -> Expr:
    """Calculate log10(x) with fast math."""
    x = _validate_fast_math_arg(x, "__log10")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__log10"), x)


def __tan(x: Expr) -> Expr:
    """Calculate tan(x) with fast math."""
    x = _validate_fast_math_arg(x, "__tan")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__tan"), x)


def __cos(x: Expr) -> Expr:
    """Calculate cos(x) with fast math."""
    x = _validate_fast_math_arg(x, "__cos")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__cos"), x)


def __sin(x: Expr) -> Expr:
    """Calculate sin(x) with fast math."""
    x = _validate_fast_math_arg(x, "__sin")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__sin"), x)


def __exp10(x: Expr) -> Expr:
    """Calculate 10**x with fast math."""
    x = _validate_fast_math_arg(x, "__exp10")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__exp10"), x)


def __exp(x: Expr) -> Expr:
    """Calculate e**x with fast math."""
    x = _validate_fast_math_arg(x, "__exp")
    return call_intrin(expr_dtype(x), ir.Op.get("tl.__exp"), x)


def fast_rcp(x: Expr) -> Expr:
    """Approximate reciprocal using CUDA fast reciprocal."""
    x = prim.convert(x)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.fast_rcp"), x)


# IEEE-compliant operations
def ieee_add(x: Expr, y: Expr, rounding_mode: str = "rn") -> Expr:
    """IEEE-compliant addition with specified rounding mode."""
    _validate_rounding_mode(rounding_mode)
    x = prim.convert(x)
    y = prim.convert(y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_add"), x, y, StringImm(rounding_mode))


def ieee_sub(x: Expr, y: Expr, rounding_mode: str = "rn") -> Expr:
    """IEEE-compliant subtraction with specified rounding mode."""
    _validate_rounding_mode(rounding_mode)
    x = prim.convert(x)
    y = prim.convert(y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_sub"), x, y, StringImm(rounding_mode))


def ieee_mul(x: Expr, y: Expr, rounding_mode: str = "rn") -> Expr:
    """IEEE-compliant multiplication with specified rounding mode."""
    _validate_rounding_mode(rounding_mode)
    x = prim.convert(x)
    y = prim.convert(y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_mul"), x, y, StringImm(rounding_mode))


def ieee_fmaf(x: Expr, y: Expr, z: Expr, rounding_mode: str = "rn") -> Expr:
    """IEEE-compliant fused multiply-add with specified rounding mode."""
    _validate_rounding_mode(rounding_mode)
    x = prim.convert(x)
    y = prim.convert(y)
    z = prim.convert(z)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_fmaf"), x, y, z, StringImm(rounding_mode))


def ieee_frcp(x: Expr, rounding_mode: str = "rn") -> Expr:
    """IEEE-compliant reciprocal with specified rounding mode."""
    _validate_rounding_mode(rounding_mode)
    x = prim.convert(x)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_frcp"), x, StringImm(rounding_mode))


def ieee_fsqrt(x: Expr, rounding_mode: str = "rn") -> Expr:
    """IEEE-compliant square root with specified rounding mode."""
    _validate_rounding_mode(rounding_mode)
    x = prim.convert(x)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_fsqrt"), x, StringImm(rounding_mode))


def ieee_frsqrt(x: Expr) -> Expr:
    """IEEE-compliant reciprocal square root (round to nearest only)."""
    x = prim.convert(x)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_frsqrt"), x)


def ieee_fdiv(x: Expr, y: Expr, rounding_mode: str = "rn") -> Expr:
    """IEEE-compliant division with specified rounding mode."""
    _validate_rounding_mode(rounding_mode)
    x = prim.convert(x)
    y = prim.convert(y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.ieee_fdiv"), x, y, StringImm(rounding_mode))


_PACKED_X2_DTYPES = frozenset({"float32x2", "bfloat16x2", "float16x2"})


def _validate_packed_x2_args(*args: Expr) -> None:
    """Validate that all arguments have the same supported packed x2 dtype."""
    dtypes_seen = []
    for arg in args:
        if not ir.is_prim_expr(arg):
            raise TypeError(f"Expected primitive Expr, got {type(arg)}: {arg}")
        dt_str = str(expr_dtype(arg))
        if dt_str not in _PACKED_X2_DTYPES:
            raise ValueError(f"Expected dtype in {sorted(_PACKED_X2_DTYPES)}, got '{dt_str}'")
        dtypes_seen.append(dt_str)
    if len(set(dtypes_seen)) > 1:
        raise ValueError(f"Expected all packed x2 arguments to have the same dtype, got {dtypes_seen}")


# ---------------------------------------------------------------------------
# Packed x2 element-wise operations
# ---------------------------------------------------------------------------


def add2(x: Expr, y: Expr) -> Expr:
    """Packed element-wise add (x + y)."""
    x = prim.convert(x)
    y = prim.convert(y)
    _validate_packed_x2_args(x, y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.add2"), x, y)


def sub2(x: Expr, y: Expr) -> Expr:
    """Packed element-wise subtract (x - y)."""
    x = prim.convert(x)
    y = prim.convert(y)
    _validate_packed_x2_args(x, y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.sub2"), x, y)


def mul2(x: Expr, y: Expr) -> Expr:
    """Packed element-wise multiply (x * y)."""
    x = prim.convert(x)
    y = prim.convert(y)
    _validate_packed_x2_args(x, y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.mul2"), x, y)


def fma2(x: Expr, y: Expr, z: Expr) -> Expr:
    """Packed fused multiply-add (x * y + z)."""
    x = prim.convert(x)
    y = prim.convert(y)
    z = prim.convert(z)
    _validate_packed_x2_args(x, y, z)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.fma2"), x, y, z)


def max2(x: Expr, y: Expr) -> Expr:
    """Packed element-wise maximum."""
    x = prim.convert(x)
    y = prim.convert(y)
    _validate_packed_x2_args(x, y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.max2"), x, y)


def min2(x: Expr, y: Expr) -> Expr:
    """Packed element-wise minimum."""
    x = prim.convert(x)
    y = prim.convert(y)
    _validate_packed_x2_args(x, y)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.min2"), x, y)


def abs2(x: Expr) -> Expr:
    """Packed element-wise absolute value."""
    x = prim.convert(x)
    _validate_packed_x2_args(x)
    return call_intrin(expr_dtype(x), ir.Op.get("tl.abs2"), x)


COMMON_MATH_INTRINSICS = [
    "add2",
    "sub2",
    "mul2",
    "fma2",
    "max2",
    "min2",
    "abs2",
]

FAST_MATH_INTRINSICS = [
    "__log",
    "__log2",
    "__log10",
    "__tan",
    "__cos",
    "__sin",
    "__exp10",
    "__exp",
]

CUDA_MATH_INTRINSICS = [
    "fast_rcp",
    "ieee_add",
    "ieee_sub",
    "ieee_mul",
    "ieee_fmaf",
    "ieee_frcp",
    "ieee_fsqrt",
    "ieee_frsqrt",
    "ieee_fdiv",
]

__all__ = FAST_MATH_INTRINSICS + CUDA_MATH_INTRINSICS + COMMON_MATH_INTRINSICS
