"""TileLang data type surface and logical dtype tags.

Under external ``apache/tvm-tirx``, standard DLPack data types are represented
directly by ``tvm_ffi.dtype``. TileLang-only logical data types that have no
upstream DLPack type code (``T.tfloat32`` and ``T.float4_e2m1_unpacked``) are
represented by :class:`TaggedDType` sentinels:

- Underlying IR types (``TensorType``, ``PrimType``, ``Cast``) ALWAYS use the
  standard storage dtype (``float32`` for ``tfloat32``, ``uint8`` for
  ``float4_e2m1_unpacked``); custom DLPack codes are never created.
- Tensor allocations and parameters record their logical tag in
  ``tl.dtype_tags[tensor_var] = tag`` on the enclosing ``tl.kernel_root``
  region attributes (or ``Function`` attrs for function parameters).
- Explicit casts ``T.cast(val, T.tfloat32)`` / ``T.tfloat32(val)`` on a
  primitive expression emit ``tl.cast`` with ``{"tl.cast_dtype": "tfloat32"}``.
"""

from __future__ import annotations

import builtins as _builtins
import functools
import re
from typing import Generic, TypeVar, TYPE_CHECKING

import numpy as np
import torch
import tvm_ffi
import tvm_tirx
from tvm_tirx import ir, prim, tirx
from tvm_tirx.ir._prim_expr_overload import EqualOp, NotEqualOp
from tilelang import logger

_T = TypeVar("_T")

DTYPE_TAGS_ATTR = "tl.dtype_tags"
TFLOAT32_TAG = "tfloat32"
FLOAT4_E2M1_UNPACKED_TAG = "float4_e2m1_unpacked"


def _make_raw_dtype(s: str) -> tvm_ffi.dtype:
    """Construct a plain ``tvm_ffi.dtype`` directly."""
    return tvm_ffi.dtype(s)


_FLOAT_TYPE_CODES = frozenset(
    _builtins.int(code)
    for code in (
        tvm_tirx.DataTypeCode.FLOAT,
        tvm_tirx.DataTypeCode.BFLOAT,
        tvm_tirx.DataTypeCode.Float8E3M4,
        tvm_tirx.DataTypeCode.Float8E4M3,
        tvm_tirx.DataTypeCode.Float8E4M3B11FNUZ,
        tvm_tirx.DataTypeCode.Float8E4M3FN,
        tvm_tirx.DataTypeCode.Float8E4M3FNUZ,
        tvm_tirx.DataTypeCode.Float8E5M2,
        tvm_tirx.DataTypeCode.Float8E5M2FNUZ,
        tvm_tirx.DataTypeCode.Float8E8M0FNU,
        tvm_tirx.DataTypeCode.Float6E2M3FN,
        tvm_tirx.DataTypeCode.Float6E3M2FN,
        tvm_tirx.DataTypeCode.Float4E2M1FN,
    )
)
_BOOL_TYPE_CODE = _builtins.int(tvm_tirx.DataTypeCode.BOOL)
_FLOAT4_E2M1FN_BITS = 4
_FLOAT4_E2M1FN_TYPE_CODE = _builtins.int(tvm_tirx.DataTypeCode.Float4E2M1FN)


def is_float_dtype(dt: tvm_ffi.dtype) -> bool:
    """Whether *dt* has a floating-point DLPack type code."""
    return _builtins.int(dt.type_code) in _FLOAT_TYPE_CODES


def is_bool_dtype(dt: tvm_ffi.dtype) -> bool:
    """Whether *dt* has the boolean DLPack type code."""
    return _builtins.int(dt.type_code) == _BOOL_TYPE_CODE


if TYPE_CHECKING:

    class dtype(tvm_ffi.dtype, Generic[_T]):
        @property
        def bits(self) -> int: ...
        @property
        def bytes(self) -> int: ...
        @property
        def lanes(self) -> int: ...
        @property
        def itemsize(self) -> int: ...
        @property
        def type_code(self) -> int: ...
        def with_lanes(self, lanes: int) -> dtype: ...
        def as_torch(self) -> torch.dtype: ...
        def is_float4_e2m1fn(self) -> bool: ...
        def is_float4_e2m1_unpacked(self) -> bool: ...
        def is_float4(self) -> bool: ...
        def __call__(self, *args, is_size_var: bool = False): ...
else:

    class dtype(tvm_ffi.dtype):
        """TileLang dtype subclass extending ``tvm_ffi.dtype`` without mutating it."""

        def __new__(cls, value: AnyDType) -> dtype | TaggedDType:
            if isinstance(value, (dtype, TaggedDType)):
                return value
            if isinstance(value, tvm_ffi.dtype):
                return super().__new__(cls, str(value))
            if isinstance(value, ir.PrimType):
                return super().__new__(cls, str(value.dtype))
            if isinstance(value, str):
                tagged = _try_parse_tagged_dtype_str(value)
                if tagged is not None:
                    return tagged
                return super().__new__(cls, _CANONICAL_TO_DISPLAY_STR.get(value, value))
            if value in _DTYPE_TO_STR:
                return super().__new__(cls, _DTYPE_TO_STR[value])
            expected = set(list(_DTYPE_TO_STR.keys()) + list(_DTYPE_TO_STR.values()))
            raise TypeError(f"Invalid DataType {value}({type(value)}), expect one of {expected}")

        def __call__(self, *args, is_size_var: bool = False):
            # When called with multiple args, pack the scalars into a vector via Shuffle.
            # e.g. T.bfloat16x2(a, b) -> prim.Shuffle([a, b], [0, 1]) : bfloat16x2
            if len(args) > 1:
                return prim.Shuffle(list(args), [ir.IntImm("int32", i) for i in range(len(args))])
            expr = args[0] if args else None
            if expr is None:
                return ir.Var("v", ir.PrimType(self))
            if isinstance(expr, (EqualOp, NotEqualOp)):
                expr = expr.__tvm_ffi_object__()
            if isinstance(expr, (_builtins.bool, _builtins.int, _builtins.float)):
                return ir.const(expr, self)
            if isinstance(expr, str):
                if is_float_dtype(self):
                    return ir.FloatImm(self, _builtins.float(expr))
                return ir.const(_builtins.int(expr), self)
            if isinstance(expr, ir.Expr):
                if ir.is_prim_expr(expr):
                    if expr.ty == ir.PrimType(self):
                        return expr
                    return prim.Cast(self, expr)
                if tirx.is_tensor_var(expr) and str(expr.scope()) == "local.var":
                    loaded = expr[0]
                    if loaded.ty == ir.PrimType(self):
                        return loaded
                    return prim.Cast(self, loaded)
                return prim.Cast(self, expr)
            raise TypeError(f"Cannot convert {expr!r} ({type(expr).__name__}) to dtype `{self}`")

        def with_lanes(self, lanes: int) -> dtype:
            return type(self)(super().with_lanes(lanes))

        @property
        def bytes(self) -> int:
            """Return the number of bytes for this dtype."""
            return self.itemsize

        def as_torch(self) -> torch.dtype:
            """Convert TileLang dtype to PyTorch dtype."""
            return _dtype_str_to_torch(str(self))

        def is_float4_e2m1fn(self) -> bool:
            """Packed 4-bit FP4 E2M1 (CUTLASS float_e2m1_t).

            Use for pure FP4 workloads on tcgen05 mxf4 / mxf4nvf4 (packed SMEM, half
            the footprint). Global tensors and packed SMEM roundtrips use this dtype.
            TMA: ``CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B``.
            """
            return self.bits == _FLOAT4_E2M1FN_BITS and _builtins.int(self.type_code) == _FLOAT4_E2M1FN_TYPE_CODE

        def is_float4_e2m1_unpacked(self) -> bool:
            """Plain DLPack dtypes are never unpacked FP4; see :class:`TaggedDType`."""
            return False

        def is_float4(self) -> bool:
            """Whether this is any FP4 E2M1 logical variant (packed or unpacked storage)."""
            return self.is_float4_e2m1fn()


class TaggedDType:
    """User-facing sentinel for TileLang logical dtypes.

    Never passed raw to ``tvm_ffi.dtype(...)`` or ``TensorType(...)``; use
    :func:`split_storage_dtype_and_tag` to obtain ``(storage_dtype, dtype_tag)``.
    """

    __slots__ = ("dtype_tag", "storage_dtype", "lanes", "name", "_torch_dtype")

    def __init__(
        self,
        dtype_tag: str,
        storage_dtype: tvm_ffi.dtype,
        *,
        lanes: int = 1,
        torch_dtype: torch.dtype,
    ) -> None:
        self.dtype_tag: str = dtype_tag
        self.storage_dtype: tvm_ffi.dtype = storage_dtype if storage_dtype.lanes == lanes else storage_dtype.with_lanes(lanes)
        self.lanes: int = lanes
        self.name: str = dtype_tag if lanes == 1 else f"{dtype_tag}x{lanes}"
        self._torch_dtype: torch.dtype = torch_dtype

    @property
    def bits(self) -> int:
        return self.storage_dtype.bits

    @property
    def bytes(self) -> int:
        return self.storage_dtype.itemsize

    @property
    def itemsize(self) -> int:
        return self.storage_dtype.itemsize

    @property
    def type_code(self) -> int:
        return _builtins.int(self.storage_dtype.type_code)

    def with_lanes(self, lanes: int) -> TaggedDType:
        if self.dtype_tag == FLOAT4_E2M1_UNPACKED_TAG and lanes != 1:
            raise ValueError("float4_e2m1_unpacked is a scalar SMEM/TMA layout type and does not support vector lanes")
        return TaggedDType(
            self.dtype_tag,
            self.storage_dtype.with_lanes(lanes),
            lanes=lanes,
            torch_dtype=self._torch_dtype,
        )

    def as_torch(self) -> torch.dtype:
        return self._torch_dtype

    def is_float4_e2m1fn(self) -> bool:
        return False

    def is_float4_e2m1_unpacked(self) -> bool:
        return self.dtype_tag == FLOAT4_E2M1_UNPACKED_TAG

    def is_float4(self) -> bool:
        return self.dtype_tag == FLOAT4_E2M1_UNPACKED_TAG

    def startswith(self, prefix: str | tuple[str, ...]) -> bool:
        return self.name.startswith(prefix)

    def endswith(self, suffix: str | tuple[str, ...]) -> bool:
        return self.name.endswith(suffix)

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"TaggedDType('{self.name}', storage='{self.storage_dtype}')"

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TaggedDType):
            return self.dtype_tag == other.dtype_tag and self.lanes == other.lanes
        if isinstance(other, str):
            return other == self.name
        return False

    def __call__(self, *args, is_size_var: bool = False):
        if len(args) > 1:
            return prim.Shuffle(list(args), [ir.IntImm("int32", i) for i in range(len(args))])
        expr = args[0] if args else None
        if expr is None:
            var = ir.Var("v", ir.PrimType(self.storage_dtype))
            var._tl_dtype_tag = self.dtype_tag
            return var
        if isinstance(expr, (EqualOp, NotEqualOp)):
            expr = expr.__tvm_ffi_object__()
        if isinstance(expr, (_builtins.bool, _builtins.int, _builtins.float)):
            expr = ir.const(expr, self.storage_dtype)
        if isinstance(expr, ir.Expr):
            from tilelang.language.tir.op import call_intrin

            return call_intrin(
                self.storage_dtype,
                ir.Op.get("tl.cast"),
                expr,
                annotations={"tl.cast_dtype": self.dtype_tag},
            )
        raise TypeError(f"Cannot convert {expr!r} ({type(expr).__name__}) to {self.name}")


# Keep a typing alias separate from the tuple used by runtime checks.
AnyDType = ir.Type | str | type | torch.dtype | tvm_ffi.dtype | dtype | TaggedDType


def _is_any_dtype(obj: object) -> bool:
    """Check if obj is a dtype-like value. Use instead of isinstance(obj, AnyDType)
    to keep the runtime check explicit."""
    return isinstance(obj, (ir.Type, str, type, torch.dtype, tvm_ffi.dtype, dtype, TaggedDType))


_PYTHON_DTYPE_TO_STR = {bool: "bool", int: "int32", float: "float32"}

_NUMPY_DTYPE_TO_STR = {
    np.bool_: "bool",
    np.short: "int16",
    np.int_: "int64",
    np.longlong: "int64",
    np.half: "float16",
    np.double: "float64",
    np.int8: "int8",
    np.int16: "int16",
    np.int32: "int32",
    np.int64: "int64",
    np.uint8: "uint8",
    np.uint16: "uint16",
    np.uint32: "uint32",
    np.uint64: "uint64",
    np.float16: "float16",
    np.float32: "float32",
    np.float64: "float64",
}

_NUMPY_DTYPE_TO_STR.update({np.dtype(k): v for k, v in _NUMPY_DTYPE_TO_STR.items()})

_TORCH_DTYPE_TO_STR = {
    torch.bool: "bool",
    torch.short: "int16",
    torch.int: "int32",
    torch.long: "int64",
    torch.half: "float16",
    torch.float: "float32",
    torch.double: "float64",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.bfloat16: "bfloat16",
}

_extended_torch_dtypes = [
    # Some dtypes are not provided by old torch versions
    ("uint16",),
    ("uint32",),
    ("uint64",),
    ("float8_e4m3fn",),
    ("float8_e4m3fnuz",),
    ("float8_e5m2",),
    ("float8_e5m2fnuz",),
    ("float8_e8m0fnu",),
    ("float4_e2m1fnx2",),
]
for dtype_name_tuple in _extended_torch_dtypes:
    dtype_name = dtype_name_tuple[0]
    if dtype_name == "float4_e2m1fnx2":
        torch_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    else:
        torch_dtype = getattr(torch, dtype_name, None)

    if torch_dtype is not None:
        _TORCH_DTYPE_TO_STR[torch_dtype] = dtype_name


_CANONICAL_TO_DISPLAY_STR = {
    "double": "float64",
    "float": "float32",
    "int": "int32",
    "long": "int64",
    "short": "int16",
    "uint": "uint32",
    "ulong": "uint64",
}

_STR_TO_TORCH_DTYPE = {v: k for k, v in _TORCH_DTYPE_TO_STR.items()}

_DTYPE_TO_STR = {**_PYTHON_DTYPE_TO_STR, **_NUMPY_DTYPE_TO_STR, **_TORCH_DTYPE_TO_STR}

_TFLOAT32_PATTERN = re.compile(r"^(?:custom\[tfloat32\]|tfloat32)(?:x(\d+))?$")
_FLOAT4_UNPACKED_PATTERN = re.compile(r"^(?:custom\[float4_e2m1_unpacked\]8|float4_e2m1_unpacked)$")


def _try_parse_tagged_dtype_str(value: str) -> TaggedDType | None:
    m = _TFLOAT32_PATTERN.match(value)
    if m is not None:
        lanes = _builtins.int(m.group(1)) if m.group(1) is not None else 1
        return TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=lanes, torch_dtype=torch.float32)
    if _FLOAT4_UNPACKED_PATTERN.match(value) is not None:
        return TaggedDType(FLOAT4_E2M1_UNPACKED_TAG, _make_raw_dtype("uint8"), lanes=1, torch_dtype=torch.uint8)
    return None


@functools.cache
def _dtype_str_to_torch(dtype_str: str) -> torch.dtype:
    """Convert a TileLang dtype string to PyTorch dtype."""
    if dtype_str == "float8_e4m3":
        # Check if we're on HIP (AMD ROCm) or CUDA
        if torch.version.hip is not None:
            # HIP backend - use float8_e4m3fnuz
            assert hasattr(torch, "float8_e4m3fnuz"), (
                "torch.float8_e4m3fnuz is not supported in this version of torch. Please upgrade torch >= 2.2.0"
            )
            return torch.float8_e4m3fnuz
        else:
            # CUDA backend - use float8_e4m3fn
            assert hasattr(torch, "float8_e4m3fn"), (
                "torch.float8_e4m3fn is not supported in this version of torch. Please upgrade torch >= 2.1.0"
            )
            return torch.float8_e4m3fn
    elif dtype_str == "float8_e5m2":
        assert hasattr(torch, "float8_e5m2"), "torch.float8_e5m2 is not supported in this version of torch. Please upgrade torch >= 2.1.0"
        return torch.float8_e5m2
    elif dtype_str in ("float8_e4m3fnuz", "e4m3fnuz_float8"):
        assert hasattr(torch, "float8_e4m3fnuz"), (
            "torch.float8_e4m3fnuz is not supported in this version of torch. Please upgrade torch >= 2.2.0"
        )
        return torch.float8_e4m3fnuz
    elif dtype_str == "float8_e8m0fnu":
        assert hasattr(torch, "float8_e8m0fnu"), (
            "torch.float8_e8m0fnu is not supported in this version of torch. Please upgrade torch >= 2.8.0"
        )
        return torch.float8_e8m0fnu
    elif dtype_str == "float4_e2m1fnx2":
        assert hasattr(torch, "float4_e2m1fn_x2"), (
            "torch.float4_e2m1fn_x2 is not supported in this version of torch. Please upgrade torch >= 2.8.0"
        )
        return torch.float4_e2m1fn_x2
    elif dtype_str == "float4_e2m1fn":
        logger.debug("torch doesn't support float4_e2m1fn, using float4_e2m1fnx2 as storage dtype.")
        return torch.float4_e2m1fn_x2 if hasattr(torch, "float4_e2m1fn_x2") else torch.int8
    elif dtype_str == "int4":
        logger.debug("torch doesn't support int4, using int8 as storage dtype.")
        return torch.int8
    elif dtype_str == "uint4":
        logger.debug("torch doesn't support uint4, using uint8 as storage dtype.")
        return torch.uint8
    elif dtype_str == "handle":
        return None
    elif dtype_str in _STR_TO_TORCH_DTYPE:
        return _STR_TO_TORCH_DTYPE[dtype_str]

    raise ValueError(f"Cannot convert dtype '{dtype_str}' to torch.dtype. Supported dtypes: {list(_STR_TO_TORCH_DTYPE.keys())}")


def is_float4_e2m1fn(value: AnyDType) -> bool:
    """Whether *value* is the packed 4-bit FP4 E2M1 variant."""
    return get_tvm_dtype(value).is_float4_e2m1fn()


def is_float4_e2m1_unpacked(value: AnyDType) -> bool:
    """Whether *value* is the 8-bit FP4 E2M1 unpacked shared-memory variant."""
    return get_tvm_dtype(value).is_float4_e2m1_unpacked()


def is_float4(value: AnyDType) -> bool:
    """Whether *value* is any FP4 E2M1 logical variant (packed or unpacked)."""
    return get_tvm_dtype(value).is_float4()


def is_f8f6f4_family(value: AnyDType) -> bool:
    """Whether *value* is a tcgen05 ``kind::f8f6f4`` / ``mxf8f6f4`` operand dtype."""
    dt = get_tvm_dtype(value)
    if dt.is_float4():
        return True
    name = str(dt)
    return (dt.bits == 8 and name.startswith("float8")) or (dt.bits == 6 and name.startswith("float6"))


def validate_gemm_ab_dtypes(
    a_dtype: AnyDType,
    b_dtype: AnyDType,
    *,
    a_in_tmem: bool = False,
    allow_f8f6f4_mixed: bool = False,
) -> None:
    """Validate mixed A/B dtypes for GEMM tile ops.

    TS variants (A in TMEM) skip validation because A/B dtypes may legitimately
    differ. Only TCGEN05 f8f6f4-family paths should opt in to mixed A/B dtypes.
    """
    if a_in_tmem:
        return
    if a_dtype == b_dtype:
        return
    if allow_f8f6f4_mixed and is_f8f6f4_family(a_dtype) and is_f8f6f4_family(b_dtype):
        return
    raise ValueError(f"Mixed-dtype GEMM only supports f8f6f4 family operands currently, got A={a_dtype}, B={b_dtype}")


def get_tvm_dtype(value: AnyDType) -> dtype | TaggedDType:
    if isinstance(value, (dtype, TaggedDType)):
        return value
    if isinstance(value, ir.PrimType):
        return dtype(value.dtype)
    if isinstance(value, ir.Type):
        return value
    return dtype(value)


def split_storage_dtype_and_tag(value: AnyDType) -> tuple[tvm_ffi.dtype, str | None]:
    """Split a TileLang dtype into ``(storage_dtype, dtype_tag)``.

    For standard DLPack dtypes, returns ``(tvm_ffi.dtype, None)``.
    For tagged logical dtypes (``T.tfloat32``, ``T.float4_e2m1_unpacked``),
    returns ``(tvm_ffi.dtype("float32"), "tfloat32")`` or
    ``(tvm_ffi.dtype("uint8"), "float4_e2m1_unpacked")``.
    """
    dt = get_tvm_dtype(value)
    if isinstance(dt, TaggedDType):
        return dt.storage_dtype, dt.dtype_tag
    if isinstance(dt, ir.PrimType):
        return dt.dtype, None
    return dt, None


def get_storage_dtype(value: AnyDType) -> tvm_ffi.dtype:
    """Return the underlying DLPack storage ``tvm_ffi.dtype`` for *value*."""
    storage_dtype, _ = split_storage_dtype_and_tag(value)
    return storage_dtype


def get_dtype_tag(value: AnyDType) -> str | None:
    """Return the logical dtype tag for *value*, or ``None``."""
    _, tag = split_storage_dtype_and_tag(value)
    return tag


def expr_dtype(value: object) -> tvm_ffi.dtype:
    """Extract the ``tvm_ffi.dtype`` from a TIRx Expr, TensorVar, TensorRegion, or dtype.

    In ``tvm_tirx``, primitive expressions expose ``expr.ty`` (``PrimType``)
    rather than ``expr.dtype``, while ``TensorVar`` exposes ``var.dtype``.
    This helper normalizes both forms to ``tvm_ffi.dtype``.
    """
    if isinstance(value, tvm_ffi.dtype):
        return value
    if isinstance(value, TaggedDType):
        return value.storage_dtype
    if isinstance(value, ir.PrimType):
        return value.dtype
    if tirx.is_tensor_var(value):
        return value.dtype
    if isinstance(value, ir.TensorRegion):
        return value.source.dtype
    if isinstance(value, (EqualOp, NotEqualOp)):
        return _make_raw_dtype("bool")
    ty = getattr(value, "ty", None)
    if isinstance(ty, ir.PrimType):
        return ty.dtype
    if isinstance(ty, (ir.PtrType, tirx.TensorMapType)):
        return _make_raw_dtype("handle")
    if isinstance(ty, tirx.TensorType):
        return ty.dtype.dtype
    if isinstance(value, str):
        return get_storage_dtype(value)
    raise TypeError(f"Cannot extract dtype from {value!r} ({type(value).__name__})")


def record_tensor_dtype_tag(tensor_var: ir.Var, tag: str | None, *, is_param: bool = False) -> None:
    """Record a logical dtype tag for *tensor_var*.

    - Always stores ``tensor_var._tl_dtype_tag = tag`` on the Python wrapper
      so function-parameter tensors built before ``IRBuilder`` entry retain
      their tag until registered by ``Builder.prim_func_arg``.
    - If *is_param* is True (or no ``tl.kernel_root`` region is open), records
      the tag on ``Builder`` for ``Function.attrs["tl.dtype_tags"]``.
    - Otherwise attaches ``{"tl.dtype_tags": {tensor_var: tag}}`` to the
      innermost enclosing ``tl.kernel_root`` region.
    """
    if tag is None:
        return
    tensor_var._tl_dtype_tag = tag

    from tilelang.language.eager.builder import Builder
    from tilelang.language.annotations import annotate_region, _find_enclosing_kernel_root

    builder = Builder.current()
    if is_param:
        if builder is not None:
            builder.record_func_dtype_tag(tensor_var, tag)
        return

    if _find_enclosing_kernel_root() is not None:
        annotate_region({DTYPE_TAGS_ATTR: {tensor_var: tag}})
    elif builder is not None:
        builder.record_func_dtype_tag(tensor_var, tag)


def get_tensor_dtype_tag(tensor_var: object) -> str | None:
    """Retrieve the logical dtype tag attached to *tensor_var*, if any."""
    if isinstance(tensor_var, (ir.TensorLoad, ir.TensorRegion)):
        tensor_var = tensor_var.source
    tag = getattr(tensor_var, "_tl_dtype_tag", None)
    if tag is not None:
        return tag
    from tilelang.language.eager.builder import Builder

    builder = Builder.current()
    if builder is not None and isinstance(tensor_var, ir.Var):
        return builder.lookup_dtype_tag(tensor_var)
    return None


def resolve_tensor_logical_dtype(tensor_var: object) -> dtype | TaggedDType:
    """Return the logical TileLang dtype of *tensor_var* (including logical dtype tag tags)."""
    if isinstance(tensor_var, (ir.TensorLoad, ir.TensorRegion)):
        tensor_var = tensor_var.source
    tag = get_tensor_dtype_tag(tensor_var)
    if tag is not None:
        return get_tvm_dtype(tag)
    return get_tvm_dtype(expr_dtype(tensor_var))


@tvm_ffi.register_global_func("tl.tvm_ffi.resolve_output_storage_dtype", override=True)
def resolve_torch_storage_dtype(value: AnyDType) -> dtype:
    """Return the TileLang dtype describing PyTorch's physical storage."""
    return dtype(get_tvm_dtype(value).as_torch())


if TYPE_CHECKING:
    # yapf: disable
    class bool(dtype): ...
    class short(dtype): ...
    class int(dtype): ...
    class uint(dtype): ...
    class long(dtype): ...
    class half(dtype): ...
    class float(dtype): ...
    class double(dtype): ...
    class int4(dtype): ...
    class int8(dtype): ...
    class int16(dtype): ...
    class int32(dtype): ...
    class int64(dtype): ...
    class int8x2(dtype): ...
    class int16x2(dtype): ...
    class int32x2(dtype): ...
    class int64x2(dtype): ...
    class int8x4(dtype): ...
    class int16x4(dtype): ...
    class int32x4(dtype): ...
    class int64x4(dtype): ...
    class int8x8(dtype): ...
    class int16x8(dtype): ...
    class int32x8(dtype): ...
    class int64x8(dtype): ...
    class int8x16(dtype): ...
    class int16x16(dtype): ...
    class int32x16(dtype): ...
    class int64x16(dtype): ...
    class int8x32(dtype): ...
    class int16x32(dtype): ...
    class int32x32(dtype): ...
    class int64x32(dtype): ...
    class int8x64(dtype): ...
    class int16x64(dtype): ...
    class int32x64(dtype): ...
    class int64x64(dtype): ...
    class uint8(dtype): ...
    class uint16(dtype): ...
    class uint32(dtype): ...
    class uint64(dtype): ...
    class uint8x2(dtype): ...
    class uint16x2(dtype): ...
    class uint32x2(dtype): ...
    class uint64x2(dtype): ...
    class uint8x4(dtype): ...
    class uint16x4(dtype): ...
    class uint32x4(dtype): ...
    class uint64x4(dtype): ...
    class uint8x8(dtype): ...
    class uint16x8(dtype): ...
    class uint32x8(dtype): ...
    class uint64x8(dtype): ...
    class uint8x16(dtype): ...
    class uint16x16(dtype): ...
    class uint32x16(dtype): ...
    class uint64x16(dtype): ...
    class uint8x32(dtype): ...
    class uint16x32(dtype): ...
    class uint32x32(dtype): ...
    class uint64x32(dtype): ...
    class uint8x64(dtype): ...
    class uint16x64(dtype): ...
    class uint32x64(dtype): ...
    class uint64x64(dtype): ...
    class float16(dtype): ...
    class float32(dtype): ...
    class float64(dtype): ...
    class float16x2(dtype): ...
    class float32x2(dtype): ...
    class float64x2(dtype): ...
    class float16x4(dtype): ...
    class float32x4(dtype): ...
    class float64x4(dtype): ...
    class float16x8(dtype): ...
    class float32x8(dtype): ...
    class float64x8(dtype): ...
    class float16x16(dtype): ...
    class float32x16(dtype): ...
    class float64x16(dtype): ...
    class float16x32(dtype): ...
    class float32x32(dtype): ...
    class float64x32(dtype): ...
    class float16x64(dtype): ...
    class float32x64(dtype): ...
    class float64x64(dtype): ...
    class float8_e3m4(dtype): ...
    class float8_e3m4x2(dtype): ...
    class float8_e3m4x4(dtype): ...
    class float8_e3m4x8(dtype): ...
    class float8_e3m4x16(dtype): ...
    class float8_e3m4x32(dtype): ...
    class float8_e3m4x64(dtype): ...
    class float8_e4m3(dtype): ...
    class float8_e4m3x2(dtype): ...
    class float8_e4m3x4(dtype): ...
    class float8_e4m3x8(dtype): ...
    class float8_e4m3x16(dtype): ...
    class float8_e4m3x32(dtype): ...
    class float8_e4m3x64(dtype): ...
    class float8_e4m3b11fnuz(dtype): ...
    class float8_e4m3b11fnuzx2(dtype): ...
    class float8_e4m3b11fnuzx4(dtype): ...
    class float8_e4m3b11fnuzx8(dtype): ...
    class float8_e4m3b11fnuzx16(dtype): ...
    class float8_e4m3b11fnuzx32(dtype): ...
    class float8_e4m3b11fnuzx64(dtype): ...
    class float8_e4m3fn(dtype): ...
    class float8_e4m3fnx2(dtype): ...
    class float8_e4m3fnx4(dtype): ...
    class float8_e4m3fnx8(dtype): ...
    class float8_e4m3fnx16(dtype): ...
    class float8_e4m3fnx32(dtype): ...
    class float8_e4m3fnx64(dtype): ...
    class float8_e4m3fnuz(dtype): ...
    class float8_e4m3fnuzx2(dtype): ...
    class float8_e4m3fnuzx4(dtype): ...
    class float8_e4m3fnuzx8(dtype): ...
    class float8_e4m3fnuzx16(dtype): ...
    class float8_e4m3fnuzx32(dtype): ...
    class float8_e4m3fnuzx64(dtype): ...
    class float8_e5m2(dtype): ...
    class float8_e5m2x2(dtype): ...
    class float8_e5m2x4(dtype): ...
    class float8_e5m2x8(dtype): ...
    class float8_e5m2x16(dtype): ...
    class float8_e5m2x32(dtype): ...
    class float8_e5m2x64(dtype): ...
    class float8_e5m2fnuz(dtype): ...
    class float8_e5m2fnuzx2(dtype): ...
    class float8_e5m2fnuzx4(dtype): ...
    class float8_e5m2fnuzx8(dtype): ...
    class float8_e5m2fnuzx16(dtype): ...
    class float8_e5m2fnuzx32(dtype): ...
    class float8_e5m2fnuzx64(dtype): ...
    class float8_e8m0fnu(dtype): ...
    class float8_e8m0fnux2(dtype): ...
    class float8_e8m0fnux4(dtype): ...
    class float8_e8m0fnux8(dtype): ...
    class float8_e8m0fnux16(dtype): ...
    class float8_e8m0fnux32(dtype): ...
    class float8_e8m0fnux64(dtype): ...
    class float6_e2m3fn(dtype): ...
    class float6_e2m3fnx2(dtype): ...
    class float6_e2m3fnx4(dtype): ...
    class float6_e2m3fnx8(dtype): ...
    class float6_e2m3fnx16(dtype): ...
    class float6_e2m3fnx32(dtype): ...
    class float6_e2m3fnx64(dtype): ...
    class float6_e3m2fn(dtype): ...
    class float6_e3m2fnx2(dtype): ...
    class float6_e3m2fnx4(dtype): ...
    class float6_e3m2fnx8(dtype): ...
    class float6_e3m2fnx16(dtype): ...
    class float6_e3m2fnx32(dtype): ...
    class float6_e3m2fnx64(dtype): ...
    class float4_e2m1fn(dtype): ...
    class float4_e2m1fnx2(dtype): ...
    class float4_e2m1fnx4(dtype): ...
    class float4_e2m1fnx8(dtype): ...
    class float4_e2m1fnx16(dtype): ...
    class float4_e2m1fnx32(dtype): ...
    class float4_e2m1fnx64(dtype): ...
    class float4_e2m1_unpacked(TaggedDType): ...
    class bfloat16(dtype): ...
    class bfloat16x2(dtype): ...
    class tfloat32(TaggedDType): ...
    class tfloat32x2(TaggedDType): ...
    class tfloat32x4(TaggedDType): ...
    class tfloat32x8(TaggedDType): ...
    class tfloat32x16(TaggedDType): ...
    class tfloat32x32(TaggedDType): ...
    class tfloat32x64(TaggedDType): ...

    # yapf: enable

else:
    bool = dtype("bool")
    short = dtype("int16")
    int = dtype("int32")
    uint = dtype("uint32")
    long = dtype("int64")
    half = dtype("float16")
    float = dtype("float32")
    double = dtype("float64")
    int4 = dtype("int4")
    int8 = dtype("int8")
    int16 = dtype("int16")
    int32 = dtype("int32")
    int64 = dtype("int64")
    int8x2 = dtype("int8x2")
    int16x2 = dtype("int16x2")
    int32x2 = dtype("int32x2")
    int64x2 = dtype("int64x2")
    int8x4 = dtype("int8x4")
    int16x4 = dtype("int16x4")
    int32x4 = dtype("int32x4")
    int64x4 = dtype("int64x4")
    int8x8 = dtype("int8x8")
    int16x8 = dtype("int16x8")
    int32x8 = dtype("int32x8")
    int64x8 = dtype("int64x8")
    int8x16 = dtype("int8x16")
    int16x16 = dtype("int16x16")
    int32x16 = dtype("int32x16")
    int64x16 = dtype("int64x16")
    int8x32 = dtype("int8x32")
    int16x32 = dtype("int16x32")
    int32x32 = dtype("int32x32")
    int64x32 = dtype("int64x32")
    int8x64 = dtype("int8x64")
    int16x64 = dtype("int16x64")
    int32x64 = dtype("int32x64")
    int64x64 = dtype("int64x64")
    uint8 = dtype("uint8")
    uint16 = dtype("uint16")
    uint32 = dtype("uint32")
    uint64 = dtype("uint64")
    uint8x2 = dtype("uint8x2")
    uint16x2 = dtype("uint16x2")
    uint32x2 = dtype("uint32x2")
    uint64x2 = dtype("uint64x2")
    uint8x4 = dtype("uint8x4")
    uint16x4 = dtype("uint16x4")
    uint32x4 = dtype("uint32x4")
    uint64x4 = dtype("uint64x4")
    uint8x8 = dtype("uint8x8")
    uint16x8 = dtype("uint16x8")
    uint32x8 = dtype("uint32x8")
    uint64x8 = dtype("uint64x8")
    uint8x16 = dtype("uint8x16")
    uint16x16 = dtype("uint16x16")
    uint32x16 = dtype("uint32x16")
    uint64x16 = dtype("uint64x16")
    uint8x32 = dtype("uint8x32")
    uint16x32 = dtype("uint16x32")
    uint32x32 = dtype("uint32x32")
    uint64x32 = dtype("uint64x32")
    uint8x64 = dtype("uint8x64")
    uint16x64 = dtype("uint16x64")
    uint32x64 = dtype("uint32x64")
    uint64x64 = dtype("uint64x64")
    float16 = dtype("float16")
    float32 = dtype("float32")
    float64 = dtype("float64")
    float16x2 = dtype("float16x2")
    float32x2 = dtype("float32x2")
    float64x2 = dtype("float64x2")
    float16x4 = dtype("float16x4")
    float32x4 = dtype("float32x4")
    float64x4 = dtype("float64x4")
    float16x8 = dtype("float16x8")
    float32x8 = dtype("float32x8")
    float64x8 = dtype("float64x8")
    float16x16 = dtype("float16x16")
    float32x16 = dtype("float32x16")
    float64x16 = dtype("float64x16")
    float16x32 = dtype("float16x32")
    float32x32 = dtype("float32x32")
    float64x32 = dtype("float64x32")
    float16x64 = dtype("float16x64")
    float32x64 = dtype("float32x64")
    float64x64 = dtype("float64x64")
    float8_e3m4 = dtype("float8_e3m4")
    float8_e3m4x2 = dtype("float8_e3m4x2")
    float8_e3m4x4 = dtype("float8_e3m4x4")
    float8_e3m4x8 = dtype("float8_e3m4x8")
    float8_e3m4x16 = dtype("float8_e3m4x16")
    float8_e3m4x32 = dtype("float8_e3m4x32")
    float8_e3m4x64 = dtype("float8_e3m4x64")
    float8_e4m3 = dtype("float8_e4m3")
    float8_e4m3x2 = dtype("float8_e4m3x2")
    float8_e4m3x4 = dtype("float8_e4m3x4")
    float8_e4m3x8 = dtype("float8_e4m3x8")
    float8_e4m3x16 = dtype("float8_e4m3x16")
    float8_e4m3x32 = dtype("float8_e4m3x32")
    float8_e4m3x64 = dtype("float8_e4m3x64")
    float8_e4m3b11fnuz = dtype("float8_e4m3b11fnuz")
    float8_e4m3b11fnuzx2 = dtype("float8_e4m3b11fnuzx2")
    float8_e4m3b11fnuzx4 = dtype("float8_e4m3b11fnuzx4")
    float8_e4m3b11fnuzx8 = dtype("float8_e4m3b11fnuzx8")
    float8_e4m3b11fnuzx16 = dtype("float8_e4m3b11fnuzx16")
    float8_e4m3b11fnuzx32 = dtype("float8_e4m3b11fnuzx32")
    float8_e4m3b11fnuzx64 = dtype("float8_e4m3b11fnuzx64")
    float8_e4m3fn = dtype("float8_e4m3fn")
    float8_e4m3fnx2 = dtype("float8_e4m3fnx2")
    float8_e4m3fnx4 = dtype("float8_e4m3fnx4")
    float8_e4m3fnx8 = dtype("float8_e4m3fnx8")
    float8_e4m3fnx16 = dtype("float8_e4m3fnx16")
    float8_e4m3fnx32 = dtype("float8_e4m3fnx32")
    float8_e4m3fnx64 = dtype("float8_e4m3fnx64")
    float8_e4m3fnuz = dtype("float8_e4m3fnuz")
    float8_e4m3fnuzx2 = dtype("float8_e4m3fnuzx2")
    float8_e4m3fnuzx4 = dtype("float8_e4m3fnuzx4")
    float8_e4m3fnuzx8 = dtype("float8_e4m3fnuzx8")
    float8_e4m3fnuzx16 = dtype("float8_e4m3fnuzx16")
    float8_e4m3fnuzx32 = dtype("float8_e4m3fnuzx32")
    float8_e4m3fnuzx64 = dtype("float8_e4m3fnuzx64")
    float8_e5m2 = dtype("float8_e5m2")
    float8_e5m2x2 = dtype("float8_e5m2x2")
    float8_e5m2x4 = dtype("float8_e5m2x4")
    float8_e5m2x8 = dtype("float8_e5m2x8")
    float8_e5m2x16 = dtype("float8_e5m2x16")
    float8_e5m2x32 = dtype("float8_e5m2x32")
    float8_e5m2x64 = dtype("float8_e5m2x64")
    float8_e5m2fnuz = dtype("float8_e5m2fnuz")
    float8_e5m2fnuzx2 = dtype("float8_e5m2fnuzx2")
    float8_e5m2fnuzx4 = dtype("float8_e5m2fnuzx4")
    float8_e5m2fnuzx8 = dtype("float8_e5m2fnuzx8")
    float8_e5m2fnuzx16 = dtype("float8_e5m2fnuzx16")
    float8_e5m2fnuzx32 = dtype("float8_e5m2fnuzx32")
    float8_e5m2fnuzx64 = dtype("float8_e5m2fnuzx64")
    float8_e8m0fnu = dtype("float8_e8m0fnu")
    float8_e8m0fnux2 = dtype("float8_e8m0fnux2")
    float8_e8m0fnux4 = dtype("float8_e8m0fnux4")
    float8_e8m0fnux8 = dtype("float8_e8m0fnux8")
    float8_e8m0fnux16 = dtype("float8_e8m0fnux16")
    float8_e8m0fnux32 = dtype("float8_e8m0fnux32")
    float8_e8m0fnux64 = dtype("float8_e8m0fnux64")
    float6_e2m3fn = dtype("float6_e2m3fn")
    float6_e2m3fnx2 = dtype("float6_e2m3fnx2")
    float6_e2m3fnx4 = dtype("float6_e2m3fnx4")
    float6_e2m3fnx8 = dtype("float6_e2m3fnx8")
    float6_e2m3fnx16 = dtype("float6_e2m3fnx16")
    float6_e2m3fnx32 = dtype("float6_e2m3fnx32")
    float6_e2m3fnx64 = dtype("float6_e2m3fnx64")
    float6_e3m2fn = dtype("float6_e3m2fn")
    float6_e3m2fnx2 = dtype("float6_e3m2fnx2")
    float6_e3m2fnx4 = dtype("float6_e3m2fnx4")
    float6_e3m2fnx8 = dtype("float6_e3m2fnx8")
    float6_e3m2fnx16 = dtype("float6_e3m2fnx16")
    float6_e3m2fnx32 = dtype("float6_e3m2fnx32")
    float6_e3m2fnx64 = dtype("float6_e3m2fnx64")
    float4_e2m1fn = dtype("float4_e2m1fn")
    float4_e2m1fnx2 = dtype("float4_e2m1fnx2")
    float4_e2m1fnx4 = dtype("float4_e2m1fnx4")
    float4_e2m1fnx8 = dtype("float4_e2m1fnx8")
    float4_e2m1fnx16 = dtype("float4_e2m1fnx16")
    float4_e2m1fnx32 = dtype("float4_e2m1fnx32")
    float4_e2m1fnx64 = dtype("float4_e2m1fnx64")
    # SMEM/TMA-only layout type (logical dtype sentinel backed by uint8).
    float4_e2m1_unpacked = TaggedDType(FLOAT4_E2M1_UNPACKED_TAG, _make_raw_dtype("uint8"), lanes=1, torch_dtype=torch.uint8)
    bfloat16 = dtype("bfloat16")
    bfloat16x2 = dtype("bfloat16x2")
    # TF32 logical type (logical dtype sentinel backed by float32).
    tfloat32 = TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=1, torch_dtype=torch.float32)
    tfloat32x2 = TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=2, torch_dtype=torch.float32)
    tfloat32x4 = TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=4, torch_dtype=torch.float32)
    tfloat32x8 = TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=8, torch_dtype=torch.float32)
    tfloat32x16 = TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=16, torch_dtype=torch.float32)
    tfloat32x32 = TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=32, torch_dtype=torch.float32)
    tfloat32x64 = TaggedDType(TFLOAT32_TAG, _make_raw_dtype("float32"), lanes=64, torch_dtype=torch.float32)

_all_dtypes = [
    "bool",
    "short",
    "int",
    "uint",
    "long",
    "half",
    "float",
    "double",
    "int4",
    "int8",
    "int16",
    "int32",
    "int64",
    "int8x2",
    "int16x2",
    "int32x2",
    "int64x2",
    "int8x4",
    "int16x4",
    "int32x4",
    "int64x4",
    "int8x8",
    "int16x8",
    "int32x8",
    "int64x8",
    "int8x16",
    "int16x16",
    "int32x16",
    "int64x16",
    "int8x32",
    "int16x32",
    "int32x32",
    "int64x32",
    "int8x64",
    "int16x64",
    "int32x64",
    "int64x64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "uint8x2",
    "uint16x2",
    "uint32x2",
    "uint64x2",
    "uint8x4",
    "uint16x4",
    "uint32x4",
    "uint64x4",
    "uint8x8",
    "uint16x8",
    "uint32x8",
    "uint64x8",
    "uint8x16",
    "uint16x16",
    "uint32x16",
    "uint64x16",
    "uint8x32",
    "uint16x32",
    "uint32x32",
    "uint64x32",
    "uint8x64",
    "uint16x64",
    "uint32x64",
    "uint64x64",
    "float16",
    "float32",
    "float64",
    "float16x2",
    "float32x2",
    "float64x2",
    "float16x4",
    "float32x4",
    "float64x4",
    "float16x8",
    "float32x8",
    "float64x8",
    "float16x16",
    "float32x16",
    "float64x16",
    "float16x32",
    "float32x32",
    "float64x32",
    "float16x64",
    "float32x64",
    "float64x64",
    "float8_e3m4",
    "float8_e3m4x2",
    "float8_e3m4x4",
    "float8_e3m4x8",
    "float8_e3m4x16",
    "float8_e3m4x32",
    "float8_e3m4x64",
    "float8_e4m3",
    "float8_e4m3x2",
    "float8_e4m3x4",
    "float8_e4m3x8",
    "float8_e4m3x16",
    "float8_e4m3x32",
    "float8_e4m3x64",
    "float8_e4m3b11fnuz",
    "float8_e4m3b11fnuzx2",
    "float8_e4m3b11fnuzx4",
    "float8_e4m3b11fnuzx8",
    "float8_e4m3b11fnuzx16",
    "float8_e4m3b11fnuzx32",
    "float8_e4m3b11fnuzx64",
    "float8_e4m3fn",
    "float8_e4m3fnx2",
    "float8_e4m3fnx4",
    "float8_e4m3fnx8",
    "float8_e4m3fnx16",
    "float8_e4m3fnx32",
    "float8_e4m3fnx64",
    "float8_e4m3fnuz",
    "float8_e4m3fnuzx2",
    "float8_e4m3fnuzx4",
    "float8_e4m3fnuzx8",
    "float8_e4m3fnuzx16",
    "float8_e4m3fnuzx32",
    "float8_e4m3fnuzx64",
    "float8_e5m2",
    "float8_e5m2x2",
    "float8_e5m2x4",
    "float8_e5m2x8",
    "float8_e5m2x16",
    "float8_e5m2x32",
    "float8_e5m2x64",
    "float8_e5m2fnuz",
    "float8_e5m2fnuzx2",
    "float8_e5m2fnuzx4",
    "float8_e5m2fnuzx8",
    "float8_e5m2fnuzx16",
    "float8_e5m2fnuzx32",
    "float8_e5m2fnuzx64",
    "float8_e8m0fnu",
    "float8_e8m0fnux2",
    "float8_e8m0fnux4",
    "float8_e8m0fnux8",
    "float8_e8m0fnux16",
    "float8_e8m0fnux32",
    "float8_e8m0fnux64",
    "float6_e2m3fn",
    "float6_e2m3fnx2",
    "float6_e2m3fnx4",
    "float6_e2m3fnx8",
    "float6_e2m3fnx16",
    "float6_e2m3fnx32",
    "float6_e2m3fnx64",
    "float6_e3m2fn",
    "float6_e3m2fnx2",
    "float6_e3m2fnx4",
    "float6_e3m2fnx8",
    "float6_e3m2fnx16",
    "float6_e3m2fnx32",
    "float6_e3m2fnx64",
    "float4_e2m1fn",
    "float4_e2m1fnx2",
    "float4_e2m1fnx4",
    "float4_e2m1fnx8",
    "float4_e2m1fnx16",
    "float4_e2m1fnx32",
    "float4_e2m1fnx64",
    "float4_e2m1_unpacked",
    "bfloat16",
    "bfloat16x2",
    "tfloat32",
    "tfloat32x2",
    "tfloat32x4",
    "tfloat32x8",
    "tfloat32x16",
    "tfloat32x32",
    "tfloat32x64",
]

__all__ = list(_all_dtypes) + [
    "dtype",
    "TaggedDType",
    "AnyDType",
    "DTYPE_TAGS_ATTR",
    "TFLOAT32_TAG",
    "FLOAT4_E2M1_UNPACKED_TAG",
    "get_tvm_dtype",
    "split_storage_dtype_and_tag",
    "get_storage_dtype",
    "get_dtype_tag",
    "expr_dtype",
    "record_tensor_dtype_tag",
    "get_tensor_dtype_tag",
    "resolve_tensor_logical_dtype",
    "is_float4_e2m1fn",
    "is_float4_e2m1_unpacked",
    "is_float4",
    "is_f8f6f4_family",
    "validate_gemm_ab_dtypes",
]
