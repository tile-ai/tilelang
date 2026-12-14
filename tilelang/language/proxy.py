"""Buffer/Tensor proxy in TileLang."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

from typing_extensions import Self
import tvm_ffi
from tvm_tirx import ir, tirx
from tvm_tirx.ir import Expr, Var
from tvm_tirx.script.ir_builder import IRBuilder, tirx as T_ib
from tvm_tirx.tirx.layout import Axis, Iter, TileLayout

from tilelang._typing import DType, ShapeType
from tilelang.jit.exceptions import JITNoBuilderError
from tilelang.language import dtypes as _dtypes
from tilelang.utils import deprecated


def _tensor_strides_property(ty: tirx.TensorType, expr: Expr) -> list[Any]:
    del expr
    layout = getattr(ty, "layout", None)
    if isinstance(layout, TileLayout) and len(layout.shard) == len(ty.shape):
        return [it.stride for it in layout.shard]
    return []


def _tensor_elem_offset_property(ty: tirx.TensorType, expr: Expr) -> Any:
    del expr
    layout = getattr(ty, "layout", None)
    if isinstance(layout, TileLayout) and layout.offset and Axis.m in layout.offset:
        return layout.offset[Axis.m]
    return ir.IntImm("int32", 0)


if "strides" not in tirx.TensorType.__expr_properties__:
    tirx.TensorType.__expr_properties__["strides"] = _tensor_strides_property
if "elem_offset" not in tirx.TensorType.__expr_properties__:
    tirx.TensorType.__expr_properties__["elem_offset"] = _tensor_elem_offset_property


def _is_dtype_arg(obj: Any) -> bool:
    return isinstance(obj, (str, _dtypes.dtype, _dtypes.TaggedDType)) or obj is ptr


def _make_tile_layout(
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


def _infer_scope_from_data(data: Any) -> Any:
    if tirx.is_tensor_var(data):
        return data.scope()
    ty = getattr(data, "ty", None)
    if isinstance(ty, ir.PtrType):
        return ty.scope
    return None


def match_buffer(
    param_or_ptr: Var | Expr,
    shape: ShapeType,
    dtype: DType = "float32",
    strides: Sequence[Any] | None = None,
    elem_offset: Any = None,
    scope: Any = None,
    align: int = 0,
    offset_factor: int = 0,
    buffer_type: str = "",
    axis_separators=None,
    name: str | None = None,
) -> Var:
    """Bind a function parameter or pointer expression as a TIRx TensorVar.

    If *param_or_ptr* is a placeholder handle parameter of the active
    :class:`Builder`, upgrades that function parameter in-place to a
    ``TensorVar`` (no ``buffer_map`` exists in ``tvm-tirx``). Otherwise emits
    ``T.decl_tensor`` inside the active ``IRBuilder`` to create an aliasing
    tensor view.
    """
    dtype = _normalize_tensor_dtype(dtype)
    storage_dtype, tag = _dtypes.split_storage_dtype_and_tag(dtype)
    layout = _make_tile_layout(shape, strides, elem_offset)
    if scope is None:
        scope = _infer_scope_from_data(param_or_ptr) or "global"
    tensor_ty = tirx.TensorType(shape, storage_dtype, scope=scope, align=align or 0, layout=layout)

    from tilelang.language.eager.builder import Builder

    builder = Builder.current()
    if (
        builder is not None
        and isinstance(param_or_ptr, Var)
        and not tirx.is_tensor_var(param_or_ptr)
        and builder.is_function_param(param_or_ptr)
    ):
        tv = ir.Var(name or param_or_ptr.name or "v", tensor_ty)
        builder.register_param_replacement(param_or_ptr, tv)
        _dtypes.record_tensor_dtype_tag(tv, tag, is_param=True)
        return tv

    if IRBuilder.is_in_scope():
        ptr_expr = param_or_ptr.data if tirx.is_tensor_var(param_or_ptr) else param_or_ptr
        tv = T_ib.bind_(T_ib.decl_tensor(ptr_expr, ty_args=[tensor_ty]), name=name)
        _dtypes.record_tensor_dtype_tag(tv, tag)
        return tv

    tv = ir.Var(name or "v", tensor_ty)
    _dtypes.record_tensor_dtype_tag(tv, tag, is_param=True)
    return tv


def _make_buffer_var(
    shape: ShapeType,
    dtype: DType = _dtypes.float32,
    data=None,
    strides=None,
    elem_offset=None,
    scope: Any = "global",
    align: int = 0,
    offset_factor: int = 0,
    buffer_type: str = "",
    axis_separators=None,
) -> Var:
    """Create a TIRx TensorVar descriptor or aliasing view (when *data* is provided)."""
    storage_dtype, tag = _dtypes.split_storage_dtype_and_tag(dtype)
    layout = _make_tile_layout(shape, strides, elem_offset)
    tensor_ty = tirx.TensorType(shape, storage_dtype, scope=scope, align=align or 0, layout=layout)

    if data is not None and IRBuilder.is_in_scope():
        ptr_expr = data.data if tirx.is_tensor_var(data) else data
        tv = T_ib.bind_(T_ib.decl_tensor(ptr_expr, ty_args=[tensor_ty]))
        _dtypes.record_tensor_dtype_tag(tv, tag)
        return tv

    tv = ir.Var("v", tensor_ty)
    if tag is not None:
        # Prototype tensor descriptor (e.g. parameter annotation `A: T.Tensor(...)`):
        # carry the Scheme A tag on the Python wrapper without registering the
        # temporary prototype Var into the active Builder's `tl.dtype_tags`.
        tv._tl_dtype_tag = tag
    return tv


class BufferProxy:
    """Buffer proxy class for constructing TIRx TensorVar descriptors/views."""

    # Index via T.Buffer(...)
    @deprecated("T.Buffer(...)", "T.Tensor(...)")
    def __call__(
        self,
        shape: ShapeType,
        dtype: DType = _dtypes.float32,
        data=None,
        strides=None,
        elem_offset=None,
        scope=None,
        align=0,
        offset_factor=0,
        buffer_type="",
        axis_separators=None,
    ) -> Var:
        if scope is None:
            scope = _infer_scope_from_data(data) if data is not None else "global"
            if scope is None:
                scope = "global"
        return _make_buffer_var(
            shape,
            dtype=dtype,
            data=data,
            strides=strides,
            elem_offset=elem_offset,
            scope=scope,
            align=align,
            offset_factor=offset_factor,
            buffer_type=buffer_type,
            axis_separators=axis_separators,
        )

    # Index via T.Buffer[...]
    @deprecated("T.Buffer[...]", "T.Tensor(...)")
    def __getitem__(self, keys) -> Var:
        if not isinstance(keys, tuple):
            return self(keys)
        if len(keys) >= 2 and not _is_dtype_arg(keys[1]):
            return self(keys)
        return self(*keys)  # type: ignore[attr-defined] # pylint: disable=no-member

    def from_ptr(self, pointer_var: Var, shape: ShapeType, dtype: DType = "float32", strides: tuple[Expr, ...] | None = None) -> Var:
        """Create a tensor view from a pointer, shape, and data type."""
        return match_buffer(pointer_var, shape, dtype=dtype, strides=strides)


def _normalize_tensor_dtype(dtype: DType) -> DType:
    # `T.Tensor(..., T.ptr)` is a frontend-only marker for pointer tables.
    # Keep the runtime ABI as int64 storage and rely on T.make_tensor(...)
    # to reinterpret loaded addresses back into typed pointers as needed.
    if dtype is ptr:
        return _dtypes.int64
    return dtype


class BaseTensorProxy:
    """Base proxy class for tensor types with configurable defaults.

    This class serves as a foundation for different tensor proxy types, providing
    customizable default values for scope, alignment, and offset factors. It implements
    the core functionality for creating TIRx TensorVars with specific memory configurations.
    """

    default_scope = "global"
    default_align = 0
    default_offset_factor = 0

    def __call__(
        self,
        shape: ShapeType,
        dtype: DType = "float32",
        data=None,
        strides=None,
        elem_offset=None,
        scope=None,  # Changed to None to use class default (or data's scope)
        align=None,
        offset_factor=None,
        buffer_type="",
        axis_separators=None,
    ) -> Var:
        dtype = _normalize_tensor_dtype(dtype)
        if scope is None and data is not None:
            scope = _infer_scope_from_data(data)
        scope = scope or self.default_scope
        align = align or self.default_align
        offset_factor = offset_factor or self.default_offset_factor
        return _make_buffer_var(
            shape,
            dtype=dtype,
            data=data,
            strides=strides,
            elem_offset=elem_offset,
            scope=scope,
            align=align,
            offset_factor=offset_factor,
            buffer_type=buffer_type,
            axis_separators=axis_separators,
        )

    def __getitem__(self, keys) -> Var:
        assert isinstance(keys, tuple)
        # Single argument (the shape)
        if all(not isinstance(s, (tuple, list)) and not _is_dtype_arg(s) for s in keys):
            keys = (keys,)
        return self(*keys)

    def from_ptr(self, pointer_var: Var, shape: ShapeType, dtype: DType = "float32", strides: tuple[Expr, ...] | None = None) -> Var:
        """Create a tensor view from a pointer, shape, and data type."""
        dtype = _normalize_tensor_dtype(dtype)
        inferred_scope = _infer_scope_from_data(pointer_var) or self.default_scope
        return match_buffer(pointer_var, shape, dtype=dtype, strides=strides, scope=inferred_scope)


class TensorProxy(BaseTensorProxy):
    """Main tensor proxy class for global scope buffers.

    This class implements the default tensor proxy with global memory scope,
    the tensor should be by default contiguous.
    """

    def __call__(self, shape: ShapeType | Expr | int, dtype: DType = "float32", data=None, scope=None) -> Var:
        # Imported lazily: `tilelang.language.eager` pulls in the builder, which
        # imports this module transitively.
        from tilelang.language.eager.utils import construct_strides

        if isinstance(shape, (int, Expr)):
            shape = (shape,)
        return super().__call__(shape, dtype=dtype, strides=construct_strides(shape), data=data, scope=scope)


class StridedTensorProxy(BaseTensorProxy):
    """Main tensor proxy class for global scope buffers, with strides supported.

    This class implements the default tensor proxy with global memory scope, with the stride information required.
    """

    def __call__(self, shape: ShapeType, strides: tuple[Any], dtype: DType = "float32", scope=None, *, data=None) -> Var:
        if len(shape) != len(strides):
            raise ValueError("Invalid shape/strides' dimensions")
        return super().__call__(shape, dtype=dtype, data=data, strides=strides, scope=scope)


class FragmentBufferProxy(BaseTensorProxy):
    """Proxy class for fragment memory buffers."""

    default_scope = "local.fragment"


class SharedBufferProxy(BaseTensorProxy):
    """Proxy class for shared memory buffers."""

    default_scope = "shared.dyn"


class LocalBufferProxy(BaseTensorProxy):
    """Proxy class for local memory buffers."""

    default_scope = "local"


Buffer = BufferProxy()  # pylint: disable=invalid-name
# Tensor is an alias for Buffer
# Because when user do jit compile, the input and output will
# be mapped with torch.Tensor.
if TYPE_CHECKING:

    class BaseTensor:
        def __class_getitem__(cls, key):
            return cls

        def __getitem__(self, key) -> Any: ...

        def __setitem__(self, key, value) -> None: ...

        def __init__(
            self,
            shape: ShapeType,
            dtype: DType = "float32",
            data=None,
            strides=None,
            elem_offset=None,
            scope=None,
            align=None,
            offset_factor=None,
            buffer_type="",
            axis_separators=None,
        ): ...

        @classmethod
        def from_ptr(
            cls, pointer_var: Var, shape: ShapeType, dtype: DType = "float32", strides: tuple[Expr, ...] | None = None
        ) -> Self: ...

    class Tensor(BaseTensor): ...

    class StridedTensor(BaseTensor): ...

    class FragmentBuffer(BaseTensor): ...

    class SharedBuffer(BaseTensor): ...

    class LocalBuffer(BaseTensor): ...
else:
    Tensor = TensorProxy()  # pylint: disable=invalid-name
    StridedTensor = StridedTensorProxy()  # pylint: disable=invalid-name
    FragmentBuffer = FragmentBufferProxy()  # pylint: disable=invalid-name
    SharedBuffer = SharedBufferProxy()  # pylint: disable=invalid-name
    LocalBuffer = LocalBufferProxy()  # pylint: disable=invalid-name


def ptr(dtype: DType | None = None, storage_scope: str = "global", *, is_size_var: bool = False) -> Var:
    """Create a TIRx var that represents a pointer.

    Parameters
    ----------
    dtype : DType | None
        The element data type of the pointer (None for ``void*``).
    storage_scope : str
        The storage scope of the pointer.
    is_size_var : bool
        Kept for signature compatibility.

    Returns
    -------
    Var
        The new pointer ``ir.Var`` with ``PtrType``.
    """
    dtype_str = str(_dtypes.get_storage_dtype(dtype)) if dtype is not None else None
    return T_ib.handle(dtype=dtype_str, storage_scope=storage_scope)


def _get_pointer_type_annotation(value: object) -> ir.PtrType | None:
    ty = getattr(value, "ty", None)
    if isinstance(ty, ir.PtrType):
        return ty
    return None


def _materialize_pointer_from_addr(addr: Expr, dtype: DType, storage_scope: str = "global") -> Var:
    from tilelang.language.eager.builder import Builder

    builder = Builder.current()
    if builder is None:
        raise JITNoBuilderError("T.make_tensor() can only be used inside @tilelang.jit or @T.prim_func context. No Builder is available.")

    storage_dtype = _dtypes.get_storage_dtype(dtype)
    ptr_type = ir.PtrType(ir.PrimType(storage_dtype), storage_scope)
    addr_ty = getattr(addr, "ty", None)
    if isinstance(addr_ty, ir.PtrType) and tvm_ffi.structural_equal(addr_ty, ptr_type):
        value = addr
    else:
        value = tirx.reinterpret(addr, ty=ptr_type)
    return T_ib.bind_(value, ty=ptr_type)


def make_tensor_from_addr(
    addr: Expr,
    shape: ShapeType,
    dtype: DType = "float32",
    strides: tuple[Expr, ...] | None = None,
    storage_scope: str = "global",
) -> Var:
    from tilelang.language.eager.builder import Builder

    if Builder.current() is None:
        raise JITNoBuilderError(
            "T.make_tensor_from_addr() can only be used inside @tilelang.jit or @T.prim_func context. No Builder is available."
        )

    dtype = _normalize_tensor_dtype(dtype)
    pointer_var = _materialize_pointer_from_addr(addr, dtype, storage_scope)
    return _make_buffer_var(shape, dtype=dtype, data=pointer_var, strides=strides, scope=storage_scope)


def make_tensor(ptr: Var | Expr, shape: ShapeType, dtype: DType = "float32", strides: tuple[Expr, ...] | None = None) -> Var:
    from tilelang.language.eager.builder import Builder

    if Builder.current() is None:
        raise JITNoBuilderError("T.make_tensor() can only be used inside @tilelang.jit or @T.prim_func context. No Builder is available.")

    dtype = _normalize_tensor_dtype(dtype)
    if isinstance(ptr, Var) and (isinstance(getattr(ptr, "ty", None), ir.PtrType) or tirx.is_tensor_var(ptr)):
        return Tensor.from_ptr(ptr, shape, dtype, strides)

    ptr_type = _get_pointer_type_annotation(ptr)
    storage_scope = str(ptr_type.scope) if ptr_type is not None and ptr_type.scope is not None else "global"
    return make_tensor_from_addr(ptr, shape, dtype=dtype, strides=strides, storage_scope=storage_scope)
