"""The profiler and convert to torch utils"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import tvm_ffi
import tvm_tirx as tvm
from tvm_tirx import ir, tirx
from tvm_tirx.ir import Expr, IntImm, PrimType, PtrType, Var
import tilelang.language as T


def _extract_dim(dim) -> int | Var | Expr:
    if isinstance(dim, IntImm):
        return int(dim.value)
    if isinstance(dim, int):
        return dim
    if isinstance(dim, (Var, Expr)):
        return dim
    raise ValueError(f"Unsupported dimension type: {type(dim)} {dim}")


def _extract_strides(tensor_var: Var) -> list[int | Var | Expr] | None:
    ty = getattr(tensor_var, "ty", None)
    layout = getattr(ty, "layout", None) if ty is not None else None
    if layout is None:
        return None
    if isinstance(layout, tirx.TileLayout) and len(layout.shard) == len(tensor_var.shape):
        return [_extract_dim(it.stride) for it in layout.shard]
    return None


@dataclass
class KernelParam:
    """
    Represents parameters for a kernel operation, storing dtype and shape information.
    Used to describe tensor or scalar parameters in TVM/PyTorch interop.
    """

    # Use tvm_ffi.dtype directly instead of torch.dtype to support more data types
    # such as float8_e4m3, float8_e5m2, float4_e2m1fn, etc.
    dtype: tvm_ffi.dtype  # Data type (supports all TVM/DLPack types)
    shape: list[int | Var | Expr]  # List of dimensions, can be integers or TVM expressions
    strides: list[int | Var | Expr] | None = None
    dtype_tag: str | None = None  # Scheme A logical dtype tag (e.g., "tfloat32", "float4_e2m1_unpacked")

    @classmethod
    def from_tensor_var(cls, tensor_var: Var, *, dtype_tag: str | None = None):
        """
        Creates a KernelParam instance from a TIRx TensorVar (Var with TensorType).

        Args:
            tensor_var: TIRx Var with TensorType containing dtype, shape, and optional layout.
            dtype_tag: Optional Scheme A logical dtype tag from ``tl.dtype_tags``.

        Returns:
            KernelParam instance with dtype, shape, optional strides, and optional dtype_tag.
        """
        dtype = tensor_var.dtype
        shape = [_extract_dim(s) for s in tensor_var.shape]
        strides = _extract_strides(tensor_var)
        return cls(dtype, shape, strides=strides, dtype_tag=dtype_tag)

    @classmethod
    def from_buffer(cls, tensor_var: Var, *, dtype_tag: str | None = None):
        """Alias for :meth:`from_tensor_var` for backwards compatibility."""
        return cls.from_tensor_var(tensor_var, dtype_tag=dtype_tag)

    @classmethod
    def from_var(cls, var: Var):
        """
        Creates a KernelParam instance from a TVM scalar/pointer Variable object.

        Args:
            var: TIRx Var object containing type information

        Returns:
            KernelParam instance representing a scalar (empty shape)
        """
        if tirx.is_tensor_var(var):
            return cls.from_tensor_var(var)
        ty = var.ty
        if isinstance(ty, PrimType):
            dtype = ty.dtype
        elif isinstance(ty, PtrType):
            dtype = tvm_ffi.dtype("handle")
        else:
            dtype = tvm_ffi.dtype("handle")
        return cls(dtype, [])

    def is_scalar(self) -> bool:
        """
        Checks if the parameter represents a scalar value.

        Returns:
            bool: True if parameter has no dimensions (empty shape), False otherwise
        """
        return len(self.shape) == 0

    def is_unsigned(self) -> bool:
        """
        Checks if the parameter represents an unsigned integer type.

        Returns:
            bool: True if parameter is an unsigned integer type, False otherwise
        """
        dtype_str = str(self.dtype)
        if dtype_str.startswith("torch."):
            dtype_str = dtype_str[6:]
        return dtype_str.startswith("uint")

    def is_float8(self) -> bool:
        """
        Checks if the parameter represents a float8 type.

        Returns:
            bool: True if parameter is a float8 type, False otherwise
        """
        dtype_str = str(self.dtype)
        if dtype_str.startswith("torch."):
            dtype_str = dtype_str[6:]
        return dtype_str.startswith("float8")

    def is_float4(self) -> bool:
        """
        Checks if the parameter represents a float4 type.

        Returns:
            bool: True if parameter is a float4 type, False otherwise
        """
        if self.dtype_tag == "float4_e2m1_unpacked":
            return True
        dtype_str = str(self.dtype)
        if dtype_str.startswith("torch."):
            dtype_str = dtype_str[6:]
        return dtype_str.startswith("float4")

    def is_boolean(self) -> bool:
        """
        Checks if the parameter represents a boolean type.

        Returns:
            bool: True if parameter is a boolean type, False otherwise
        """
        dtype_str = str(self.dtype)
        if dtype_str.startswith("torch."):
            dtype_str = dtype_str[6:]
        return dtype_str.startswith("bool")

    def torch_dtype(self) -> torch.dtype:
        """
        Converts the TVM DataType to PyTorch dtype.

        This method is used when creating PyTorch tensors from KernelParam,
        as PyTorch's tensor creation functions require torch.dtype.

        Returns:
            torch.dtype: Corresponding PyTorch dtype

        Example:
            >>> param = KernelParam.from_buffer(buffer)
            >>> tensor = torch.empty(shape, dtype=param.torch_dtype())
        """
        return T.dtype(self.dtype).as_torch()

    def tilelang_dtype(self) -> T.dtype:
        """
        Converts the TVM DataType to TileLang dtype.

        Returns:
            T.dtype: Corresponding TileLang dtype
        """
        return T.dtype(self.dtype)


@dataclass
class CompiledArtifact:
    """
    Represents a compiled kernel artifact containing both host and device code.
    Stores all necessary components for kernel execution in the TVM runtime.
    """

    host_mod: tvm.IRModule  # Host-side TVM IR module for managing kernel execution
    device_mod: tvm.IRModule  # Device-side TVM IR module containing the actual kernel code
    params: list[KernelParam]  # List of parameters (tensors/scalars) used by the kernel
    kernel_source: str  # Raw source code of the generated kernel
    rt_mod: tvm_ffi.Module | None = None  # Runtime module for execution, may be lazily initialized
    target: tvm.target.Target | None = None  # Normalized device target used for lowering
    target_host: tvm.target.Target | None = None  # Normalized host target used for host codegen/export


def dump_kernel_params(params: list[KernelParam]) -> str:
    """Serialize kernel parameters to JSON text.

    Uses TVM's JSON reflection (``tvm_tirx.ir.save_json``) so symbolic shape
    expressions round-trip, including shared ``Var`` identity across params.
    The result contains only IR node data and can be loaded without executing
    any code, unlike a pickle.
    """
    records = []
    for param in params:
        record = {"dtype": str(param.dtype), "shape": list(param.shape)}
        if param.strides is not None:
            record["strides"] = list(param.strides)
        if param.dtype_tag is not None:
            record["dtype_tag"] = param.dtype_tag
        records.append(record)
    return ir.save_json(tvm_ffi.convert(records))


def load_kernel_params(text: str) -> list[KernelParam]:
    """Reconstruct kernel parameters written by :func:`dump_kernel_params`."""
    params = []
    for record in ir.load_json(text):
        dtype = tvm_ffi.dtype(str(record["dtype"]))
        shape = [dim if isinstance(dim, Expr) else int(dim) for dim in record["shape"]]
        strides = None
        if "strides" in record and record["strides"] is not None:
            strides = [dim if isinstance(dim, Expr) else int(dim) for dim in record["strides"]]
        dtype_tag = str(record["dtype_tag"]) if "dtype_tag" in record and record["dtype_tag"] is not None else None
        params.append(KernelParam(dtype, shape, strides=strides, dtype_tag=dtype_tag))
    return params
