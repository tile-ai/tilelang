"""Torch host ranges and CANN tensor-shape reporting for Ascend kernel calls."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache, wraps
import logging
import struct
from typing import TYPE_CHECKING, Any, NamedTuple

import tvm_ffi
from tvm import tirx

from tilelang.env import env

if TYPE_CHECKING:
    from tvm.tirx import PrimFunc

logger = logging.getLogger(__name__)
_WARNED_UNSUPPORTED_DTYPES: set[Any] = set()

# Values mirrored from CANN's aprof_pub.h (`struct MsrofTensorData`,
# `MSPROF_GE_TENSOR_TYPE_*`, `MSPROF_GE_TENSOR_DATA_SHAPE_LEN`) and GE enums
# (`FORMAT_ND`, `DT_UNDEFINED`) so TileLang keeps no runtime dependency on CANN
# Python packages. C++ static_asserts in ascend_profiling.h verify ABI parity.
_GE_FORMAT_ND = 2  # GE Format::FORMAT_ND
_GE_DTYPE_UNDEFINED = 28  # GE DataType::DT_UNDEFINED
_TENSOR_TYPE_INPUT = 0  # MSPROF_GE_TENSOR_TYPE_INPUT
_TENSOR_TYPE_OUTPUT = 1  # MSPROF_GE_TENSOR_TYPE_OUTPUT
_MAX_SHAPE_DIMS = 8  # MSPROF_GE_TENSOR_DATA_SHAPE_LEN
_MAX_UINT32 = 0xFFFFFFFF
_TENSOR_STRUCT = struct.Struct(f"<3I{_MAX_SHAPE_DIMS}I")

# Matches CANN GeDataType enum values (msprof ge_enum_constant.py).
_TORCH_TO_GE_DTYPE_NAMES: dict[str, int] = {
    "float32": 0,
    "float16": 1,
    "int8": 2,
    "int32": 3,
    "uint8": 4,
    "int16": 6,
    "uint16": 7,
    "uint32": 8,
    "int64": 9,
    "uint64": 10,
    "float64": 11,
    "bool": 12,
    "complex64": 16,
    "complex128": 17,
    "bfloat16": 27,
    "int4": 29,
    "complex32": 33,
    "float8_e5m2": 35,
    "float8_e4m3fn": 36,
    "float8_e8m0fnu": 37,
    "float4_e2m1fn_x2": 40,
}


class _NativeProfileHooks(NamedTuple):
    begin: Callable[[bool], None]
    has_pending: Callable[[], bool]
    finish: Callable[[bytes], None]
    abort: Callable[[], None]


def _is_profile_enabled() -> bool:
    return str(env.TILELANG_ASCEND_PROFILE).strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=1)
def _get_torch_dtype_map() -> dict[Any, int]:
    import torch

    return {dt: ge_dtype for attr, ge_dtype in _TORCH_TO_GE_DTYPE_NAMES.items() if (dt := getattr(torch, attr, None)) is not None}


@lru_cache(maxsize=1)
def _get_native_hooks() -> _NativeProfileHooks | None:
    fns = [
        tvm_ffi.get_global_func(f"tl.ascend.{name}_launch_profile", allow_missing=True)
        for name in ("begin", "has_pending", "finish", "abort")
    ]
    return _NativeProfileHooks(*fns) if all(fns) else None


@lru_cache(maxsize=1)
def _get_npu_helpers() -> tuple[Callable[[], bool] | None, Callable[[Any], int] | None]:
    import torch

    npu = getattr(torch, "npu", None)
    if npu is None:
        return None, None
    get_npu_format = None
    try:
        import torch_npu

        get_npu_format = getattr(torch_npu, "get_npu_format", None)
    except (ImportError, OSError):
        pass
    return getattr(npu, "is_current_stream_capturing", None), get_npu_format


def _analyze_prim_func_io(prim_func: PrimFunc) -> tuple[frozenset[int], frozenset[int]]:
    """Infer read and written tensor parameter indices from an unlowered PrimFunc."""
    buffer_map = prim_func.buffer_map
    # Match Vars by C++ identity (`same_as`) because `tirx.Var.__eq__` returns a PrimExpr.
    tracked_vars: list[tuple[Any, int]] = []
    tensor_params: list[int] = []
    for idx, param in enumerate(prim_func.params):
        if param in buffer_map:
            tensor_params.append(idx)
            data = buffer_map[param].data
            tracked_vars.append((data, idx))
            if not data.same_as(param):
                tracked_vars.append((param, idx))
    if not tensor_params:
        return frozenset(), frozenset()

    read_indices: set[int] = set()
    written_indices: set[int] = set()
    all_loads: list[Any] = []
    wrapped_loads: list[Any] = []

    def _record_access(var: Any, mask: int | Any) -> None:
        idx = next((i for tv, i in tracked_vars if tv.same_as(var)), None)
        if idx is None:
            return
        mask_val = mask if isinstance(mask, int) else (int(mask.value) if isinstance(mask, tirx.IntImm) else 3)
        if mask_val & 1:
            read_indices.add(idx)
        if mask_val & 2:
            written_indices.add(idx)

    def _visit(node: Any) -> None:
        if isinstance(node, tirx.BufferLoad):
            all_loads.append(node)
        elif isinstance(node, tirx.BufferStore):
            _record_access(node.buffer.data, 2)
        elif isinstance(node, tirx.Call):
            op_name = getattr(node.op, "name", None)
            if op_name == "tl.region" and len(node.args) >= 2 and isinstance(node.args[0], tirx.BufferLoad):
                wrapped_loads.append(node.args[0])
                _record_access(node.args[0].buffer.data, node.args[1])
            elif op_name == "tir.tvm_access_ptr" and len(node.args) >= 5:
                _record_access(node.args[1], node.args[4])
            elif op_name == "tir.address_of" and len(node.args) == 1 and isinstance(node.args[0], tirx.BufferLoad):
                wrapped_loads.append(node.args[0])
                _record_access(node.args[0].buffer.data, 3)

    tirx.stmt_functor.post_order_visit(prim_func.body, _visit)
    for load in all_loads:
        if not any(load.same_as(w) for w in wrapped_loads):
            _record_access(load.buffer.data, 1)

    if not read_indices and not written_indices:
        return frozenset(tensor_params), frozenset()
    return frozenset(read_indices), frozenset(written_indices)


def _split_io_tensors(
    args: tuple[Any, ...],
    result: Any,
    read_indices: frozenset[int],
    written_indices: frozenset[int],
    tensor_type: type,
) -> tuple[list[Any], list[Any]]:
    if isinstance(result, tensor_type):
        outputs = [result]
    elif isinstance(result, (list, tuple)):
        outputs = [item for item in result if isinstance(item, tensor_type)]
    else:
        outputs = []
    if outputs:
        return [arg for arg in args if isinstance(arg, tensor_type)], outputs

    # Caller-provided outputs (out_idx=None): classify args using PrimFunc I/O.
    inputs: list[Any] = []
    for idx, arg in enumerate(args):
        if not isinstance(arg, tensor_type):
            continue
        if idx in read_indices or idx not in written_indices:
            inputs.append(arg)
        if idx in written_indices:
            outputs.append(arg)
    return inputs, outputs


def _pack_tensor_infos(
    inputs: list[Any],
    outputs: list[Any],
    dtype_map: dict[Any, int],
    get_npu_format: Callable[[Any], int] | None,
) -> bytes:
    parts: list[bytes] = []
    for tensor_type, tensors in ((_TENSOR_TYPE_INPUT, inputs), (_TENSOR_TYPE_OUTPUT, outputs)):
        for tensor in tensors:
            fmt = _GE_FORMAT_ND
            if get_npu_format is not None and tensor.device.type == "npu":
                try:
                    fmt = int(get_npu_format(tensor))
                except Exception:
                    fmt = _GE_FORMAT_ND
            dtype_id = dtype_map.get(tensor.dtype)
            if dtype_id is None:
                if tensor.dtype not in _WARNED_UNSUPPORTED_DTYPES:
                    _WARNED_UNSUPPORTED_DTYPES.add(tensor.dtype)
                    logger.warning(
                        "Ascend profiling does not have a CANN GeDataType mapping for %s; reporting DT_UNDEFINED while preserving tensor shape.",
                        tensor.dtype,
                    )
                dtype_id = _GE_DTYPE_UNDEFINED
            dims = [min(max(int(d), 0), _MAX_UINT32) for d in tensor.shape[:_MAX_SHAPE_DIMS]]
            dims.extend([0] * (_MAX_SHAPE_DIMS - len(dims)))
            parts.append(_TENSOR_STRUCT.pack(tensor_type, fmt, dtype_id, *dims))
    return b"".join(parts)


def maybe_wrap_host_profile(func: Callable[..., Any], prim_func: PrimFunc) -> Callable[..., Any]:
    """Optionally wrap an Ascend callable for Torch host ranges and CANN shape reporting.

    Resolved once when the callable is created. When ``TILELANG_ASCEND_PROFILE``
    is disabled (default) or ``global_symbol`` is absent, ``func`` is returned
    unchanged so eager and ACLGraph inference incur zero wrapper overhead.
    """
    if not _is_profile_enabled():
        return func

    attrs = prim_func.attrs
    kernel_name = attrs.get("global_symbol") if attrs is not None else None
    if kernel_name is None:
        return func

    from torch.profiler import record_function

    range_name = f"tilelang::{kernel_name}"
    native_hooks = _get_native_hooks()
    if native_hooks is None:

        @wraps(func)
        def profiled_range_only(*args, **kwargs):
            with record_function(range_name):
                return func(*args, **kwargs)

        return profiled_range_only

    import torch

    tensor_cls = torch.Tensor
    dtype_map = _get_torch_dtype_map()
    is_capturing, get_npu_format = _get_npu_helpers()
    read_indices, written_indices = _analyze_prim_func_io(prim_func)

    @wraps(func)
    def profiled_func(*args, **kwargs):
        native_hooks.begin(bool(is_capturing is not None and is_capturing()))
        finished = False
        try:
            with record_function(range_name):
                result = func(*args, **kwargs)
            if native_hooks.has_pending():
                inputs, outputs = _split_io_tensors(args, result, read_indices, written_indices, tensor_cls)
                native_hooks.finish(_pack_tensor_infos(inputs, outputs, dtype_map, get_npu_format))
                finished = True
            return result
        finally:
            if not finished:
                native_hooks.abort()

    return profiled_func
