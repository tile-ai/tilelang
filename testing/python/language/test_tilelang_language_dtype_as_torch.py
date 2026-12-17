import pytest
import torch
import tvm_ffi
import tvm_tirx

import tilelang.language as T
from tilelang.language.dtypes import dtype as tl_dtype, resolve_torch_storage_dtype


def test_import_does_not_monkey_patch_tvm_ffi_dtype_or_tensor_type():
    """TileLang extends dtypes via subclassing and never mutates upstream classes."""
    assert issubclass(tl_dtype, tvm_ffi.dtype)
    assert isinstance(T.float32, tl_dtype)
    assert isinstance(T.float32, tvm_ffi.dtype)
    assert isinstance(T.float32.with_lanes(4), tl_dtype)
    assert not hasattr(tvm_ffi.dtype, "as_torch")
    assert not hasattr(tvm_ffi.dtype, "bytes")
    assert not hasattr(tvm_ffi.dtype, "is_float4")
    assert "strides" not in tvm_tirx.tirx.TensorType.__expr_properties__
    assert T.float32("1.5").value == 1.5
    assert T.int32("42").value == 42


@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"),
    reason="PyTorch float4_e2m1fn_x2 dtype is unavailable",
)
def test_float4_e2m1fnx2_as_torch_uses_storage_dtype_name():
    assert T.float4_e2m1fnx2.as_torch() is torch.float4_e2m1fn_x2
    assert T.float4_e2m1fn.as_torch() is torch.float4_e2m1fn_x2


def test_resolve_torch_storage_dtype_round_trips_through_torch():
    assert resolve_torch_storage_dtype(T.float16) == T.float16
    assert resolve_torch_storage_dtype(T.int4) == T.int8
    assert resolve_torch_storage_dtype(T.dtype("uint4")) == T.uint8

    expected_fp4 = T.float4_e2m1fnx2 if hasattr(torch, "float4_e2m1fn_x2") else T.int8
    assert resolve_torch_storage_dtype(T.float4_e2m1fn) == expected_fp4
