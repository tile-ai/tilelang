"""Tests for the FP4 E2M1 unpacked shared-memory dtype."""

import pytest
import tvm_ffi

import tilelang
import tilelang.testing
import tilelang.language as T
import tvm_tirx
from tilelang import _ffi_api
from tilelang.language.dtypes import (
    DTYPE_TAGS_ATTR,
    FLOAT4_E2M1_UNPACKED_TAG,
    TaggedDType,
    is_float4,
    is_float4_e2m1_unpacked,
    is_float4_e2m1fn,
    split_storage_dtype_and_tag,
)


def test_float4_e2m1_unpacked_dtype_properties():
    dt = T.float4_e2m1_unpacked
    assert isinstance(dt, TaggedDType)
    assert dt.bits == 8
    assert int(dt.type_code) == int(T.uint8.type_code)
    assert dt.storage_dtype == T.uint8
    assert dt.dtype_tag == FLOAT4_E2M1_UNPACKED_TAG
    assert str(dt) == "float4_e2m1_unpacked"
    assert dt.lanes == 1
    assert split_storage_dtype_and_tag(dt) == (T.uint8, FLOAT4_E2M1_UNPACKED_TAG)
    with pytest.raises(ValueError):
        dt.with_lanes(2)


def test_float4_e2m1_unpacked_tir_dtype_tag():
    from tilelang import language as T_lang

    @T_lang.prim_func
    def main():
        # IR-level tag only; runtime numeric conversion is intentionally absent.
        T_lang.evaluate(T_lang.float4_e2m1_unpacked(0.0))

    stmt = main.body[0]
    assert isinstance(stmt, tvm_tirx.ir.Evaluate)
    call = stmt.value
    assert isinstance(call, tvm_tirx.ir.Call)
    assert call.op == tvm_tirx.ir.Op.get("tl.cast")
    assert call.ty == tvm_tirx.ir.PrimType("uint8")
    assert call.attrs["tl.cast_dtype"] == FLOAT4_E2M1_UNPACKED_TAG

    @T_lang.prim_func
    def alloc_kernel():
        with T_lang.Kernel(1, threads=32):
            A_shared = T_lang.alloc_shared((32, 64), T_lang.float4_e2m1_unpacked)
            T_lang.clear(A_shared)

    kernel_roots = []

    def collect_kernel_root(node):
        if node.op == tvm_tirx.ir.Op.get("tl.kernel_root"):
            kernel_roots.append(node)

    tvm_ffi.structural_walk(alloc_kernel.body, (tvm_tirx.ir.RegionStmt, collect_kernel_root))
    assert len(kernel_roots) == 1
    dtype_tags = kernel_roots[0].attrs[DTYPE_TAGS_ATTR]
    alloc_vars = [v for v in dtype_tags if v.name == "A_shared"]
    assert len(alloc_vars) == 1
    assert alloc_vars[0].ty.dtype == T_lang.uint8
    assert dtype_tags[alloc_vars[0]] == FLOAT4_E2M1_UNPACKED_TAG


def test_float4_e2m1_unpacked_distinct_from_packed():
    packed = T.float4_e2m1fn
    unpacked = T.float4_e2m1_unpacked
    assert packed.bits == 4
    assert unpacked.bits == 8
    assert packed != unpacked


def test_float4_e2m1_unpacked_dtype_helpers():
    packed = T.float4_e2m1fn
    unpacked = T.float4_e2m1_unpacked
    assert packed.is_float4_e2m1fn()
    assert not packed.is_float4_e2m1_unpacked()
    assert packed.is_float4()
    assert unpacked.is_float4_e2m1_unpacked()
    assert not unpacked.is_float4_e2m1fn()
    assert unpacked.is_float4()
    assert T.float4_e2m1fnx2.is_float4()
    assert not hasattr(T, "float4_e2m1_unpackedx2")
    assert is_float4_e2m1fn(packed)
    assert is_float4_e2m1_unpacked(unpacked)
    assert is_float4("float4_e2m1fn")
    assert is_float4("float4_e2m1_unpacked")
    assert is_float4_e2m1_unpacked("float4_e2m1_unpacked")
    assert not is_float4(T.float16)
    assert not T.uint8.is_float4_e2m1_unpacked()
    assert not is_float4(T.uint8)


@tilelang.testing.requires_cuda
def test_float4_simt_copy_bans_packed_to_unpacked():
    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float4_e2m1fn),
    ):
        with T.Kernel(T.ceildiv(128, 64), T.ceildiv(64, 32), threads=128) as (bx, by):
            A_shared = T.alloc_shared((32, 64), T.float4_e2m1_unpacked)
            T.copy(A[by * 32, bx * 64], A_shared)

    with pytest.raises(RuntimeError, match="SIMT copy from packed global float4_e2m1fn"):
        tilelang.compile(main, target="cuda")


def _decode_tcgen05_formats(desc: int) -> tuple[int, int]:
    return (desc >> 7) & 0x7, (desc >> 10) & 0x7


@tilelang.testing.requires_cuda
def test_tcgen05_instr_desc_fp4_unpacked_x_fp8():
    fp4 = T.float4_e2m1_unpacked.dtype_tag
    fp8 = T.dtype("float8_e4m3fn")
    f32 = T.dtype("float32")
    desc = int(_ffi_api.get_tcgen5_instr_desc(128, 128, 32, fp4, fp8, f32, True, True, 1, 1))
    a_format, b_format = _decode_tcgen05_formats(desc)
    assert a_format == 5
    assert b_format == 0


@tilelang.testing.requires_cuda
def test_tcgen05_blockscaled_instr_desc_mxfp4_unpacked_x_mxfp8():
    fp4 = T.float4_e2m1_unpacked.dtype_tag
    fp8 = T.dtype("float8_e4m3fn")
    desc = int(_ffi_api.get_tcgen5_blockscaled_instr_desc(128, 128, fp4, fp8, True, True, 1, 1, 0, 0))
    a_format, b_format = _decode_tcgen05_formats(desc)
    assert a_format == 5
    assert b_format == 0
    assert (desc >> 23) & 0x1 == 1  # scale_format = E8M0


if __name__ == "__main__":
    test_float4_e2m1_unpacked_dtype_properties()
    test_float4_e2m1_unpacked_tir_dtype_tag()
    test_float4_e2m1_unpacked_distinct_from_packed()
    test_float4_e2m1_unpacked_dtype_helpers()
    print("ok")
