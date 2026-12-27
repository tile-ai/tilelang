"""Runtime regression for 32-byte alignment between physical UB versions."""

import pytest
import torch
import torch_npu  # noqa: F401

import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang.layout import make_ascend_nz_layout


@tilelang.jit(target="ascend")
def kernel_builder():
    @T.prim_func
    def kernel(OUT: T.Tensor((8, 4), "uint16")):
        with T.Kernel(1):
            # One logical version is 8 uint16 values = 16 bytes. Physical
            # versions must nevertheless begin at 32-byte-aligned addresses.
            ub = T.alloc_shared((4, 2), "uint16")
            T.annotate_buffer_versions({ub: 2})
            for w in T.serial(2):
                for i in T.serial(4):
                    for j in T.serial(2):
                        ub[i, j] = T.uint16(1)
                T.copy(ub[:, :], OUT[w * 4, 0])

    return kernel


def test_multibuffer_copy_uses_32byte_aligned_version_stride():
    kernel = kernel_builder()

    out = torch.zeros((8, 4), dtype=torch.int16, device="npu").view(torch.uint16)
    kernel(out)
    torch.npu.synchronize()
    expected = torch.zeros((8, 4), dtype=torch.int16, device="npu")
    expected[:, :2] = 1
    assert torch.equal(out.view(torch.int16), expected)


@tilelang.jit(target="ascend")
def dtype_view_kernel_builder():
    @T.prim_func
    def kernel(A: T.Tensor((8,), "uint16"), OUT: T.Tensor((16,), "uint8")):
        with T.Kernel(1):
            # One logical version is 4 uint16 = 8 bytes. A uint8 view aliases the
            # same storage with a different element dtype; both must resolve to
            # the same 32-byte-aligned physical version slot.
            ub = T.alloc_shared((4,), "uint16")
            v8 = T.view(ub, (8,), dtype="uint8")
            T.annotate_buffer_versions({ub: 2})
            for w in T.serial(2):
                for i in T.serial(8):
                    v8[i] = T.uint8(0)
                for i in T.serial(4):
                    ub[i] = A[w * 4 + i]
                T.copy(v8[:], OUT[w * 8])

    return kernel


def test_multibuffer_dtype_changing_view_shares_aligned_storage():
    kernel = dtype_view_kernel_builder()
    # 8-byte slot padded to a 32-byte version stride, shared by both dtypes.

    a = (torch.arange(8, device="npu") + 1).to(torch.int16).view(torch.uint16)
    out = torch.zeros(16, dtype=torch.uint8, device="npu")
    kernel(a, out)
    torch.npu.synchronize()
    expected = torch.tensor(list(a.view(torch.int16).cpu().numpy().tobytes()), dtype=torch.uint8)
    assert torch.equal(out.cpu(), expected), (out.cpu().tolist(), expected.tolist())


def layout_remap_kernel_builder():
    @T.prim_func
    def kernel(A: T.Tensor((2, 16, 16), "bfloat16"), OUT: T.Tensor((2, 16, 16), "bfloat16")):
        with T.Kernel(1):
            ub = T.alloc_shared((16, 16), "bfloat16")
            T.annotate_layout({ub: make_ascend_nz_layout(ub)})
            T.annotate_buffer_versions({ub: 2})
            for w in T.serial(2):
                for i in T.serial(16):
                    for j in T.serial(16):
                        ub[i, j] = A[w, i, j]
                for i in T.serial(16):
                    for j in T.serial(16):
                        OUT[w, i, j] = ub[i, j]

    return kernel


def test_layout_remap_preserves_multibuffer_version_owner():
    kernel = tilelang.compile(layout_remap_kernel_builder(), target="ascend", out_idx=-1)
    source = torch.arange(512, dtype=torch.float32, device="npu").reshape(2, 16, 16).to(torch.bfloat16)
    torch.testing.assert_close(kernel(source), source, rtol=0, atol=0)


@pytest.mark.parametrize("dtype,slot_extent", [("float16", 10), ("uint8", 20)])
def test_manual_reshaped_ring_dma_alignment(dtype, slot_extent):
    # Both views describe a 20-byte logical slot. Keep GM rows aligned so the
    # only unaligned address in the original kernel is the second UB slot.
    row_extent = 32 if dtype == "uint8" else 16

    @T.prim_func
    def main(A: T.Tensor((4, row_extent), dtype), B: T.Tensor((4, row_extent), dtype)):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            if dtype == "float16":
                ring = T.reshape(raw, (2, slot_extent))
            else:
                ring = T.view(raw, (2, slot_extent), dtype=dtype)
            T.annotate_manual_multi_buffer(ring)
            for k in T.serial(4):
                T.copy(A[k, :slot_extent], ring[k % 2, :])
                T.copy(ring[k % 2, :], B[k, :slot_extent])

    kernel = tilelang.compile(main, target="ascend", out_idx=-1)
    a = torch.arange(4 * row_extent, dtype=torch.int32).reshape(4, row_extent).to(getattr(torch, dtype)).npu()
    actual = kernel(a)
    torch.testing.assert_close(actual[:, :slot_extent].cpu(), a[:, :slot_extent].cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("multi_row_load", [True, False], ids=["gm-to-ub", "ub-to-gm"])
@pytest.mark.parametrize("gm_width,width", [(32, 5), (10, 10)], ids=["partial", "whole"])
def test_manual_ring_dma_row_stride(multi_row_load, gm_width, width):
    # Use single-slot transfers on the opposite side so two stale strides
    # cannot cancel each other out in a round trip.
    @T.prim_func
    def main(A: T.Tensor((2, gm_width), "float16"), B: T.Tensor((2, gm_width), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((20,), "float16")
            ring = T.reshape(raw, (2, 10))
            T.annotate_manual_multi_buffer(ring)
            if multi_row_load:
                T.copy(A[:, :width], ring[:, :width])
                for k in T.serial(2):
                    T.copy(ring[k, :width], B[k, :width])
            else:
                for k in T.serial(2):
                    T.copy(A[k, :width], ring[k, :width])
                T.copy(ring[:, :width], B[:, :width])

    kernel = tilelang.compile(main, target="ascend", out_idx=-1)
    a = torch.arange(2 * gm_width, dtype=torch.float16).reshape(2, gm_width).npu()
    actual = kernel(a)
    torch.testing.assert_close(actual[:, :width].cpu(), a[:, :width].cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("load", [True, False], ids=["gm-to-ub", "ub-to-gm"])
def test_dynamic_ring_dma(load):
    @T.prim_func
    def main(A: T.Tensor((3, 10), "float16"), B: T.Tensor((3, 10), "float16"), n: T.int32):
        with T.Kernel(1):
            raw = T.alloc_shared((30,), "float16")
            ring = T.reshape(raw, (3, 10))
            T.annotate_manual_multi_buffer(ring)
            if load:
                T.copy(A[:n, :], ring[:n, :], pad_value=0.0)
                for k in T.serial(n):
                    T.copy(ring[k, :], B[k, :])
            else:
                for k in T.serial(3):
                    T.copy(A[k, :], ring[k, :])
                T.copy(ring[:n, :], B[:n, :])

    kernel = tilelang.compile(main, target="ascend")
    a = torch.arange(30, dtype=torch.float16).reshape(3, 10).npu()
    for n in (0, 1, 2, 3):
        b = torch.full_like(a, -1)
        kernel(a, b, n)
        expected = torch.full_like(a, -1)
        expected[:n] = a[:n]
        torch.testing.assert_close(b.cpu(), expected.cpu(), rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
