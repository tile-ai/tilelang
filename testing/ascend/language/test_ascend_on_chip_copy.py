"""Verify DMA ordering across one or two on-chip copies."""

import pytest
import tilelang
import tilelang.ascend.language as T
from tilelang.contrib.bisheng import get_npu_arch
import torch


@pytest.mark.parametrize("hops", [1, 2])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_on_chip_copy_waits_for_its_dma_producer(hops, dtype):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")

    rows, cols = 16, 128
    torch_dtype = getattr(torch, dtype)

    def build():
        if hops == 1:

            @T.prim_func
            def main(A: T.Tensor((rows, cols), dtype), C: T.Tensor((rows, cols), dtype)):
                with T.Kernel(1):
                    first = T.alloc_shared((rows, cols), dtype)
                    second = T.alloc_shared((rows, cols), dtype)
                    T.copy(A, first)
                    T.copy(first, second)
                    T.copy(second, C)

            return main

        @T.prim_func
        def main(A: T.Tensor((rows, cols), dtype), C: T.Tensor((rows, cols), dtype)):
            with T.Kernel(1):
                first = T.alloc_shared((rows, cols), dtype)
                second = T.alloc_shared((rows, cols), dtype)
                third = T.alloc_shared((rows, cols), dtype)
                T.copy(A, first)
                T.copy(first, second)
                T.copy(second, third)
                T.copy(third, C)

        return main

    kernel = tilelang.compile(build(), target="ascend")
    source = kernel.get_kernel_source()
    if get_npu_arch() == "dav-3510":
        assert "vlds_norm" in source and "vsts_norm" in source
        for producer, consumer in (("MTE2", "V"), ("V", "MTE3")):
            for op in ("notify", "wait"):
                assert f"asc_sync_{op}(PIPE_{producer}, PIPE_{consumer}," in source

    torch.manual_seed(0)
    for _ in range(4):
        A = torch.randn(rows, cols, device="npu").to(torch_dtype)
        C = torch.full((rows, cols), -999.0, device="npu", dtype=torch_dtype)
        kernel(A, C)
        torch.npu.synchronize()
        torch.testing.assert_close(C, A, rtol=0, atol=0)


def test_on_chip_copy_uses_current_buffer_version():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")

    @T.prim_func
    def mult(A: T.Tensor((4, 128), T.float32), C: T.Tensor((4, 128), T.float32)):
        with T.Kernel(1):
            src = T.alloc_shared((128,), T.float32)
            dst = T.alloc_shared((128,), T.float32)
            T.annotate_buffer_versions({src: 2, dst: 2})
            for t in T.serial(4):
                T.copy(A[t, 0:128], src)
                T.copy(src, dst)
                T.copy(dst, C[t, 0:128])

    kernel = tilelang.compile(mult, target="ascend", execution_backend="tvm_ffi")
    if get_npu_arch() == "dav-3510":
        source = kernel.get_kernel_source()
        assert "vlds_norm" in source and "vsts_norm" in source
    values = torch.arange(4 * 128, dtype=torch.float32, device="npu").reshape(4, 128)
    out = torch.full_like(values, -1)
    kernel(values, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, values, rtol=0, atol=0)
