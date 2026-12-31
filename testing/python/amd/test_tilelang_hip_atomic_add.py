"""Regression tests for HIP scalar and vectorized atomic_add (issue #2645, H3 & H4)."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _auto_vec_atomic_add_program(M: int, N: int, threads: int, src_dtype: str, dst_dtype: str, memory_order: str | None = None):
    @T.prim_func
    def main(A: T.Tensor((M, N), src_dtype), B: T.Tensor((M, N), dst_dtype)):
        with T.Kernel(1, threads=threads):
            frag = T.alloc_fragment((M, N), src_dtype)
            T.copy(A, frag)
            for i, j in T.Parallel(M, N):
                if memory_order is None:
                    T.atomic_add(B[i, j], frag[i, j])
                else:
                    T.atomic_add(B[i, j], frag[i, j], memory_order=memory_order)

    return main


def _tile_region_atomic_add_program(K: int, M: int, N: int, dtype: str):
    @T.prim_func
    def main(A: T.Tensor((K, M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(K, threads=64) as bz:
            A_shared = T.alloc_shared((M, N), dtype)
            T.copy(A[bz, 0:M, 0:N], A_shared)
            T.atomic_add(B, A_shared)

    return main


def _explicit_vector_atomic_program(
    lanes: int,
    src_dtype: str,
    dst_dtype: str,
    offset: int = 0,
    nthreads: int = 64,
    use_shared: bool = False,
):
    atomic_op = T.atomic_addx2 if lanes == 2 else T.atomic_addx4
    total = offset + lanes

    @T.prim_func
    def main(A: T.Tensor((total,), src_dtype), B: T.Tensor((total,), dst_dtype)):
        with T.Kernel(1, threads=nthreads):
            if use_shared:
                S = T.alloc_shared((total,), dst_dtype)
                tx = T.get_thread_binding()
                if tx < total:
                    S[tx] = B[tx]
                T.tvm_storage_sync("shared")
                atomic_op(S[offset : offset + lanes], A[offset : offset + lanes])
                T.tvm_storage_sync("shared")
                if tx < total:
                    B[tx] = S[tx]
            else:
                atomic_op(B[offset : offset + lanes], A[offset : offset + lanes])

    return main


def _contended_scalar_atomic_program(dtype: str, offset: int = 0, nthreads: int = 64, use_shared: bool = False):
    total = offset + 2

    @T.prim_func
    def main(A: T.Tensor((total,), dtype), B: T.Tensor((total,), dtype)):
        with T.Kernel(1, threads=nthreads):
            if use_shared:
                S = T.alloc_shared((total,), dtype)
                tx = T.get_thread_binding()
                if tx < total:
                    S[tx] = B[tx]
                T.tvm_storage_sync("shared")
                T.atomic_add(S[offset], A[offset])
                T.tvm_storage_sync("shared")
                if tx < total:
                    B[tx] = S[tx]
            else:
                T.atomic_add(B[offset], A[offset])

    return main


# ---------------------------------------------------------------------------
# Compile-only HIP codegen checks
# ---------------------------------------------------------------------------


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize("mcpu", ["gfx942", "gfx950", "gfx1100", "gfx1200"])
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_hip_auto_vectorized_16bit_atomic_add_codegen(mcpu, dtype):
    target = {"kind": "hip", "mcpu": mcpu}
    art = tilelang.lower(
        _auto_vec_atomic_add_program(16, 32, 256, dtype, dtype, memory_order="release"),
        target=target,
        enable_device_compile=False,
    )
    assert "AtomicAddx2(" in art.kernel_source
    assert ", 3);" in art.kernel_source


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize(
    "src_dtype,dst_dtype,cast_elem",
    [
        (T.float16, T.bfloat16, "(bfloat16_t)"),
        (T.bfloat16, T.float16, "(half_t)"),
    ],
)
def test_hip_auto_vectorized_mixed_16bit_atomic_add_codegen(src_dtype, dst_dtype, cast_elem):
    target = {"kind": "hip", "mcpu": "gfx950"}
    art = tilelang.lower(
        _auto_vec_atomic_add_program(16, 32, 256, src_dtype, dst_dtype),
        target=target,
        enable_device_compile=False,
    )
    assert "AtomicAddx2(" in art.kernel_source
    assert cast_elem in art.kernel_source


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.float32])
@pytest.mark.parametrize("lanes", [2, 4])
def test_hip_explicit_vector_atomic_add_codegen(dtype, lanes):
    target = {"kind": "hip", "mcpu": "gfx950"}
    art = tilelang.lower(
        _explicit_vector_atomic_program(lanes, dtype, dtype),
        target=target,
        enable_device_compile=False,
    )
    assert f"AtomicAddx{lanes}(" in art.kernel_source


# ---------------------------------------------------------------------------
# Device compilation & MI355X / ROCm execution tests
# ---------------------------------------------------------------------------


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("mcpu", ["gfx942", "gfx950", "gfx1100", "gfx1200"])
def test_hip_vector_atomic_headers_compile_across_archs(mcpu):
    @T.prim_func
    def all_variants(
        F16Src: T.Tensor((8,), T.float16),
        F16Dst: T.Tensor((8,), T.float16),
        BF16Src: T.Tensor((8,), T.bfloat16),
        BF16Dst: T.Tensor((8,), T.bfloat16),
        F32Src: T.Tensor((8,), T.float32),
        F32Dst: T.Tensor((8,), T.float32),
    ):
        with T.Kernel(1, threads=1):
            T.atomic_add(F16Dst[0], F16Src[0])
            T.atomic_add(BF16Dst[0], BF16Src[0])
            T.atomic_addx2(F16Dst[0:2], F16Src[0:2])
            T.atomic_addx2(BF16Dst[0:2], BF16Src[0:2])
            T.atomic_addx2(F32Dst[0:2], F32Src[0:2])
            T.atomic_addx4(F16Dst[0:4], F16Src[0:4])
            T.atomic_addx4(BF16Dst[0:4], BF16Src[0:4])
            T.atomic_addx4(F32Dst[0:4], F32Src[0:4])
            F16Dst[4:6] = T.atomic_addx2(F16Dst[2:4], F16Src[2:4], return_prev=True)
            BF16Dst[4:6] = T.atomic_addx2(BF16Dst[2:4], BF16Src[2:4], return_prev=True)
            F16Dst[4:8] = T.atomic_addx4(F16Dst[0:4], F16Src[0:4], return_prev=True)
            BF16Dst[4:8] = T.atomic_addx4(BF16Dst[0:4], BF16Src[0:4], return_prev=True)

    kernel = tilelang.compile(all_variants, target={"kind": "hip", "mcpu": mcpu})
    assert kernel is not None


@tilelang.testing.requires_rocm
@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        (T.float16, T.float16),
        (T.bfloat16, T.bfloat16),
        (T.float16, T.bfloat16),
        (T.bfloat16, T.float16),
        (T.float32, T.float16),
        (T.float32, T.bfloat16),
    ],
)
def test_hip_auto_vectorized_atomic_add_runtime(src_dtype, dst_dtype):
    M, N = 16, 32
    kernel = tilelang.compile(
        _auto_vec_atomic_add_program(M, N, 256, src_dtype, dst_dtype, memory_order="release"),
        target="hip",
    )
    assert "AtomicAddx2(" in kernel.get_kernel_source()

    src_torch = getattr(torch, str(src_dtype))
    dst_torch = getattr(torch, str(dst_dtype))
    a = torch.randint(1, 5, (M, N), device="cuda").to(src_torch)
    init_b = torch.randint(1, 5, (M, N), device="cuda").to(dst_torch)
    b = init_b.clone()

    kernel(a, b)
    expected = (init_b.float() + a.float()).to(dst_torch)
    torch.testing.assert_close(b, expected, atol=0, rtol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_hip_tile_region_atomic_add_16bit_runtime(dtype):
    K, M, N = 8, 16, 32
    kernel = tilelang.compile(_tile_region_atomic_add_program(K, M, N, dtype), target="hip")
    assert "AtomicAddx2(" in kernel.get_kernel_source()

    torch_dtype = getattr(torch, str(dtype))
    a = torch.ones((K, M, N), dtype=torch_dtype, device="cuda")
    b = torch.full((M, N), 2.0, dtype=torch_dtype, device="cuda")
    kernel(a, b)
    torch.testing.assert_close(b, torch.full((M, N), 2.0 + K, dtype=torch_dtype, device="cuda"), atol=0, rtol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.float32])
@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("use_shared", [False, True])
def test_hip_explicit_vector_atomic_add_contended_runtime(dtype, lanes, offset, use_shared):
    if dtype == T.float32 and offset != 0:
        pytest.skip("Odd element offset check targets 2-byte aligned 16-bit types")
    # Keep max sum (3 + 32 * 4 = 131) below 256 so every intermediate and final
    # partial sum is exact in 7-bit-mantissa bfloat16 as well as fp16/fp32.
    nthreads = 32
    kernel = tilelang.compile(
        _explicit_vector_atomic_program(lanes, dtype, dtype, offset=offset, nthreads=nthreads, use_shared=use_shared),
        target="hip",
    )
    assert f"AtomicAddx{lanes}(" in kernel.get_kernel_source()

    torch_dtype = getattr(torch, str(dtype))
    total = offset + lanes
    a = torch.zeros(total, dtype=torch_dtype, device="cuda")
    a[offset : offset + lanes] = torch.arange(1, lanes + 1, dtype=torch_dtype, device="cuda")
    init_b = torch.full((total,), 3.0, dtype=torch_dtype, device="cuda")
    b = init_b.clone()

    kernel(a, b)

    expected = init_b.float()
    expected[offset : offset + lanes] += nthreads * a[offset : offset + lanes].float()
    torch.testing.assert_close(b.float(), expected, atol=0, rtol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    [
        (T.float16, T.bfloat16),
        (T.bfloat16, T.float16),
        (T.float32, T.float16),
        (T.float32, T.bfloat16),
        (T.float16, T.float32),
        (T.bfloat16, T.float32),
    ],
)
@pytest.mark.parametrize("lanes", [2, 4])
def test_hip_explicit_vector_atomic_add_mixed_dtype_runtime(src_dtype, dst_dtype, lanes):
    nthreads = 32
    kernel = tilelang.compile(
        _explicit_vector_atomic_program(lanes, src_dtype, dst_dtype, offset=0, nthreads=nthreads, use_shared=False),
        target="hip",
    )
    assert f"AtomicAddx{lanes}(" in kernel.get_kernel_source()

    src_torch = getattr(torch, str(src_dtype))
    dst_torch = getattr(torch, str(dst_dtype))
    a = torch.arange(1, lanes + 1, dtype=src_torch, device="cuda")
    init_b = torch.full((lanes,), 2.0, dtype=dst_torch, device="cuda")
    b = init_b.clone()

    kernel(a, b)
    expected = (init_b.float() + nthreads * a.float()).to(dst_torch)
    torch.testing.assert_close(b, expected, atol=0, rtol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.int64])
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("use_shared", [False, True])
def test_hip_contended_scalar_atomic_add_runtime(dtype, offset, use_shared):
    nthreads = 64
    kernel = tilelang.compile(
        _contended_scalar_atomic_program(dtype, offset=offset, nthreads=nthreads, use_shared=use_shared),
        target="hip",
    )
    assert "AtomicAdd(" in kernel.get_kernel_source()

    torch_dtype = getattr(torch, str(dtype))
    total = offset + 2
    step = (1 << 32) if dtype == T.int64 else 1
    init_val = (1 << 40) if dtype == T.int64 else 5
    neighbor_sentinel = -777 if dtype == T.int64 else -7
    a = torch.full((total,), step, dtype=torch_dtype, device="cuda")
    init_b = torch.full((total,), neighbor_sentinel, dtype=torch_dtype, device="cuda")
    init_b[offset] = init_val
    b = init_b.clone()

    kernel(a, b)
    assert b[offset].item() == init_val + nthreads * step
    assert torch.equal(b[:offset], init_b[:offset])
    assert torch.equal(b[offset + 1 :], init_b[offset + 1 :])


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("use_shared", [False, True])
def test_hip_adjacent_16bit_lanes_simultaneous_contention(dtype, use_shared):
    """Threads concurrently updating low and high 16-bit halves of the same
    32-bit containing word must not lose updates on either lane."""
    nthreads = 64

    @T.prim_func
    def main(B: T.Tensor((2,), dtype)):
        with T.Kernel(1, threads=nthreads):
            tx = T.get_thread_binding()
            lane = tx % 2
            val = T.if_then_else(lane == 0, T.cast(1.5, dtype), T.cast(2.0, dtype))
            if use_shared:
                S = T.alloc_shared((2,), dtype)
                if tx < 2:
                    S[tx] = B[tx]
                T.tvm_storage_sync("shared")
                T.atomic_add(S[lane], val)
                T.tvm_storage_sync("shared")
                if tx < 2:
                    B[tx] = S[tx]
            else:
                T.atomic_add(B[lane], val)

    kernel = tilelang.compile(main, target="hip")
    torch_dtype = getattr(torch, str(dtype))
    b = torch.tensor([3.0, 5.0], dtype=torch_dtype, device="cuda")
    kernel(b)
    # 32 even threads add 1.5 -> 3.0 + 48.0 = 51.0; 32 odd threads add 2.0 -> 5.0 + 64.0 = 69.0.
    expected = torch.tensor([51.0, 69.0], dtype=torch_dtype, device="cuda")
    torch.testing.assert_close(b, expected, atol=0, rtol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.int32, T.int64])
@pytest.mark.parametrize("lanes", [2, 4])
def test_hip_vector_atomic_add_rejects_integer_destinations(dtype, lanes):
    with pytest.raises(Exception, match=rf"AtomicAddx{lanes}"):
        tilelang.compile(_explicit_vector_atomic_program(lanes, dtype, dtype, nthreads=1), target="hip")


if __name__ == "__main__":
    tilelang.testing.main()
