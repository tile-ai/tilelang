import pytest
import tilelang
from tilelang import tvm as tvm
import tilelang.testing
import tilelang.language as T
import torch


@tilelang.jit
def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float32, accum_dtype=T.float32):
    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype, scope="shared")
            B_shared = T.alloc_shared((block_K, block_N), dtype, scope="shared")
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)

            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared, coalesced_width=2)
                T.copy(B[ko * block_K, bx * block_N], B_shared, coalesced_width=2)

                for i, j in T.Parallel(block_M, block_N):
                    for k in T.Serial(block_K):
                        C_local[i, j] += A_shared[i, k] * B_shared[k, j]

            T.copy(C_local, C[by * block_M, bx * block_N], coalesced_width=2)

    return gemm


def assert_gemm(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    dtype=T.float32,
    accum_dtype=T.float32,
    atol=1e-8,
):
    jit_kernel = matmul(M, N, K, block_M, block_N, block_K, dtype=dtype, accum_dtype=accum_dtype)

    torch_dtype = dtype.as_torch()
    a, b = None, None
    if "int" in dtype:
        a = torch.randint(100, (M, K), dtype=torch_dtype, device="mps")
        b = torch.randint(100, (K, N), dtype=torch_dtype, device="mps")
    else:
        a = torch.randn(M, K, dtype=torch_dtype, device="mps")
        b = torch.randn(K, N, dtype=torch_dtype, device="mps")
    c = torch.zeros(M, N, dtype=torch_dtype, device="mps")

    jit_kernel(a, b, c)

    assert torch.allclose(a @ b, c, atol=atol)

    assert jit_kernel.kernel_source is not None


@tilelang.testing.requires_metal
def test_gemm_float32():
    assert_gemm(1024, 1024, 1024, 16, 16, 16)


@tilelang.testing.requires_metal
def test_gemm_float16():
    assert_gemm(1024, 1024, 1024, 16, 16, 16, dtype=T.float16, atol=1)


@tilelang.testing.requires_metal
def test_gemm_int32():
    assert_gemm(1024, 1024, 1024, 16, 16, 16, dtype=T.int32, atol=1)


@tilelang.testing.requires_metal
@pytest.mark.parametrize("num_elems", [2, 8])
def test_copy_respects_buffer_alignment(num_elems):
    offset = T.Var("offset", "int32")

    @T.prim_func
    def copy(
        src: T.Buffer((num_elems,), "float16", elem_offset=offset, align=2),
        dst: T.Buffer((num_elems,), "float16", elem_offset=offset, align=2),
    ):
        with T.Kernel(1, threads=1):
            for i in T.Parallel(num_elems):
                dst[i] = src[i]

    kernel = tilelang.compile(copy, target="metal", target_host="c", execution_backend="tvm_ffi")

    src_base = torch.arange(num_elems + 4, dtype=torch.float16, device="mps") + 1
    dst_base = torch.full((num_elems + 4,), -1, dtype=torch.float16, device="mps")
    src_view = src_base[1 : num_elems + 1]
    dst_view = dst_base[1 : num_elems + 1]
    assert src_view.data_ptr() % 2 == 0 and src_view.data_ptr() % 16 != 0
    assert dst_view.data_ptr() % 2 == 0 and dst_view.data_ptr() % 16 != 0
    src_before = src_base.clone()
    expected_dst = dst_base.clone()
    expected_dst[1 : num_elems + 1] = src_view

    kernel(src_view, dst_view)
    torch.mps.synchronize()

    assert torch.equal(dst_base, expected_dst)
    assert torch.equal(src_base, src_before)


if __name__ == "__main__":
    if torch.mps.is_available():
        tilelang.testing.main()
