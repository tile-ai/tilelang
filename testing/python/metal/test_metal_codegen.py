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
@pytest.mark.parametrize(
    ("lanes", "op_name"),
    [
        (4, "add"),
        (8, "add"),
        (8, "sub"),
        (8, "mul"),
        (8, "div"),
        (8, "min"),
        (8, "max"),
    ],
)
def test_packed_fp16_vector_arithmetic(lanes, op_name):
    ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "min": T.min,
        "max": T.max,
    }

    @T.prim_func
    def kernel(
        a: T.Tensor((lanes,), T.float16),
        b: T.Tensor((lanes,), T.float16),
        c: T.Tensor((lanes,), T.float16),
    ):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(lanes):
                c[i] = ops[op_name](a[i], b[i])

    compiled = tilelang.compile(
        kernel,
        out_idx=[],
        target="metal",
        target_host="c",
        execution_backend="tvm_ffi",
    )
    a_vals = [-1.0, 2.5, -3.5, 5.0, 6.5, -7.5, 9.0, -10.5][:lanes]
    b_vals = [1.5, -1.25, 0.75, -2.0, 3.0, 0.25, -4.0, 1.25][:lanes]
    if op_name == "div":
        b_vals = [-0.5, 2.0, -4.0, 0.25, -1.0, 0.5, -2.0, 0.25][:lanes]
    a = torch.tensor(a_vals, dtype=torch.float16, device="mps")
    b = torch.tensor(b_vals, dtype=torch.float16, device="mps")
    c = torch.empty(lanes, dtype=torch.float16, device="mps")
    compiled(a, b, c)
    torch.mps.synchronize()

    ref_ops = {
        "add": lambda x, y: x + y,
        "sub": lambda x, y: x - y,
        "mul": lambda x, y: x * y,
        "div": lambda x, y: x / y,
        "min": min,
        "max": max,
    }
    expected = torch.tensor([ref_ops[op_name](x, y) for x, y in zip(a_vals, b_vals)], dtype=torch.float16)
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_metal
def test_packed_fp16_vector_in_place_add_twice():
    @T.prim_func
    def kernel(a: T.Tensor((8,), T.float16), b: T.Tensor((8,), T.float16)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(8):
                a[i] = a[i] + b[i]
            for i in T.vectorized(8):
                a[i] = a[i] + b[i]

    compiled = tilelang.compile(
        kernel,
        out_idx=[],
        target="metal",
        target_host="c",
        execution_backend="tvm_ffi",
    )
    a = torch.ones(8, dtype=torch.float16, device="mps")
    b = torch.ones_like(a)
    compiled(a, b)
    torch.mps.synchronize()
    torch.testing.assert_close(a.cpu(), torch.full((8,), 3.0, dtype=torch.float16), rtol=0, atol=0)


if __name__ == "__main__":
    if torch.mps.is_available():
        tilelang.testing.main()
