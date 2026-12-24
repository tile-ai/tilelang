import re

import pytest
import tilelang
from tilelang import tvm as tvm
import tilelang.testing
import tilelang.language as T


def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)

            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared, coalesced_width=2)
                T.copy(B[ko * block_K, bx * block_N], B_shared, coalesced_width=2)

                for i, j, k in T.grid(block_M, block_N, block_K):
                    C_local[i, j] += A_shared[i, k] * B_shared[k, j]

            T.copy(C_local, C[by * block_M, bx * block_N], coalesced_width=2)

    return main


def assert_gemm_codegen(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    func = matmul(M, N, K, block_M, block_N, block_K, dtype=dtype, accum_dtype=accum_dtype)
    # Because the current pass context have been polluted by previous testing.
    with tvm.transform.PassContext(), tvm.target.Target("webgpu"):
        artifact = tilelang.lower(func, target="webgpu")

    src_code = artifact.kernel_source

    assert src_code is not None


def test_gemm_codegen():
    assert_gemm_codegen(1024, 1024, 1024, 16, 16, 16)


@pytest.mark.parametrize("region", ["uniform_offset", "varying_offset", "dynamic_extent"])
def test_fragment_relayout_workspace(region):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((32,), "float32"), n: T.int32):
        with T.Kernel(1, threads=64):
            src = T.alloc_fragment((64,), "float32")
            dst = T.alloc_fragment((32,), "float32")
            T.annotate_layout(
                {
                    src: T.Fragment((64,), forward_thread_fn=lambda i: i, forward_index_fn=lambda i: 0),
                    dst: T.Fragment((32,), forward_thread_fn=lambda i: i // 2, forward_index_fn=lambda i: i % 2),
                }
            )
            T.copy(x, src)
            tx = T.get_thread_binding()
            shifted = tx + (n % 2) * 128
            size = n % 32 + 1 if region == "dynamic_extent" else 32
            for k in T.serial(4):
                offset = (shifted + k) // (64 if region == "varying_offset" else 128)
                T.copy(src[offset : offset + size], dst[:size])
            T.copy(dst, y)

    config = {tilelang.PassConfigKey.TL_SIMPLIFY: {tilelang.PassConfigKey.TL_SIMPLIFY_ENABLE_LET_INLINE: False}}
    with tvm.target.Target("webgpu"), tvm.transform.PassContext(config=config):
        if region == "varying_offset":
            with pytest.raises(tvm.error.InternalError, match="Layout infer conflict"):
                tilelang.lower(kernel, target="webgpu")
        elif region == "dynamic_extent":
            with pytest.raises(tvm.error.InternalError, match="WebGPU shared workspace requires a constant shape"):
                tilelang.lower(kernel, target="webgpu")
        else:
            source = tilelang.lower(kernel, target="webgpu").kernel_source
            workspace = re.search(r"var<workgroup>\s+(\w+)", source)
            assert workspace
            loop = re.search(r"^([ \t]*)for \([^\n]+\) \{(.*?)^\1\}", source, re.MULTILINE | re.DOTALL)
            assert loop
            before_write, after_write = re.split(rf"\b{workspace[1]}\[.*?\]\s*=", loop[2])
            read = f"{workspace[1]}["
            barrier = "workgroupBarrier();"
            assert barrier in after_write[: after_write.index(read)]
            assert barrier in before_write or barrier in after_write[after_write.rindex(read) :]


if __name__ == "__main__":
    tilelang.testing.main()
