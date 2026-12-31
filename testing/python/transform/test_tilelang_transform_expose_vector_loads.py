import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _two_row_scale_kernel(M: int, N: int, dtype: str = "bfloat16"):
    threads = 256
    vec = 8
    rows_per_block = 2
    iters = N // (threads * vec)

    @tilelang.jit(out_idx=[-1], target="cuda")
    def kernel():
        @T.prim_func
        def main(
            X: T.Tensor((M, N), dtype),
            W: T.Tensor((N,), dtype),
            Y: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(M // rows_per_block, threads=threads) as bx:
                tx = T.get_thread_binding()
                row0 = bx * rows_per_block
                reg = T.alloc_local((rows_per_block, vec), dtype)
                wreg = T.alloc_local((vec,), dtype)
                for it in T.serial(iters):
                    col = (it * threads + tx) * vec
                    for v in T.vectorized(vec):
                        wreg[v] = W[col + v]
                        for r in T.unroll(rows_per_block):
                            reg[r, v] = X[row0 + r, col + v]
                    for r in T.unroll(rows_per_block):
                        for v in T.unroll(vec):
                            reg[r, v] = T.cast(
                                T.cast(reg[r, v], "float32") * T.cast(wreg[v], "float32"),
                                dtype,
                            )
                    for v in T.vectorized(vec):
                        for r in T.unroll(rows_per_block):
                            Y[row0 + r, col + v] = reg[r, v]

        return main

    return kernel()


@tilelang.testing.requires_cuda
def test_expose_vector_loads_emits_uint4_and_matches_reference():
    M, N = 128, 2048
    kernel = _two_row_scale_kernel(M, N)
    cuda_src = kernel.get_kernel_source()
    assert cuda_src.count("uint4") >= 5, cuda_src

    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((N,), dtype=torch.bfloat16, device="cuda")
    out = kernel(x, w)
    ref = (x.float() * w.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref)


def test_expose_vector_loads_skips_large_unroll_and_annotated_loops():
    @T.prim_func
    def large_unroll(X: T.Tensor((16, 8), "bfloat16"), Y: T.Tensor((16, 8), "bfloat16")):
        with T.Kernel(1, threads=1):
            reg = T.alloc_local((16, 8), "bfloat16")
            for v in T.vectorized(8):
                for r in T.unroll(16):
                    reg[r, v] = X[r, v]
            for v in T.vectorized(8):
                for r in T.unroll(16):
                    Y[r, v] = reg[r, v]

    mod = tilelang.tvm.IRModule({"main": large_unroll})
    out_mod = tilelang.cuda.transform.ExposeVectorLoads()(mod)
    assert out_mod["main"].same_as(large_unroll)


def test_expose_vector_loads_skips_reduction_body():
    @T.prim_func
    def reduction_loop(X: T.Tensor((4, 8), "float32"), Y: T.Tensor((8,), "float32")):
        with T.Kernel(1, threads=1):
            acc = T.alloc_local((8,), "float32")
            for v in T.vectorized(8):
                acc[v] = 0.0
                for r in T.unroll(4):
                    acc[v] = acc[v] + X[r, v]
                Y[v] = acc[v]

    mod = tilelang.tvm.IRModule({"main": reduction_loop})
    out_mod = tilelang.cuda.transform.ExposeVectorLoads()(mod)
    assert out_mod["main"].same_as(reduction_loop)


if __name__ == "__main__":
    tilelang.testing.main()
