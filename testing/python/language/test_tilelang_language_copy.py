import tilelang
import tilelang.language as T
import pytest
import torch
import tilelang.testing
from tilelang import tvm
from tilelang.layout import make_gemm_fragment_8x8_transposed

print(torch.__version__)


# add decorator @tilelang.jit if you want to return a torch function
# @tilelang.jit
def tilelang_copy(M, N, block_M, block_N, src_dtype=T.float16, dst_dtype=T.float16):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), src_dtype),
        B: T.Tensor((M, N), dst_dtype),
    ):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            T.copy(
                A[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N],
                B[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N],
            )

    return main


def run_tilelang_copy(M=1024, N=1024, block_M=128, block_N=128, dtype=T.float16):
    program = tilelang_copy(M, N, block_M, block_N, src_dtype=dtype, dst_dtype=dtype)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    source = kernel.get_kernel_source()
    print(source)
    a = torch.randn(M, N, device="cuda", dtype=getattr(torch, dtype))
    b = kernel(a)
    torch.testing.assert_close(b, a, rtol=1e-2, atol=1e-2)


def test_tilelang_copy():
    run_tilelang_copy(M=1024, N=1024, block_M=128, block_N=128)
    run_tilelang_copy(M=1024, N=576, block_M=32, block_N=576)
    run_tilelang_copy(M=1024, N=576, block_M=32, block_N=576, dtype=T.float32)


def test_scalar_copy_annotations_preserved():
    @T.prim_func
    def main(A: T.Tensor((1,), T.float32), B: T.Tensor((1,), T.float32)):
        with T.Kernel(1, threads=32):
            A_shared = T.alloc_shared((1,), T.float32)
            T.copy(A[0], B[0], annotations={"test.copy": "sync"})
            T.async_copy(A[0], A_shared[0], annotations={"test.copy": "async"})

    lines = main.script().splitlines()
    copy_line = next(line for line in lines if "T.copy(" in line)
    async_line = next(line for line in lines if "T.async_copy(" in line)
    assert 'test.copy="sync"' in copy_line
    assert 'test.copy="async"' in async_line


def run_tilelang_copy_cross_dtype(M=256, N=256, block_M=128, block_N=128, src_dtype=T.float16, dst_dtype=T.bfloat16):
    program = tilelang_copy(M, N, block_M, block_N, src_dtype=src_dtype, dst_dtype=dst_dtype)
    kernel = tilelang.compile(program, out_idx=[1])
    a = torch.randn(M, N, device="cuda", dtype=getattr(torch, src_dtype))
    b = kernel(a)
    torch.testing.assert_close(b, a.to(getattr(torch, dst_dtype)), rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
def test_tilelang_copy_cross_dtype():
    run_tilelang_copy_cross_dtype(src_dtype=T.float16, dst_dtype=T.bfloat16)
    run_tilelang_copy_cross_dtype(src_dtype=T.bfloat16, dst_dtype=T.float16)


def tilelang_copy_oob_safe_value(
    M,
    N,
    padded_M,
    padded_N,
    block_M,
    block_N,
    src_dtype=T.float32,
    dst_dtype=T.float32,
    pad_value=None,
):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), src_dtype),
        B: T.Tensor((padded_M, padded_N), dst_dtype),
    ):
        with T.Kernel(T.ceildiv(padded_N, block_N), T.ceildiv(padded_M, block_M), threads=128) as (bx, by):
            if pad_value is not None:
                T.annotate_safe_value({A: pad_value})
            T.copy(
                A[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N],
                B[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N],
            )

    return main


def run_tilelang_copy_oob_safe_value(
    M=70,
    N=75,
    block_M=32,
    block_N=32,
    src_dtype=T.float32,
    dst_dtype=T.float32,
    pad_value=None,
):
    padded_M = tilelang.cdiv(M, block_M) * block_M
    padded_N = tilelang.cdiv(N, block_N) * block_N
    program = tilelang_copy_oob_safe_value(
        M,
        N,
        padded_M,
        padded_N,
        block_M,
        block_N,
        src_dtype,
        dst_dtype,
        pad_value,
    )
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    a = torch.randn(M, N, device="cuda", dtype=getattr(torch, src_dtype))
    b = kernel(a)
    torch_dst_dtype = getattr(torch, dst_dtype)
    fallback_value = 0 if pad_value is None else pad_value
    ref_b = torch.full((padded_M, padded_N), fallback_value, device="cuda", dtype=torch_dst_dtype)
    ref_b[:M, :N] = a.to(torch_dst_dtype)
    torch.testing.assert_close(b[:M, :N], ref_b[:M, :N], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(b[M:, :N], ref_b[M:, :N], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(b[:M, N:], ref_b[:M, N:], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(b[M:, N:], ref_b[M:, N:], rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
def test_tilelang_copy_oob_safe_value_uses_annotation():
    run_tilelang_copy_oob_safe_value(pad_value=-99)


@tilelang.testing.requires_cuda
def test_tilelang_copy_oob_safe_value_defaults_to_zero():
    run_tilelang_copy_oob_safe_value(pad_value=None)


@tilelang.testing.requires_cuda
def test_tilelang_copy_oob_safe_value_casts_to_destination_dtype():
    run_tilelang_copy_oob_safe_value(src_dtype=T.float32, dst_dtype=T.float16, pad_value=-99)


def tilelang_elementwise_copy_oob_safe_value(M, N, padded_M, padded_N, dtype=T.float32, pad_value=-99):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((padded_M, padded_N), dtype),
    ):
        with T.Kernel(1, threads=128):
            T.annotate_safe_value({A: pad_value})
            for i, j in T.Parallel(padded_M, padded_N):
                T.copy(A[i, j], B[i, j])

    return main


@tilelang.testing.requires_cuda
def test_tilelang_elementwise_copy_oob_safe_value_non_regression():
    M, N = 70, 75
    padded_M, padded_N = 96, 96
    program = tilelang_elementwise_copy_oob_safe_value(M, N, padded_M, padded_N)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    a = torch.randn(M, N, device="cuda", dtype=torch.float32)
    b = kernel(a)
    ref_b = torch.full((padded_M, padded_N), -99, device="cuda", dtype=torch.float32)
    ref_b[:M, :N] = a
    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


def tilelang_copy_oob_safe_value_lexical_scope():
    M = N = 60
    BM = BN = 64

    @T.prim_func
    def main(A: T.Tensor((M, N), "int32"), Out: T.Tensor((BM, BN), "int32")):
        with T.Kernel(1, threads=128):
            inner = T.alloc_shared((BM, BN), "int32")
            outer = T.alloc_shared((BM, BN), "int32")
            with T.sblock("outer"):
                T.reads()
                T.writes()
                T.annotate_safe_value({A: -1})
                with T.sblock("inner"):
                    T.reads()
                    T.writes()
                    T.annotate_safe_value({A: -99})
                    T.copy(A[0:BM, 0:BN], inner)
                T.copy(A[0:BM, 0:BN], outer)
                for i, j in T.Parallel(BM, BN):
                    Out[i, j] = outer[i, j]

    return main


@tilelang.testing.requires_cuda
def test_tilelang_copy_oob_safe_value_lexical_scope():
    M = N = 60
    BM = BN = 64
    kernel = tilelang.compile(
        tilelang_copy_oob_safe_value_lexical_scope(),
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    a = torch.arange(M * N, dtype=torch.int32, device="cuda").reshape(M, N)
    out = kernel(a)
    assert out.shape == (BM, BN)
    assert "-1" in kernel.get_kernel_source()
    torch.testing.assert_close(out[:M, :N].cpu(), a.cpu(), rtol=0, atol=0)
    assert out[60, :8].cpu().tolist() == [-1] * 8
    assert out[:8, 60].cpu().tolist() == [-1] * 8
    assert out[60, 60].item() == -1


def tilelang_copy_with_stride(M, N, NN, block_M, block_N, dtype=T.float16):
    @T.prim_func
    def main(
        A: T.StridedTensor((M, N), (NN, 1), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                B[by * block_M + i, bx * block_N + j] = A[by * block_M + i, bx * block_N + j]

    return main


def run_tilelang_copy_with_stride(M=1024, N=1024, NN=2048, block_M=128, block_N=128, dtype=T.float16):
    if isinstance(NN, int):
        assert NN > N, "NN must be greater than N"
    program = tilelang_copy_with_stride(M, N, NN, block_M, block_N, dtype)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    if isinstance(NN, T.Var):
        NN = N * 2
    a = torch.randn(M, NN, device="cuda", dtype=getattr(torch, dtype))
    b = kernel(a[:, :N])
    torch.testing.assert_close(b, a[:, :N], rtol=1e-2, atol=1e-2)


def test_tilelang_copy_with_stride():
    run_tilelang_copy_with_stride(M=1024, N=1024, NN=2048, block_M=128, block_N=128)
    run_tilelang_copy_with_stride(M=1024, N=1024, NN=T.dynamic("NN"), block_M=128, block_N=128)


def tilelang_copy_bufferload(num_tokens, dtype=T.float16):
    @T.prim_func
    def main(
        indices: T.Tensor((num_tokens,), T.int32),
        x: T.Tensor((num_tokens,), dtype),
    ):
        with T.Kernel(num_tokens, threads=32) as pid:
            idx = T.alloc_local([1], T.int32)
            T.copy(indices[pid], idx[0])
            x[idx[0]] = x[idx[0]] + 1

    return main


def run_tilelang_copy_bufferload(num_tokens=128, dtype=T.float16):
    program = tilelang_copy_bufferload(num_tokens, dtype)
    # test compilation only
    tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )


def test_tilelang_copy_bufferload():
    run_tilelang_copy_bufferload(num_tokens=128)


def tilelang_copy_bufferload_cross_dtype(num_tokens, index_dtype=T.int64):
    @T.prim_func
    def main(
        indices: T.Tensor((num_tokens,), index_dtype),
        out: T.Tensor((num_tokens,), T.int32),
    ):
        with T.Kernel(num_tokens, threads=1) as pid:
            idx = T.alloc_local([1], T.int32)
            T.copy(indices[pid], idx[0])
            out[pid] = idx[0]

    return main


def run_tilelang_copy_bufferload_cross_dtype(num_tokens=128, index_dtype=T.int64):
    program = tilelang_copy_bufferload_cross_dtype(num_tokens, index_dtype)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    # Keep the range within the (possibly narrow) index dtype.
    hi = 30000 if index_dtype == T.int16 else 1_000_000
    indices = torch.randint(0, hi, (num_tokens,), dtype=index_dtype.as_torch(), device="cuda")
    out = kernel(indices)
    torch.testing.assert_close(out, indices.to(torch.int32))


@tilelang.testing.requires_cuda
def test_tilelang_copy_bufferload_cross_dtype():
    # int64 index into an int32 scratch -- the gather from #2689.
    run_tilelang_copy_bufferload_cross_dtype(num_tokens=128, index_dtype=T.int64)
    run_tilelang_copy_bufferload_cross_dtype(num_tokens=128, index_dtype=T.int16)


def tilelang_copy_buffer_load_with_parallel(M, N, block_M, block_N, dtype=T.float16):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                T.copy(A[by * block_M + i, bx * block_N + j], B[by * block_M + i, bx * block_N + j])

    return main


def run_tilelang_copy_buffer_load_with_parallel(M=1024, N=1024, block_M=128, block_N=128, dtype=T.float16):
    program = tilelang_copy_buffer_load_with_parallel(M, N, block_M, block_N, dtype)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    a = torch.randn(M, N, device="cuda", dtype=getattr(torch, dtype))
    b = kernel(a)
    torch.testing.assert_close(b, a, rtol=1e-2, atol=1e-2)


def test_tilelang_copy_buffer_load_with_parallel():
    run_tilelang_copy_buffer_load_with_parallel(M=1024, N=1024, block_M=128, block_N=128)


def tilelang_copy_fixed_indices(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 8, 2, 16), dtype), B: T.Tensor((8, 16), dtype)):
        with T.Kernel(1, threads=128):
            # Bare buffer destination: its full shape is the logical tile.
            T.copy(A[0, :, 1, :], B)
            # Start-only destination: the trailing extents come from the source.
            T.copy(A[0, :, 1, :], B[0, 0])
            # Two point addresses copy a single element.
            T.copy(A[0, 1, 2, 3], B[0, 0])

    return main


def run_tilelang_copy_fixed_indices(dtype=T.float16):
    program = tilelang_copy_fixed_indices(dtype)
    tilelang.compile(program, out_idx=[1])


def tilelang_copy_singleton_slice_mismatch(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 8, 2, 16), dtype), B: T.Tensor((8, 16), dtype)):
        with T.Kernel(1, threads=128):
            # ERROR logic shape [1, 8, 16] -> [8, 16]
            T.copy(A[0:1, :, 1, :], B)

    return main


def test_copy_fixed_indices_and_singleton_slices():
    run_tilelang_copy_fixed_indices()
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[1, 8, 16\] and destination \[8, 16\]"):
        tilelang_copy_singleton_slice_mismatch()


def tilelang_copy_let_bound_region_alias(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 8), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=128):
            # Eager-frontend let binding: the alias must keep its slice axes.
            tile = A[0, :8]
            T.copy(tile, B[:8])

    return main


def tilelang_copy_singleton_region_alias(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 8), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=128):
            tile = A[0:1, :8]
            T.copy(tile, B[:8])

    return main


def run_tilelang_copy_let_bound_region_alias(dtype=T.float16):
    program = tilelang_copy_let_bound_region_alias(dtype)
    tilelang.compile(program, out_idx=[1])


def test_copy_let_bound_region_alias():
    run_tilelang_copy_let_bound_region_alias()
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[1, 8\] and destination \[8\]"):
        tilelang_copy_singleton_region_alias()


@T.macro
def copy_ref_macro(src: T.Ref, dst: T.Ref):
    """Copy through ``T.Ref`` arguments so a macro round-trips BufferRegions."""
    T.copy(src, dst)


def tilelang_copy_via_ref_macro(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 8), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=128):
            copy_ref_macro(A[0, :8], B[:8])

    return main


def tilelang_copy_singleton_via_ref_macro(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 8), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=128):
            copy_ref_macro(A[0:1, :8], B[:8])

    return main


def run_tilelang_copy_via_ref_macro(dtype=T.float16):
    program = tilelang_copy_via_ref_macro(dtype)
    tilelang.compile(program, out_idx=[1])


def test_copy_region_via_ref_macro():
    run_tilelang_copy_via_ref_macro()
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[1, 8\] and destination \[8\]"):
        tilelang_copy_singleton_via_ref_macro()


def tilelang_copy_symbolic_via_ref_macro(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 16), dtype), B: T.Tensor((16,), dtype), n: T.int32):
        with T.Kernel(1, threads=128):
            copy_ref_macro(A[0, : 2 * n], B[: 2 * n])

    return main


def tilelang_copy_mismatched_symbolic_via_ref_macro(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((2, 16), dtype), B: T.Tensor((16,), dtype), n: T.int32):
        with T.Kernel(1, threads=128):
            copy_ref_macro(A[0, : 2 * n], B[: 2 * n + 1])

    return main


def run_tilelang_copy_symbolic_via_ref_macro(dtype=T.float16):
    program = tilelang_copy_symbolic_via_ref_macro(dtype)
    tilelang.compile(program, out_idx=[1])


def test_copy_symbolic_region_via_ref_macro():
    run_tilelang_copy_symbolic_via_ref_macro()
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[n \* 2\] and destination \[n \* 2 \+ 1\]"):
        tilelang_copy_mismatched_symbolic_via_ref_macro()


def tilelang_copy_let_chain_extent(extra, dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((1024,), dtype), B: T.Tensor((1024,), dtype), n: T.int32):
        with T.Kernel(1, threads=128):
            # Shared dependencies: resolving outer bindings before inner ones
            # expands exponentially and stops before reaching ``89 * n + 55``.
            x0 = n
            x1 = n + 1
            x2 = x1 + x0
            x3 = x2 + x1
            x4 = x3 + x2
            x5 = x4 + x3
            x6 = x5 + x4
            x7 = x6 + x5
            x8 = x7 + x6
            x9 = x8 + x7
            x10 = x9 + x8
            T.copy(A[:x10], B[: 89 * n + 55 + extra])

    return main


def test_copy_let_chain_extent():
    tilelang_copy_let_chain_extent(0)
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[x0 \* 89 \+ 55\] and destination \[x0 \* 89 \+ 56\]"):
        tilelang_copy_let_chain_extent(1)


def tilelang_copy_symbolic_bare_buffers(extra=0, dtype=T.float16):
    n = T.dynamic("n")

    @T.prim_func
    def main(A: T.Tensor((n * 2,), dtype), B: T.Tensor((n + n + extra,), dtype)):
        with T.Kernel(1, threads=128):
            # Structurally different but provably equal shapes when extra == 0.
            T.copy(A, B)

    return main


def test_copy_symbolic_equal_bare_buffers():
    tilelang_copy_symbolic_bare_buffers(0)
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[n \* 2\] and destination \[n \* 2 \+ 1\]"):
        tilelang_copy_symbolic_bare_buffers(1)


def tilelang_copy_let_bound_scalar(dtype=T.int32):
    @T.prim_func
    def main(A: T.Tensor((8,), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=128):
            x = A[0]
            A[0] = 42
            T.copy(x, B[0])

    return main


def test_copy_rejects_let_bound_scalar():
    with pytest.raises(AssertionError, match=r"Can't deduce copy extents from args. Both src and dst miss extents info."):
        tilelang_copy_let_bound_scalar()


def tilelang_copy_let_bound_unit_extent(dtype=T.float32):
    @T.prim_func
    def main(A: T.Tensor((4, 8), dtype), B: T.Tensor((4, 8), dtype)):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((1, 8), dtype)
            unit = T.int64(1)
            T.copy(A[:unit, :8], A_shared[:1, :8])
            T.copy(A_shared, B[:1, :8])

    return main


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("enable_let_inline", [True, False])
def test_copy_let_bound_unit_extent(enable_let_inline):
    # With let inlining disabled `unit` survives into lowering, so T.copy must
    # emit the proven unit extent as a literal one on both operands.
    program = tilelang_copy_let_bound_unit_extent()
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={
            tilelang.PassConfigKey.TL_SIMPLIFY: {tilelang.PassConfigKey.TL_SIMPLIFY_ENABLE_LET_INLINE: enable_let_inline},
        },
    )
    a = torch.randn(4, 8, device="cuda", dtype=torch.float32)
    b = kernel(a)
    torch.testing.assert_close(b[0], a[0])


def tilelang_copy_open_slice_to_start_address(scope, dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((64,), dtype), B: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=128):
            if scope == "global":
                # Start-only destination: copy the 16-element source slice.
                T.copy(A[:16], B[0])
            elif scope == "shared":
                B_shared = T.alloc_shared((64,), dtype)
                T.copy(A[:16], B_shared[0])
                T.copy(B_shared, B)
            else:
                B_frag = T.alloc_fragment((64,), dtype)
                T.copy(A[:16], B_frag[0])
                T.copy(B_frag, B)

    return main


def tilelang_copy_full_slice_mismatch(scope, dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((64,), dtype), B: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=128):
            if scope == "global":
                # A full-slice destination keeps its 64-element extent.
                T.copy(A[:16], B[0:])
            elif scope == "shared":
                B_shared = T.alloc_shared((64,), dtype)
                T.copy(A[:16], B_shared[0:])
                T.copy(B_shared, B)
            else:
                B_frag = T.alloc_fragment((64,), dtype)
                T.copy(A[:16], B_frag[0:])
                T.copy(B_frag, B)

    return main


@pytest.mark.parametrize("scope", ["global", "shared", "local.fragment"])
def test_copy_open_slice_and_start_address(scope):
    program = tilelang_copy_open_slice_to_start_address(scope)
    tilelang.compile(program, out_idx=[1])
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[16\] and destination \[64\]"):
        tilelang_copy_full_slice_mismatch(scope)


def tilelang_copy_tma_with_reshape(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((8, 16), dtype), B: T.Tensor((16, 8), dtype)):
        with T.Kernel(1, threads=128):
            B_shared = T.alloc_shared((16, 8), dtype)
            # The reshaped view makes the logical tile match the shared buffer.
            T.copy(T.reshape(A, (16, 8)), B_shared, prefer_instruction="tma")
            T.copy(B_shared, B)

    return main


def tilelang_copy_tma_without_reshape(dtype=T.float16):
    @T.prim_func
    def main(A: T.Tensor((8, 16), dtype), B: T.Tensor((16, 8), dtype)):
        with T.Kernel(1, threads=128):
            B_shared = T.alloc_shared((16, 8), dtype)
            T.copy(A[:, :], B_shared, prefer_instruction="tma")
            T.copy(B_shared, B)

    return main


def test_tma_hint_requires_explicit_reshape():
    tilelang_copy_tma_with_reshape()
    with pytest.raises(ValueError, match=r"equal logical shapes, got source \[8, 16\] and destination \[16, 8\]"):
        tilelang_copy_tma_without_reshape()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_tma_hint_requires_explicit_reshape_compilation():
    tilelang.compile(tilelang_copy_tma_with_reshape())


def run_tilelang_copy_fp8_e8m0(M=1024, N=1024, block_M=128, block_N=128, src_dtype=T.float8_e8m0fnu, dst_dtype=T.float8_e8m0fnu):
    program = tilelang_copy(M, N, block_M, block_N, src_dtype=src_dtype, dst_dtype=dst_dtype)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
    )
    source = kernel.get_kernel_source()
    assert "fp8_e8_t" in source
    dummy_input = torch.randint(0, 100, (M, N), device="cuda", dtype=torch.int8).view(torch.float8_e8m0fnu)
    output = kernel(dummy_input)
    assert output is not None


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(10, 0)
def test_tilelang_copy_fp8_e8m0():
    run_tilelang_copy_fp8_e8m0(src_dtype=T.float8_e8m0fnu, dst_dtype=T.float8_e8m0fnu)


def run_tilelang_copy_fp4(M=1024, N=1024, block_M=128, block_N=128, src_dtype=T.float4_e2m1fn, dst_dtype=T.float4_e2m1fn):
    program = tilelang_copy(M, N, block_M, block_N, src_dtype=src_dtype, dst_dtype=dst_dtype)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
    )
    source = kernel.get_kernel_source()
    assert "fp4_e2_t" in source
    # For FP4, use same shape as kernel expects, since int8 is used as storage type
    dummy_input = torch.randint(0, 100, (M, N // 2), device="cuda", dtype=torch.int8)
    output = kernel(dummy_input)
    if src_dtype == dst_dtype:
        assert torch.allclose(output.view(torch.int8), dummy_input)
    assert output is not None


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(10, 0)
def test_tilelang_copy_fp4():
    run_tilelang_copy_fp4(src_dtype=T.float4_e2m1fn, dst_dtype=T.float4_e2m1fn)
    run_tilelang_copy_fp4(src_dtype=T.float4_e2m1fn, dst_dtype=T.float16)
    run_tilelang_copy_fp4(src_dtype=T.float4_e2m1fn, dst_dtype=T.bfloat16)


@tilelang.testing.requires_cuda
def test_tilelang_copy_uses_stmatrix_m16n8_for_sm100_int8_shared_store():
    @T.prim_func
    def main(A: T.Tensor((8, 16), T.int8)):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((8, 16), T.int8)
            smem = T.alloc_shared((8, 16), T.int8)

            T.annotate_layout({frag: make_gemm_fragment_8x8_transposed().repeat([1, 2], repeat_on_thread=False)})

            for i, j in T.Parallel(8, 16):
                frag[i, j] = A[i, j]

            T.copy(frag, smem)

    target = {"kind": "cuda", "arch": "sm_100a"}
    with tvm.target.Target(target):
        artifact = tilelang.lower(main, target=target)

    assert "tl::ptx_stmatrix_m16n8_x1_trans" in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()
