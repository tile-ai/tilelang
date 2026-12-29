import math

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.layout import Fragment


@pytest.mark.parametrize("n", [127, 128, 129, 192, 229, 256, 257, 384])
def test_fragment_inferred_index_slots_ragged_width(n: int):
    """Inferred fragment index covers ceildiv(N, T) slots for ragged widths."""
    threads = 128
    frag = Fragment([1, n], forward_thread_fn=lambda i, j: j % threads)
    expected_slots = math.ceil(n / threads)
    assert [int(x) for x in frag.get_output_shape()] == [expected_slots]


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("n", [127, 128, 129, 192, 229, 256, 257, 384])
def test_issue_2398_fragment_ragged_width_copy_parallel(n: int):
    """#2398: T.copy + T.Parallel + T.copy over a fragment with N > T and N % T != 0."""
    threads = 128

    @tilelang.jit(target="cuda", execution_backend="tvm_ffi")
    def kernel(X: T.Tensor((1, n), "float32"), Y: T.Tensor((1, n), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((1, n), "float32")
            T.copy(X, f)
            for i, j in T.Parallel(1, n):
                f[i, j] = f[i, j] * 2.0 + 1.0
            T.copy(f, Y)

    x = torch.arange(n, device="cuda", dtype=torch.float32).reshape(1, n)
    y = torch.empty_like(x)
    kernel(x, y)
    torch.testing.assert_close(y, x * 2.0 + 1.0)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("n", [129, 229, 257])
def test_issue_2398_fragment_ragged_width_parallel_only(n: int):
    """T.Parallel-only chain over a ragged-width fragment without T.copy."""
    threads = 128

    @tilelang.jit(target="cuda", execution_backend="tvm_ffi")
    def kernel(X: T.Tensor((1, n), "float32"), Y: T.Tensor((1, n), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((1, n), "float32")
            for i, j in T.Parallel(1, n):
                f[i, j] = X[i, j]
            for i, j in T.Parallel(1, n):
                f[i, j] = f[i, j] * 3.0
            for i, j in T.Parallel(1, n):
                Y[i, j] = f[i, j]

    x = torch.arange(n, device="cuda", dtype=torch.float32).reshape(1, n)
    y = torch.empty_like(x)
    kernel(x, y)
    torch.testing.assert_close(y, x * 3.0)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    ("shape", "threads"),
    [
        ((2, 100), 128),
        ((3, 75), 128),
        ((1, 150), 96),
    ],
)
def test_issue_2398_fragment_ragged_multidim_and_non_pow2_threads(shape: tuple[int, int], threads: int):
    """Multi-dimensional ragged fragments, non-power-of-two threads, and T.fill/T.clear."""
    m, n = shape

    @tilelang.jit(target="cuda", execution_backend="tvm_ffi")
    def kernel(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, n), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((m, n), "float32")
            acc = T.alloc_fragment((m, n), "float32")
            T.clear(acc)
            T.fill(f, 5.0)
            for i, j in T.Parallel(m, n):
                acc[i, j] = acc[i, j] + f[i, j]
            T.copy(X, f)
            for i, j in T.Parallel(m, n):
                f[i, j] = f[i, j] + acc[i, j]
            T.copy(f, Y)

    x = torch.arange(m * n, device="cuda", dtype=torch.float32).reshape(m, n)
    y = torch.empty_like(x)
    kernel(x, y)
    torch.testing.assert_close(y, x + 5.0)


@tilelang.testing.requires_cuda
def test_issue_2398_fragment_ragged_slice_oob_guard():
    """Guarded padded fragment copy must not touch sentinel elements outside the slice."""
    n = 229
    total = 320
    offset = 17
    threads = 128
    sentinel = -999.0

    @tilelang.jit(target="cuda", execution_backend="tvm_ffi")
    def kernel(X: T.Tensor((1, total), "float32"), Y: T.Tensor((1, total), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((1, n), "float32")
            T.copy(X[0:1, offset : offset + n], f)
            for i, j in T.Parallel(1, n):
                f[i, j] = f[i, j] * 2.0
            T.copy(f, Y[0:1, offset : offset + n])

    x = torch.full((1, total), sentinel, device="cuda", dtype=torch.float32)
    x[0, offset : offset + n] = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.full((1, total), sentinel, device="cuda", dtype=torch.float32)
    kernel(x, y)

    expected = torch.full((1, total), sentinel, device="cuda", dtype=torch.float32)
    expected[0, offset : offset + n] = torch.arange(n, device="cuda", dtype=torch.float32) * 2.0
    torch.testing.assert_close(y, expected)


@tilelang.testing.requires_cuda
def test_issue_2398_replicated_padded_fragment():
    """Replicated ragged fragment must guard both logical bounds and replicas."""
    n = 101
    total = 160
    offset = 13
    threads = 128
    sentinel = -777.0

    @T.prim_func
    def kernel_ir(X: T.Tensor((1, total), "float32"), Y: T.Tensor((1, total), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((1, n), "float32")
            T.annotate_layout(
                {
                    f: T.Fragment(
                        (1, n),
                        forward_fn=lambda i, j, rep: (rep * 64 + j % 64, j // 64),
                        replicate=2,
                    )
                }
            )
            T.copy(X[0:1, offset : offset + n], f)
            for i, j in T.Parallel(1, n):
                f[i, j] = f[i, j] * 2.0 + 3.0
            T.copy(f, Y[0:1, offset : offset + n])

    art = tilelang.compile(kernel_ir, target="cuda", execution_backend="tvm_ffi")
    src = art.get_kernel_source()
    assert f"< {n}" in src
    assert ">> 6) == 0" in src

    x = torch.full((1, total), sentinel, device="cuda", dtype=torch.float32)
    x[0, offset : offset + n] = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.full((1, total), sentinel, device="cuda", dtype=torch.float32)
    art(x, y)

    expected = torch.full((1, total), sentinel, device="cuda", dtype=torch.float32)
    expected[0, offset : offset + n] = torch.arange(n, device="cuda", dtype=torch.float32) * 2.0 + 3.0
    torch.testing.assert_close(y, expected)


@tilelang.testing.requires_cuda
def test_issue_2398_split_replicate_guard_uses_replicate_extent():
    """Replica guard must bound by ReplicateExtent (3), not over-approximated inv OutputShape (4)."""
    threads = 64

    @T.prim_func
    def kernel_ir(counts: T.Tensor((16,), "int32"), thread_hits: T.Tensor((threads,), "int32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((16,), "int32")
            T.annotate_layout(
                {
                    f: T.Fragment(
                        (16,),
                        forward_fn=lambda j, rep: ((rep // 2) * 32 + j * 2 + (rep % 2), 0),
                        replicate=3,
                    )
                }
            )
            for j in T.Parallel(16):
                tx = T.get_thread_binding(0)
                f[j] = tx
                T.atomic_add(counts[j], 1)
                thread_hits[tx] = f[j] + 1

    art = tilelang.compile(kernel_ir, target="cuda", execution_backend="tvm_ffi")
    src = art.get_kernel_source()
    assert "< 3)" in src

    counts = torch.zeros(16, device="cuda", dtype=torch.int32)
    thread_hits = torch.zeros(threads, device="cuda", dtype=torch.int32)
    art(counts, thread_hits)

    assert counts.tolist() == [3] * 16
    expected_hits = [t + 1 if (t < 32 or t % 2 == 0) else 0 for t in range(threads)]
    assert thread_hits.tolist() == expected_hits


@tilelang.testing.requires_cuda
def test_issue_2398_invalid_padded_inverse_rejected():
    """Non-round-tripping padded fragment inverse (shifted mod) must be rejected."""
    n = 229
    threads = 128

    @T.prim_func
    def kernel(X: T.Tensor((1, n), "float32"), Y: T.Tensor((1, n), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((1, n), "float32")
            T.annotate_layout(
                {
                    f: T.Fragment(
                        (1, n),
                        forward_fn=lambda i, j: ((j + 1) % threads, j // threads),
                    )
                }
            )
            for i, j in T.Parallel(1, n):
                f[i, j] = X[i, j]
                Y[i, j] = f[i, j]

    with pytest.raises(Exception, match="non-round-tripping inverse"):
        tilelang.compile(kernel, target="cuda")


@tilelang.testing.requires_cuda
def test_issue_2398_unknown_padded_inverse_rejected():
    """Unverifiable padded fragment inverse exceeding the exact-check cap must be rejected."""
    n = 262200  # > kMaxExactLayoutDomain (262,144)
    threads = 128

    @T.prim_func
    def kernel(X: T.Tensor((1, n), "float32"), Y: T.Tensor((1, n), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((1, n), "float32")
            T.annotate_layout(
                {
                    f: T.Fragment(
                        (1, n),
                        forward_fn=lambda i, j: ((j + 1) % threads, j // threads),
                    )
                }
            )
            for i, j in T.Parallel(1, n):
                f[i, j] = X[i, j]
                Y[i, j] = f[i, j]

    target = tilelang.tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    mod = tilelang.tvm.IRModule.from_expr(kernel)
    mod = tilelang.tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    with target, pytest.raises(Exception, match="could not verify guarded inverse round-trip"):
        tilelang.transform.LayoutInference()(mod)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    ("shape", "use_fragment"),
    [
        ((1024, 300), False),  # 307,200 > kMaxExactLayoutDomain (262,144)
        ((1, 262200), True),  # 262,200 > kMaxExactLayoutDomain (262,144)
    ],
)
def test_issue_2398_large_padded_layout_symbolically_verified(shape: tuple[int, int], use_fragment: bool):
    """Valid padded layouts exceeding the static enumeration cap lower via symbolic proof."""
    m, n = shape
    threads = 128

    @T.prim_func
    def kernel(X: T.Tensor((m, n), "float32"), Y: T.Tensor((m, n), "float32")):
        with T.Kernel(1, threads=threads):
            if use_fragment:
                f = T.alloc_fragment((m, n), "float32")
                for i, j in T.Parallel(m, n):
                    f[i, j] = X[i, j] * 2.0
                    Y[i, j] = f[i, j]
            else:
                for i, j in T.Parallel(m, n):
                    Y[i, j] = X[i, j] * 2.0

    target = tilelang.tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    mod = tilelang.tvm.IRModule.from_expr(kernel)
    mod = tilelang.tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    with target:
        mod = tilelang.transform.LayoutInference()(mod)
        assert "parallel_loop_requires_padding_guard" in mod.script(show_meta=True)
        tilelang.transform.LowerTileOp()(mod)


@tilelang.testing.requires_cuda
def test_issue_2398_reduce_on_padded_fragment_rejected():
    """T.reduce_sum on a padded fragment must fail loudly instead of reducing padding slots."""
    n = 229
    threads = 128

    @T.prim_func
    def kernel(X: T.Tensor((1, n), "float32"), Y: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((1, n), "float32")
            out = T.alloc_fragment((1,), "float32")
            T.copy(X, f)
            T.reduce_sum(f, out, dim=-1)
            T.copy(out, Y)

    with pytest.raises(Exception, match="ReduceOp does not support padded fragment layout"):
        tilelang.compile(kernel, target="cuda")


@tilelang.testing.requires_cuda
def test_issue_2398_reduce_on_padded_dst_fragment_rejected():
    """T.reduce_sum producing a padded reduced/destination fragment must fail loudly."""
    rows, cols = 3, 64
    threads = 128

    @T.prim_func
    def kernel(X: T.Tensor((rows, cols), "float32"), Y: T.Tensor((rows,), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((rows, cols), "float32")
            out = T.alloc_fragment((rows,), "float32")
            for i, j in T.Parallel(rows, cols):
                f[i, j] = X[i, j]
            T.reduce_sum(f, out, dim=1)
            for i in T.Parallel(rows):
                Y[i] = out[i]

    with pytest.raises(Exception, match="ReduceOp does not support padded fragment layout for destination"):
        tilelang.compile(kernel, target="cuda")


@tilelang.testing.requires_cuda
def test_issue_2398_reduce_on_padded_src_exact_coverage_allowed():
    """Padded src fragment with non-padded dst/reduced layout and exact reduction coverage lowers cleanly."""
    threads = 64
    src_layout = Fragment(
        (3, 32, 2),
        forward_thread_fn=lambda m1, m2, k: m2 * 2 + k,
        forward_index_fn=lambda m1, m2, k: (m1 % 2) * 2 + (m1 // 2),
    )
    # 3 * 32 * 2 = 192 < 4 * 64 = 256 -> src_layout is genuinely padded, while
    # the reduced/destination layout (3, 32) -> (3,), rep=2 is exact (192 == 3 * 64)
    # and the reduction along dim=2 covers exactly 2 slots for extent 2.
    assert [int(x) for x in src_layout.get_output_shape()] == [4]

    @tilelang.jit(target="cuda", execution_backend="tvm_ffi")
    def kernel(X: T.Tensor((3, 32, 2), "float32"), Y: T.Tensor((3, 32), "float32")):
        with T.Kernel(1, threads=threads):
            f = T.alloc_fragment((3, 32, 2), "float32")
            out = T.alloc_fragment((3, 32), "float32")
            T.annotate_layout({f: src_layout})
            for m1, m2, k in T.Parallel(3, 32, 2):
                f[m1, m2, k] = X[m1, m2, k]
            T.reduce_sum(f, out, dim=2)
            for m1, m2 in T.Parallel(3, 32):
                Y[m1, m2] = out[m1, m2]

    x = torch.arange(3 * 32 * 2, device="cuda", dtype=torch.float32).reshape(3, 32, 2)
    y = torch.empty((3, 32), device="cuda", dtype=torch.float32)
    kernel(x, y)
    torch.testing.assert_close(y, x.sum(dim=2))


@tilelang.testing.requires_cuda
def test_issue_2398_reduce_on_custom_partial_thread_fragment_allowed():
    """Non-padded partial-thread custom fragment layout in T.reduce_sum still works."""
    rows, width = 2, 512
    thread_offset = 32
    vector_size = 8

    @tilelang.jit(target="cuda", execution_backend="tvm_ffi")
    def kernel(X: T.Tensor((rows, width), "float32"), Y: T.Tensor((rows,), "float32")):
        with T.Kernel(1, threads=128):
            f = T.alloc_fragment((rows, width), "float32")
            out = T.alloc_fragment((rows,), "float32")
            T.annotate_layout(
                {
                    f: T.Fragment(
                        (rows, width),
                        forward_fn=lambda i, j: (
                            thread_offset + j // vector_size,
                            i * vector_size + j % vector_size,
                        ),
                    ),
                    out: T.Fragment(
                        (rows,),
                        forward_fn=lambda i, rep: (thread_offset + rep, i),
                        replicate=64,
                    ),
                }
            )
            for i, j in T.Parallel(rows, width):
                f[i, j] = X[i, j]
            T.reduce_sum(f, out, dim=1)
            for i in T.Parallel(rows):
                Y[i] = out[i]

    x = torch.randn(rows, width, device="cuda", dtype=torch.float32)
    y = torch.empty(rows, device="cuda", dtype=torch.float32)
    kernel(x, y)
    torch.testing.assert_close(y, x.sum(dim=1), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    tilelang.testing.main()
