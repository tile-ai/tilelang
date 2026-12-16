"""Tests for the warp-specialized producer/consumer pass."""

import re

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm as tvm
from tilelang.layout import make_swizzled_layout
from tilelang.backend.target import determine_target


def matmul_pipelined(M, N, K, block_M, block_K, block_N, num_stages, dtype="float16", threads=128):
    """A simple pipelined GEMM using T.copy + T.gemm tile ops."""

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (
            bx,
            by,
        ):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            T.clear(C_local)

            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def device_bound_copy_pipelined(size=16, dtype="float16", threads=128):
    """A TMA-shaped copy whose global base comes from a pointer table."""

    @T.prim_func
    def main(
        src_ptrs: T.Tensor((1,), T.ptr),
        out: T.Tensor((size, size), dtype),
    ):
        with T.Kernel(1, threads=threads):
            src = T.make_tensor(src_ptrs[0], (size, size), dtype)
            shared = T.alloc_shared((size, size), dtype)
            for _ in T.Pipelined(1, num_stages=1):
                T.copy(src, shared)
                T.copy(shared, out)

    return main


def dual_gemm_shared_accumulator(
    M,
    N,
    K0,
    K1,
    block_M,
    block_N,
    block_K,
    num_stages,
    dtype="float16",
    threads=128,
):
    """A prelude GEMM and a pipelined-loop GEMM accumulating into the same
    fragment, mirroring the #2547 `example_mamba_chunk_scan.py` pattern:
    `T.gemm(A0, B0, acc)` runs once before the loop, then
    `T.gemm(A1_k, B1_k, acc)` accumulates into the same `acc` inside a
    `T.Pipelined` loop. Under warp specialization, the prelude GEMM must be
    classified consumer-only so both GEMMs share one thread_range for `acc`.
    """

    @T.prim_func
    def main(
        A0: T.Tensor((M, K0), dtype),
        B0: T.Tensor((K0, N), dtype),
        A1: T.Tensor((M, K1), dtype),
        B1: T.Tensor((K1, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (
            bx,
            by,
        ):
            acc = T.alloc_fragment((block_M, block_N), "float32")
            A0_shared = T.alloc_shared((block_M, K0), dtype)
            B0_shared = T.alloc_shared((K0, block_N), dtype)
            A1_shared = T.alloc_shared((block_M, block_K), dtype)
            B1_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), dtype)

            T.clear(acc)
            T.copy(A0[by * block_M, 0], A0_shared)
            T.copy(B0[0, bx * block_N], B0_shared)
            T.gemm(A0_shared, B0_shared, acc)  # prelude GEMM -> acc

            for ko in T.Pipelined(T.ceildiv(K1, block_K), num_stages=num_stages):
                T.copy(A1[by * block_M, ko * block_K], A1_shared)
                T.copy(B1[ko * block_K, bx * block_N], B1_shared)
                T.gemm(A1_shared, B1_shared, acc)  # loop GEMM -> same acc

            T.copy(acc, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def matmul_windowed_pipelined(
    M,
    N,
    K,
    block_M,
    block_K,
    block_N,
    num_stages,
    window_tiles=2,
    dtype="float16",
    threads=128,
):
    """A pipelined GEMM whose K-loop has a dynamic lower bound."""

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (
            bx,
            by,
        ):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            T.clear(C_local)

            start = T.max(0, bx - (window_tiles - 1))
            end = T.min(T.ceildiv(K, block_K), bx + 1)
            for ko in T.Pipelined(start, end, num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def prelude_tma_wait_sink(block=64, iters=2, dtype="float16", threads=128):
    """A tiled-WS kernel with pre-loop TMA loads consumed at different points."""

    @T.prim_func
    def main(
        Q: T.Buffer((iters * block, block), dtype),
        K_in: T.Buffer((block, block), dtype),
        V_in: T.Buffer((block, block), dtype),
        O: T.Buffer((block, block), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            K_shared = T.alloc_shared((block, block), dtype)
            V_shared = T.alloc_shared((block, block), dtype)
            q = T.alloc_shared((block, block), dtype)
            acc0 = T.alloc_fragment((block, block), "float32")
            acc1 = T.alloc_fragment((block, block), "float32")
            out = T.alloc_fragment((block, block), "float32")

            T.copy(K_in[0, 0], K_shared)
            T.copy(V_in[0, 0], V_shared)
            T.clear(out)
            for ko in T.Pipelined(iters, num_stages=2):
                T.copy(Q[ko * block, 0], q)
                T.clear(acc0)
                T.gemm(K_shared, q, acc0, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.clear(acc1)
                T.gemm(V_shared, q, acc1, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block, block):
                    out[i, j] = acc0[i, j] + acc1[i, j]

            T.copy(out, O[0, 0])

    return main


def prelude_tma_bound_index(block=64, iters=2, dtype="float16", threads=128):
    """Pre-loop TMA load uses a scalar bind that is also consumed in the WS branch."""

    @T.prim_func
    def main(
        Q: T.Buffer((iters * block, block), dtype),
        K_in: T.Buffer((iters * block, block), dtype),
        idx: T.Buffer((1,), "int32"),
        O: T.Buffer((block, block), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            K_shared = T.alloc_shared((block, block), dtype)
            q = T.alloc_shared((block, block), dtype)
            acc = T.alloc_fragment((block, block), "float32")
            out = T.alloc_fragment((block, block), "float32")

            start = idx[0]
            T.copy(K_in[start, 0], K_shared)
            T.clear(out)
            for ko in T.Pipelined(iters, num_stages=2):
                T.copy(Q[ko * block, 0], q)
                T.clear(acc)
                T.gemm(K_shared, q, acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block, block):
                    out[i, j] += acc[i, j] + T.cast(start, "float32")

            T.copy(out, O[0, 0])

    return main


def guarded_prelude_tma_postloop_scalar(block=64, iters=2, dtype="float16", threads=128):
    """Nested guarded pipeline whose post-loop consumer uses a prelude scalar."""

    @T.prim_func
    def main(
        Q: T.Buffer((iters * block * 2, block), dtype),
        K: T.Buffer((iters * block * 2, block), dtype),
        LSE: T.Buffer((block * 2, block), dtype),
        idx: T.Buffer((1,), "int32"),
        O: T.Buffer((block, block), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            Q_shared = T.alloc_shared((block, block), dtype)
            K_shared = T.alloc_shared((block, block), dtype)
            LSE_shared = T.alloc_shared((block, block), dtype)
            acc = T.alloc_fragment((block, block), "float32")

            base = idx[0]
            T.clear(acc)
            if base < block:
                T.copy(LSE[base, 0], LSE_shared)
                for ko in T.Pipelined(iters, num_stages=2):
                    T.copy(Q[ko * block + base, 0], Q_shared)
                    T.copy(K[ko * block + base, 0], K_shared)
                    T.gemm(Q_shared, K_shared, acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block, block):
                    O[i, j] = acc[i, j] + LSE_shared[i, j] + T.cast(base, "float32")

    return main


def explicit_cp_async_wait_position(iters=4, block=16, cp_elems=8, dtype="float16", threads=128):
    """A mixed TMA + explicit cp.async pipeline with cp.async consumed first."""

    @T.prim_func
    def main(
        A: T.Buffer((iters, block), dtype),
        B: T.Buffer((iters, cp_elems), dtype),
        B_out: T.Buffer((iters,), dtype),
        A_out: T.Buffer((iters, block), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            A_shared = T.alloc_shared((block,), dtype)
            B_shared = T.alloc_shared((cp_elems,), dtype)

            for ko in T.Pipelined(iters, num_stages=2):
                T.ptx_cp_async(
                    T.access_ptr(B_shared[0], "w", cp_elems),
                    T.access_ptr(B[ko, 0], "r", cp_elems),
                    cp_elems,
                )
                T.copy(A[ko, 0], A_shared)
                B_out[ko] = B_shared[0]
                for i in T.Parallel(block):
                    A_out[ko, i] = A_shared[i]

    return main


def grouped_gemm_padded_pipelined(
    batch_sizes,
    K,
    N,
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    threads=256,
    dtype="float16",
):
    """Grouped GEMM with padded M tiles to exercise WS shared-prelude local vars."""

    batch_sizes = tuple(batch_sizes)
    batch_count = len(batch_sizes)
    batch_sum = sum(batch_sizes)
    total_m_blocks = sum((size + block_M - 1) // block_M for size in batch_sizes)

    @T.prim_func
    def main(
        A: T.Buffer((batch_sum, K), dtype),
        B: T.Buffer((batch_count, K, N), dtype),
        C: T.Buffer((batch_sum, N), dtype),
        batch_sizes_buf: T.Buffer((batch_count,), "int32"),
        batch_offsets: T.Buffer((batch_count,), "int32"),
        batch_padded_offsets: T.Buffer((batch_count,), "int32"),
    ):
        with T.Kernel(total_m_blocks, T.ceildiv(N, block_N), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")
            cur_batch_idx = T.alloc_var("int32")
            cur_batch_size = T.alloc_var("int32")

            m_start_padded = bx * block_M
            for i in range(batch_count):
                in_cur_batch_idx = m_start_padded >= batch_padded_offsets[i]
                cur_batch_idx = T.if_then_else(in_cur_batch_idx, i, cur_batch_idx)

            cur_batch_size = batch_sizes_buf[cur_batch_idx]
            m_start = m_start_padded - batch_padded_offsets[cur_batch_idx] + batch_offsets[cur_batch_idx]
            actual_rows = T.max(
                0,
                T.min(block_M, cur_batch_size + batch_padded_offsets[cur_batch_idx] - m_start_padded),
            )

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[m_start, ko * block_K], A_shared)
                T.copy(B[cur_batch_idx, ko * block_K, by * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            for i, j in T.Parallel(block_M, block_N):
                if i < actual_rows:
                    C[m_start + i, by * block_N + j] = C_local[i, j]

    return main


def grouped_gemm_reference(A, B, batch_sizes):
    import torch

    outputs = []
    start = 0
    for idx, size in enumerate(batch_sizes):
        end = start + size
        outputs.append(torch.mm(A[start:end], B[idx]))
        start = end
    return torch.cat(outputs, dim=0)


def grouped_gemm_inputs(batch_sizes, K, N, block_M, dtype="float16"):
    import math
    import torch

    batch_sizes = list(batch_sizes)
    batch_offsets = [0]
    batch_padded_offsets = [0]
    for i in range(len(batch_sizes) - 1):
        batch_offsets.append(batch_offsets[-1] + batch_sizes[i])
        batch_padded_offsets.append(batch_padded_offsets[-1] + math.ceil(batch_sizes[i] / block_M) * block_M)

    A = torch.randn(sum(batch_sizes), K, dtype=getattr(torch, dtype), device="cuda")
    B = torch.randn(len(batch_sizes), K, N, dtype=getattr(torch, dtype), device="cuda")
    batch_sizes_t = torch.tensor(batch_sizes, dtype=torch.int32, device="cuda")
    batch_offsets_t = torch.tensor(batch_offsets, dtype=torch.int32, device="cuda")
    batch_padded_offsets_t = torch.tensor(batch_padded_offsets, dtype=torch.int32, device="cuda")
    return A, B, batch_sizes_t, batch_offsets_t, batch_padded_offsets_t


def _find_after(src, needle, start=0):
    pos = src.find(needle, start)
    assert pos >= 0, f"missing substring: {needle}"
    return pos


def _count_device_bound_copy_annotations(func):
    annotated = 0
    total = 0

    def _visit(node):
        nonlocal annotated, total
        if not isinstance(node, tvm.tirx.Call) or not isinstance(node.op, tvm.ir.Op):
            return
        if str(node.op.name) not in {
            "tl.tileop.copy",
            "tl.tileop.async_copy",
            "tl.tileop.tma_copy",
        }:
            return
        total += 1
        value = node.annotations.get("tma_descriptor_base_is_device_bound") if node.annotations else None
        if isinstance(value, tvm.tirx.IntImm) and int(value.value) != 0:
            annotated += 1

    tvm.tirx.stmt_functor.post_order_visit(func.body, _visit)
    return annotated, total


def _compile_grouped_gemm_ws(batch_sizes=(63, 77), K=128, N=128, block_M=64, block_N=64, block_K=32):
    pass_configs = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False}
    func = grouped_gemm_padded_pipelined(batch_sizes, K, N, block_M, block_N, block_K)
    kernel = _compile_tvm_ffi(func, pass_configs, out_idx=[2])
    return kernel, batch_sizes


@tilelang.testing.requires_cuda
def test_tiled_ws_skips_device_bound_tma_descriptor_base():
    func = device_bound_copy_pipelined().with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.cuda.transform.AnnotateDeviceBoundTmaCopies()(mod)
    mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)

    annotated, total = _count_device_bound_copy_annotations(mod["main"])
    assert (annotated, total) == (1, 2)

    script = mod["main"].script()
    assert "tl_tiled_ws_applied" not in script
    assert "T.tma_copy" not in script


@tilelang.testing.requires_cuda
def test_tiled_ws_places_producer_in_first_warp_group():
    """Auto-WS should put the producer in the low threadIdx.x partition."""

    func = matmul_pipelined(64, 64, 64, 64, 32, 64, num_stages=2).with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
    script = mod["main"].script()

    assert "tl_tiled_ws_applied" in script
    branch = _find_after(script, "if tx < 128:")
    producer_tma = _find_after(script, "T.tma_copy", branch)
    consumer_branch = _find_after(script, "else:", producer_tma)
    consumer_gemm = _find_after(script, "T.gemm", consumer_branch)

    assert branch < producer_tma < consumer_branch < consumer_gemm
    assert "if 128 <= tx:" not in script


@tilelang.testing.requires_cuda
def test_tiled_ws_accepts_int64_pipeline_indices():
    """Inductor-style TIR may use int64 shapes and loop extents."""

    func = matmul_pipelined(
        T.int64(32),
        T.int64(1024),
        T.int64(256),
        T.int64(32),
        T.int64(64),
        T.int64(128),
        num_stages=4,
        dtype="bfloat16",
    ).with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
    script = mod["main"].script()

    assert "tl_tiled_ws_applied" in script
    assert "T.tma_copy" in script


def _run_grouped_gemm_ws(kernel, batch_sizes, K=128, N=128, block_M=64, dtype="float16"):
    import torch

    A, B, batch_sizes_t, batch_offsets_t, batch_padded_offsets_t = grouped_gemm_inputs(batch_sizes, K, N, block_M, dtype)
    out = kernel(A, B, batch_sizes_t, batch_offsets_t, batch_padded_offsets_t)
    ref = grouped_gemm_reference(A.float(), B.float(), batch_sizes)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)
    return out


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_stage1_dynamic_loop_start():
    """Stage-1 tiled WS should handle dynamic pipeline loop bounds."""
    import torch

    M, N, K = 64, 128, 64
    block_M, block_K, block_N = 64, 32, 64
    func = matmul_windowed_pipelined(
        M,
        N,
        K,
        block_M,
        block_K,
        block_N,
        num_stages=1,
        window_tiles=2,
    )
    target = determine_target()
    kernel = tilelang.compile(func, target=target, out_idx=[2])
    source = kernel.get_kernel_source()

    assert "__launch_bounds__(256, 1)" in source

    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)

    ref = torch.zeros(M, N, dtype=torch.float32, device="cuda")
    num_k_tiles = (K + block_K - 1) // block_K
    num_n_tiles = (N + block_N - 1) // block_N
    for bx in range(num_n_tiles):
        start = max(0, bx - 1)
        end = min(num_k_tiles, bx + 1)
        n_slice = slice(bx * block_N, min((bx + 1) * block_N, N))
        acc = torch.zeros(M, n_slice.stop - n_slice.start, dtype=torch.float32, device="cuda")
        for ko in range(start, end):
            k_slice = slice(ko * block_K, min((ko + 1) * block_K, K))
            acc += A[:, k_slice].float() @ B[k_slice, n_slice].float()
        ref[:, n_slice] = acc

    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_correctness():
    """End-to-end correctness test: pipelined GEMM via tiled WS."""
    import torch

    M, N, K = 256, 256, 256
    func = matmul_pipelined(M, N, K, 64, 32, 64, num_stages=2)
    target = determine_target()
    kernel = tilelang.compile(func, target=target, out_idx=[2])

    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)

    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_stage3():
    """Pipelined GEMM with 3 stages."""
    import torch

    M, N, K = 512, 512, 512
    func = matmul_pipelined(M, N, K, 128, 64, 128, num_stages=3)
    target = determine_target()
    kernel = tilelang.compile(func, target=target, out_idx=[2])

    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)

    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_dual_gemm_shared_accumulator_correctness():
    """Regression test for #2547.

    A prelude GEMM and a pipelined-loop GEMM accumulate into the same
    fragment. Before the fix, `LocalAccessCollector` never recorded the
    prelude GEMM's write to `acc`, so it was misclassified as
    `kKeepSharedPrelude` and stayed in the shared `[0, 2*threads)` prelude,
    while the loop GEMM ran consumer-only in `[threads, 2*threads)`.
    `LayoutInference` then aborted with "Get different layout for acc"
    because the two GEMMs disagreed on `acc`'s thread_range.
    """
    import torch

    M, N, K0, K1 = 64, 64, 64, 128
    block_M, block_N, block_K = 64, 64, 64
    func = dual_gemm_shared_accumulator(M, N, K0, K1, block_M, block_N, block_K, num_stages=2)
    target = determine_target()
    kernel = tilelang.compile(func, target=target, out_idx=[4])

    A0 = torch.randn(M, K0, dtype=torch.float16, device="cuda")
    B0 = torch.randn(K0, N, dtype=torch.float16, device="cuda")
    A1 = torch.randn(M, K1, dtype=torch.float16, device="cuda")
    B1 = torch.randn(K1, N, dtype=torch.float16, device="cuda")
    C = kernel(A0, B0, A1, B1)

    ref = A0.float() @ B0.float() + A1.float() @ B1.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_dual_gemm_shared_accumulator_disable_wgmma():
    """Same dual-GEMM-into-one-accumulator pattern, with WGMMA disabled.

    #2547 showed the crash was gated purely by warp specialization, not by
    WGMMA instruction selection: `tl.disable_wgmma=True` (WS still on) hit
    the identical thread_range conflict on an MMA-shaped fragment, so this
    is not an "accumulator unsupported" guard but a thread-range bookkeeping
    defect in the WS pass itself.
    """
    import torch

    M, N, K0, K1 = 64, 64, 64, 128
    block_M, block_N, block_K = 64, 64, 64
    func = dual_gemm_shared_accumulator(M, N, K0, K1, block_M, block_N, block_K, num_stages=2)
    target = determine_target()
    kernel = tilelang.compile(
        func,
        target=target,
        out_idx=[4],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WGMMA: True},
    )

    A0 = torch.randn(M, K0, dtype=torch.float16, device="cuda")
    B0 = torch.randn(K0, N, dtype=torch.float16, device="cuda")
    A1 = torch.randn(M, K1, dtype=torch.float16, device="cuda")
    B1 = torch.randn(K1, N, dtype=torch.float16, device="cuda")
    C = kernel(A0, B0, A1, B1)

    ref = A0.float() @ B0.float() + A1.float() @ B1.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


def _compile_tvm_ffi(func, pass_configs=None, **kwargs):
    with tilelang.testing.without_kernel_cache():
        return tilelang.compile(
            func,
            target="cuda",
            execution_backend="tvm_ffi",
            pass_configs=pass_configs or {},
            **kwargs,
        )


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_swizzled_layout_allows_ws():
    """Swizzled layout on a TMA copy target should NOT block warp specialization.

    Swizzled layouts are valid TMA layouts (TMA supports 32B/64B/128B swizzle).
    Layout::Expand correctly handles MVB expansion for swizzled layouts.
    """
    import torch

    M, N, K = 256, 256, 256
    block_M, block_K, block_N = 64, 64, 64

    @T.prim_func
    def gemm_swizzled(
        A: T.Buffer((M, K), "float16"),
        B: T.Buffer((K, N), "float16"),
        C: T.Buffer((M, N), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), "float16")
            B_shared = T.alloc_shared((block_K, block_N), "float16")
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            T.annotate_layout({A_shared: make_swizzled_layout(A_shared), B_shared: make_swizzled_layout(B_shared)})

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    pass_configs = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False}
    kernel = _compile_tvm_ffi(gemm_swizzled, pass_configs, out_idx=[2])
    src = kernel.get_kernel_source()

    # WS should be applied: launch bounds should include producer warp group
    assert "__launch_bounds__(256, 1)" in src
    # TMA loads should be present
    assert "tl::tma_load" in src

    # Correctness check
    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)
    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_incompatible_layout_blocks_ws():
    """A non-swizzle, non-linear layout on ALL TMA copy targets should block WS.

    If every copy that could be a TMA producer has an incompatible layout,
    there are no real TMA candidates and WS should not apply.
    """
    from tilelang.layout import Layout

    M, K = 16, 128
    block_m, block_k = 16, 128

    # A padded layout: (i, j) -> i * (block_k + 8) + j
    # This is neither a swizzle layout nor a linear layout (output shape != input shape).
    padded_continuous = block_k + 8
    padded_layout = Layout([block_m, block_k], lambda i, j: i * padded_continuous + j)

    @T.prim_func
    def copy_with_padded_layout(
        x: T.Tensor((M, K), "float16"),
        y: T.Tensor((M, K), "float16"),
    ):
        with T.Kernel(T.ceildiv(M, block_m), threads=128) as pid_m:
            x_shared = T.alloc_shared((block_m, block_k), "float16")

            T.annotate_layout({x_shared: padded_layout})

            for _ in T.Pipelined(1, num_stages=1):
                T.copy(x[pid_m * block_m, 0], x_shared)
                T.copy(x_shared, y[pid_m * block_m, 0])

    pass_configs = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False}
    kernel = _compile_tvm_ffi(copy_with_padded_layout, pass_configs, out_idx=[1])
    src = kernel.get_kernel_source()

    # WS should NOT be applied: no producer/consumer split
    assert "__launch_bounds__(256, 1)" not in src


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_sinks_preloop_tma_waits_into_consumer():
    """Pre-loop TMA loads should not emit immediate waits in the common prelude."""

    pass_configs = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False}
    kernel = _compile_tvm_ffi(prelude_tma_wait_sink(), pass_configs, out_idx=[3])
    src = kernel.get_kernel_source()

    k_load = src.find("tl::tma_load(K_in_desc")
    v_load = src.find("tl::tma_load(V_in_desc")
    branch = src.find("if (((int)threadIdx.x) < 128)")
    first_wait = src.find(".wait(0)")

    assert min(k_load, v_load, branch, first_wait) >= 0
    assert k_load < v_load < branch < first_wait


@tilelang.testing.requires_cuda
def test_tiled_ws_explicit_cp_async_wait_precedes_first_consumer_read():
    """Explicit cp.async destinations must pull the consumer wait earlier."""

    func = explicit_cp_async_wait_position().with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
    script = mod["main"].script()

    assert "tl_tiled_ws_applied" in script
    assert "T.ptx_cp_async" in script
    assert "T.tma_copy" in script

    consumer_branch = _find_after(script, "else:")
    wait = _find_after(script, "T.mbarrier_wait_parity", consumer_branch)
    cp_async_read = _find_after(script, "B_out[ko] = B_shared[0]", consumer_branch)
    tma_read = _find_after(script, "A_out[ko, i] = A_shared", consumer_branch)

    assert wait < cp_async_read < tma_read


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_keeps_preloop_tma_scalar_bind_shared():
    """Scalar binds used by common pre-loop TMA copies must stay before WS."""

    pass_configs = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False}
    kernel = _compile_tvm_ffi(prelude_tma_bound_index(), pass_configs, out_idx=[3])
    src = kernel.get_kernel_source()

    start_bind = _find_after(src, "int start =")
    k_load = _find_after(src, "tl::tma_load(K_in_desc")
    branch = _find_after(src, "if (((int)threadIdx.x) < 128)")

    assert start_bind < k_load < branch


@tilelang.testing.requires_cuda
def test_tiled_ws_propagates_nested_postloop_liveness_to_outer_prelude():
    """Outer scalar binds used by nested post-loop consumers must stay shared."""

    func = guarded_prelude_tma_postloop_scalar().with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
    script = mod["main"].script()

    assert "tl_tiled_ws_applied" in script
    shared_base = _find_after(script, "base: T.int32 = idx[0]")
    guard = _find_after(script, "if base < 64:")
    branch = _find_after(script, 'T.attr([128, 128], "kWarpSpecializationScope", 0)')
    producer_base = script.find("base = idx[0]", branch)

    assert shared_base < guard < branch
    assert producer_base < 0


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_keeps_shared_prelude_local_vars_for_grouped_gemm():
    """Shared-prelude grouped-gemm indices must stay outside WS branches."""
    kernel, batch_sizes = _compile_grouped_gemm_ws()
    src = kernel.get_kernel_source()

    branch = _find_after(src, "if (((int)threadIdx.x) < 128)")
    cur_batch_idx_loop = _find_after(src, "for (int i = 0; i < 2; ++i)")
    m_start = _find_after(src, "int m_start =")
    actual_rows = _find_after(src, "int actual_rows =")

    assert cur_batch_idx_loop < m_start < actual_rows < branch
    _run_grouped_gemm_ws(kernel, batch_sizes)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_does_not_clone_local_var_into_producer_branch():
    """Producer branch should reuse shared local.var state instead of cloning it."""
    kernel, batch_sizes = _compile_grouped_gemm_ws()
    src = kernel.get_kernel_source()

    assert "cur_batch_idx_producer_ws" not in src
    assert "cur_batch_size_producer_ws" not in src
    assert "tl::tma_load(B_desc" in src
    assert "cur_batch_idx);" in src
    _run_grouped_gemm_ws(kernel, batch_sizes)


def guarded_page_table_gather(store_first):
    """Guarded pipelined gather with a local flag store next to a page lookup."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            valid = T.alloc_var(T.int32)
            valid = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    if store_first:
                        valid = 1
                        page = table[idx]
                    else:
                        page = table[idx]
                        valid = 1
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_guarded_page_table_binding_after_local_store():
    """A local store before a page-table lookup must not strand the binding.

    Regression test for #5349: with `valid = 1` before `page = table[idx]`
    inside the guard, warp specialization left `page` unbound in the
    producer and lowering failed in MakePackedAPI. Both statement orders
    must lower, with the producer reading the page table for its TMA load.
    """
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    for store_first in (True, False):
        with target:
            artifact = tilelang.lower(guarded_page_table_gather(store_first), target=target)
        source = artifact.kernel_source
        assert "tl::tma_load(" in source
        assert "table[" in source

    # Independent case: the skipped store stays only in the consumer while
    # the page binding moves to the producer.
    script = _producer_consumer_ws_script(guarded_page_table_gather(True))
    consumer_branch = _find_after(script, "else:")
    page_bind = _find_after(script, "page: T.int32 = table[idx]")
    valid_store = _find_after(script, "valid[0] = 1")
    assert script.count("valid[0] = 1") == 1
    assert page_bind < consumer_branch < valid_store
    # The producer's page lookup and TMA copy must stay inside the
    # validity guard: ids[k] = -1 must not trigger a table lookup the
    # original kernel skips.
    producer_guard = _find_after(script, "if idx >= 0:")
    producer_tma = _find_after(script, "T.tma_copy(")
    assert producer_guard < page_bind < producer_tma < consumer_branch


def _producer_consumer_ws_script(func):
    func = func.with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
    return mod["main"].script()


def guarded_page_table_gather_from_local(aliased):
    """Guarded gather whose page binding reads the local store's buffer."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            state = T.alloc_local((2,), T.int32)
            state_view = T.view(state, (2,))
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    state[0] = table[idx]
                    if aliased:
                        page = state_view[0]
                    else:
                        page = state[0]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_local_store_skip_conflict_fallback():
    """A binding reading the kept store's buffer must not move past it.

    The producer-needed `page` binding reads the buffer the skipped local
    store writes, directly or through a `T.view` alias sharing the same
    data Var. Moving it into the producer would read the unwritten value,
    and merely refusing movement would leave the producer's TMA copy
    reading an unbound `page`, so warp specialization must be skipped for
    the loop and the module must still lower.
    """
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    for aliased in (False, True):
        func = guarded_page_table_gather_from_local(aliased)
        script = _producer_consumer_ws_script(func)
        assert "else:" not in script
        state_store = _find_after(script, "state[0] = table[idx]")
        page_bind = _find_after(script, "page: T.int32 = state")
        assert state_store < page_bind
        with target:
            tilelang.lower(func, target=target)


def guarded_page_table_gather_stateful(variant):
    """Guarded gather where a kept store updates state read outside flat_stmts.

    The local `state` is read by a peeled leading binding (`outer`/`inner`)
    or by the loop-body guard itself (`condition`), and a kept consumer
    store increments it each iteration.
    """

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            state = T.alloc_local((2,), T.int32)
            state[0] = 0
            for k in T.Pipelined(4, num_stages=2):
                if variant == "outer":
                    idx = state[0]
                    if idx >= 0:
                        state[0] = state[0] + 1
                        page = table[idx]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                elif variant == "inner":
                    if ids[k] >= 0:
                        idx = state[0]
                        state[0] = state[0] + 1
                        page = table[idx]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                else:  # condition
                    if state[0] >= 0:
                        state[0] = state[0] + 1
                        page = table[ids[k]]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_local_store_skip_peeled_state_conflict():
    """A kept store updating peeled/guard-read state must refuse the skip.

    The peeled leading bindings and the loop-body guard are duplicated
    into the producer, so if a kept consumer store updates the local state
    they read, moving the page binding into the producer would leave the
    producer's copy of that state stale (never incremented). Refusing
    movement alone would leave the producer reading an unbound `page`, so
    warp specialization must be skipped for the loop and the module must
    still lower. The independent-flag case that should still move is
    covered by test_tiled_ws_guarded_page_table_binding_after_local_store.
    """
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    for variant in ("outer", "inner", "condition"):
        func = guarded_page_table_gather_stateful(variant)
        script = _producer_consumer_ws_script(func)
        assert "else:" not in script
        state_store = _find_after(script, "state[0] = state[0] + 1")
        page_bind = _find_after(script, "page: T.int32 = table[")
        assert state_store < page_bind
        with target:
            tilelang.lower(func, target=target)


def guarded_page_table_gather_suffix_state(aliased=False, independent=False):
    """Guarded gather with a consumer suffix write after the wait.

    The moved `page` binding reads local `state` (directly or through a
    `T.view` alias) that the consumer suffix increments each iteration, or
    reads only the page table while the suffix writes an independent flag.
    """

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            state = T.alloc_local((2,), T.int32)
            state_view = T.view(state, (2,))
            valid = T.alloc_var(T.int32)
            state[0] = 0
            valid = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    valid = 1
                    if independent:
                        page = table[idx]
                    elif aliased:
                        page = table[state_view[0]]
                    else:
                        page = table[state[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                    if independent:
                        valid = 0
                    else:
                        state[0] = state[0] + 1
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_suffix_write_conflict_skips_ws():
    """A suffix write to state read by a moved binding is loop-carried.

    `page = table[state[0]]` moved into the producer would read stale
    state every iteration because the consumer suffix increment never
    reaches the producer copy, so warp specialization must be skipped
    for the loop (direct and `T.view`-aliased reads alike) and the module
    must still lower. An independent suffix flag write must not block
    movement.
    """
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    for aliased in (False, True):
        func = guarded_page_table_gather_suffix_state(aliased=aliased)
        script = _producer_consumer_ws_script(func)
        assert "else:" not in script
        page_bind = _find_after(script, "page: T.int32 = table[")
        state_store = _find_after(script, "state[0] = state[0] + 1")
        assert page_bind < state_store
        with target:
            tilelang.lower(func, target=target)

    script = _producer_consumer_ws_script(guarded_page_table_gather_suffix_state(independent=True))
    consumer_branch = _find_after(script, "else:")
    page_bind = _find_after(script, "page: T.int32 = table[idx]")
    producer_guard = _find_after(script, "if idx >= 0:")
    producer_tma = _find_after(script, "T.tma_copy(")
    assert producer_guard < page_bind < producer_tma < consumer_branch


def guarded_page_table_gather_peeled_suffix_state(variant):
    """Guarded gather whose peeled binding/guard reads suffix-updated state.

    The moved `page` binding reads only `idx`, but the peeled
    `idx = state[0]` (outer/inner) or the loop guard itself (`condition`)
    reads local `state` that the consumer suffix increments each
    iteration.
    """

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            state = T.alloc_local((2,), T.int32)
            valid = T.alloc_var(T.int32)
            state[0] = 0
            valid = 0
            for k in T.Pipelined(4, num_stages=2):
                if variant == "outer":
                    idx = state[0]
                    if idx >= 0:
                        valid = 1
                        page = table[idx]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                        state[0] = state[0] + 1
                elif variant == "inner":
                    if ids[k] >= 0:
                        idx = state[0]
                        valid = 1
                        page = table[idx]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                        state[0] = state[0] + 1
                else:  # condition
                    if state[0] >= 0:
                        valid = 1
                        page = table[ids[k]]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                        state[0] = state[0] + 1
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_suffix_write_conflicts_with_peeled_binding():
    """Suffix writes must be checked against peeled bindings and the guard.

    Comparing suffix writes only against the selected prefix misses a
    peeled `idx = state[0]` (or a state-dependent guard): the producer
    copy of `state` never observes the consumer suffix increment, so it
    would select the same page every iteration. Warp specialization
    must be skipped for the loop and the module must still lower.
    """
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    for variant in ("outer", "inner", "condition"):
        func = guarded_page_table_gather_peeled_suffix_state(variant)
        script = _producer_consumer_ws_script(func)
        assert "else:" not in script
        assert "num_stages" not in script
        with target:
            tilelang.lower(func, target=target)


def declined_and_specialized_gather_loops():
    """One declined pipelined loop and one specialized loop in one PrimFunc."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        out2: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
        touched: T.Tensor((256,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            state = T.alloc_local((2,), T.int32)
            valid = T.alloc_var(T.int32)
            state[0] = 0
            valid = 0
            with T.sblock("declined"):
                touched[T.get_thread_binding()] = 1
                for k in T.Pipelined(4, num_stages=2):
                    idx = ids[k]
                    if idx >= 0:
                        valid = 1
                        page = table[state[0]]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                        state[0] = state[0] + 1
            with T.sblock("specialized"):
                for k in T.Pipelined(4, num_stages=2):
                    idx2 = ids[k]
                    if idx2 >= 0:
                        page2 = table[idx2]
                        T.copy(pages[page2, :, :], tile)
                        T.copy(tile, out2[k, :, :])
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_declined_loop_strips_num_stages():
    """A declined loop cannot coexist with a specialized sibling loop.

    Specializing the sibling widens the thread extent to 128+128, so the
    declined loop's unguarded `touched[threadIdx.x] = 1` would also write
    entries 128-255, and the sibling producer would run concurrently with
    the declined loop over the shared tile. The pass must fall back at
    function level: no warp specialization, the original 128-thread
    extent, and no `num_stages` left for pipeline planning. The module
    must still lower.
    """
    func = declined_and_specialized_gather_loops()
    script = _producer_consumer_ws_script(func)
    assert "else:" not in script
    assert "num_stages" not in script
    assert 'tx = T.launch_thread("threadIdx.x", 128)' in script
    assert "touched[tx] = 1" in script
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        tilelang.lower(func, target=target)


def two_launch_gather_and_combine(combine_first=False):
    """Specialized gather launch plus one-stage no-TMA combine launch."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        touched: T.Tensor((256,), T.int32),
    ):
        if combine_first:
            with T.Kernel(1, threads=128):
                acc = T.alloc_fragment((64, 64), T.float32)
                T.clear(acc)
                for k in T.Pipelined(4, num_stages=1):
                    touched[T.get_thread_binding()] = k
                    for i, j in T.Parallel(64, 64):
                        acc[i, j] += 1.0
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    page = table[idx]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
        if not combine_first:
            with T.Kernel(1, threads=128):
                acc = T.alloc_fragment((64, 64), T.float32)
                T.clear(acc)
                for k in T.Pipelined(4, num_stages=1):
                    touched[T.get_thread_binding()] = k
                    for i, j in T.Parallel(64, 64):
                        acc[i, j] += 1.0

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_declined_launch_does_not_undo_sibling_launch():
    """A declined loop only falls back its own T.Kernel launch.

    Regression test for the #5349 B200 retest: the attention launch
    specializes and keeps its TMA loads, but the separate combine
    launch has a one-stage pipeline with no TMA producer and
    declines. The mixed declined/specialized fallback used to run
    for the whole PrimFunc, undoing warp specialization in the
    attention launch as well (0 TMA loads, ~8x slower on B200).
    Separate launches have separate thread extents and a launch
    boundary between them, so the fallback is scoped to the
    affected launch; sibling loops sharing one launch keep the
    whole-launch fallback (see the declined-loop test above).
    """
    for combine_first in (False, True):
        func = two_launch_gather_and_combine(combine_first=combine_first)
        script = _producer_consumer_ws_script(func)
        assert "kWarpSpecializationScope" in script
        assert script.count("T.tma_copy(") >= 1
        assert "num_stages" not in script
        # The combine launch keeps its original 128-thread extent.
        assert 'tx = T.launch_thread("threadIdx.x", 128)' in script
        assert "touched[tx] = k" in script
        target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
        with target:
            artifact = tilelang.lower(func, target=target)
        assert artifact.kernel_source.count("tl::tma_load(") >= 1


def guarded_page_table_gather_view_init():
    """Page binding reads local storage through a view; init is pre-loop."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            B = T.alloc_local((2,), T.int32)
            V = T.view(B, (2,))
            valid = T.alloc_var(T.int32)
            B[0] = 1
            valid = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    valid = B[0]
                    page = table[V[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_view_alias_read_gets_producer_init():
    """A producer read through a T.view alias needs the base initializer.

    `valid = B[0]` stays in the consumer while `page = table[V[0]]` moves
    to the producer. Matching the view read to `B`'s storage by data Var
    must duplicate `B[0] = 1` into the producer (on its cloned buffer,
    with the view remapped to the clone); handle identity left the
    initializer only in the consumer and the producer reading
    uninitialized storage.
    """
    func = guarded_page_table_gather_view_init()
    script = _producer_consumer_ws_script(func)
    consumer_branch = _find_after(script, "else:")
    producer_init = _find_after(script, "B_producer_ws[0] = 1")
    page_bind = _find_after(script, "page: T.int32 = table[V[0]]")
    assert producer_init < page_bind < consumer_branch
    assert "data=B_producer_ws.data" in script
    assert script.count("B[0] = 1") == 1
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        tilelang.lower(func, target=target)


def guarded_page_table_gather_access_ptr_init():
    """Page binding reads a view initialized through access_ptr pre-loop."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            B = T.alloc_local((2,), T.int32)
            V = T.view(B, (2,))
            valid = T.alloc_var(T.int32)
            T.evaluate(T.call_extern("void", "init_page", T.access_ptr(V[0], "w", 1)))
            valid = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    valid = B[0]
                    page = table[V[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_access_ptr_init_matches_view_read():
    """access_ptr writes must share the view read's canonical storage.

    The pre-loop initializer writes through `T.access_ptr(V, "w")` while
    the producer page binding reads `V[0]`. Recording the alias handle
    for the pointer write separated it from the canonical read key, so
    the initializer stayed in the shared prelude, `B` was cloned for
    the producer anyway, and the producer read uninitialized cloned
    storage. The initializer must reach the producer branch (on the
    clone, with the view remapped) before the page binding.
    """
    script = _producer_consumer_ws_script(guarded_page_table_gather_access_ptr_init())
    producer_branch = _find_after(script, "if tx < 128:")
    consumer_branch = _find_after(script, "else:", producer_branch)
    producer = script[producer_branch:consumer_branch]
    # Scope every check to the producer branch: an initializer left in
    # the common prelude writing the original allocation must not pass,
    # and the view the initializer writes through must be the same
    # cloned storage the page binding reads.
    clone_view = _find_after(producer, "data=B_producer_ws.data")
    producer_init = _find_after(producer, "init_page", clone_view)
    page_bind = _find_after(producer, "page: T.int32 = table[V[0]]", producer_init)
    assert clone_view < producer_init < page_bind
    assert "init_page" not in script[:producer_branch]


def guarded_page_table_gather_mixed_cp_async():
    """Mixed cp.async + TMA producer using the moved page binding."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        aux: T.Tensor((8, 8), T.float16),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            aux_shared = T.alloc_shared((8,), T.float16)
            valid = T.alloc_var(T.int32)
            valid = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    valid = 1
                    page = table[idx]
                    T.ptx_cp_async(
                        T.access_ptr(aux_shared[0], "w", 8),
                        T.access_ptr(aux[page, 0], "r", 8),
                        8,
                    )
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_mixed_cp_async_after_page_binding():
    """Required bindings must dominate SIMT/cp.async producer uses.

    `valid = 1` stays in the consumer and `page = table[idx]` moves to
    the producer prefix, but SIMT/cp.async statements were emitted
    before that prefix, so the cp.async read `aux[page, 0]` before
    `page` was defined in the producer branch.
    """
    script = _producer_consumer_ws_script(guarded_page_table_gather_mixed_cp_async())
    consumer_branch = _find_after(script, "else:")
    page_bind = _find_after(script, "page: T.int32 = table[idx]")
    cp_async = _find_after(script, "T.ptx_cp_async(")
    tma_copy = _find_after(script, "T.tma_copy(")
    assert page_bind < cp_async < tma_copy < consumer_branch
    assert script.count("valid[0] = 1") == 1


def guarded_page_table_gather_shared_index_reorder():
    """Prefix updates a shared index a cp.async reads with the page."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        aux: T.Tensor((8, 8), T.float16),
        sel: T.Tensor((4, 1), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            aux_shared = T.alloc_shared((8,), T.float16)
            S = T.alloc_shared((1,), T.int32)
            valid = T.alloc_var(T.int32)
            valid = 0
            S[0] = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    valid = 1
                    page = table[idx]
                    T.ptx_cp_async(
                        T.access_ptr(aux_shared[0], "w", 8),
                        T.access_ptr(aux[page + S[0], 0], "r", 8),
                        8,
                    )
                    T.copy(sel[k : k + 1, :], S)
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                    seen[0] = aux_shared[0]
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_shared_index_conflict_declines_ws():
    """Early prefix emission must not reorder shared-memory accesses.

    The cp.async reads `aux[page + S[0], 0]` before the synchronous
    copy updates the shared index `S`. Emitting the producer prefix
    (page binding plus that copy) ahead of the cp.async made it copy
    the row selected by the updated index. Local-access summaries
    cannot see shared memory, so the conflict gate missed it; warp
    specialization must decline for this loop instead.
    """
    func = guarded_page_table_gather_shared_index_reorder()
    script = _producer_consumer_ws_script(func)
    assert "kWarpSpecializationScope" not in script
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        tilelang.lower(func, target=target)


def guarded_page_table_gather_clear_acc():
    """Guarded gather with an accumulator clear between copy and GEMM."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float32),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            acc = T.alloc_fragment((64, 64), T.float32)
            valid = T.alloc_var(T.int32)
            valid = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    valid = 1
                    page = table[idx]
                    T.copy(pages[page, :, :], tile)
                    T.clear(acc)
                    T.gemm(tile, tile, acc)
                    T.copy(acc, out[k, :, :])
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


def guarded_page_table_gather_fill_conflict():
    """Guarded gather whose page binding reads the buffer a fill writes."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            state = T.alloc_local((1,), T.int32)
            state[0] = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    T.fill(state, 1)
                    page = table[state[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_accumulator_clear_keeps_ws_and_tma():
    """An independent accumulator clear must not decline warp specialization.

    Regression test for the #5349 follow-up: `T.clear(acc)` between the
    guarded page copy and the first GEMM lowers to a `T.fill` on a local
    fragment. The prefix scan could neither move it to the producer nor
    skip it, and since the producer needs the page binding the pass
    declined warp specialization for the whole block, losing the TMA
    loads. The fill now stays in the consumer while the page binding
    moves to the producer. A fill that writes state the page binding
    reads must still decline instead of moving the binding past it.
    """
    func = guarded_page_table_gather_clear_acc()
    script = _producer_consumer_ws_script(func)
    consumer_branch = _find_after(script, "else:")
    page_bind = _find_after(script, "page: T.int32 = table[idx]")
    producer_guard = _find_after(script, "if idx >= 0:")
    producer_tma = _find_after(script, "T.tma_copy(")
    fill = _find_after(script, "T.fill(")
    assert script.count("T.fill(") == 1
    assert producer_guard < page_bind < producer_tma < consumer_branch < fill

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        artifact = tilelang.lower(func, target=target)
    assert "tl::tma_load(" in artifact.kernel_source

    conflict = guarded_page_table_gather_fill_conflict()
    conflict_script = _producer_consumer_ws_script(conflict)
    assert "kWarpSpecializationScope" not in conflict_script
    with target:
        tilelang.lower(conflict, target=target)


def guarded_gather_multigroup(segment_writes_tile=False):
    """Two producer groups with the first tile consumed between copies.

    Shape from the #5349 B200 follow-up: copy K, clear, GEMM reading
    K_shared, then copy V and a second GEMM. The segment between the
    K wait and the V wait reads K_shared, an asynchronous destination
    of the earlier group.
    """

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            Q_shared = T.alloc_shared((64, 64), T.float16)
            K_shared = T.alloc_shared((64, 64), T.float16)
            V_shared = T.alloc_shared((64, 64), T.float16)
            acc_s = T.alloc_fragment((64, 64), T.float32)
            acc_o = T.alloc_fragment((64, 64), T.float32)
            T.copy(pages[0, :, :], Q_shared)
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    page = table[idx]
                    T.copy(pages[page, :, :], K_shared)
                    T.clear(acc_s)
                    T.gemm(Q_shared, K_shared, acc_s, transpose_B=True)
                    if segment_writes_tile:
                        for i, j in T.Parallel(64, 64):
                            K_shared[i, j] = T.float16(0)
                    T.copy(pages[page, :, :], V_shared)
                    T.clear(acc_o)
                    T.gemm(K_shared, V_shared, acc_o)
                    T.copy(acc_o, out[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_multigroup_segment_read_keeps_ws_and_tma():
    """A segment reading an earlier group's tile must not decline WS.

    Regression test for the #5349 B200 retest: with two producer
    groups, the segment between the K wait and the V wait contains
    the first GEMM reading K_shared. The segment-vs-producer conflict
    check treated the producer's TMA write to K_shared against that
    read as a race and declined warp specialization for the whole
    block, losing every TMA load, even though the read is ordered by
    K's forward barrier wait and protected by stage versioning. Only
    the producer-write -> segment-read direction is exempt for
    asynchronous destinations; a segment writing the tile itself
    must still decline.
    """
    func = guarded_gather_multigroup()
    script = _producer_consumer_ws_script(func)
    assert "kWarpSpecializationScope" in script
    assert script.count("T.tma_copy(") >= 2
    page_bind = _find_after(script, "page: T.int32 = table[idx]")
    consumer_branch = _find_after(script, "else:")
    assert page_bind < consumer_branch

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        artifact = tilelang.lower(func, target=target)
    assert artifact.kernel_source.count("tl::tma_load(") >= 2

    _assert_ws_declined_and_lowers(guarded_gather_multigroup(segment_writes_tile=True))


def _assert_ws_declined_and_lowers(func):
    script = _producer_consumer_ws_script(func)
    assert "kWarpSpecializationScope" not in script
    assert "num_stages" not in script
    assert 'tx = T.launch_thread("threadIdx.x", 128)' in script
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        tilelang.lower(func, target=target)
    return script


def guarded_gather_moved_binding_reads_tma_tile():
    """Second copy indexed by a binding reading the first TMA tile."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.int32),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            tile1 = T.alloc_shared((64, 64), T.int32)
            tile2 = T.alloc_shared((64, 64), T.int32)
            acc = T.alloc_fragment((64, 64), T.float32)
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    T.clear(acc)
                    page = table[idx]
                    T.copy(pages[page, :, :], tile1)
                    offset = tile1[0, 0]
                    T.copy(pages[offset, :, :], tile2)
                    for i, j in T.Parallel(64, 64):
                        acc[i, j] += T.cast(tile2[i, j], T.float32)
                    T.copy(acc, out[k, :, :])

    return main


def guarded_gather_kept_fill_later_segment():
    """Kept fill in segment one, state-reading binding in segment two.

    This shape trips two gates at once (see the test docstring): the
    moved-binding async-destination gate on `offset = tile1[0, 0]` and
    the earlier-kept gate on `page2 = table[state[0]]` vs the kept
    fill. It is a combination fixture, not an isolation of either.
    """

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.int32),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile1 = T.alloc_shared((64, 64), T.int32)
            tile2 = T.alloc_shared((64, 64), T.int32)
            state = T.alloc_local((1,), T.int32)
            state[0] = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    T.fill(state, 1)
                    page1 = table[idx]
                    T.copy(pages[page1, :, :], tile1)
                    offset = tile1[0, 0]
                    page2 = table[state[0]]
                    T.copy(pages[page2 + offset, :, :], tile2)
                    T.copy(tile2, out[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_moved_binding_and_kept_fill_decline():
    """Moved bindings must not read unfinished TMA destinations, and a
    fill kept in an earlier segment must be checked against bindings
    moved for later groups.

    `offset = tile1[0, 0]` between two TMA copies would run in the
    producer right after the first transfer is issued, with no
    completion wait, reading stale shared memory. In the second shape
    the kept `T.fill(state, 1)` sits in the first segment while
    `page2 = table[state[0]]` moves for the second group; the producer
    clone of `state` is never filled, so page2 would always read
    table[0]. Both must decline warp specialization and still lower.
    The independent accumulator clear that must keep specializing is
    covered by test_tiled_ws_accumulator_clear_keeps_ws_and_tma.

    The second shape alone does not isolate the earlier-kept gate: it
    also contains the tile1 read, so the moved-binding async gate
    rejects it on its own, and removing that read collapses it into a
    single segment (the first tile is then dead, its wait is 0, and
    the same-segment resident-vs-moved gate fires with the
    earlier-kept summary still empty), while consuming tile1 in the
    consumer makes the segment scan decline before the earlier-kept
    check. The earlier-kept check is defense-in-depth that no
    black-box shape isolates; coverage is by triangulation instead:
    guarded_gather_moved_binding_reads_tma_tile exercises the async
    gate alone, guarded_page_table_gather_fill_conflict exercises a
    kept fill against a state-reading binding alone, and this fixture
    covers their combination across segments.
    """
    _assert_ws_declined_and_lowers(guarded_gather_moved_binding_reads_tma_tile())
    _assert_ws_declined_and_lowers(guarded_gather_kept_fill_later_segment())


def _shared_global_state_gather(variant):
    """Page index from shared/global state updated in the consumer."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        gstate: T.Tensor((1,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            S = T.alloc_shared((1,), T.int32)
            S[0] = 0
            for k in T.Pipelined(4, num_stages=2):
                if variant == "suffix_shared":
                    page = table[S[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                    S[0] = S[0] + 1
                elif variant == "suffix_global":
                    page = table[gstate[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                    gstate[0] = gstate[0] + 1
                elif variant == "peeled_shared":
                    idx = S[0]
                    if idx >= 0:
                        page = table[idx]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                        S[0] = S[0] + 1
                elif variant == "guard_shared":
                    if S[0] >= 0:
                        page = table[ids[k]]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
                        S[0] = S[0] + 1
                elif variant == "prefix_fill_shared":
                    T.fill(S, 1)
                    T.copy(pages[S[0], :, :], tile)
                    T.copy(tile, out[k, :, :])
                elif variant == "suffix_atomic_shared":
                    page = table[S[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                    T.atomic_add(S[0], 1)
                else:  # suffix_atomic_global
                    page = table[gstate[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                    T.atomic_add(gstate[0], 1)

    return main


def _tile_op_suffix_state_gather(variant):
    """Suffix tile op (reduce/cumsum) writes state the page binding reads."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            acc = T.alloc_fragment((64, 64), T.float32)
            if variant == "reduce":
                state_shared = T.alloc_shared((64,), T.float32)
                T.fill(state_shared, 0)
            else:
                state_frag = T.alloc_fragment((64, 64), T.float32)
                T.clear(state_frag)
            T.clear(acc)
            for k in T.Pipelined(4, num_stages=2):
                if variant == "reduce":
                    page = table[T.cast(state_shared[0], "int32")]
                else:
                    page = table[T.cast(state_frag[0, 0], "int32")]
                T.copy(pages[page, :, :], tile)
                T.gemm(tile, tile, acc)
                if variant == "reduce":
                    T.reduce(acc, state_shared, "sum", dim=0, clear=True)
                else:
                    T.cumsum(acc, state_frag, dim=0)
                T.copy(acc, out[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_shared_global_and_tile_op_conflicts_decline():
    """Conflict gates cover shared/global storage and every tile op.

    Local-access summaries cannot see a suffix increment of a shared or
    global index, a peeled/guard read of shared state the suffix
    updates, a shared fill initializing an index the producer copy
    reads directly, or a suffix reduce/cumsum/atomic writing the state
    the page binding reads. Each shape would let the producer select
    pages from stale or racy state, so warp specialization must decline
    and the module must still lower.
    """
    for variant in (
        "suffix_shared",
        "suffix_global",
        "peeled_shared",
        "guard_shared",
        "prefix_fill_shared",
        "suffix_atomic_shared",
        "suffix_atomic_global",
    ):
        _assert_ws_declined_and_lowers(_shared_global_state_gather(variant))
    for variant in ("reduce", "cumsum"):
        _assert_ws_declined_and_lowers(_tile_op_suffix_state_gather(variant))


def _early_decline_sibling_gather():
    """A no-TMA pipelined loop next to a specialized sibling loop."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        out2: T.Tensor((4, 64, 64), T.float16),
        touched: T.Tensor((256,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile_a = T.alloc_shared((64, 64), T.float16)
            tile_b = T.alloc_shared((64, 64), T.float16)
            with T.sblock("no_tma"):
                touched[T.get_thread_binding()] = 1
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(tile_a, out[k, :, :])
            with T.sblock("specialized"):
                for k in T.Pipelined(4, num_stages=2):
                    idx = ids[k]
                    if idx >= 0:
                        page = table[idx]
                        T.copy(pages[page, :, :], tile_b)
                        T.copy(tile_b, out2[k, :, :])

    return main


def _decline_annotation_gather():
    """Declined loop carrying every pipeline annotation key."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            S = T.alloc_shared((1,), T.int32)
            S[0] = 0
            for k in T.serial(
                4,
                annotations={
                    "num_stages": 2,
                    "tl_pipeline_order": [0, 1, 2, 3],
                    "tl_pipeline_stage": [0, 0, 1, 1],
                    "software_pipeline_order": [0, 1, 2, 3],
                    "software_pipeline_stage": [0, 0, 1, 1],
                },
            ):
                page = table[S[0]]
                T.copy(pages[page, :, :], tile)
                T.copy(tile, out[k, :, :])
                S[0] = S[0] + 1

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_early_decline_and_annotation_stripping():
    """Early-decline loops are counted, stripped, and block siblings.

    A pipelined loop with no TMA producer used to return silently:
    uncounted and still carrying num_stages, it ran under the widened
    thread extent of a specialized sibling (`touched[tx] = 1` writing
    entries 128-255). Declining must fall back at function level with
    the original extent. A declined loop must also shed every pipeline
    annotation key, not just num_stages, so pipeline planning cannot
    re-pipeline it.
    """
    script = _assert_ws_declined_and_lowers(_early_decline_sibling_gather())
    assert "touched[tx] = 1" in script
    script = _assert_ws_declined_and_lowers(_decline_annotation_gather())
    for key in (
        "tl_pipeline_order",
        "tl_pipeline_stage",
        "software_pipeline_order",
        "software_pipeline_stage",
    ):
        assert key not in script


def _nested_alloc_gather():
    """Producer-read local state allocated in a nested block."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            valid = T.alloc_var(T.int32)
            valid = 0
            with T.sblock("inner"):
                state = T.alloc_local((2,), T.int32)
                state[0] = 1
                for k in T.Pipelined(4, num_stages=2):
                    idx = ids[k]
                    if idx >= 0:
                        valid = 1
                        page = table[state[0]]
                        T.copy(pages[page, :, :], tile)
                        T.copy(tile, out[k, :, :])
            seen[0] = valid

    return main


def _initializer_conflict_gather(variant):
    """Initializers that cannot run widened, duplicated, or partition-only."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
        g: T.Tensor((1,), T.int32),
        touched: T.Tensor((256,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.float16)
            S = T.alloc_shared((128,), T.int32)
            B = T.alloc_local((2,), T.int32)
            valid = T.alloc_var(T.int32)
            valid = 0
            if variant == "shared_tx_init":
                S[T.get_thread_binding()] = 1
            elif variant == "dup_global_init":
                T.evaluate(
                    T.call_extern(
                        "void",
                        "init_page_g",
                        T.access_ptr(B[0], "w", 1),
                        T.access_ptr(g[0], "w", 1),
                    )
                )
            elif variant == "sibling_before":
                touched[T.get_thread_binding()] = 1
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    if variant == "dup_global_init":
                        valid = B[0]
                        page = table[B[0]]
                    elif variant == "shared_tx_init":
                        valid = 1
                        page = table[S[0]]
                    else:
                        valid = 1
                        page = table[idx]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
            if variant == "sibling_after":
                touched[T.get_thread_binding()] = 1
            seen[0] = valid

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_nested_alloc_clone_and_initializer_gates():
    """Nested allocations clone for the producer; unsafe inits decline.

    Local state allocated in a nested block is canonicalized for
    conflict checks, so it must also be cloned (with its initializer)
    for the producer instead of being shared across partitions.
    Conversely, a thread-indexed shared initializer (`S[tx] = 1`) or a
    non-pipelined sibling store before the loop would execute under the
    widened extent, and an initializer writing global storage cannot be
    duplicated into both branches; those decline. The same sibling
    store after the loop is consumer-guarded and still specializes.
    """
    script = _producer_consumer_ws_script(_nested_alloc_gather())
    consumer_branch = _find_after(script, "else:")
    producer_init = _find_after(script, "state_producer_ws[0] = 1")
    page_bind = _find_after(script, "page: T.int32 = table[state_producer_ws[0]]")
    assert producer_init < page_bind < consumer_branch
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        tilelang.lower(_nested_alloc_gather(), target=target)

    for variant in ("shared_tx_init", "dup_global_init", "sibling_before"):
        _assert_ws_declined_and_lowers(_initializer_conflict_gather(variant))

    script = _producer_consumer_ws_script(_initializer_conflict_gather("sibling_after"))
    assert "kWarpSpecializationScope" in script
    with target:
        tilelang.lower(_initializer_conflict_gather("sibling_after"), target=target)


def _async_destination_read_gather(variant):
    """Producer-side reads of unfinished asynchronous destinations."""

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.int32),
        table: T.Tensor((8,), T.int32),
        sel: T.Tensor((4, 1), T.int32),
        out: T.Tensor((4, 64, 64), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.int32)
            tile2 = T.alloc_shared((64, 64), T.int32)
            S = T.alloc_shared((1,), T.int32)
            for k in T.Pipelined(4, num_stages=2):
                if variant == "cp_async_dst":
                    T.ptx_cp_async(
                        T.access_ptr(S[0], "w", 1),
                        T.access_ptr(sel[k, 0], "r", 1),
                        1,
                    )
                    page = table[S[0]]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                else:
                    idx = sel[k, 0]
                    if idx >= 0:
                        page = table[idx]
                        T.copy(pages[page, :, :], tile)
                        T.copy(pages[tile[0, 0], :, :], tile2)
                        T.copy(tile2, out[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_async_destination_reads_decline():
    """Bindings and copies must not read unfinished async destinations.

    A page binding reading a cp.async destination sits after the
    producer statement in the flat body; the wait pulled to its read
    position leaves the binding unselected, and the final needed-def
    gate declines because the producer would read `page` unbound (the
    moved-binding async-destination gate never sees it, since nothing
    was selected). A second TMA copy indexed directly by the first
    tile has the same unfinished-transfer read without any binding.
    Both decline and still lower.
    """
    for variant in ("cp_async_dst", "tma_indexed_by_tile"):
        _assert_ws_declined_and_lowers(_async_destination_read_gather(variant))


def _wide_linear_reduce_kernel(rows, mids, width, batches, rows_per_batch, dtype, num_stages=2):
    """A grad_w-style batched reduction: each pipelined iteration TMA-loads a
    (rows_per_batch, width) slice (fixed middle index, strided rows) into a
    linear-layout shared buffer and accumulates it into a fragment."""

    @T.prim_func
    def main(
        src: T.Tensor((rows, mids, width), dtype),
        out: T.Tensor((mids, width), "float32"),
    ):
        with T.Kernel(mids, threads=128) as bx:
            smem = T.alloc_shared((rows_per_batch, width), dtype)
            acc = T.alloc_fragment((width,), "float32")
            T.clear(acc)
            for k in T.Pipelined(batches, num_stages=num_stages):
                T.copy(src[k * rows_per_batch : (k + 1) * rows_per_batch, bx, :], smem)
                for i in T.Serial(rows_per_batch):
                    for j in T.Parallel(width):
                        acc[j] += smem[i, j]
            T.copy(acc, out[bx, :])

    return main


def _run_wide_linear_reduce(kernel, rows, mids, width, dtype):
    import torch

    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    src = torch.randn(rows, mids, width, device="cuda", dtype=torch_dtype)
    out = torch.zeros(mids, width, device="cuda", dtype=torch.float32)
    kernel(src, out)
    ref = src.float().sum(dim=0)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_multi_versioned_wide_linear_smem_keeps_tma():
    """A multi-versioned linear shared buffer with a >256-element row must
    stay a TMA producer: the version axis stays outside the per-copy TMA tile,
    while the width quotient stays outside its 256-element box. Pins the fix
    for the gapped-slice bijection ICHECK."""
    func = _wide_linear_reduce_kernel(rows=128, mids=4, width=512, batches=4, rows_per_batch=32, dtype="float32")
    kernel = tilelang.compile(func, target="cuda")
    src = kernel.get_kernel_source()
    assert "tl::tma_load(" in src
    assert "cp_async" not in src
    assert re.search(r"for \(int \w+ = 0; \w+ < 2; \+\+\w+\) \{\n\s*tl::tma_load\(", src)
    _run_wide_linear_reduce(kernel, 128, 4, 512, "float32")


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_wide_linear_smem_multi_way_box_split():
    """1024 bf16 columns force a (256, 4) split of the contiguous box mode."""
    func = _wide_linear_reduce_kernel(rows=64, mids=2, width=1024, batches=4, rows_per_batch=16, dtype="bfloat16")
    kernel = tilelang.compile(func, target="cuda")
    src = kernel.get_kernel_source()
    assert "tl::tma_load(" in src
    _run_wide_linear_reduce(kernel, 64, 2, 1024, "bfloat16")


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_wide_linear_smem_three_stages():
    """Three versions interleave the ring dimension above the 256-splits."""
    func = _wide_linear_reduce_kernel(rows=48, mids=2, width=768, batches=3, rows_per_batch=16, dtype="float32", num_stages=3)
    kernel = tilelang.compile(func, target="cuda")
    src = kernel.get_kernel_source()
    assert "cp_async" not in src
    assert re.search(r"for \(int \w+ = 0; \w+ < 3; \+\+\w+\) \{\n\s*tl::tma_load\(", src)
    _run_wide_linear_reduce(kernel, 48, 2, 768, "float32")


def _suffix_segment_gather(variant):
    """Peeled/producer state read, unneeded segment binding, suffix write.

    The `valid[0] = 1` store stops `x = ids[k]` being peeled as a
    leading binding and the producer does not need `x`, so the segment
    stays in the consumer (the not-all-movable path); the suffix then
    updates the state the producer side reads.
    """

    @T.prim_func
    def main_global(
        pages: T.Tensor((8, 64, 64), T.int32),
        ids: T.Tensor((4,), T.int32),
        gstate: T.Tensor((1,), T.int32),
        hstate: T.Tensor((1,), T.int32),
        out: T.Tensor((4, 64, 64), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.int32)
            valid = T.alloc_local((1,), T.int32)
            for k in T.Pipelined(4, num_stages=2):
                idx = gstate[0]
                valid[0] = 1
                if variant != "global_no_x":
                    x = ids[k]
                T.copy(pages[idx, :, :], tile)
                T.copy(tile, out[k, :, :])
                if variant == "global_independent":
                    hstate[0] = hstate[0] + x
                elif variant == "global_no_x":
                    gstate[0] = gstate[0] + 1
                else:
                    gstate[0] = gstate[0] + x

    @T.prim_func
    def main_shared(
        pages: T.Tensor((8, 64, 64), T.int32),
        ids: T.Tensor((4,), T.int32),
        out: T.Tensor((4, 64, 64), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.int32)
            sstate = T.alloc_shared((1,), T.int32)
            sstate[0] = 0
            valid = T.alloc_local((1,), T.int32)
            for k in T.Pipelined(4, num_stages=2):
                idx = sstate[0]
                valid[0] = 1
                x = ids[k]
                T.copy(pages[idx, :, :], tile)
                T.copy(tile, out[k, :, :])
                sstate[0] = sstate[0] + x

    @T.prim_func
    def main_local(
        pages: T.Tensor((8, 64, 64), T.int32),
        ids: T.Tensor((4,), T.int32),
        out: T.Tensor((4, 64, 64), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.int32)
            state = T.alloc_local((1,), T.int32)
            state[0] = 0
            valid = T.alloc_local((1,), T.int32)
            for k in T.Pipelined(4, num_stages=2):
                idx = state[0]
                valid[0] = 1
                x = ids[k]
                T.copy(pages[idx, :, :], tile)
                T.copy(tile, out[k, :, :])
                state[0] = state[0] + x

    @T.prim_func
    def main_guard(
        pages: T.Tensor((8, 64, 64), T.int32),
        ids: T.Tensor((4,), T.int32),
        gstate: T.Tensor((1,), T.int32),
        out: T.Tensor((4, 64, 64), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.int32)
            valid = T.alloc_local((1,), T.int32)
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if gstate[0] >= 0:
                    page = idx
                    valid[0] = 1
                    x = ids[k]
                    T.copy(pages[page, :, :], tile)
                    T.copy(tile, out[k, :, :])
                    gstate[0] = gstate[0] + x

    @T.prim_func
    def main_producer_direct(
        pages: T.Tensor((8, 64, 64), T.int32),
        ids: T.Tensor((4,), T.int32),
        gstate: T.Tensor((1,), T.int32),
        out: T.Tensor((4, 64, 64), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile = T.alloc_shared((64, 64), T.int32)
            valid = T.alloc_local((1,), T.int32)
            for k in T.Pipelined(4, num_stages=2):
                valid[0] = 1
                x = ids[k]
                T.copy(pages[gstate[0], :, :], tile)
                T.copy(tile, out[k, :, :])
                gstate[0] = gstate[0] + x

    return {
        "global": main_global,
        "global_no_x": main_global,
        "global_independent": main_global,
        "shared": main_shared,
        "local": main_local,
        "guard": main_guard,
        "producer_direct": main_producer_direct,
    }[variant]


@tilelang.testing.requires_cuda
def test_tiled_ws_suffix_gate_runs_when_segment_stays_in_consumer():
    """Suffix writes must be checked on the not-all-movable path too.

    When an unneeded segment binding keeps the segment in the
    consumer, the suffix conflict gate used to be skipped entirely, so
    a suffix update of global/shared/local state read by a peeled
    binding, the guard, or the producer copy itself specialized on
    stale state. All of those must decline and still lower; the
    no-segment-binding control (all-movable path) declines as before,
    and an independent suffix write the producer never reads must
    keep specializing.
    """
    for variant in ("global", "global_no_x", "shared", "local", "guard", "producer_direct"):
        _assert_ws_declined_and_lowers(_suffix_segment_gather(variant))

    func = _suffix_segment_gather("global_independent")
    script = _producer_consumer_ws_script(func)
    assert "kWarpSpecializationScope" in script
    assert "T.tma_copy(" in script
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with target:
        artifact = tilelang.lower(func, target=target)
    assert "tl::tma_load(" in artifact.kernel_source


def _annotated_matmul(annotations):
    """Pipelined GEMM whose loop carries hand-written annotations."""

    @T.prim_func
    def main(
        A: T.Buffer((256, 256), "float16"),
        B: T.Buffer((256, 256), "float16"),
        C: T.Buffer((256, 256), "float16"),
    ):
        with T.Kernel(4, 4, threads=128) as (bx, by):
            A_shared = T.alloc_shared((64, 32), "float16")
            B_shared = T.alloc_shared((32, 64), "float16")
            C_local = T.alloc_fragment((64, 64), "float32")
            T.clear(C_local)
            for ko in T.serial(8, annotations=annotations):
                T.copy(A[by * 64, ko * 32], A_shared)
                T.copy(B[ko * 32, bx * 64], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * 64, bx * 64])

    return main


def _pipeline_planning_script(func, inject=False):
    func = func.with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    if inject:
        mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    return mod["main"].script()


@tilelang.testing.requires_cuda
def test_tiled_ws_pod_int64_num_stages_versions_buffers():
    """A POD int64 num_stages must version buffers like an IntImm.

    T.serial(annotations={"num_stages": 2}) carries a POD int64 where
    T.Pipelined emits an IntImm. The WS pass accepted both forms and
    built stage barriers from the count, but the multi-version buffer
    rewriter only recognized IntImm, leaving single-slot shared
    buffers under a multi-stage barrier (a silent race). Both depths
    must now specialize with versioned buffers and matching barriers.
    """
    for stages, barrier_count in ((2, 4), (3, 6)):
        script = _producer_consumer_ws_script(_annotated_matmul({"num_stages": stages}))
        assert "kWarpSpecializationScope" in script
        assert f"A_shared = T.sblock_alloc_buffer(({stages}, 64, 32)" in script
        assert f"B_shared = T.sblock_alloc_buffer(({stages}, 32, 64)" in script
        assert f"mbarrier_1 = T.sblock_alloc_buffer(({barrier_count},)" in script


@tilelang.testing.requires_cuda
def test_tiled_ws_pod_num_stages_depth_consistent_with_stage_array():
    """num_stages wins over a shallower stage array, consistently.

    With num_stages=3 next to a software_pipeline_stage array spanning
    depth 2, every reader (WS barriers, buffer versioning) must use
    the same depth 3 rather than mixing depths.
    """
    func = _annotated_matmul(
        {
            "num_stages": 3,
            "software_pipeline_order": [0, 1, 2],
            "software_pipeline_stage": [0, 0, 1],
        }
    )
    script = _producer_consumer_ws_script(func)
    assert "kWarpSpecializationScope" in script
    assert "A_shared = T.sblock_alloc_buffer((3, 64, 32)" in script
    assert "mbarrier_1 = T.sblock_alloc_buffer((6,)" in script


@tilelang.testing.requires_cuda
def test_pipeline_num_stages_malformed_annotation_errors():
    """Malformed stage counts must error clearly, not segfault.

    String/float/bool/list forms and counts below 1 used to reach an
    unchecked IntImmNode dereference in PipelinePlanning. Every
    reader now goes through one parser that rejects them by name.
    """
    for bad in ("2", 2.0, True, [2], 0, -1):
        try:
            _pipeline_planning_script(_annotated_matmul({"num_stages": bad}))
        except Exception as err:  # noqa: BLE001 - any clear error is fine
            assert "num_stages" in str(err), (bad, err)
        else:
            raise AssertionError(f"num_stages={bad!r} was accepted")
    try:
        _producer_consumer_ws_script(_annotated_matmul({"num_stages": "2"}))
    except Exception as err:  # noqa: BLE001
        assert "num_stages" in str(err), err
    else:
        raise AssertionError("WS pass accepted a string num_stages")


@tilelang.testing.requires_cuda
def test_pipeline_planning_accepts_pod_int64_num_stages():
    """Non-WS POD num_stages must pass planning and injection.

    The same hand-written annotation without warp specialization goes
    through PipelinePlanning/InjectSoftwarePipeline, which must read
    the POD form, record tl_pipelined_num_stages, and version the
    shared buffers to the same depth.
    """
    script = _pipeline_planning_script(_annotated_matmul({"num_stages": 2}), inject=True)
    assert '"tl_pipelined_num_stages": 2' in script
    assert "A_shared = T.sblock_alloc_buffer((2, 64, 32)" in script


def _group_order_gather(pre="fill", groups=2, consume="last", async_kind="none", chain=False, sync_index=False):
    """Guarded gather whose first tile is dead unless consume says so.

    A kept statement before page1 blocks leading-binding peeling; with
    tile1 unconsumed its wait is 0, so page1/page2 used to be selected
    into a later group's prefix, emitted after the TMA copy reading
    page1.
    """

    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        aux: T.Tensor((8, 8), T.float16),
        sel: T.Tensor((4, 1), T.int32),
        out: T.Tensor((4, 64, 64), T.float32),
        out2: T.Tensor((4, 64, 64), T.float16),
        seen: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1, threads=128):
            tile1 = T.alloc_shared((64, 64), T.float16)
            tile2 = T.alloc_shared((64, 64), T.float16)
            tile3 = T.alloc_shared((64, 64), T.float16)
            aux_shared = T.alloc_shared((8,), T.float16)
            S = T.alloc_shared((1,), T.int32)
            acc = T.alloc_fragment((64, 64), T.float32)
            state = T.alloc_local((1,), T.int32)
            valid = T.alloc_var(T.int32)
            valid = 0
            state[0] = 0
            S[0] = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                if idx >= 0:
                    if pre == "fill":
                        T.fill(state, 1)
                    elif pre == "store_valid":
                        valid = 1
                    elif pre == "clear":
                        T.clear(acc)
                    elif pre == "sync_copy":
                        T.copy(sel[k : k + 1, :], S)
                    if sync_index:
                        T.copy(pages[S[0], :, :], tile1)
                    elif chain:
                        base = table[idx]
                        page1 = table[base]
                        T.copy(pages[page1, :, :], tile1)
                    else:
                        page1 = table[idx]
                        T.copy(pages[page1, :, :], tile1)
                    if groups >= 2:
                        page2 = table[idx]
                        T.copy(pages[page2, :, :], tile2)
                    if groups >= 3:
                        page3 = table[idx]
                        T.copy(pages[page3, :, :], tile3)
                    if async_kind == "cp_idx":
                        T.ptx_cp_async(
                            T.access_ptr(aux_shared[0], "w", 8),
                            T.access_ptr(aux[idx, 0], "r", 8),
                            8,
                        )
                    elif async_kind == "simt_idx":
                        for i in T.Parallel(8):
                            aux_shared[i] = aux[idx, i]
                    if consume == "last":
                        T.copy(tile3 if groups >= 3 else tile2, out2[k, :, :])
                    elif consume == "gemm_last":
                        T.gemm(tile2, tile2, acc)
                        T.copy(acc, out[k, :, :])
                    elif consume == "gemm_all":
                        T.clear(acc)
                        T.gemm(tile1, tile3 if groups >= 3 else tile2, acc)
                        T.copy(acc, out[k, :, :])
                    elif consume == "writeonly_suffix":
                        T.copy(tile2, out2[k, :, :])
                        for i, j in T.Parallel(64, 64):
                            tile1[i, j] = T.float16(0)
                    elif consume == "after_loop":
                        T.copy(tile2, out2[k, :, :])
                    if async_kind != "none":
                        seen[0] = T.cast(aux_shared[0], T.int32)
            if consume == "after_loop":
                T.copy(tile1, out2[0, :, :])
            if T.get_thread_binding() == 0:
                seen[0] = valid

    return main


def _group_order_no_guard():
    @T.prim_func
    def main(
        pages: T.Tensor((8, 64, 64), T.float16),
        ids: T.Tensor((4,), T.int32),
        table: T.Tensor((8,), T.int32),
        out2: T.Tensor((4, 64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            tile1 = T.alloc_shared((64, 64), T.float16)
            tile2 = T.alloc_shared((64, 64), T.float16)
            state = T.alloc_local((1,), T.int32)
            state[0] = 0
            for k in T.Pipelined(4, num_stages=2):
                idx = ids[k]
                T.fill(state, 1)
                page1 = table[idx]
                T.copy(pages[page1, :, :], tile1)
                page2 = table[idx]
                T.copy(pages[page2, :, :], tile2)
                T.copy(tile2, out2[k, :, :])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_late_selected_prefix_definition_declines():
    """A definition selected into a later group than its use declines.

    With the first tile dead, its wait is 0 and the page bindings land
    in a later segment; prefix[g] is emitted just before group g's TMA
    copy, so group 0's copy read page1 before its definition (lowering
    failed with page1 undefined, or, for a sync copy writing a shared
    index, silently read the previous iteration's index). Every shape
    below must decline warp specialization and still lower, while the
    peeled and both-tiles-consumed controls keep specializing with
    page1 defined before the first TMA copy.
    """
    declined = [
        _group_order_gather(),
        _group_order_gather(pre="store_valid"),
        _group_order_gather(pre="clear", consume="gemm_last"),
        _group_order_gather(pre="sync_copy"),
        _group_order_no_guard(),
        _group_order_gather(chain=True),
        _group_order_gather(groups=3),
        _group_order_gather(consume="writeonly_suffix"),
        _group_order_gather(consume="after_loop"),
        _group_order_gather(async_kind="cp_idx"),
        _group_order_gather(async_kind="simt_idx"),
        # Sync copy writes the shared index copy1 reads; selected into
        # group 1's prefix it used to lower with a stale index.
        _group_order_gather(pre="sync_copy", sync_index=True),
    ]
    for func in declined:
        _assert_ws_declined_and_lowers(func)

    for func in (_group_order_gather(pre="none"), _group_order_gather(consume="gemm_all")):
        script = _producer_consumer_ws_script(func)
        assert "kWarpSpecializationScope" in script
        assert _find_after(script, "page1: T.int32 = table[idx]") < _find_after(script, "T.tma_copy(")
        target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
        with target:
            tilelang.lower(func, target=target)


if __name__ == "__main__":
    test_tiled_ws_skips_device_bound_tma_descriptor_base()
    test_tiled_ws_places_producer_in_first_warp_group()
    test_tiled_ws_accepts_int64_pipeline_indices()
    test_tiled_ws_stage1_dynamic_loop_start()
    test_tiled_ws_correctness()
    test_tiled_ws_stage3()
    test_tiled_ws_dual_gemm_shared_accumulator_correctness()
    test_tiled_ws_dual_gemm_shared_accumulator_disable_wgmma()
    test_tiled_ws_swizzled_layout_allows_ws()
    test_tiled_ws_incompatible_layout_blocks_ws()
    test_tiled_ws_sinks_preloop_tma_waits_into_consumer()
    test_tiled_ws_explicit_cp_async_wait_precedes_first_consumer_read()
    test_tiled_ws_keeps_shared_prelude_local_vars_for_grouped_gemm()
    test_tiled_ws_does_not_clone_local_var_into_producer_branch()
    test_tiled_ws_multi_versioned_wide_linear_smem_keeps_tma()
    test_tiled_ws_wide_linear_smem_multi_way_box_split()
    test_tiled_ws_wide_linear_smem_three_stages()
