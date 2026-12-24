"""Tests for the warp-specialized producer/consumer pass."""

import re

import pytest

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


def _lower_cuda_arch(func, arch, pass_configs=None):
    target = determine_target({"kind": "cuda", "arch": arch}, return_object=True)
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target)


def _extract_producer_branch(src, producer_threads=128):
    """Extract the brace-balanced producer branch body without truncating at
    nested if/else statements."""
    flat_src = " ".join(src.split())
    marker = f"if (((int)threadIdx.x) < {producer_threads}) {{"
    start = flat_src.find(marker)
    assert start >= 0, src
    idx = start + len(marker)
    depth = 1
    i = idx
    while i < len(flat_src) and depth > 0:
        if flat_src[i] == "{":
            depth += 1
        elif flat_src[i] == "}":
            depth -= 1
        i += 1
    assert depth == 0, src
    return flat_src[idx : i - 1]


def _assert_proxy_fence_between_store_and_release(producer, store_symbol, expect_tma=True):
    store_matches = list(re.finditer(rf"[^;{{}}]*\b{re.escape(store_symbol)}\b[^;=]*=(?!=)", producer))
    assert store_matches, f"Expected a shared store to {store_symbol} in:\n{producer}"
    store_match = store_matches[-1]
    fence_pos = producer.index("tl::fence_proxy_async();")
    arrive_pos = producer.index(".arrive();")
    assert store_match.end() < fence_pos < arrive_pos, producer
    # Confirm the fence is not tucked inside a stricter inner `if (...)` block
    # after the store statement (which could skip some writing lanes).
    between = producer[store_match.end() : fence_pos]
    open_inner_ifs = 0
    for token in re.findall(r"\bif\s*\(|\{|\}", between):
        if token == "{":
            open_inner_ifs += 1
        elif token == "}":
            open_inner_ifs = max(0, open_inner_ifs - 1)
    assert open_inner_ifs == 0, f"Fence appears inside an inner predicate block:\n{between}"
    if expect_tma:
        elect_pos = producer.index("tl_shuffle_elect")
        assert fence_pos < elect_pos, producer
        assert producer.count("tl::fence_proxy_async();") == 1, producer


def _assert_reconciled_regular_arrive(producer, store_symbol=None, check_no_cp_async=True):
    if check_no_cp_async:
        assert "cp_async_gs" not in producer
    assert "cp_async_commit" not in producer
    assert "mbarrier_cp_async_arrive_noinc" not in producer
    assert producer.count(".arrive();") == 1, producer
    if store_symbol is not None:
        _assert_proxy_fence_between_store_and_release(producer, store_symbol)


def _run_reconcile(func, arch="sm_90"):
    target = determine_target({"kind": "cuda", "arch": arch}, return_object=True)
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    return tilelang.cuda.transform.ReconcileWSAsyncBarriers()(mod)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    "arrival, extra, ws_scope, move, binding",
    [
        ("noinc", "none", "kWarpSpecializationScope", True, "attr"),
        ("paired", "none", "kWarpSpecializationScope", True, "attr"),
        ("noinc", "cp_async", "kWarpSpecializationScope", False, "attr"),
        ("paired", "opaque", "kWarpSpecializationScope", False, "attr"),
        ("paired", "effectful_address", "kWarpSpecializationScope", False, "attr"),
        ("paired", "mutable_slot", "kWarpSpecializationScope", False, "attr"),
        ("paired", "none", "kCustomWarpSpecialization", False, "attr"),
        ("paired", "none", "kWarpSpecializationScope", True, "for"),
    ],
)
def test_reconcile_ws_async_registration_preserves_leader_effects(arrival, extra, ws_scope, move, binding):
    from tvm.script import tirx as S

    cp_op = tvm.ir.Op.get("tl.ptx_cp_async")
    noinc_op = tvm.ir.Op.get("tl.ptx_cp_async_barrier_noinc")
    load_op = tvm.ir.Op.get("tl.tma_load")
    expect_op = tvm.ir.Op.get("tl.mbarrier_expect_tx")
    wait_op = tvm.ir.Op.get("tl.mbarrier_wait_parity")

    @S.prim_func
    def mixed(
        A: S.Buffer((512,), "int32"),
        out: S.Buffer((128,), "int32"),
        selector: S.Buffer((1,), "int32"),
        descriptor: S.handle,
    ):
        lane = S.launch_thread("threadIdx.x", 256)
        copies = S.alloc_buffer((512,), "int32", scope="shared.dyn")
        generic = S.alloc_buffer((128,), "int32", scope="shared.dyn")
        tma = S.alloc_buffer((128, 32), "int32", scope="shared.dyn")
        extra_copy = S.alloc_buffer((4,), "int32", scope="shared.dyn")
        barrier = S.alloc_buffer((2,), "uint64", scope="shared.barrier")
        with S.attr(0, ws_scope, 0):
            if lane < 128:
                S.call_intrin("handle", cp_op, S.address_of(copies[lane * 4]), S.address_of(A[lane * 4]), 16)
                generic[lane] = A[lane] * 3
                S.ptx_commit_group()
                if lane == 0:
                    S.call_intrin("handle", expect_op, barrier[selector[0] if extra == "mutable_slot" else 0], 16384)
                    if extra == "effectful_address":
                        S.call_intrin(
                            "handle",
                            load_op,
                            descriptor,
                            barrier[0],
                            S.call_extern("handle", "tma_destination", S.address_of(tma[0, 0])),
                            0,
                            0,
                            0,
                        )
                    else:
                        S.call_intrin(
                            "handle",
                            load_op,
                            descriptor,
                            barrier[selector[0] if extra == "mutable_slot" else 0],
                            S.address_of(tma[0, 0]),
                            0,
                            0,
                            0,
                        )
                    if extra == "cp_async":
                        S.call_intrin("handle", cp_op, S.address_of(extra_copy[0]), S.address_of(A[0]), 16)
                    elif extra == "opaque":
                        S.call_extern("int32", "producer_effect", S.address_of(generic[0]))
                if arrival == "noinc":
                    S.call_intrin("handle", noinc_op, barrier[0])
                else:
                    S.ptx_cp_async_barrier(barrier[selector[0] if extra == "mutable_slot" else 0])
                    S.ptx_arrive_barrier(barrier[selector[0] if extra == "mutable_slot" else 0])
            else:
                S.call_intrin("handle", wait_op, barrier[selector[0] if extra == "mutable_slot" else 0], 0)
                out[lane - 128] = copies[(lane - 128) * 4] + generic[lane - 128] + tma[lane - 128, 0]

    if binding == "for":

        def lift_binding(stmt):
            if isinstance(stmt, tvm.tirx.AttrStmt) and stmt.attr_key == "thread_extent":
                return tvm.tirx.For(stmt.node.var, 0, stmt.value, tvm.tirx.ForKind.THREAD_BINDING, stmt.body, thread_binding=stmt.node)
            return None

        mixed = mixed.with_body(tvm.tirx.stmt_functor.ir_transform(mixed.body, lift_binding, None))
    script = _run_reconcile(mixed)["main"].script()
    registration = script.index("T.ptx_cp_async_barrier(")
    leader = script.index("if lane == 0:")
    release = script.index("T.ptx_arrive_barrier(")
    assert (registration < leader) == move, script
    assert leader < release, script


def _fp8_to_bf16_simt_gemm(M=128, N=64, K=128, block_M=64, block_N=64, block_K=64, num_stages=2):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, K), T.float8_e4m3fn),
        C: T.Tensor((M, N), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            W_shared = T.alloc_shared((block_N, block_K), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_shared)
                for i, j in T.Parallel(block_N, block_K):
                    W_shared[i, j] = T.cast(W[bx * block_N + i, k * block_K + j], T.bfloat16)
                T.gemm(A_shared, W_shared, C_local, transpose_B=True)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def _conv1d_simt_gather_gemm(L=128, C_in=32, KS=3, C_out=64, BM=64, BN=64, BK=48, num_stages=2):
    @T.prim_func
    def main(
        X: T.Tensor((1, L + KS - 1, C_in), T.float16),
        W: T.Tensor((C_in * KS, C_out), T.float16),
        Y: T.Tensor((1, L, C_out), T.float16),
    ):
        with T.Kernel(T.ceildiv(C_out, BN), T.ceildiv(L, BM), threads=128) as (bx, by):
            X_shared = T.alloc_shared((BM, BK), T.float16)
            W_shared = T.alloc_shared((BK, BN), T.float16)
            Y_local = T.alloc_fragment((BM, BN), T.float32)
            T.clear(Y_local)
            for k in T.Pipelined(T.ceildiv(C_in * KS, BK), num_stages=num_stages):
                for i, j in T.Parallel(BM, BK):
                    col = k * BK + j
                    X_shared[i, j] = X[0, by * BM + i + col % KS, col // KS]
                T.copy(W[k * BK, bx * BN], W_shared)
                T.gemm(X_shared, W_shared, Y_local)
            T.copy(Y_local, Y[0, by * BM, bx * BN])

    return main


def _mixed_cp_async_and_gather_gemm(M=128, N=64, K=128, BM=64, BN=64, BK=32, num_stages=2):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        B: T.Tensor((K, N), T.float16),
        S: T.Tensor((N, K), T.float16),
        C: T.Tensor((M, N), T.float16),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            A_shared = T.alloc_shared((BM, BK), T.float16)
            B_shared = T.alloc_shared((BK, BN), T.float16)
            S_shared = T.alloc_shared((BK, BN), T.float16)
            C_local = T.alloc_fragment((BM, BN), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=num_stages):
                T.copy(A[by * BM, k * BK], A_shared)
                for i, j in T.Parallel(BK, BN):
                    B_shared[i, j] = B[k * BK + i, bx * BN + j]
                for i, j in T.Parallel(BK, BN):
                    S_shared[i, j] = S[bx * BN + j, k * BK + i]
                T.gemm(A_shared, B_shared, C_local)
                T.gemm(A_shared, S_shared, C_local)
            T.copy(C_local, C[by * BM, bx * BN])

    return main


@tilelang.testing.requires_cuda
def test_tiled_ws_simt_cast_producer_uses_regular_arrive_and_proxy_fence():
    """SIMT producers with casts cannot lower to cp.async, so WS must release
    via regular mbarrier.arrive and proxy-fence generic stores on WGMMA targets."""
    func = _fp8_to_bf16_simt_gemm().with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
    script = mod["main"].script()

    assert "tl_tiled_ws_applied" in script
    producer_ir = script.split("else:", 1)[0]
    assert "ptx_arrive_barrier" in producer_ir
    assert "ptx_cp_async_barrier_noinc" not in producer_ir
    assert "ptx_commit_group" not in producer_ir
    assert "parallel_async_without_async_commit_wait" not in producer_ir

    src = _lower_cuda_arch(func, "sm_90").kernel_source
    producer = _extract_producer_branch(src, 128)
    assert re.search(r"tl::wgmma_ss\s*[<(]", src), src
    assert re.findall(r"mbarrier\[\d+\]\.init\((\d+)\);", src) == ["128"] * 4, src
    _assert_reconciled_regular_arrive(producer, "W_shared")


@tilelang.testing.requires_cuda
def test_tiled_ws_reconciles_simt_gather_fallback_after_lower_tile_op():
    """A SIMT global->shared gather that falls back from cp.async during
    LowerTileOp must reconcile away dead commit/noinc arrivals and fence
    generic writes before release for WGMMA (sm_90) and TCGEN05 (sm_100a)."""
    src_sm90 = _lower_cuda_arch(_conv1d_simt_gather_gemm(), "sm_90").kernel_source
    producer_sm90 = _extract_producer_branch(src_sm90, 128)
    assert re.search(r"tl::wgmma_ss\s*[<(]", src_sm90), src_sm90
    assert re.findall(r"mbarrier\[\d+\]\.init\((\d+)\);", src_sm90) == ["128"] * 4, src_sm90
    _assert_reconciled_regular_arrive(producer_sm90, "X_shared")

    L, C_in, KS, C_out = 256, 32, 3, 128
    BM, BN, BK = 128, 128, 48

    @T.prim_func
    def conv1d_tmem(
        X: T.Tensor((1, L + KS - 1, C_in), T.float16),
        W: T.Tensor((C_in * KS, C_out), T.float16),
        Y: T.Tensor((1, L, C_out), T.float16),
    ):
        with T.Kernel(T.ceildiv(C_out, BN), T.ceildiv(L, BM), threads=128) as (bx, by):
            X_shared = T.alloc_shared((BM, BK), T.float16)
            W_shared = T.alloc_shared((BK, BN), T.float16)
            Y_tmem = T.alloc_tmem([BM, BN], T.float32)
            Y_local = T.alloc_fragment((BM, BN), T.float32)
            mbar = T.alloc_barrier(1)
            for k in T.Pipelined(T.ceildiv(C_in * KS, BK), num_stages=2):
                for i, j in T.Parallel(BM, BK):
                    col = k * BK + j
                    X_shared[i, j] = X[0, by * BM + i + col % KS, col // KS]
                T.copy(W[k * BK, bx * BN], W_shared)
                T.gemm(X_shared, W_shared, Y_tmem, mbar=mbar, clear_accum=(k == 0))
                T.mbarrier_wait_parity(mbar, k % 2)
            T.copy(Y_tmem, Y_local)
            T.copy(Y_local, Y[0, by * BM, bx * BN])

    src_sm100 = _lower_cuda_arch(conv1d_tmem, "sm_100a").kernel_source
    producer_sm100 = _extract_producer_branch(src_sm100, 128)
    assert re.search(r"tl::tcgen05mma_ss\s*[<(]", src_sm100), src_sm100
    _assert_reconciled_regular_arrive(producer_sm100, "X_shared")


@tilelang.testing.requires_cuda
def test_tiled_ws_mixed_cp_async_and_sync_simt_producer_uses_paired_arrive():
    """When one SIMT producer lowers to cp.async and another falls back to
    generic shared stores, WS must pair non-noinc cp.async arrive with regular
    mbarrier.arrive and fence generic writes before release."""
    src = _lower_cuda_arch(_mixed_cp_async_and_gather_gemm(), "sm_90").kernel_source
    producer = _extract_producer_branch(src, 128)
    assert re.findall(r"mbarrier\[\d+\]\.init\((\d+)\);", src) == ["128"] * 4, src
    assert "cp_async_gs" in producer
    assert "cp_async_commit" in producer
    assert "mbarrier_cp_async_arrive_noinc" not in producer
    cp_arrive = re.search(r"tl::mbarrier_cp_async_arrive\(mbarrier\[([^;]+?)\]\);", producer)
    release = re.search(r"mbarrier\[([^;]+?)\]\.arrive\(\);", producer)
    assert cp_arrive is not None and release is not None, producer
    assert cp_arrive.group(1) == release.group(1), producer
    assert cp_arrive.start() < producer.index("tl::tma_load(") < release.start(), producer
    # Full barrier slot is `(k & 1)` (not the empty barrier `((k & 1) + 2)`),
    # matching the consumer's `mbarrier[(k_1 & 1)].wait(...)`.
    assert "+ 2" not in cp_arrive.group(1), cp_arrive.group(1)
    assert re.search(r"mbarrier\[\(\w+ & 1\)\]\.wait\(", src), src
    assert producer.count(".arrive();") == 1, producer
    _assert_proxy_fence_between_store_and_release(producer, "S_shared")


@tilelang.testing.requires_cuda
def test_tiled_ws_disabled_async_copy_reconciles_to_regular_arrive():
    """Disabling tl.enable_async_copy must turn SIMT global->shared copies into
    regular mbarrier.arrive releases while keeping default cp.async intact."""
    M, N, K = 128, 64, 128
    BM, BN, BK = 64, 64, 32

    @T.prim_func
    def plain_simt_gemm(
        A: T.Tensor((M, K), T.float16),
        B: T.Tensor((K, N), T.float16),
        C: T.Tensor((M, N), T.float16),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            A_shared = T.alloc_shared((BM, BK), T.float16)
            B_shared = T.alloc_shared((BK, BN), T.float16)
            C_local = T.alloc_fragment((BM, BN), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
                T.copy(A[by * BM, k * BK], A_shared)
                for i, j in T.Parallel(BK, BN):
                    B_shared[i, j] = B[k * BK + i, bx * BN + j]
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * BM, bx * BN])

    src_enabled = _lower_cuda_arch(plain_simt_gemm, "sm_90").kernel_source
    producer_enabled = _extract_producer_branch(src_enabled, 128)
    assert "cp_async_gs" in producer_enabled
    assert "mbarrier_cp_async_arrive_noinc" in producer_enabled

    src_disabled = _lower_cuda_arch(
        plain_simt_gemm,
        "sm_90",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: False},
    ).kernel_source
    producer_disabled = _extract_producer_branch(src_disabled, 128)
    assert re.findall(r"mbarrier\[\d+\]\.init\((\d+)\);", src_disabled) == ["128"] * 4, src_disabled
    _assert_reconciled_regular_arrive(producer_disabled, "B_shared")


@tilelang.testing.requires_cuda
def test_tiled_ws_guarded_loop_reconciles_simt_fallback_and_proxy_fence():
    """IfStmtBinding splits guarded T.Pipelined loops into per-statement
    IfThenElse wrappers before LowerTileOp; ReconcileWSAsyncBarriers must still
    reconcile guarded arrivals and insert all-thread fence.proxy.async for both
    pure and buffer-backed loop guards."""
    L, C_in, KS, C_out = 128, 32, 3, 64
    BM, BN, BK = 64, 64, 48

    @T.prim_func
    def guarded_conv1d(
        X: T.Tensor((1, L + KS - 1, C_in), T.float16),
        W: T.Tensor((C_in * KS, C_out), T.float16),
        Y: T.Tensor((1, L, C_out), T.float16),
        limit: T.int32,
        tx: T.int32,
    ):
        with T.Kernel(T.ceildiv(C_out, BN), T.ceildiv(L, BM), threads=128) as (bx, by):
            X_shared = T.alloc_shared((BM, BK), T.float16)
            W_shared = T.alloc_shared((BK, BN), T.float16)
            Y_local = T.alloc_fragment((BM, BN), T.float32)
            T.clear(Y_local)
            for k in T.Pipelined(T.ceildiv(C_in * KS, BK), num_stages=2):
                if (k < limit) and (tx == 0):
                    for i, j in T.Parallel(BM, BK):
                        col = k * BK + j
                        X_shared[i, j] = X[0, by * BM + i + col % KS, col // KS]
                    T.copy(W[k * BK, bx * BN], W_shared)
                    T.gemm(X_shared, W_shared, Y_local)
            T.copy(Y_local, Y[0, by * BM, bx * BN])

    src_conv = _lower_cuda_arch(guarded_conv1d, "sm_90").kernel_source
    prod_conv = _extract_producer_branch(src_conv, 128)
    assert re.search(r"tl::wgmma_ss\s*[<(]", src_conv), src_conv
    assert re.findall(r"mbarrier\[\d+\]\.init\((\d+)\);", src_conv) == ["128"] * 4, src_conv
    _assert_reconciled_regular_arrive(prod_conv, "X_shared")

    M, N, K = 128, 64, 128

    @T.prim_func
    def guarded_mask_fp8(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, K), T.float8_e4m3fn),
        Mask: T.Tensor((2,), T.int32),
        C: T.Tensor((M, N), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(N, 64), T.ceildiv(M, 64), threads=128) as (bx, by):
            A_shared = T.alloc_shared((64, 64), T.bfloat16)
            W_shared = T.alloc_shared((64, 64), T.bfloat16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, 64), num_stages=2):
                if Mask[k] > 0:
                    T.copy(A[by * 64, k * 64], A_shared)
                    for i, j in T.Parallel(64, 64):
                        W_shared[i, j] = T.cast(W[bx * 64 + i, k * 64 + j], T.bfloat16)
                    T.gemm(A_shared, W_shared, C_local, transpose_B=True)
            T.copy(C_local, C[by * 64, bx * 64])

    src_mask = _lower_cuda_arch(guarded_mask_fp8, "sm_90").kernel_source
    prod_mask = _extract_producer_branch(src_mask, 128)
    assert re.search(r"tl::wgmma_ss\s*[<(]", src_mask), src_mask
    _assert_reconciled_regular_arrive(prod_mask, "W_shared", check_no_cp_async=False)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("guard", ["scalar", "unit_y"])
@pytest.mark.parametrize("binding", ["attr", "for"])
def test_reconcile_ws_async_barriers_uses_thread_binding_identity(guard, binding):
    """Uniform guards must publish stores, regardless of scalar/axis names."""
    from tvm.script import tirx as S

    noinc = tvm.ir.Op.get("tl.ptx_cp_async_barrier_noinc")
    tma_store = tvm.ir.Op.get("tl.tma_store")

    @S.prim_func
    def raw(tx: S.int32):
        ty = S.launch_thread("threadIdx.y", 1)
        for lane in S.thread_binding(0, 256, thread="threadIdx.x"):
            smem = S.alloc_buffer((128,), "int32", scope="shared.dyn")
            barrier = S.alloc_buffer((1,), "uint64", scope="shared.barrier")
            with S.attr(0, "kWarpSpecializationScope", 0):
                if lane < 128:
                    if tx == 0 if guard == "scalar" else ty == 0:
                        smem[lane] = 1
                        S.ptx_commit_group()
                        S.call_intrin("handle", noinc, barrier[0])
                else:
                    S.call_intrin("handle", tma_store, S.address_of(smem[0]))

    if binding == "attr":

        def lower_binding(stmt):
            if isinstance(stmt, tvm.tirx.For) and stmt.thread_binding is not None:
                axis = tvm.tirx.IterVar(
                    tvm.ir.Range.from_min_extent(stmt.min, stmt.extent),
                    stmt.loop_var,
                    tvm.tirx.IterVar.ThreadIndex,
                    stmt.thread_binding.thread_tag,
                )
                return tvm.tirx.AttrStmt(axis, "thread_extent", stmt.extent, stmt.body)
            return None

        raw = raw.with_body(tvm.tirx.stmt_functor.ir_transform(raw.body, lower_binding, None))
    script = _run_reconcile(raw)["main"].script()
    producer = script.split("else:", 1)[0]
    assert "ptx_commit_group" not in producer, script
    assert "ptx_cp_async_barrier_noinc" not in producer, script
    assert producer.count("ptx_arrive_barrier") == 1, script
    assert producer.count("fence_proxy_async") == 1, script
    assert producer.index("smem[lane] = 1") < producer.index("fence_proxy_async") < producer.index("ptx_arrive_barrier"), script


@tilelang.testing.requires_cuda
def test_tiled_ws_kcpasync_producer_fallback_reconciles_to_regular_arrive():
    """An explicit prefer_instruction='cp_async' copy that falls back to
    generic shared stores inside Copy::LowerCPAsync must reconcile to regular
    mbarrier.arrive and drop dead cp_async_commit."""

    @T.prim_func
    def kcpasync_fallback(
        A: T.Tensor((128, 64), T.float16),
        S: T.Tensor((128, 4), T.int8),
        Out: T.Tensor((64, 64), T.float16),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 64), T.float16)
            S_shared = T.alloc_shared((64, 2), T.int8)
            acc = T.alloc_fragment((64, 64), T.float32)
            T.clear(acc)
            for k in T.Pipelined(2, num_stages=2):
                T.copy(A[k * 64, 0], A_shared)
                T.copy(S[k * 64 : (k + 1) * 64, 0:2], S_shared, prefer_instruction="cp_async")
                for i, j in T.Parallel(64, 64):
                    acc[i, j] += T.cast(A_shared[i, j], T.float32) + T.cast(S_shared[i, j % 2], T.float32)
            T.copy(acc, Out)

    src = _lower_cuda_arch(kcpasync_fallback, "sm_90").kernel_source
    producer = _extract_producer_branch(src, 128)
    assert re.findall(r"mbarrier\[\d+\]\.init\((\d+)\);", src) == ["128"] * 4, src
    _assert_reconciled_regular_arrive(producer)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("ws_scope", ["kWarpSpecializationScope", "kCustomWarpSpecialization"])
@pytest.mark.parametrize("arrival", ["cp_async", "regular", "regular_fenced"])
def test_reconcile_ws_async_barriers_detects_value_returning_shared_write(ws_scope, arrival):
    """Standalone ReconcileWSAsyncBarriers must treat value-returning extern
    calls writing shared memory (e.g. atomic/bind results) as generic writes."""
    from tvm.script import tirx as tir_script

    noinc_op = tvm.ir.Op.get("tl.ptx_cp_async_barrier_noinc")
    tma_store_op = tvm.ir.Op.get("tl.tma_store")
    fence_op = tvm.ir.Op.get("tl.fence_proxy_async")

    @tir_script.prim_func
    def raw_ws_extern_write(out: tir_script.Buffer((1,), "int32")):
        tx = tir_script.launch_thread("threadIdx.x", 256)
        smem = tir_script.alloc_buffer((64,), "int32", scope="shared.dyn")
        mbar = tir_script.alloc_buffer((1,), "uint64", scope="shared.barrier")
        with tir_script.attr(0, ws_scope, 0):
            if tx < 128:
                prev: tir_script.int32 = tir_script.call_extern(
                    "int32", "custom_atomic_xchg", tir_script.address_of(smem[0]), tir_script.int32(1)
                )
                out[0] = prev
                if arrival == "cp_async":
                    tir_script.ptx_commit_group()
                    tir_script.call_intrin("handle", noinc_op, mbar[0])
                else:
                    if arrival == "regular_fenced":
                        tir_script.call_intrin("handle", fence_op)
                    tir_script.ptx_arrive_barrier(mbar[0])
            else:
                tir_script.call_intrin("handle", tma_store_op, tir_script.address_of(smem[0]))

    script = _run_reconcile(raw_ws_extern_write)["main"].script()
    producer_ir = script.split("else:", 1)[0]
    assert "ptx_commit_group" not in producer_ir, script
    assert "ptx_cp_async_barrier_noinc" not in producer_ir, script
    assert "ptx_arrive_barrier" in producer_ir, script
    assert producer_ir.count("fence_proxy_async") == 1, script
    assert producer_ir.index("custom_atomic_xchg") < producer_ir.index("fence_proxy_async") < producer_ir.index("ptx_arrive_barrier"), (
        script
    )


@tilelang.testing.requires_cuda
def test_tiled_ws_zero_fill_simt_store_and_reconcile_guard_edge_cases():
    """Cover zero-fill SIMT analysis and ReconcileWSAsyncBarriers guard/pre-role corner cases."""
    from tvm import tirx
    from tvm.script import tirx as tir_script

    # 1. Zero-filled SIMT store in ProducerConsumerWarpSpecialized
    @T.prim_func
    def zero_fill_simt_gemm(
        A: T.Tensor((128, 128), T.float16),
        B: T.Tensor((128, 64), T.float16),
        C: T.Tensor((128, 64), T.float16),
        valid_k: T.int32,
    ):
        with T.Kernel(1, 2, threads=128) as (bx, by):
            A_shared = T.alloc_shared((64, 32), T.float16)
            B_shared = T.alloc_shared((32, 64), T.float16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[by * 64, k * 32], A_shared)
                for i, j in T.Parallel(32, 64):
                    B_shared[i, j] = T.if_then_else(k * 32 + i < valid_k, B[k * 32 + i, bx * 64 + j], T.float16(0))
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * 64, bx * 64])

    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    ws_mod = tvm.IRModule.from_expr(zero_fill_simt_gemm.with_attr("global_symbol", "main"))
    ws_mod = tirx.transform.BindTarget(target)(ws_mod)
    ws_mod = tilelang.transform.MaterializeKernelLaunch()(ws_mod)
    ws_mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(ws_mod)
    ws_script = ws_mod["main"].script()
    assert "tl_tiled_ws_applied" in ws_script
    assert "ptx_cp_async_barrier_noinc" in ws_script.split("else:", 1)[0]

    # 2. Disjunctive leader guard + side-effectful commit guard in ReconcileWSAsyncBarriers
    noinc_op = tvm.ir.Op.get("tl.ptx_cp_async_barrier_noinc")
    tma_store_op = tvm.ir.Op.get("tl.tma_store")

    @tir_script.prim_func
    def disjunctive_and_effectful_guards(
        enable: tir_script.int32,
        counter: tir_script.Buffer((1,), "int32"),
    ):
        tx = tir_script.launch_thread("threadIdx.x", 256)
        smem = tir_script.alloc_buffer((256,), "int32", scope="shared.dyn")
        mbar = tir_script.alloc_buffer((1,), "uint64", scope="shared.barrier")
        with tir_script.attr(0, "kWarpSpecializationScope", 0):
            if tx < 128:
                if (tx == 0) or (enable > 0):
                    smem[tx] = tir_script.int32(1)
                    if tir_script.call_extern("int32", "tick_and_test", tir_script.address_of(counter[0])) != 0:
                        tir_script.ptx_commit_group()
                    tir_script.call_intrin("handle", noinc_op, mbar[0])
            else:
                tir_script.call_intrin("handle", tma_store_op, tir_script.address_of(smem[0]))

    mod = _run_reconcile(disjunctive_and_effectful_guards)
    script = mod["main"].script()
    producer_ir = script.split("else:", 1)[0]
    assert "ptx_commit_group" not in producer_ir, script
    assert "ptx_cp_async_barrier_noinc" not in producer_ir, script
    assert producer_ir.count("tick_and_test") == 1, script

    disj_ifs = []
    tirx.stmt_functor.post_order_visit(
        mod["main"].body,
        lambda node: disj_ifs.append(node) if isinstance(node, tirx.IfThenElse) and isinstance(node.condition, tirx.Or) else None,
    )
    assert len(disj_ifs) == 1, script
    disj_body = disj_ifs[0].then_case
    assert isinstance(disj_body, tirx.SeqStmt), disj_body
    body_stmts = [s.script() for s in disj_body.seq]
    assert any("smem[" in s for s in body_stmts), body_stmts
    assert sum("tick_and_test" in s for s in body_stmts) == 1, body_stmts
    fence_idx = [i for i, s in enumerate(body_stmts) if "fence_proxy_async" in s and "if " not in s]
    arrive_idx = [i for i, s in enumerate(body_stmts) if "ptx_arrive_barrier" in s and "if " not in s]
    assert len(fence_idx) == 1 and len(arrive_idx) == 1 and fence_idx[0] < arrive_idx[0], body_stmts

    # Also test standalone IfThenElse visitor path (not inside SeqStmt) for effectful guard
    @tir_script.prim_func
    def standalone_effectful_commit(counter: tir_script.Buffer((1,), "int32")):
        tx = tir_script.launch_thread("threadIdx.x", 256)
        with tir_script.attr(0, "kWarpSpecializationScope", 0):
            if tx < 128:
                if tir_script.call_extern("int32", "tick_and_test", tir_script.address_of(counter[0])) != 0:
                    tir_script.ptx_commit_group()
            else:
                tir_script.evaluate(0)

    script2 = _run_reconcile(standalone_effectful_commit)["main"].script()
    producer_ir2 = script2.split("else:", 1)[0]
    assert "ptx_commit_group" not in producer_ir2, script2
    assert producer_ir2.count("tick_and_test") == 1, script2

    # 3. Modulo guard (`tx % 2 == 0`) must NOT be treated as leader-only
    @tir_script.prim_func
    def modulo_guard_producer():
        tx = tir_script.launch_thread("threadIdx.x", 256)
        smem = tir_script.alloc_buffer((256,), "int32", scope="shared.dyn")
        mbar = tir_script.alloc_buffer((1,), "uint64", scope="shared.barrier")
        with tir_script.attr(0, "kWarpSpecializationScope", 0):
            if tx < 128:
                if tx % 2 == 0:
                    smem[tx] = tir_script.int32(1)
                    tir_script.ptx_commit_group()
                    tir_script.call_intrin("handle", noinc_op, mbar[0])
            else:
                tir_script.call_intrin("handle", tma_store_op, tir_script.address_of(smem[0]))

    script3 = _run_reconcile(modulo_guard_producer)["main"].script()
    prod3 = script3.split("else:", 1)[0]
    assert "ptx_commit_group" not in prod3, script3
    assert "ptx_cp_async_barrier_noinc" not in prod3, script3
    assert prod3.index("fence_proxy_async") < prod3.index("ptx_arrive_barrier"), script3

    # 4. Shared write inside an `if` predicate must fence outside the `if` so
    #    the fall-through path is also fenced before a later leader TMA + arrive
    elect_op = tvm.ir.Op.get("tl.tl_shuffle_elect")

    @tir_script.prim_func
    def predicate_shared_write_fallthrough():
        tx = tir_script.launch_thread("threadIdx.x", 256)
        smem = tir_script.alloc_buffer((256,), "int32", scope="shared.dyn")
        mbar = tir_script.alloc_buffer((1,), "uint64", scope="shared.barrier")
        with tir_script.attr(0, "kWarpSpecializationScope", 0):
            if tx < 128:
                if tir_script.call_extern("int32", "pred_writes_smem", tir_script.address_of(smem[0])) != 0:
                    smem[tx] = tir_script.int32(1)
                if tir_script.call_intrin("bool", elect_op, tir_script.int32(128)):
                    tir_script.evaluate(0)
                tir_script.ptx_arrive_barrier(mbar[0])
            else:
                tir_script.call_intrin("handle", tma_store_op, tir_script.address_of(smem[0]))

    mod4 = _run_reconcile(predicate_shared_write_fallthrough)
    pred_ifs = []
    tirx.stmt_functor.post_order_visit(
        mod4["main"].body,
        lambda node: pred_ifs.append(node) if isinstance(node, tirx.IfThenElse) and "pred_writes_smem" in node.condition.script() else None,
    )
    assert len(pred_ifs) == 1, mod4["main"].script()
    assert "fence_proxy_async" not in pred_ifs[0].then_case.script(), mod4["main"].script()
    prod4 = mod4["main"].script().split("else:", 1)[0]
    assert prod4.index("pred_writes_smem") < prod4.index("fence_proxy_async") < prod4.index("ptx_arrive_barrier"), prod4

    # 5. Pre-role `cp.async` before `kCustomWarpSpecialization` must preserve
    #    `ptx_commit_group()` inside a custom role arm
    @tir_script.prim_func
    def pre_role_cp_async_custom_ws(G: tir_script.Buffer((64,), "int32")):
        tx = tir_script.launch_thread("threadIdx.x", 64)
        smem = tir_script.alloc_buffer((64,), "int32", scope="shared.dyn")
        tir_script.ptx_cp_async("int32", smem.data, tx, G.data, tx, 4)
        with tir_script.attr(0, "kCustomWarpSpecialization", 1):
            if tx < 32:
                tir_script.ptx_commit_group()
                tir_script.ptx_wait_group(0)
            else:
                tir_script.evaluate(0)

    script5 = _run_reconcile(pre_role_cp_async_custom_ws)["main"].script()
    assert "ptx_commit_group" in script5, script5


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
@pytest.mark.parametrize("num_stages, K", [(1, 32), (2, 96), (2, 256), (3, 416)])
def test_tiled_ws_mixed_producer_runtime(num_stages, K):
    """Replay mixed-transfer GEMMs across shared-buffer reuse and phase wraps."""
    import torch

    M, N = 256, 128
    kernel = _compile_tvm_ffi(_mixed_cp_async_and_gather_gemm(M=M, N=N, K=K, num_stages=num_stages), {})
    torch.manual_seed(0)
    c = torch.empty(M, N, device="cuda", dtype=torch.float16)
    for replay in range(4):
        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b = torch.randn(K, N, device="cuda", dtype=torch.float16)
        s = torch.randn(N, K, device="cuda", dtype=torch.float16)
        if replay == 1:
            b.zero_()
        elif replay == 2:
            s.zero_()
        expected = (a.float() @ b.float() + a.float() @ s.float().T).half()
        c.fill_(float("nan"))
        kernel(a, b, s, c)
        torch.testing.assert_close(c, expected, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_tiled_ws_simt_fallback_runtime():
    """End-to-end GPU replay verification for FP8->BF16 cast, Conv1d SIMT
    gather fallback, and a TMA-store consumer
    exercising the all-thread fence.proxy.async path on hardware."""
    import torch

    torch.manual_seed(0)

    # 1. FP8->BF16 GEMM (#3641)
    M, N, K = 256, 256, 512
    fp8_kernel = _compile_tvm_ffi(_fp8_to_bf16_simt_gemm(M=M, N=N, K=K), {})
    fp8_producer = _extract_producer_branch(fp8_kernel.get_kernel_source(), 128)
    assert "mbarrier_cp_async_arrive_noinc" not in fp8_producer
    assert ".arrive();" in fp8_producer

    a_bf16 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w_fp8 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    c_bf16 = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    ref_fp8 = torch.matmul(a_bf16.float(), w_fp8.to(torch.bfloat16).float().T).to(torch.bfloat16)
    for _ in range(32):
        c_bf16.zero_()
        fp8_kernel(a_bf16, w_fp8, c_bf16)
        torch.testing.assert_close(c_bf16, ref_fp8, rtol=1e-2, atol=1e-1)

    # 2. Conv1d SIMT gather fallback
    L, C_in, KS, C_out = 256, 32, 3, 128
    conv_kernel = _compile_tvm_ffi(_conv1d_simt_gather_gemm(L=L, C_in=C_in, KS=KS, C_out=C_out), {})
    conv_producer = _extract_producer_branch(conv_kernel.get_kernel_source(), 128)
    assert "mbarrier_cp_async_arrive_noinc" not in conv_producer
    assert ".arrive();" in conv_producer

    x = torch.randn(1, L + KS - 1, C_in, device="cuda", dtype=torch.float16)
    w = torch.randn(C_in * KS, C_out, device="cuda", dtype=torch.float16)
    y = torch.empty(1, L, C_out, device="cuda", dtype=torch.float16)
    cols = torch.arange(C_in * KS, device="cuda")
    pos = torch.arange(L, device="cuda")[:, None] + (cols % KS)[None, :]
    im2col = x[0, pos, (cols // KS)[None, :]]
    ref_conv = (im2col.float() @ w.float()).to(torch.float16).unsqueeze(0)
    for _ in range(16):
        y.zero_()
        conv_kernel(x, w, y)
        torch.testing.assert_close(y, ref_conv, rtol=1e-2, atol=1e-2)

    # 3. Generic SIMT cast producer + TMA-store consumer (exercises all-thread
    #    fence.proxy.async on hardware across SM90 / SM100 / SM120)
    @T.prim_func
    def simt_cast_to_tma_store(
        A: T.Tensor((256, 64), T.bfloat16),
        W: T.Tensor((256, 64), T.float8_e4m3fn),
        OutA: T.Tensor((256, 64), T.bfloat16),
        OutW: T.Tensor((256, 64), T.bfloat16),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 64), T.bfloat16)
            W_shared = T.alloc_shared((64, 64), T.bfloat16)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[k * 64, 0], A_shared)
                for i, j in T.Parallel(64, 64):
                    W_shared[i, j] = T.cast(W[k * 64 + i, j], T.bfloat16)
                T.copy(A_shared, OutA[k * 64, 0])
                T.copy(W_shared, OutW[k * 64, 0])

    tma_store_kernel = _compile_tvm_ffi(simt_cast_to_tma_store, {})
    tma_store_src = tma_store_kernel.get_kernel_source()
    tma_store_prod = _extract_producer_branch(tma_store_src, 128)
    assert re.search(r"tl::tma_store\(\s*OutW_desc\b[^;]*\bW_shared\b", tma_store_src), (
        f"Expected TMA store reading W_shared into OutW_desc in:\n{tma_store_src}"
    )
    assert "mbarrier_cp_async_arrive_noinc" not in tma_store_prod
    _assert_proxy_fence_between_store_and_release(tma_store_prod, "W_shared")

    a_in = torch.randn(256, 64, device="cuda", dtype=torch.bfloat16)
    w_in = torch.randn(256, 64, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    out_a = torch.empty_like(a_in)
    out_w = torch.empty_like(a_in)
    ref_w = w_in.to(torch.bfloat16)
    for _ in range(32):
        out_a.zero_()
        out_w.zero_()
        tma_store_kernel(a_in, w_in, out_a, out_w)
        torch.testing.assert_close(out_a, a_in, rtol=0, atol=0)
        torch.testing.assert_close(out_w, ref_w, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
