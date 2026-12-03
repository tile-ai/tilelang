"""Multi-Head Attention forward kernel on Ascend NPU using Cube + Vector cores.

Online-softmax MHA: O = softmax(Q @ K^T / sqrt(d)) @ V

The score GEMM computes K @ Q^T so SIMD softmax lanes span queries.
"""

import tilelang
import tilelang.ascend.language as T

from tilelang.profiler import do_bench

from core import FwdTiling, flash_attention_fwd


def mha(D_val=128, SEQ_LEN=4096):
    """Pass None for independent runtime lengths with positive, 128-aligned KV length."""
    q_len = SEQ_LEN if SEQ_LEN is not None else T.dynamic("q_len")
    kv_len = SEQ_LEN if SEQ_LEN is not None else T.dynamic("kv_len")
    return flash_attention_fwd(
        q_len=q_len,
        kv_len=kv_len,
        head_dim=D_val,
        out_dtype="float32",
        tiling=FwdTiling(num_stages=2),
        transpose_scores=True,
    )


def _merge_partials(q_len, kv_len, cores):
    S = T.simd
    rows, dim, tile = 64, 128, 128
    q_tiles = T.ceildiv(q_len, tile)
    kv_tiles = kv_len // tile
    tasks = q_tiles * kv_tiles
    # The binder cannot recover q_len from the padded workspace extent.
    partial_rows = T.dynamic("partial_rows") if not isinstance(q_len, int) else (q_tiles + cores - 1) * tile

    @T.prim_func
    def merge(
        P: T.Buffer((partial_rows, dim), "float32"),
        LSE: T.Buffer((partial_rows,), "float32"),
        K: T.Buffer((kv_len, dim), "bfloat16"),
        O: T.Buffer((q_len, dim), "float32"),
    ):
        with T.Kernel(T.ceildiv(q_len, rows)) as bx:
            accum = T.alloc_shared((rows, dim), "float32")
            part = T.alloc_shared((rows, dim), "float32")
            merged_lse = T.alloc_shared((rows,), "float32")
            part_lse = T.alloc_shared((rows,), "float32")
            mt = bx // 2
            first = ((mt * kv_tiles + 1) * cores - 1) // tasks
            last = ((mt + 1) * kv_tiles * cores - 1) // tasks
            start = (mt + first) * tile + bx % 2 * rows
            T.copy(P[start : start + rows, 0:dim], accum)
            # Each core owns at least one Q tile's worth of KV blocks, so
            # a tile can span at most two consecutive cores.
            if first != last:
                step = start + tile
                T.copy(P[step : step + rows, 0:dim], part)
                T.copy(LSE[start : start + rows], merged_lse)
                T.copy(LSE[step : step + rows], part_lse)
                with T.SimdVF():
                    mask = S.pset(32)
                    a = S.vld(merged_lse[0])
                    b = S.vld(part_lse[0])
                    common = S.vmax(a, b, mask)
                    wa = S.vexpdif(a, common, mask)
                    wb = S.vexpdif(b, common, mask)
                    S.vsts(part_lse[0], S.vdiv(wb, S.vadd(wa, wb, mask), mask), mask)
                    S.mem_bar("VST_VLD")
                    for r in range(rows):
                        weight = S.vld(part_lse[r], "BRC_B32")
                        for c in range(0, dim, rows):
                            previous = S.vld(accum[r, c])
                            delta = S.vsub(S.vld(part[r, c]), previous, mask)
                            S.vsts(accum[r, c], S.vadd(previous, S.vmul(weight, delta, mask), mask), mask)
            T.copy(accum, O[bx * rows : (bx + 1) * rows, 0:dim])

    return merge


def compile_mha(q_len=None, kv_len=None, *, num_blocks=None):
    """Build a launcher with a direct path and a balanced split-KV path."""
    from functools import lru_cache
    import torch

    pass_configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    q_dim = T.dynamic("q_len") if q_len is None else q_len
    kv_dim = T.dynamic("kv_len") if kv_len is None else kv_len

    @lru_cache(maxsize=None)
    def compile_path(cores, split):
        program = flash_attention_fwd(
            q_dim,
            kv_dim,
            out_dtype="float32",
            num_blocks=cores,
            tiling=FwdTiling(num_stages=2),
            transpose_scores=True,
            split_kv=split,
        )
        forward = tilelang.compile(program, out_idx=None if split else -1, pass_configs=pass_configs)
        merge = tilelang.compile(_merge_partials(q_dim, kv_dim, cores), pass_configs=pass_configs) if split else None
        return forward, merge

    def run(Q, K, V):
        q_tiles = (Q.shape[0] + 127) // 128
        cores = num_blocks if num_blocks is not None else torch.npu.get_device_properties(Q.device.index).cube_core_num
        split = q_tiles > cores and (Q.shape[0] % 128 != 0 or q_tiles % cores != 0)
        launch_cores = cores if split or q_tiles >= cores else None
        forward, merge = compile_path(launch_cores, split)
        if merge is None:
            return forward(Q, K, V)

        partial_rows = (q_tiles + cores - 1) * 128
        partial = torch.empty((partial_rows, Q.shape[1]), dtype=torch.float32, device=Q.device)
        lse = torch.empty((partial_rows,), dtype=torch.float32, device=Q.device)
        forward(Q, K, V, partial, lse)
        output = torch.empty(Q.shape, dtype=torch.float32, device=Q.device)
        merge(partial, lse, K, output)
        return output

    return run


def ref_program(Q, K, V):
    import torch

    return torch.nn.functional.scaled_dot_product_attention(Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0)).squeeze(0).to(torch.float32)


def run_regression_perf(D_val=128, SEQ_LEN=4096):
    """Compile + benchmark the FlashAttention kernel, returning latency in ms."""
    import torch

    device = torch.device("npu")
    kernel = compile_mha(SEQ_LEN, SEQ_LEN)

    torch.manual_seed(42)
    Q = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    K = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    V = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    kernel(Q, K, V)
    torch.npu.synchronize()

    prof = do_bench(lambda: kernel(Q, K, V), backend="msprof_detail", _n_warmup=30, _n_repeat=500)
    flops = 4.0 * SEQ_LEN * SEQ_LEN * D_val
    print(f"    [D={D_val} SEQ_LEN={SEQ_LEN}] {prof.dur_us:.2f} us/iter  |  {prof.tflops(flops):.1f} TFLOPS")
    return prof.dur_ns / 1e6


def bench_torch_mha(D_val=128, SEQ_LEN=4096):
    """Benchmark PyTorch SDPA (MHA path) for comparison."""
    import torch
    import math

    softmax_scale = 1.0 / math.sqrt(D_val)
    device = torch.device("npu")
    torch.manual_seed(42)
    Q = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    K = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    V = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    # Pre-reshape to SDPA format so the timed lambda only contains the op
    q_sdpa = Q.unsqueeze(0).unsqueeze(0)  # (1, 1, SEQ_LEN, D)
    k_sdpa = K.unsqueeze(0).unsqueeze(0)  # (1, 1, SEQ_LEN, D)
    v_sdpa = V.unsqueeze(0).unsqueeze(0)  # (1, 1, SEQ_LEN, D)

    torch.npu.synchronize()
    prof = do_bench(
        lambda: torch.nn.functional.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=softmax_scale),
        backend="msprof_detail",
        _n_warmup=30,
        _n_repeat=500,
    )
    flops = 4.0 * SEQ_LEN * SEQ_LEN * D_val
    print(f"  Torch SDPA: {prof.dur_us:.2f} us/iter | {prof.tflops(flops):.1f} TFLOPS")
    return prof.dur_ns / 1e6


if __name__ == "__main__":
    import torch

    D_val = 128
    SEQ_LEN = 4096

    device = torch.device("npu")
    print(f"Compiling mha (D={D_val}, SEQ_LEN={SEQ_LEN})...")
    kernel = compile_mha(SEQ_LEN, SEQ_LEN)

    torch.manual_seed(42)
    Q = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    K = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)
    V = torch.randn(SEQ_LEN, D_val, dtype=torch.bfloat16, device=device)

    O = kernel(Q, K, V)
    torch.npu.synchronize()

    expected = ref_program(Q, K, V)
    diff = (O.cpu().float() - expected.cpu()).abs().max().item()
    rel = diff / expected.cpu().abs().max().item()
    print(f"  rel={rel:.4f} {'PASS' if rel < 0.05 else 'FAIL'}")

    prof = do_bench(lambda: kernel(Q, K, V), backend="msprof_detail", _n_warmup=30, _n_repeat=500)
    flops = 4.0 * SEQ_LEN * SEQ_LEN * D_val
    print(f"  {prof.dur_us:6.1f} us  |  {prof.tflops(flops):5.1f} TFLOPS")

    print("\n--- Performance comparison ---")
    tilelang_ms = prof.dur_ns / 1e6
    torch_ms = bench_torch_mha(D_val, SEQ_LEN)
    ratio = torch_ms / tilelang_ms
    print(
        f"\n  TileLang: {tilelang_ms:.2f} ms | Torch: {torch_ms:.2f} ms | Speedup: {ratio:.2f}x"
        if ratio >= 1
        else f"\n  TileLang: {tilelang_ms:.2f} ms | Torch: {torch_ms:.2f} ms | Torch is {1 / ratio:.2f}x faster"
    )
