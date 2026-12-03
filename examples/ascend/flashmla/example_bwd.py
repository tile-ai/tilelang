"""Fused FlashMLA sparse attention backward example for Ascend 950 NPU.

Matches the native FlashMLA prefill shape convention in ``run_prefill.py`` and
``README.md``: ``H=64``, ``D=512``, ``nq=4096``, ``nk=4096``, ``topk=640``,
``sink=True``, BF16 Q/KV/O/dO/dQ/dKV, and causal-like sparse token indices.
"""

import math

import tilelang
from tilelang.profiler import do_bench

try:
    from kernel_bwd import sparse_attention_bwd
except ImportError:
    from examples.ascend.flashmla.kernel_bwd import sparse_attention_bwd

ASCEND_950DT_BF16_PEAK_TFLOPS = 486.6048


def make_causal_inputs(nq, nk, topk, *, seed=42, include_all_invalid=False):
    """Generate BF16 Q/KV/dO, causal-like sparse int32 indices, and FP32 sink on CPU."""

    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((nq, 64, 512), generator=gen, dtype=torch.bfloat16) * 0.25
    kv = torch.randn((nk, 512), generator=gen, dtype=torch.bfloat16) * 0.25
    do = torch.randn((nq, 64, 512), generator=gen, dtype=torch.bfloat16) * 0.25
    sink = torch.randn((64,), generator=gen, dtype=torch.float32) * 0.5

    indices = torch.full((nq, topk), -1, dtype=torch.int32)
    for qi in range(nq):
        upper = max(1, min(nk, ((qi + 1) * nk + nq - 1) // nq))
        n_valid = min(topk, upper)
        perm = torch.randperm(upper, generator=gen, dtype=torch.int32)[:n_valid]
        indices[qi, :n_valid] = perm
    if include_all_invalid and nq > 0:
        indices[0::4].fill_(-1)
    return q, kv, indices, do, sink


def ref_sparse_mla_fwd_and_bwd(q_bf16, kv_bf16, indices_i32, do_bf16, sink_fp32, scale, *, sink=True, chunk=128):
    """Chunked FP32 PyTorch reference for forward (O, LSE) and backward (dQ, dKV, dSink)."""

    import torch

    nq = q_bf16.shape[0]
    nk = kv_bf16.shape[0]
    kv = kv_bf16.float()
    o_out = torch.empty_like(q_bf16)
    lse_out = torch.empty((nq, 64), dtype=torch.float32)
    dq_out = torch.empty_like(q_bf16)
    dkv_acc = torch.zeros((nk, 512), dtype=torch.float32)
    dsink_acc = torch.zeros((64,), dtype=torch.float32)

    for start in range(0, nq, chunk):
        end = min(nq, start + chunk)
        q = q_bf16[start:end].float()
        do = do_bf16[start:end].float()
        idx = indices_i32[start:end]
        invalid = (idx < 0) | (idx >= nk)
        safe_idx = idx.masked_fill(invalid, 0).long()
        focused_kv = kv[safe_idx]  # [c, topk, 512]

        logits = torch.matmul(q, focused_kv.transpose(-1, -2)) * scale
        logits = logits.masked_fill(invalid[:, None, :], float("-inf"))
        lse_raw = torch.logsumexp(logits, dim=-1)
        all_inv = invalid.all(dim=-1)
        lse_raw = torch.where(all_inv[:, None], torch.full_like(lse_raw, float("inf")), lse_raw)

        if sink:
            s_col = sink_fp32.view(1, 64, 1).expand(end - start, 64, 1)
            logits_ext = torch.cat([logits, s_col], dim=-1)
            probs_ext = torch.softmax(logits_ext, dim=-1)
            probs = probs_ext[..., :-1]
            p_sink = probs_ext[..., -1]
        else:
            probs = torch.softmax(logits, dim=-1)
            probs = torch.where(all_inv[:, None, None], torch.zeros_like(probs), probs)
            p_sink = None

        o = torch.matmul(probs, focused_kv)
        delta = (o * do).sum(dim=-1)
        dp = torch.matmul(do, focused_kv.transpose(-1, -2))
        ds = probs * (dp - delta[..., None]) * scale
        dq = torch.matmul(ds, focused_kv)
        dkv_chunk = torch.matmul(probs.transpose(-1, -2), do) + torch.matmul(ds.transpose(-1, -2), q)

        o_out[start:end] = o.to(torch.bfloat16)
        lse_out[start:end] = lse_raw
        dq_out[start:end] = dq.to(torch.bfloat16)
        valid_mask = (~invalid).reshape(-1)
        dkv_acc.index_add_(0, safe_idx.reshape(-1)[valid_mask], dkv_chunk.reshape(-1, 512)[valid_mask])
        if sink:
            dsink_acc += -(p_sink * delta).sum(dim=0)

    return o_out, lse_out, dq_out, dkv_acc.to(torch.bfloat16), dsink_acc


def _check_close(name, actual, expected, *, cos_tol=1e-4, abs_tol=1e-2):
    import torch

    a = actual.double().reshape(-1)
    b = expected.double().reshape(-1)
    assert torch.isfinite(a).all(), f"{name} contains non-finite values"
    diff = (a - b).abs()
    max_abs = diff.max().item()
    norm_a = a.norm().item()
    norm_b = b.norm().item()
    if norm_a < 1e-12 and norm_b < 1e-12:
        cos_diff = 0.0
    else:
        cos_diff = 1.0 - (torch.dot(a, b) / (norm_a * norm_b)).item()
    rel_l2 = diff.norm().item() / max(norm_b, 1e-12)
    print(f"  {name}: max_abs={max_abs:.6f}, rel_l2={rel_l2:.4e}, cos_diff={cos_diff:.3e}")
    assert cos_diff < cos_tol or max_abs < abs_tol, f"{name} mismatch: max_abs={max_abs}, cos_diff={cos_diff}"


def run_correctness(nq=65, nk=95, topk=128, *, sink=True, all_invalid=False, core_count=36):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_op_timeout_ms(30000)
    scale = 1.0 / math.sqrt(512.0)
    kernel = tilelang.compile(
        sparse_attention_bwd(nq, nk, topk, scale=scale, sink=sink, core_count=core_count),
        target="ascend",
    )

    q_c, kv_c, idx_c, do_c, sink_c = make_causal_inputs(nq, nk, topk, include_all_invalid=all_invalid)
    o_c, lse_c, dq_ref, dkv_ref, dsink_ref = ref_sparse_mla_fwd_and_bwd(q_c, kv_c, idx_c, do_c, sink_c, scale, sink=sink)

    dev = "npu:0"
    q, kv, o, do, indices, lse = [t.to(dev) for t in (q_c, kv_c, o_c, do_c, idx_c, lse_c)]
    sink_t = sink_c.to(dev)
    delta = torch.empty((nq, 64), dtype=torch.float32, device=dev)
    lse_tot = torch.empty((nq, 64), dtype=torch.float32, device=dev)
    dq = torch.empty_like(q)
    dkv_accum = torch.zeros((nk, 512), dtype=torch.float32, device=dev)
    dkv = torch.empty_like(kv)
    dsink = torch.zeros((64,), dtype=torch.float32, device=dev)

    kernel(q, kv, o, do, indices, lse, sink_t, delta, lse_tot, dq, dkv_accum, dkv, dsink)
    torch.npu.synchronize()

    print(f"Correctness nq={nq}, nk={nk}, topk={topk}, sink={sink}, all_invalid={all_invalid}:")
    _check_close("dQ", dq.cpu(), dq_ref)
    _check_close("dKV", dkv.cpu(), dkv_ref)
    if sink:
        _check_close("dSink", dsink.cpu(), dsink_ref, cos_tol=1e-5, abs_tol=1e-3)


def _print_pipe_utilization(name, profile):
    print(f"  {name}:")
    if getattr(profile, "aic_total_cycles", 0):
        print(
            "    AIC: "
            f"MAD={profile.aic_mad:7.2%}  Scalar={profile.aic_scalar:7.2%}  "
            f"MTE1={profile.aic_mte1:7.2%}  MTE2={profile.aic_mte2:7.2%}  "
            f"FixPipe={profile.aic_fixpipe:7.2%}  cycles={profile.aic_total_cycles}"
        )
    if getattr(profile, "aiv_total_cycles", 0):
        print(
            "    AIV: "
            f"Vector={profile.aiv_vec:7.2%}  Scalar={profile.aiv_scalar:7.2%}  "
            f"MTE2={profile.aiv_mte2:7.2%}  MTE3={profile.aiv_mte3:7.2%}  "
            f"cycles={profile.aiv_total_cycles}"
        )


def _bench_torch_npu_profiler(fn, dev, *, n_warmup=5, n_repeat=10):
    """Cold-L2 device timing fallback via torch_npu.profiler when aclrtDeviceL2CacheFlush is unsupported."""

    import csv
    import glob
    import os
    import shutil
    import statistics
    import tempfile

    import torch
    import torch_npu

    flush_buf = torch.empty((256 * 1024 * 1024,), dtype=torch.int32, device=dev)
    for _ in range(n_warmup):
        flush_buf.zero_()
        fn()
    torch.npu.synchronize()

    prof_dir = tempfile.mkdtemp(prefix="flashmla_bwd_prof_")
    try:
        ec = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            data_simplification=False,
        )
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            experimental_config=ec,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir),
        ):
            for _ in range(n_repeat):
                flush_buf.zero_()
                fn()
            torch.npu.synchronize()

        csvs = glob.glob(os.path.join(prof_dir, "**", "kernel_details.csv"), recursive=True)
        if not csvs:
            raise RuntimeError("torch_npu.profiler produced no kernel_details.csv")
        with open(csvs[0], encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    finally:
        shutil.rmtree(prof_dir, ignore_errors=True)

    main_us, e2e_us, mac_ratios, mte2_ratios = [], [], [], []
    for idx, row in enumerate(rows):
        if "main_kernel" in row.get("Name", ""):
            d_main = float(row["Duration(us)"])
            d_zero = sum(
                float(rows[j]["Duration(us)"]) for j in range(max(0, idx - 2), idx) if "Zero" in rows[j].get("Name", "")
            )
            main_us.append(d_main)
            e2e_us.append(d_main + d_zero)
            if row.get("aic_mac_ratio"):
                mac_ratios.append(float(row["aic_mac_ratio"]))
            if row.get("aic_mte2_ratio"):
                mte2_ratios.append(float(row["aic_mte2_ratio"]))

    return {
        "main_us": statistics.median(main_us),
        "dur_us": statistics.median(e2e_us),
        "aic_mac": statistics.median(mac_ratios) if mac_ratios else 0.0,
        "aic_mte2": statistics.median(mte2_ratios) if mte2_ratios else 0.0,
    }


def run_benchmark(nq=4096, nk=4096, topk=640, *, sink=True, core_count=36, n_warmup=5, n_repeat=10, check=True):
    """Benchmark fused FlashMLA backward on the native prefill shape (4096, 4096, 640)."""

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_op_timeout_ms(60000)
    scale = 1.0 / math.sqrt(512.0)
    kernel = tilelang.compile(
        sparse_attention_bwd(nq, nk, topk, scale=scale, sink=sink, core_count=core_count),
        target="ascend",
    )

    dev = "npu:0"
    q_c, kv_c, idx_c, do_c, sink_c = make_causal_inputs(nq, nk, topk)
    if check and nq <= 4096:
        o_c, lse_c, dq_ref, dkv_ref, dsink_ref = ref_sparse_mla_fwd_and_bwd(q_c, kv_c, idx_c, do_c, sink_c, scale, sink=sink)
        o, lse = o_c.to(dev), lse_c.to(dev)
    else:
        o = torch.randn((nq, 64, 512), dtype=torch.bfloat16, device=dev) * 0.25
        lse = torch.zeros((nq, 64), dtype=torch.float32, device=dev)
        dq_ref = dkv_ref = dsink_ref = None

    q, kv, do, indices, sink_t = [t.to(dev) for t in (q_c, kv_c, do_c, idx_c, sink_c)]
    delta = torch.empty((nq, 64), dtype=torch.float32, device=dev)
    lse_tot = torch.empty((nq, 64), dtype=torch.float32, device=dev)
    dq = torch.empty_like(q)
    dkv_accum = torch.zeros((nk, 512), dtype=torch.float32, device=dev)
    dkv = torch.empty_like(kv)
    dsink = torch.zeros((64,), dtype=torch.float32, device=dev)

    def tilelang_bwd():
        dkv_accum.zero_()
        dsink.zero_()
        kernel(q, kv, o, do, indices, lse, sink_t, delta, lse_tot, dq, dkv_accum, dkv, dsink)

    tilelang_bwd()
    torch.npu.synchronize()
    print(f"shape: nq={nq}, nk={nk}, topk={topk}, H=64, D=512, sink={sink}, dtype=bfloat16, causal-like")
    if dq_ref is not None:
        _check_close("dQ", dq.cpu(), dq_ref)
        _check_close("dKV", dkv.cpu(), dkv_ref)
        if sink:
            _check_close("dSink", dsink.cpu(), dsink_ref, cos_tol=1e-5, abs_tol=1e-3)

    bwd_flops = 5.0 * 2.0 * nq * 64.0 * topk * 512.0
    try:
        prof = do_bench(tilelang_bwd, backend="msprof_detail", _n_warmup=n_warmup, _n_repeat=n_repeat)
        dur_us = prof.dur_us
        tflops = prof.tflops(bwd_flops)
        mfu = tflops / ASCEND_950DT_BF16_PEAK_TFLOPS * 100.0
        print(f"\nFFTS duration (cold L2): {dur_us:.2f} us | {tflops:.2f} TFLOPS | MFU={mfu:.2f}%")
        _print_pipe_utilization("FlashMLA fused bwd + zero", prof)
    except RuntimeError as exc:
        if "aclrtDeviceL2CacheFlush" not in str(exc):
            raise
        stats = _bench_torch_npu_profiler(tilelang_bwd, dev, n_warmup=n_warmup, n_repeat=n_repeat)
        dur_us = stats["dur_us"]
        tflops = bwd_flops / (dur_us * 1e6)
        mfu = tflops / ASCEND_950DT_BF16_PEAK_TFLOPS * 100.0
        print(
            f"\nDevice duration (cold L2): e2e={dur_us:.2f} us (main={stats['main_us']:.2f} us) | "
            f"{tflops:.2f} TFLOPS | MFU={mfu:.2f}% | aic_mac={stats['aic_mac']:.2%} | aic_mte2={stats['aic_mte2']:.2%}"
        )
    return {"dur_us": dur_us, "tflops": tflops, "mfu": mfu}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--perf", action=argparse.BooleanOptionalAction, default=True, help="run benchmark (default: 4096x4096, topk=640)")
    parser.add_argument("--nq", type=int)
    parser.add_argument("--nk", type=int)
    parser.add_argument("--topk", type=int)
    parser.add_argument("--sink", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if args.perf:
        run_benchmark(args.nq or 4096, args.nk or 4096, args.topk or 640, sink=args.sink, n_warmup=args.warmup, n_repeat=args.repeat)
    else:
        run_correctness(args.nq or 65, args.nk or 95, args.topk or 128, sink=args.sink)
