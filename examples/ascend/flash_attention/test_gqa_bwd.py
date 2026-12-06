"""Correctness test for the grouped-query FlashAttention backward kernels."""

import pytest
import tilelang
import torch

from core_bwd import flash_attention_bwd_fused_dq_atomic_staged, flash_attention_bwd_preprocess
from example_gqa_bwd import ref_backward, run_correctness


@pytest.mark.parametrize("S1,G,S2", [(192, 2, 128), (320, 2, 640), (512, 2, 384)])
def test_gqa_bwd(S1, G, S2):
    # Three query tiles cover loops shorter than the four-slot input ring;
    # five and eight tiles exercise slot reuse and non-power-of-two tails.
    # G > 1 and multiple KV tiles cover shared-K/V and atomic dQ reductions.
    run_correctness(S1=S1, G=G, S2=S2, D=128)


@pytest.mark.parametrize("q_len,kv_len", [(257, 256), (384, 129), (384, 193), (385, 129), (387, 193)])
def test_gqa_bwd_partial_tiles(q_len, kv_len):
    # Q and KV tails cover odd Q lanes and KV rows on both AIVs. Produce the
    # saved forward values with PyTorch for these logical lengths.
    width = 128
    generator = torch.Generator().manual_seed(42)
    q, k, v, do = (torch.randn(n, width, generator=generator).bfloat16() for n in (q_len, kv_len, kv_len, q_len))
    scores = q.float() @ k.float().T / width**0.5
    o = (scores.softmax(dim=-1) @ v.float()).bfloat16()
    lse = scores.logsumexp(dim=-1)

    pass_configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    delta_kernel = tilelang.compile(flash_attention_bwd_preprocess(q_len, width), out_idx=[2], pass_configs=pass_configs)
    bwd = tilelang.compile(flash_attention_bwd_fused_dq_atomic_staged(q_len, kv_len, width), out_idx=[], pass_configs=pass_configs)

    delta = delta_kernel(o.npu(), do.npu())
    expected_delta = (o.float() * do.float()).sum(dim=-1)
    torch.testing.assert_close(delta.cpu(), expected_delta, rtol=3e-6, atol=1e-5)

    guard_rows = 8
    pools = [torch.full((n + 2 * width, width), -73, dtype=torch.bfloat16, device="npu") for n in (q_len, kv_len, kv_len)]
    grads = [pool[guard_rows : guard_rows + n] for pool, n in zip(pools, (q_len, kv_len, kv_len))]
    grads[0].zero_()
    bwd(q.npu(), k.npu(), v.npu(), do.npu(), lse.npu(), delta, *grads)
    for name, pool, actual, expected in zip(("dQ", "dK", "dV"), pools, grads, ref_backward(q, k, v, do)):
        error = actual.cpu().float() - expected
        rel_l2 = error.norm() / expected.norm()
        assert error.abs().max() < 0.02 and rel_l2 < (0.011 if name == "dQ" else 0.01), name
        assert (pool[:guard_rows] == -73).all() and (pool[guard_rows + actual.size(0) :] == -73).all(), name


if __name__ == "__main__":
    test_gqa_bwd(512, 2, 384)
