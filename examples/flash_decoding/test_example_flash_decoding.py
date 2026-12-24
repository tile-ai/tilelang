import tilelang.testing

import example_gqa_decode
import example_mha_inference
import example_gqa_decode_varlen_logits


@tilelang.testing.requires_cuda
def test_example_example_gqa_decode():
    example_gqa_decode.main()


def test_example_example_mha_inference():
    example_mha_inference.main(BATCH=1, H=32, Q_CTX=128, KV_CTX=2048, D_HEAD=128, causal=False)


def test_example_example_gqa_decode_varlen_logits():
    example_gqa_decode_varlen_logits.main()


@tilelang.testing.requires_cuda
def test_example_gqa_decode_varlen_logits_sink_short_and_large_sink():
    import argparse
    import torch
    import tilelang.language as T

    # Regression for #5158: short KV sequences where raw-sink vs exp(sink - max) diverges.
    for batch_size, k_seqlen in ((1, 64), (1, 16), (4, 64)):
        args = argparse.Namespace(
            batch_size=batch_size,
            q_heads=32,
            kv_heads=8,
            k_seqlen=k_seqlen,
            head_size=128,
            block_size=128,
            dtype=T.float16,
            test_sink=True,
            test_varlen=True,
            num_split=1,
        )
        example_gqa_decode_varlen_logits.test_varlen_decode_main(args)

    # Stress numerical stability: sink > max_logit, dominant early block, and empty sequence.
    torch.manual_seed(42)
    batch_size, q_heads, kv_heads, max_k_seqlen, head_size, block_size = 3, 32, 8, 256, 128, 128
    k_seqlens = torch.tensor([200, 17, 0], dtype=torch.int32)
    cu_seqlens_k = torch.zeros(batch_size + 1, device="cuda", dtype=torch.int32)
    cu_seqlens_k[1:] = torch.cumsum(k_seqlens, dim=0).to(torch.int32).cuda()
    total_k = int(cu_seqlens_k[-1].item())

    q = torch.randn(batch_size, q_heads, head_size, device="cuda", dtype=torch.float16)
    k_var = torch.randn(total_k, kv_heads, head_size, device="cuda", dtype=torch.float16)
    v_var = torch.randn(total_k, kv_heads, head_size, device="cuda", dtype=torch.float16)
    # Create an early-to-late raw-logit gap > 1200 so non-monotonic scores_max
    # would overflow exp2((m_prev - m_cur) * scale) in fp32 without the running-max fix.
    q[0] = 4.0
    k_var[0] = 4.0  # raw dot = 128 * 16 = 2048 in block 0
    k_var[block_size:200] = 0.0  # raw dot = 0 in block 1 (gap = 2048)

    ker = example_gqa_decode_varlen_logits.flashattn(batch_size, q_heads, kv_heads, max_k_seqlen, total_k, head_size, True)
    k_pad = torch.zeros(2, kv_heads, 200, head_size, device="cuda", dtype=torch.float16)
    v_pad = torch.zeros(2, kv_heads, 200, head_size, device="cuda", dtype=torch.float16)
    for b in range(2):
        sl = int(k_seqlens[b].item())
        k_pad[b, :, :sl] = k_var[cu_seqlens_k[b] : cu_seqlens_k[b + 1]].transpose(0, 1)
        v_pad[b, :, :sl] = v_var[cu_seqlens_k[b] : cu_seqlens_k[b + 1]].transpose(0, 1)

    for sink in (
        torch.full((q_heads,), 5.0, device="cuda", dtype=torch.float32),
        torch.full((q_heads,), 100.0, device="cuda", dtype=torch.float32),
        torch.linspace(-20.0, 50.0, q_heads, device="cuda", dtype=torch.float32),
    ):
        o_tl, s_tl = ker(q, k_var, v_var, cu_seqlens_k, sink)
        assert not torch.isnan(o_tl).any()
        assert not torch.isnan(s_tl).any()
        o_ref, attn_ref = example_gqa_decode_varlen_logits.ref_attention(q[:2], k_pad, v_pad, k_seqlens[:2].cuda(), q_heads, sink)
        s_ref = torch.max_pool2d(attn_ref, kernel_size=(1, block_size), stride=(1, block_size), ceil_mode=True).to(torch.float16)
        torch.testing.assert_close(o_tl[:2], o_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(s_tl[:2], s_ref, atol=1e-2, rtol=1e-2)
        assert (o_tl[2] == 0).all()
        assert (s_tl[2] == 0).all()


if __name__ == "__main__":
    tilelang.testing.main()
