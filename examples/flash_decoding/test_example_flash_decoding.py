import tilelang.testing
import torch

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
def test_gqa_decode_varlen_logits_with_one_key_and_sink():
    heads, kv_heads, head_dim = 32, 8, 128
    q = torch.zeros((1, heads, head_dim), device="cuda", dtype=torch.float16)
    k = torch.zeros((1, kv_heads, head_dim), device="cuda", dtype=torch.float16)
    v = torch.ones_like(k)
    offsets = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    sink = torch.tensor([0.0, -2.0, 2.0, 100.0], device="cuda").repeat(heads // 4)

    decode = example_gqa_decode_varlen_logits.flashattn(1, heads, kv_heads, 1, 1, head_dim, True)
    output, scores = decode(q, k, v, offsets, sink)
    expected, weights = example_gqa_decode_varlen_logits.ref_attention(
        q, k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), offsets[1:], heads, sink
    )

    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(scores, weights.to(scores.dtype))


@tilelang.testing.requires_cuda
def test_gqa_decode_varlen_logits_with_descending_block_maxima():
    heads, kv_heads, head_dim = 32, 8, 128
    block_size = 128
    key_count = 2 * block_size
    q = torch.zeros((1, heads, head_dim), device="cuda", dtype=torch.float16)
    k = torch.zeros((key_count, kv_heads, head_dim), device="cuda", dtype=torch.float16)
    q[..., 0] = 8
    k[:block_size, :, 0] = 128
    v = torch.ones_like(k)
    offsets = torch.tensor([0, key_count], device="cuda", dtype=torch.int32)
    sink = torch.full((heads,), 100.0, device="cuda")

    decode = example_gqa_decode_varlen_logits.flashattn(1, heads, kv_heads, key_count, key_count, head_dim, True, block_N=block_size)
    output, scores = decode(q, k, v, offsets, sink)
    expected, weights = example_gqa_decode_varlen_logits.ref_attention(
        q.float(), k.transpose(0, 1).unsqueeze(0).float(), v.transpose(0, 1).unsqueeze(0).float(), offsets[1:], heads, sink
    )
    torch.testing.assert_close(output, expected.to(output.dtype))
    pooled_weights = weights.reshape(1, heads, 2, block_size).amax(dim=-1)
    torch.testing.assert_close(scores, pooled_weights.to(scores.dtype))


@tilelang.testing.requires_cuda
def test_gqa_decode_varlen_logits_with_empty_segment_and_sink():
    heads, kv_heads, head_dim = 32, 8, 128
    q = torch.randn((2, heads, head_dim), device="cuda", dtype=torch.float16)
    k = torch.randn((1, kv_heads, head_dim), device="cuda", dtype=torch.float16)
    v = torch.randn((1, kv_heads, head_dim), device="cuda", dtype=torch.float16)
    # The first segment holds no key, the second holds one.
    offsets = torch.tensor([0, 0, 1], device="cuda", dtype=torch.int32)
    sink = torch.full((heads,), 0.0, device="cuda")

    decode = example_gqa_decode_varlen_logits.flashattn(2, heads, kv_heads, 1, 1, head_dim, True)
    output, scores = decode(q, k, v, offsets, sink)
    expected, weights = example_gqa_decode_varlen_logits.ref_attention(
        q, k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), offsets[1:], heads, sink
    )

    # The kernel returns float16, so compare at the example's own tolerance.
    torch.testing.assert_close(output.float(), expected.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(scores.float(), weights.float(), atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
