import pytest
import torch

import tilelang.testing

import example_gqa_decode
import example_mha_inference
import example_gqa_decode_varlen_logits


@tilelang.testing.requires_cuda
def test_example_example_gqa_decode():
    example_gqa_decode.main()


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    "length, num_split, heads",
    [
        pytest.param(129, 2, 32, id="tail"),
        pytest.param(192, 2, 8, id="overlap"),
        pytest.param(128, 1, 32, id="masked-tile"),
        pytest.param(128, 2, 32, id="empty-split"),
    ],
)
def test_gqa_decode_split_boundaries(length, num_split, heads):
    # Zero logits give a uniform average over the unmasked keys.
    q = torch.zeros((1, heads, 128), device="cuda", dtype=torch.float16)
    k = torch.zeros((1, length, 8, 128), device="cuda", dtype=q.dtype)
    v = torch.zeros_like(k)
    mask = torch.ones((1, length, 8), device="cuda", dtype=torch.uint8)
    expected = torch.ones_like(q)
    if length == 129:
        v[:, -1] = length
    elif length == 192:
        v[:, 96:128] = 6  # The old split boundary counted these 32 keys twice.
    else:
        mask[:, :64] = 0
        v[:, 64:] = 1
        # Fully mask one KV head while the others still have valid keys.
        mask[:, :, 0] = 0
        expected[:, : heads // 8] = 0

    kernel = example_gqa_decode.flashattn(1, heads, 8, length, 128, block_N=64, block_H=64, num_split=num_split, num_stages=1, threads=128)
    torch.testing.assert_close(kernel(q, k, v, mask), expected, atol=1e-2, rtol=0)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("key_value", [-64.0, 64.0], ids=["negative-lse", "positive-lse"])
def test_gqa_decode_single_key_large_lse(key_value):
    q = torch.full((1, 32, 128), 64.0, dtype=torch.float16, device="cuda")
    k = q.new_zeros((1, 129, 8, 128))
    v = torch.zeros_like(k)
    mask = torch.zeros(k.shape[:-1], dtype=torch.uint8, device=q.device)
    # Only the last key contributes, even when its split LSE exceeds the FP16 range.
    k[:, -1] = key_value
    v[:, -1] = 1
    mask[:, -1] = 1

    kernel = example_gqa_decode.flashattn(1, 32, 8, 129, 128, block_N=64, block_H=64, num_split=2, num_stages=1, threads=128)
    torch.testing.assert_close(kernel(q, k, v, mask), torch.ones_like(q), atol=0, rtol=0)


def test_example_example_mha_inference():
    example_mha_inference.main(BATCH=1, H=32, Q_CTX=128, KV_CTX=2048, D_HEAD=128, causal=False)


def test_example_example_gqa_decode_varlen_logits():
    example_gqa_decode_varlen_logits.main()


if __name__ == "__main__":
    tilelang.testing.main()
