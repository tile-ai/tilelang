import pytest
import tilelang.testing

import example_gqa_decode
import example_mha_inference
import example_gqa_decode_varlen_logits


@tilelang.testing.requires_cuda
def test_example_example_gqa_decode():
    example_gqa_decode.main()


def test_example_example_mha_inference():
    example_mha_inference.main(BATCH=1, H=32, Q_CTX=128, KV_CTX=2048, D_HEAD=128, causal=False)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("kv_ctx", [2050, 1000, 400, 5])
def test_example_mha_inference_uneven_splits(kv_ctx):
    # Split length not a multiple of block_N, seqlen_kv not a multiple of num_split, and
    # (for 5 keys) splits with no keys at all.
    example_mha_inference.main(BATCH=1, H=32, Q_CTX=128, KV_CTX=kv_ctx, D_HEAD=128, causal=False)


def test_example_example_gqa_decode_varlen_logits():
    example_gqa_decode_varlen_logits.main()


if __name__ == "__main__":
    tilelang.testing.main()
