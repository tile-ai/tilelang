import math

import pytest
import torch

import tilelang.testing
from example_mla_decode_paged import mla_decode_tilelang, run_torch_mla


def _run_paged_mla_case(
    seqlens_list: list[int],
    num_split: int,
    block_size: int,
    *,
    shuffled_block_table: bool = False,
    h_q: int = 128,
    h_kv: int = 1,
    d: int = 576,
    dv: int = 512,
    block_N: int = 64,
) -> None:
    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.float16
    b = len(seqlens_list)
    s_q = 1
    dpe = d - dv
    block_H = min(64, h_q // h_kv)

    cache_seqlens = torch.tensor(seqlens_list, dtype=torch.int32, device=device)
    max_seqlen = max(1, cache_seqlens.max().item())
    max_seqlen_pad = max(256, math.ceil(max_seqlen / 256) * 256)
    blocks_per_seq = max_seqlen_pad // block_size
    total_blocks = b * blocks_per_seq

    q = torch.randn(b, s_q, h_q, d, dtype=dtype, device=device)
    if shuffled_block_table:
        block_table = torch.randperm(total_blocks, dtype=torch.int32, device=device).view(b, blocks_per_seq)
    else:
        block_table = torch.arange(total_blocks, dtype=torch.int32, device=device).view(b, blocks_per_seq)
    blocked_k = torch.randn(total_blocks, block_size, h_kv, d, dtype=dtype, device=device)

    out_partial = torch.empty(b, h_q, num_split, dv, dtype=dtype, device=device)
    glse = torch.empty(b, h_q, num_split, dtype=dtype, device=device)

    kernel = mla_decode_tilelang(
        b,
        h_q,
        h_kv,
        max_seqlen_pad,
        dv,
        dpe,
        block_N,
        block_H,
        num_split,
        block_size,
        d**-0.5,
    )
    out = kernel(
        q[..., :dv].contiguous().view(-1, h_q, dv),
        q[..., dv:].contiguous().view(-1, h_q, dpe),
        blocked_k[..., :dv].contiguous().view(-1, h_kv, dv),
        blocked_k[..., dv:].contiguous().view(-1, h_kv, dpe),
        block_table,
        cache_seqlens,
        glse,
        out_partial,
    ).view(b, s_q, h_q, dv)

    ref = run_torch_mla(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        True,
        dtype,
    )

    assert not torch.isnan(out).any(), "Output contains NaN"
    assert not torch.isinf(out).any(), "Output contains Inf"
    for idx, seqlen in enumerate(seqlens_list):
        if seqlen == 0:
            torch.testing.assert_close(out[idx], torch.zeros_like(out[idx]), rtol=0.0, atol=0.0)
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("shuffled_block_table", [False, True], ids=["seq-bt", "shuffled-bt"])
def test_mla_decode_paged_split_block_size_gt_block_n(shuffled_block_table):
    # Regression for #5156 (Bug A): split start not aligned to block_size when block_size > block_N.
    _run_paged_mla_case(
        [256, 258, 320, 384],
        num_split=4,
        block_size=128,
        shuffled_block_table=shuffled_block_table,
    )


@tilelang.testing.requires_cuda
def test_mla_decode_paged_partial_empty_splits():
    # Regression for #5156 (Bug B): ceil(seqlen / block_N) < num_split leaves empty splits.
    _run_paged_mla_case(
        [100, 102, 104, 106],
        num_split=4,
        block_size=64,
        shuffled_block_table=True,
    )


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    ("num_split", "block_size"),
    [(1, 64), (4, 64), (1, 128), (4, 128)],
)
def test_mla_decode_paged_mixed_zero_seqlens(num_split, block_size):
    _run_paged_mla_case(
        [0, 1, 100, 257],
        num_split=num_split,
        block_size=block_size,
        shuffled_block_table=True,
    )


if __name__ == "__main__":
    tilelang.testing.main()
