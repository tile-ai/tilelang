import torch
import tilelang.testing
import block_sparse_attn_triton
import example_tilelang_block_sparse_attn
import example_tilelang_sparse_gqa_decode_varlen_indice
import example_tilelang_sparse_gqa_decode_varlen_mask


def test_block_sparse_attn_triton():
    block_sparse_attn_triton.main()


def test_example_tilelang_block_sparse_attn():
    example_tilelang_block_sparse_attn.main()


@tilelang.testing.requires_package("flash_attn")
def test_example_tilelang_sparse_gqa_decode_varlen_indice():
    example_tilelang_sparse_gqa_decode_varlen_indice.main(batch=1, max_cache_seqlen=2048)


def test_example_tilelang_sparse_gqa_decode_varlen_mask():
    example_tilelang_sparse_gqa_decode_varlen_mask.main(batch=1, max_cache_seqlen=2048)


def test_example_tilelang_sparse_gqa_decode_varlen_mask_split_and_gqa_edge_cases():
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    ex = example_tilelang_sparse_gqa_decode_varlen_mask
    block_size = 32
    max_cache_seqlen = 2048
    num_blocks = max_cache_seqlen // block_size
    dim = 128
    dim_v = 128

    # 1. Empty splits (all empty, single non-empty split, non-contiguous non-empty splits,
    #    num_split == 1, valid split with exact lse == 0, and mask past cache_seqlens)
    batch, heads, heads_kv = 1, 32, 8
    kw = dict(dtype=torch.float16, device="cuda")
    Q = torch.randn((batch, heads, dim), **kw)
    K = torch.randn((batch, max_cache_seqlen, heads_kv, dim), **kw)
    V = torch.randn((batch, max_cache_seqlen, heads_kv, dim_v), **kw)
    cache_seqlens = torch.tensor([max_cache_seqlen], dtype=torch.int32, device="cuda")

    kernel = ex.flashattn(batch, heads, heads_kv, dim, dim_v, block_N=block_size, block_H=64, num_stages=2, threads=128)

    def run_with_splits(q, k, v, mask, seqlens, num_split):
        glse = torch.empty((batch, heads, num_split), dtype=torch.float32, device="cuda")
        output_partial = torch.empty((batch, heads, num_split, dim_v), dtype=torch.float32, device="cuda")
        return kernel(q, k, v, mask, seqlens, glse, output_partial)

    # All splits empty -> clean zeros, no NaNs
    empty_mask = torch.zeros((batch, heads_kv, num_blocks), dtype=torch.bool, device="cuda")
    for num_split in (1, 4):
        out = run_with_splits(Q, K, V, empty_mask, cache_seqlens, num_split)
        assert not torch.isnan(out).any()
        torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)

    # Non-contiguous valid splits (split 0 empty, split 1 valid, split 2 empty, split 3 valid)
    nc_mask = torch.zeros((batch, heads_kv, num_blocks), dtype=torch.bool, device="cuda")
    nc_mask[:, :, 20] = True
    nc_mask[:, :, 50] = True
    ref_nc = ex.ref_program_torch(Q, K, V, nc_mask, cache_seqlens, max_cache_seqlen, num_blocks, block_size)
    for num_split in (1, 4):
        out = run_with_splits(Q, K, V, nc_mask, cache_seqlens, num_split)
        torch.testing.assert_close(out, ref_nc, atol=1e-3, rtol=1e-3)

    # Single non-empty split at the end (earlier splits all empty)
    tail_mask = torch.zeros((batch, heads_kv, num_blocks), dtype=torch.bool, device="cuda")
    tail_mask[:, :, num_blocks - 1] = True
    ref_tail = ex.ref_program_torch(Q, K, V, tail_mask, cache_seqlens, max_cache_seqlen, num_blocks, block_size)
    out_tail = run_with_splits(Q, K, V, tail_mask, cache_seqlens, num_split=4)
    torch.testing.assert_close(out_tail, ref_tail, atol=1e-3, rtol=1e-3)

    # Valid split with exact lse == 0.0 (Q = 0, single valid token)
    zero_q = torch.zeros_like(Q)
    one_seqlen = torch.tensor([1], dtype=torch.int32, device="cuda")
    first_block_mask = torch.zeros((batch, heads_kv, num_blocks), dtype=torch.bool, device="cuda")
    first_block_mask[:, :, 0] = True
    ref_zero_lse = ex.ref_program_torch(zero_q, K, V, first_block_mask, one_seqlen, max_cache_seqlen, num_blocks, block_size)
    out_zero_lse = run_with_splits(zero_q, K, V, first_block_mask, one_seqlen, num_split=4)
    torch.testing.assert_close(out_zero_lse, ref_zero_lse, atol=1e-3, rtol=1e-3)

    # Mask with True beyond cache_seqlens
    short_seqlen = torch.tensor([100], dtype=torch.int32, device="cuda")
    all_true_mask = torch.ones((batch, heads_kv, num_blocks), dtype=torch.bool, device="cuda")
    ref_short = ex.ref_program_torch(Q, K, V, all_true_mask, short_seqlen, max_cache_seqlen, num_blocks, block_size)
    out_short = run_with_splits(Q, K, V, all_true_mask, short_seqlen, num_split=4)
    torch.testing.assert_close(out_short, ref_short, atol=1e-3, rtol=1e-3)

    # 2. heads // heads_kv > block_H (64): block_mask must be indexed by cur_kv_head
    for heads_large, heads_kv_large in ((128, 1), (256, 2)):
        q_l = torch.randn((batch, heads_large, dim), **kw)
        k_l = torch.randn((batch, max_cache_seqlen, heads_kv_large, dim), **kw)
        v_l = torch.randn((batch, max_cache_seqlen, heads_kv_large, dim_v), **kw)
        mask_l = torch.zeros((batch, heads_kv_large, num_blocks), dtype=torch.bool, device="cuda")
        for h in range(heads_kv_large):
            perm = torch.randperm(num_blocks, device="cuda")[:13]
            mask_l[0, h, perm] = True
        ref_l = ex.ref_program_torch(q_l, k_l, v_l, mask_l, cache_seqlens, max_cache_seqlen, num_blocks, block_size)
        out_l = ex.SparseFlashAttn(batch, heads_large, heads_kv_large, dim, dim_v, block_size)(q_l, k_l, v_l, mask_l, cache_seqlens)
        torch.testing.assert_close(out_l, ref_l, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    tilelang.testing.main()
