# ruff: noqa
import torch
import tilelang.testing

import example_tilelang_nsa_decode
import example_tilelang_nsa_fwd
from example_tilelang_nsa_fwd import main as main_fwd
from example_tilelang_nsa_decode import main as main_fwd_decode


def _ref_nsa_masked(q, k, v, block_indices, block_size, is_causal, scale=None):
    """Independent FP32 masked reference for selected-block attention."""
    b, tq, hq, d = q.shape
    _, tk, h, _ = k.shape
    g = hq // h
    scale = d**-0.5 if scale is None else scale
    q_f = q.float().view(b, tq, h, g, d)
    k_f = k.float()
    v_f = v.float()
    out = torch.zeros_like(q_f)
    for bi in range(b):
        for qi in range(tq):
            for hi in range(h):
                pos_list = []
                valid_list = []
                for blk in block_indices[bi, qi, hi].tolist():
                    i_s = blk * block_size
                    if i_s < 0 or (is_causal and i_s > qi) or (not is_causal and i_s >= tk):
                        continue
                    offs = torch.arange(i_s, i_s + block_size, device=q.device)
                    v_mask = (offs <= qi) & (offs < tk) if is_causal else (offs < tk)
                    pos_list.append(offs)
                    valid_list.append(v_mask)
                if not pos_list:
                    continue
                pos = torch.cat(pos_list)
                v_mask = torch.cat(valid_list)
                safe_pos = pos.clamp(0, tk - 1)
                ks = k_f[bi, safe_pos, hi]
                vs = v_f[bi, safe_pos, hi]
                scores = (q_f[bi, qi, hi] @ ks.T) * scale
                scores = scores.masked_fill(~v_mask[None, :], float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                out[bi, qi, hi] = probs @ vs
    return out.view(b, tq, hq, d).to(q.dtype)


def test_example_tilelang_nsa_fwd():
    main_fwd()


def test_example_tilelang_nsa_fwd_decode():
    main_fwd_decode()


def test_example_tilelang_nsa_decode_multi_block():
    """Verify decode online softmax across block orders, padding/OOB indices, and partial tail."""
    torch.random.manual_seed(0)
    b, h, hq, d, bs = 2, 2, 32, 32, 32
    cases = [
        (64, [0, 1]),
        (64, [1, 0]),
        (64, [-1, 1, 2, 0]),
        (64, [2, 2]),  # all out-of-range padding -> zero output (no NaN)
        (64, [-1, -1]),  # all negative padding -> zero output (no NaN)
        (50, [0, 1]),
        (50, [1, 0]),
        (50, [2, 1, -1, 0]),
    ]
    for seq_len, idx_list in cases:
        s = len(idx_list)
        q = torch.randn((b, 1, hq, d), dtype=torch.float16, device="cuda")
        k = torch.randn((b, seq_len, h, d), dtype=torch.float16, device="cuda")
        v = torch.randn((b, seq_len, h, d), dtype=torch.float16, device="cuda")
        block_indices = torch.tensor(idx_list, dtype=torch.int32, device="cuda").view(1, 1, 1, s).expand(b, 1, h, s).contiguous()
        out = example_tilelang_nsa_decode.native_sparse_attention(
            q,
            k,
            v,
            block_indices,
            dim=d,
            block_size=bs,
            groups=hq // h,
            selected_blocks=s,
        )
        ref = _ref_nsa_masked(q, k, v, block_indices, block_size=bs, is_causal=False)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_example_tilelang_nsa_fwd_multi_block_and_noncausal():
    """Verify forward online softmax across block orders, padding, partial tail, and non-causal mode."""
    torch.random.manual_seed(0)
    b, h, hq, d, bs, scale = 2, 2, 32, 32, 32, 0.1
    cases = [
        (64, True, [0, 1]),
        (64, True, [1, 0]),
        (64, True, [-1, 1, 64, 0]),
        (64, True, [-1, -1]),  # all negative padding -> zero output (no NaN)
        (64, True, [1, 1]),  # causal future-only for i_t < 32 -> zero output (no NaN)
        (64, False, [0, 1]),
        (64, False, [1, 0]),
        (64, False, [-1, 1, 2, 0]),
        (64, False, [2, 2]),  # all out-of-range padding -> zero output (no NaN)
        (50, True, [0, 1]),
        (50, False, [0, 1]),
        (50, False, [1, 0]),
    ]
    for seq_len, is_causal, idx_list in cases:
        s = len(idx_list)
        q = torch.randn((b, seq_len, hq, d), dtype=torch.float16, device="cuda")
        k = torch.randn((b, seq_len, h, d), dtype=torch.float16, device="cuda")
        v = torch.randn((b, seq_len, h, d), dtype=torch.float16, device="cuda")
        block_indices = torch.tensor(idx_list, dtype=torch.int32, device="cuda").view(1, 1, 1, s).expand(b, seq_len, h, s).contiguous()
        out = example_tilelang_nsa_fwd.native_sparse_attention(
            q,
            k,
            v,
            block_indices,
            dim=d,
            is_causal=is_causal,
            scale=scale,
            block_size=bs,
            groups=hq // h,
            selected_blocks=s,
        )
        ref = _ref_nsa_masked(q, k, v, block_indices, block_size=bs, is_causal=is_causal, scale=scale)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # Also verify running max does not overflow when an earlier block has a much higher score than a later block.
    seq_len = 64
    q_hi = torch.ones((1, seq_len, 16, d), dtype=torch.float16, device="cuda")
    k_hi = torch.zeros((1, seq_len, 1, d), dtype=torch.float16, device="cuda")
    k_hi[:, 0] = 20.0
    k_hi[:, 32:] = -20.0
    v_hi = torch.ones((1, seq_len, 1, d), dtype=torch.float16, device="cuda")
    v_hi[:, 32:] = -1.0
    idx_hi = torch.tensor([0, 1], dtype=torch.int32, device="cuda").view(1, 1, 1, 2).expand(1, seq_len, 1, 2).contiguous()
    out_hi = example_tilelang_nsa_fwd.native_sparse_attention(
        q_hi, k_hi, v_hi, idx_hi, dim=d, is_causal=True, block_size=bs, groups=16, selected_blocks=2
    )
    ref_hi = _ref_nsa_masked(q_hi, k_hi, v_hi, idx_hi, block_size=bs, is_causal=True)
    torch.testing.assert_close(out_hi, ref_hi, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
