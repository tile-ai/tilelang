# ruff: noqa
import tilelang
import tilelang.testing
import torch

import topk_selector
import fp8_lighting_indexer
import sparse_mla_fwd
import sparse_mla_fwd_fp8
import sparse_mla_fwd_pipelined
import sparse_mla_bwd


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_topk_selector():
    topk_selector.test_topk_selector()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_fp8_lighting_indexer():
    fp8_lighting_indexer.test_fp8_lighting_indexer(S=512, SKV=1024, H=32, HKV=1, D=64, kv_stride=1)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_sparse_mla_fwd():
    # small shapes for testing
    sparse_mla_fwd.test_sparse_mla_fwd(S=256, SKV=1024, H=64, HKV=1, DQK=576, DV=512, topk=256, check_correctness=False)


@tilelang.testing.requires_rocm
def test_example_sparse_mla_fwd_rocm():
    """Validate the bounded one-wave sparse MLA configuration on ROCm."""
    sequence_length = 32
    indices = (
        torch.arange(sequence_length, device="cuda", dtype=torch.int32)
        .reshape(1, 1, 1, sequence_length)
        .expand(1, sequence_length, 1, sequence_length)
        .contiguous()
    )
    sparse_mla_fwd.test_sparse_mla_fwd(
        S=sequence_length,
        SKV=sequence_length,
        H=16,
        HKV=1,
        DQK=576,
        DV=512,
        topk=sequence_length,
        check_correctness=True,
        profile=False,
        indices=indices,
        block_I=32,
        num_stages=2,
        threads=64,
    )


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_sparse_mla_fwd_fp8():
    # small shapes for testing
    sparse_mla_fwd_fp8.test_sparse_mla_fwd_fp8(S=256, SKV=1024, H=64, HKV=1, DQK=576, DV=512, topk=256, check_correctness=False)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_sparse_mla_fwd_pipelined():
    # small shapes for testing
    sparse_mla_fwd_pipelined.test_sparse_mla_fwd_pipelined(S=256, SKV=512, H=64, HKV=1, DQK=576, DV=512, topk=256, check_correctness=False)


def _ref_sparse_mla_fwd_out_and_lse(q, kv, indices, q_start_index_s, kv_stride, sm_scale=None):
    """Independent FP32 reference returning (out_bf16, lse_base2_fp32)."""
    import math

    q_f = q.float()
    kv_f = kv.float()
    b, sq, h, dq = q_f.shape
    _, sk, g, _ = kv_f.shape
    dim = 512
    sm_scale = dq**-0.5 if sm_scale is None else sm_scale

    idx = indices.transpose(1, 2)  # [b, g, sq, topk]
    q_pos = torch.arange(q_start_index_s, q_start_index_s + sq, dtype=torch.int32, device=q.device)
    max_kv_i = torch.div(q_pos + 1 - kv_stride, kv_stride, rounding_mode="floor")
    valid = (idx >= 0) & (idx <= max_kv_i.view(1, 1, sq, 1)) & (idx < sk)

    safe_idx = idx.clamp(0, sk - 1).long()
    k_g = kv_f.permute(0, 2, 1, 3)  # [b, g, sk, dq]
    v_g = kv_f[..., :dim].permute(0, 2, 1, 3)  # [b, g, sk, dim]
    flat_idx = safe_idx.reshape(b, g, sq * safe_idx.shape[-1], 1)
    k_sel = k_g.gather(2, flat_idx.expand(-1, -1, -1, dq)).view(b, g, sq, -1, dq)
    v_sel = v_g.gather(2, flat_idx.expand(-1, -1, -1, dim)).view(b, g, sq, -1, dim)

    q_g = q_f.view(b, sq, g, h // g, dq).permute(0, 2, 3, 1, 4)
    scores = torch.einsum("bghsd,bgstd->bghst", q_g, k_sel) * sm_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))

    lse_base2 = torch.logsumexp(scores, dim=-1) / math.log(2.0)
    has_valid = valid.any(dim=-1, keepdim=True).unsqueeze(2)
    safe_scores = torch.where(has_valid, scores, torch.zeros_like(scores))
    probs = torch.where(has_valid, torch.softmax(safe_scores, dim=-1), torch.zeros_like(scores))
    out = torch.einsum("bghst,bgstd->bghsd", probs, v_sel)
    out = out.permute(0, 3, 1, 2, 4).reshape(b, sq, h, dim).to(torch.bfloat16)
    lse_base2 = lse_base2.permute(0, 3, 1, 2).reshape(b, sq, h)
    return out, lse_base2


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_sparse_mla_fwd_pipelined_lse():
    """Verify pipelined sparse MLA stores base-2 LSE accurately across head layouts and skipped prefix."""
    torch.random.manual_seed(0)
    cases = [
        # (B, S, SKV, H, HKV, topk, q_start_index_s, kv_stride)
        (1, 16, 256, 64, 1, 128, 128, 1),  # 64 heads, single head block
        (1, 16, 256, 128, 1, 128, 128, 1),  # 128 heads, replicated head groups (REPLICATE_H=2)
        (1, 16, 256, 128, 2, 128, 128, 1),  # 128 heads across 2 kv groups
        (1, 16, 256, 64, 1, 128, 0, 4),  # CP0 skipped prefix rows with kv_stride > 1
        (1, 16, 256, 128, 1, 128, 0, 4),  # CP0 skipped prefix + replicated head groups
    ]
    for b, sq, skv, h, hkv, topk, q_start, kv_stride in cases:
        q = torch.randn((b, sq, h, 576), dtype=torch.bfloat16, device="cuda") / 10
        kv = torch.randn((b, skv, hkv, 576), dtype=torch.bfloat16, device="cuda") / 10
        indices = torch.full((b, sq, hkv, topk), skv, dtype=torch.int32, device="cuda")
        for bi in range(b):
            for t in range(sq):
                max_k = (q_start + t + 1 - kv_stride) // kv_stride
                n_avail = min(max(0, max_k + 1), skv)
                for g in range(hkv):
                    if n_avail > 0:
                        perm = torch.randperm(n_avail, device="cuda", dtype=torch.int32)[:topk]
                        indices[bi, t, g, : len(perm)] = perm

        # Reuse allocator memory with a sentinel value so unwritten Lse buffers cannot pass by chance.
        sentinel = torch.full((b, sq, h), 1234.5, dtype=torch.float32, device="cuda")
        del sentinel

        tl_out, tl_lse = sparse_mla_fwd_pipelined.sparse_mla_fwd_interface(q, kv, indices, q_start, kv_stride)
        # Run reference on CPU so GPU shared memory is not touched between test cases.
        ref_out, ref_lse = _ref_sparse_mla_fwd_out_and_lse(q.cpu(), kv.cpu(), indices.cpu(), q_start, kv_stride)
        tl_out_cpu, tl_lse_cpu = tl_out.cpu(), tl_lse.cpu()

        if q_start == 0 and kv_stride > 1:
            assert (tl_out_cpu[:, : kv_stride - 1, :, :] == 0).all()
            assert torch.isneginf(tl_lse_cpu[:, : kv_stride - 1, :]).all()
            torch.testing.assert_close(tl_out_cpu[:, kv_stride - 1 :], ref_out[:, kv_stride - 1 :], rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(tl_lse_cpu[:, kv_stride - 1 :], ref_lse[:, kv_stride - 1 :], rtol=1e-3, atol=1e-3)
        else:
            torch.testing.assert_close(tl_out_cpu, ref_out, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(tl_lse_cpu, ref_lse, rtol=1e-3, atol=1e-3)

    # All-invalid / empty-row edge cases: output must be zero (no NaN) and LSE must be -inf.
    b, sq, skv, h, hkv, topk = 1, 8, 256, 64, 1, 128
    q_rand = torch.randn((b, sq, h, 576), dtype=torch.bfloat16, device="cuda") / 10
    q_zero = torch.zeros((b, sq, h, 576), dtype=torch.bfloat16, device="cuda")
    kv_rand = torch.randn((b, skv, hkv, 576), dtype=torch.bfloat16, device="cuda") / 10

    empty_cases = [
        (q_rand, torch.full((b, sq, hkv, topk), skv, dtype=torch.int32, device="cuda"), 128, 1),  # all indices == SKV, causal masked
        (q_zero, torch.full((b, sq, hkv, topk), -1, dtype=torch.int32, device="cuda"), 128, 1),  # negative padding indices
        (q_rand, torch.full((b, sq, hkv, topk), skv, dtype=torch.int32, device="cuda"), 256, 1),  # indices == SKV with max_kv_i >= SKV
        (
            q_rand[:, :3].contiguous(),
            torch.full((b, 3, hkv, topk), skv, dtype=torch.int32, device="cuda"),
            0,
            4,
        ),  # CP0 entirely skipped prefix
    ]
    for q_in, idx_in, q_start, kv_stride in empty_cases:
        tl_out, tl_lse = sparse_mla_fwd_pipelined.sparse_mla_fwd_interface(q_in, kv_rand, idx_in, q_start, kv_stride)
        assert (tl_out == 0).all()
        assert torch.isneginf(tl_lse).all()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_sparse_mla_bwd():
    sparse_mla_bwd.test_sparse_mla_bwd(S=256, SKV=512, H=64, HKV=1, DQKV=576, DV=512, topk=256, check_correctness=True)
    sparse_mla_bwd.test_sparse_mla_bwd(S=256, SKV=512, H=128, HKV=1, DQKV=576, DV=512, topk=256, check_correctness=True)  # test for large H


if __name__ == "__main__":
    tilelang.testing.main()
