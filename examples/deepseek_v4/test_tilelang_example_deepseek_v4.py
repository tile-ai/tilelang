import tilelang.testing
import torch

import act_quant
import fp8_fp4_gemm_1d1d_sm100
import sparse_attn_fwd_sm90


@tilelang.testing.requires_cuda
def test_example_act_quant():
    act_quant.test_fp8_act_quant(M=64, N=256, block_size=128)
    act_quant.test_fp4_act_quant(M=64, N=256, block_size=32)
    act_quant.test_round_trip_error()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(10)
@tilelang.testing.requires_cuda_compute_version_lt(11)
def test_example_fp8_fp4_gemm_1d1d():
    fp8_fp4_gemm_1d1d_sm100.check_correctness(M=256, N=8192, K=512)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_example_sparse_attn_fwd_sm90():
    sparse_attn_fwd_sm90.test_correctness()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_eq(9, 0)
def test_sparse_attn_ragged_topk():
    # Include a sink-only row, an interior hole, and rows on both sides of a tile boundary.
    torch.manual_seed(42)
    lengths = torch.tensor([[0, 1, 63, 64, 65, 73]], device="cuda", dtype=torch.int32)
    n, h, d, k = lengths.shape[1], 8, 128, 73
    q = torch.randn(1, n, h, d, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(1, 128, d, device="cuda", dtype=q.dtype)
    sink = torch.randn(h, device="cuda", dtype=q.dtype)
    indices = torch.randint(128, (1, n, k), device="cuda", dtype=torch.int32)
    indices[:, :, 7] = -1
    padded = indices.masked_fill(torch.arange(k, device="cuda") >= lengths[..., None], -1)

    ref = sparse_attn_fwd_sm90.torch_sparse_attention(q, kv, sink, padded, d**-0.5)
    torch.testing.assert_close(sparse_attn_fwd_sm90.torch_sparse_attention(q, kv, sink, indices, d**-0.5, lengths), ref)
    torch.testing.assert_close(ref[:, 0], torch.zeros_like(ref[:, 0]))
    # In the length-aware path the unused suffix still contains valid indices.
    for use_lengths in (False, True):
        kernel = sparse_attn_fwd_sm90.sparse_attn_fwd(1, h, n, kv.shape[1], d, k, use_topk_lengths=use_lengths)
        out = kernel(q, kv, indices, sink, lengths) if use_lengths else kernel(q, kv, padded, sink)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # Cross the shared-memory staging limit without changing the active selections.
    wide = torch.nn.functional.pad(indices, (0, 2049 - k), value=0)
    kernel = sparse_attn_fwd_sm90.sparse_attn_fwd(1, h, n, kv.shape[1], d, wide.shape[-1], use_topk_lengths=True)
    torch.testing.assert_close(kernel(q, kv, wide, sink, lengths), ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
