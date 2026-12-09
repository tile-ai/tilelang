import tilelang.testing
import torch

import example_topk


@tilelang.testing.requires_cuda
def test_topk_tilelang():
    example_topk.main(argv=[])


@tilelang.testing.requires_rocm
def test_topk_tilelang_rocm():
    """Validate every generic Top-K thread candidate on ROCm."""
    torch.manual_seed(0)
    logits = torch.rand((64, 64), device="cuda", dtype=torch.float32)
    for threads in (128, 256, 512):
        example_topk.validate_topk(logits, topk=4, blk_m=64, threads=threads)


@tilelang.testing.requires_cuda_or_cdna
def test_topk_selects_distinct_indices_for_ties_and_low_logits():
    logits = torch.full((64, 64), -20002.0, device="cuda", dtype=torch.float32)
    logits[::3, :3] = 0.9
    logits[1::3, :3] = -20001.0
    logits[2::3] = -torch.inf

    gates, indices = example_topk.tl_topk(logits, topk=4, blk_m=64, threads=128)

    torch.testing.assert_close(gates, logits.topk(4, dim=1).values)
    torch.testing.assert_close(gates, logits.gather(1, indices.long()))
    ordered_indices = indices.sort(dim=1).values
    assert (ordered_indices[:, 1:] != ordered_indices[:, :-1]).all()


if __name__ == "__main__":
    tilelang.testing.main()
