import pytest
import tilelang.testing
import torch

import example_topk


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("topk", [6, 128])
def test_topk_ties_and_negative_logits(topk):
    # A random permutation keeps the unmodified rows free of ties.
    logits = torch.randperm(64 * 128, generator=torch.Generator().manual_seed(0)).reshape(64, 128).float()
    logits[0, [3, 77]] = 10000.0
    logits[1] = 0.0
    logits[2] = -10000.0
    logits[3] = -10000.0 - torch.arange(128)
    logits[4] = -1e30
    logits[5:7] = -torch.inf
    logits[5, [0, 2, 77]] = torch.tensor([-1e6, -1e30, -1e9])
    logits = logits.cuda()

    gates, indices = example_topk.validate_topk(logits, topk, blk_m=64, threads=128)
    torch.testing.assert_close(gates, logits.gather(1, indices.long()), atol=0, rtol=0)
    torch.testing.assert_close(indices[7:], logits[7:].topk(topk).indices.int())
