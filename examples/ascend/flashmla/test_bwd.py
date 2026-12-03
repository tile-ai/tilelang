"""Correctness tests for the fused FlashMLA sparse attention backward kernel."""

import pytest

try:
    from example_bwd import run_correctness
except ImportError:
    from examples.ascend.flashmla.example_bwd import run_correctness


@pytest.mark.parametrize(
    "nq,nk,topk,sink,all_invalid",
    [
        (65, 95, 128, True, True),
        (65, 95, 128, False, False),
        (65, 128, 64, True, False),
        (4, 128, 128, True, False),
    ],
)
def test_flashmla_bwd(nq, nk, topk, sink, all_invalid):
    # Covers all-invalid rows, sink=True/False, minimum topk=64 (nb=1),
    # and nq < core_count to verify SyncAll deadlock freedom.
    run_correctness(nq=nq, nk=nk, topk=topk, sink=sink, all_invalid=all_invalid)


if __name__ == "__main__":
    test_flashmla_bwd(65, 95, 128, True, True)
