"""pytest test for example_mha.py — MHA Mix kernel (SimdVF softmax)."""

import pytest
import torch
import tilelang
import tilelang.testing

from core import max_relative_error
from example_mha import mha, ref_program


@pytest.mark.parametrize(
    "actual,expected,error",
    [
        ([0.0, 0.0], [0.0, 0.0], 0.0),
        ([0.0, 1.0], [0.0, 0.0], float("inf")),
        ([1.0, -3.0], [1.0, -4.0], 0.25),
    ],
)
def test_max_relative_error(actual, expected, error):
    assert max_relative_error(torch.tensor(actual), torch.tensor(expected)) == error


@tilelang.testing.requires_ascend
def test_mha():
    D = 128
    SEQ_LEN = 4096

    kernel = tilelang.compile(
        mha(D, SEQ_LEN),
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )

    device = torch.device("npu")
    torch.manual_seed(42)
    Q = torch.randn(SEQ_LEN, D, dtype=torch.bfloat16, device=device)
    K = torch.randn(SEQ_LEN, D, dtype=torch.bfloat16, device=device)
    V = torch.randn(SEQ_LEN, D, dtype=torch.bfloat16, device=device)

    O = kernel(Q, K, V)
    torch.npu.synchronize()

    expected = ref_program(Q, K, V)
    rel = max_relative_error(O.cpu().float(), expected.cpu())
    assert rel < 0.05, f"rel={rel:.4f}"


if __name__ == "__main__":
    test_mha()
    print("PASS: test_mha")
