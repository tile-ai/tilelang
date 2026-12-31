import pytest
import torch

import tilelang.language as T
from tilelang.engine.param import KernelParam
from tilelang.profiler import Profiler
from tilelang.utils import device
from tilelang.utils.tensor import TensorSupplyType


@pytest.mark.parametrize(
    "dtype, width, supply",
    [
        (T.float4_e2m1fn, 6, TensorSupplyType.Auto),
        (T.float4_e2m1fnx2, 3, TensorSupplyType.Integer),
        (T.float4_e2m1fn, 6, TensorSupplyType.Zero),
        (T.float4_e2m1fn, 6, TensorSupplyType.One),
    ],
)
def test_profiler_packed_fp4_inputs(monkeypatch, dtype, width, supply):
    if dtype == T.float4_e2m1fnx2 and not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("PyTorch has no FP4x2 dtype")
    monkeypatch.setattr(device, "get_current_device", lambda: torch.device("cpu"))
    param = KernelParam.from_buffer(T.Tensor((4, width), dtype))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        value = Profiler([param], None, supply).run_once(lambda x: x)

    assert value.dtype == param.torch_dtype()
    assert value.shape == (4, 3)
    raw = value.view(torch.uint8)
    if supply == TensorSupplyType.Zero:
        assert (raw == 0).all()
    elif supply == TensorSupplyType.One:
        assert (raw == 0x22).all()
    else:
        assert (raw & 0x0F).any() and (raw & 0xF0).any()


def test_profiler_rejects_unpaired_fp4_input(monkeypatch):
    monkeypatch.setattr(device, "get_current_device", lambda: torch.device("cpu"))
    param = KernelParam.from_buffer(T.Tensor((4, 3), T.float4_e2m1fn))
    with pytest.raises(ValueError, match="even"):
        Profiler([param], None, TensorSupplyType.Auto).run_once(lambda x: x)
