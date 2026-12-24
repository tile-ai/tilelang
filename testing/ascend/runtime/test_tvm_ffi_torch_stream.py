"""Verify Torch producer work and TVM-FFI kernels share one NPU stream."""

from __future__ import annotations

import pytest
import torch

import tilelang
from tilelang.ascend import language as T


pytest.importorskip("torch_npu")

PROBE_ELEMENTS = 256


@tilelang.jit(
    target="ascend",
    execution_backend="tvm_ffi",
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    compile_flags=["-O2"],
)
def build_copy_kernel():
    @T.prim_func
    def copy_kernel(
        source: T.Tensor((PROBE_ELEMENTS,), T.bfloat16),
        destination: T.Tensor((PROBE_ELEMENTS,), T.bfloat16),
    ):
        with T.Kernel(1), T.SimtVF(threads=128):
            for index in T.Parallel(PROBE_ELEMENTS):
                destination[index] = source[index]

    return copy_kernel


def test_tvm_ffi_uses_torch_current_npu_stream() -> None:
    if not torch.npu.is_available():
        pytest.skip("an available Ascend NPU is required")

    copy_kernel = build_copy_kernel()

    size = 1024
    source = torch.full(
        (size, size),
        7,
        dtype=torch.bfloat16,
        device="npu",
    ).T
    prepared = torch.zeros(
        (size, size),
        dtype=torch.bfloat16,
        device="npu",
    )
    observed = torch.empty(
        (PROBE_ELEMENTS,),
        dtype=torch.bfloat16,
        device="npu",
    )
    work = torch.randn(
        (size, size),
        dtype=torch.bfloat16,
        device="npu",
    )
    scratch = torch.empty_like(work)

    prepared.copy_(source)
    torch.npu.synchronize()
    copy_kernel(prepared.view(-1)[:PROBE_ELEMENTS], observed)
    torch.npu.synchronize()

    prepared.zero_()
    observed.fill_(-1)
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        # Delay the producer so launching on a different stream can read stale data.
        for _ in range(64):
            torch.mm(work, work, out=scratch)
        prepared.copy_(source)
        copy_kernel(prepared.view(-1)[:PROBE_ELEMENTS], observed)
    torch.npu.synchronize()

    assert torch.count_nonzero(observed != 7).item() == 0


@T.prim_func
def add_const_kernel(
    a: T.Tensor((PROBE_ELEMENTS,), T.float32),
    b: T.Tensor((PROBE_ELEMENTS,), T.float32),
):
    with T.Kernel(1), T.SimtVF(threads=128):
        for i in T.Parallel(PROBE_ELEMENTS):
            b[i] = a[i] + T.float32(127.0)


@pytest.mark.parametrize("callee_allocated_output", [False, True])
def test_tvm_ffi_switches_and_restores_npu_device(callee_allocated_output: bool) -> None:
    """Inputs on a non-current NPU run on that NPU and restore the caller's device (#5390)."""
    if not torch.npu.is_available() or torch.npu.device_count() < 2:
        pytest.skip("requires at least two Ascend NPUs")

    kernel = tilelang.compile(
        add_const_kernel,
        target="ascend",
        out_idx=[1] if callee_allocated_output else [],
        execution_backend="tvm_ffi",
    )
    for caller, device in ((0, "npu:1"), (0, "npu:0"), (1, "npu:0"), (1, "npu:1")):
        a = torch.arange(PROBE_ELEMENTS, dtype=torch.float32, device=device)
        with torch.npu.device(caller):
            if callee_allocated_output:
                b = kernel(a)
            else:
                b = torch.zeros_like(a)
                kernel(a, b)
            assert torch.npu.current_device() == caller
        torch.npu.synchronize(a.device)
        assert b.device == a.device
        torch.testing.assert_close(b.cpu(), a.cpu() + 127.0, rtol=0, atol=0)


def test_tvm_ffi_direct_executable_switches_npu_device() -> None:
    """Direct TVM-FFI invocation switches NPU device via AscendDeviceAPI::SetDevice (#5390)."""
    if not torch.npu.is_available() or torch.npu.device_count() < 2:
        pytest.skip("requires at least two Ascend NPUs")

    from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange

    kernel = tilelang.compile(
        add_const_kernel,
        target="ascend",
        out_idx=[],
        execution_backend="tvm_ffi",
    )
    install_torch_npu_stream_exchange()
    executable = kernel.adapter._get_executable()

    a = torch.arange(PROBE_ELEMENTS, dtype=torch.float32, device="npu:1")
    b = torch.zeros_like(a)
    prev_device = torch.npu.current_device()
    try:
        torch.npu.set_device(0)
        executable(a, b)
    finally:
        # Raw aclrtSetDevice(1) bypassed torch_npu's cached current device;
        # step through device 1 so restoring prev_device always re-syncs ACL.
        torch.npu.set_device(1)
        torch.npu.set_device(prev_device)
    torch.npu.synchronize(a.device)
    torch.testing.assert_close(b.cpu(), a.cpu() + 127.0, rtol=0, atol=0)
