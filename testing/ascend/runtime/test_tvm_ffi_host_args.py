"""Exercise the ACL host-argument ABI used by the tvm-ffi Ascend runtime."""

from __future__ import annotations

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang.ascend import language as T


pytest.importorskip("torch_npu")

ELEMENTS = 128
ROWS = T.dynamic("rows")
WIDTH = 128


@T.prim_func
def scalar_args_kernel(
    output: T.Tensor((ELEMENTS,), T.int64),
    left: T.int32,
    wide: T.int64,
    right: T.int32,
):
    with T.Kernel(1), T.SimtVF(threads=ELEMENTS):
        for i in T.Parallel(ELEMENTS):
            output[i] = left + wide + right


@T.prim_func
def dynamic_grid_kernel(
    source: T.Tensor((ROWS, WIDTH), T.bfloat16),
    destination: T.Tensor((ROWS, WIDTH), T.bfloat16),
):
    with T.Kernel(ROWS) as row:
        tile = T.alloc_shared((WIDTH,), T.bfloat16)
        T.copy(source[row, :], tile)
        T.copy(tile, destination[row, :])


def require_npu() -> None:
    if not torch.npu.is_available():
        pytest.skip("an available Ascend NPU is required")


def test_tvm_ffi_packs_mixed_width_scalars() -> None:
    require_npu()
    kernel = tilelang.compile(
        scalar_args_kernel,
        out_idx=0,
        target="ascend",
        execution_backend="tvm_ffi",
    )

    left = 17
    wide = 1 << 40
    right = -9
    output = kernel(left, wide, right)
    torch.npu.synchronize()

    expected = torch.full_like(output, left + wide + right)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("replicate", [False, True])
def test_tvm_ffi_dynamic_grid(rows: int, replicate: bool) -> None:
    require_npu()
    kernel = tilelang.compile(
        dynamic_grid_kernel,
        out_idx=-1,
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_ASCEND_REPLICATE_ARGS: replicate},
    )

    source = torch.randn(
        (rows, WIDTH),
        dtype=torch.bfloat16,
        device="npu",
    )
    destination = kernel(source)
    torch.npu.synchronize()

    torch.testing.assert_close(destination, source)


@pytest.mark.parametrize("replicate", [False, True])
def test_tvm_ffi_mixed_core_argument_copies(replicate: bool) -> None:
    require_npu()

    @T.prim_func
    def mixed_args(
        source: T.Tensor((64,), T.int32),
        cube_out: T.Tensor((32, 64), T.int64),
        vector_out: T.Tensor((64, 64), T.int64),
        add: T.int32,
        wide: T.int64,
    ):
        with T.Kernel(32) as block:
            with T.Cube():
                cube_out[block, 0] = wide + source[block] + add
            with T.Vector(2) as sub:
                lane = block * 2 + sub
                vector_out[lane, 0] = wide + source[lane] - add

    kernel = tilelang.compile(
        mixed_args,
        target="ascend",
        execution_backend="tvm_ffi",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_ENABLE_ASCEND_REPLICATE_ARGS: replicate,
        },
    )
    assert ("get_para_base()" in kernel.get_kernel_source()) == replicate

    source = torch.arange(64, dtype=torch.int32, device="npu")
    cube_out = torch.zeros((32, 64), dtype=torch.int64, device="npu")
    vector_out = torch.zeros((64, 64), dtype=torch.int64, device="npu")
    add, wide = -17, (1 << 40) + 3
    kernel(source, cube_out, vector_out, add, wide)
    # Each scalar output has a separate GM cache line on every physical core.
    indices = torch.arange(64, dtype=torch.int64)
    torch.testing.assert_close(cube_out.cpu()[:, 0], wide + indices[:32] + add)
    torch.testing.assert_close(vector_out.cpu()[:, 0], wide + indices - add)


if __name__ == "__main__":
    tilelang.testing.main()
