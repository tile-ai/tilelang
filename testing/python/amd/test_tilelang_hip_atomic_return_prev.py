import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


def _atomic_add_vector_return_prev_program(lanes: int, dtype: str = T.float32, offset: int = 0, add_val_expr: bool = False):
    atomic_add = T.atomic_addx2 if lanes == 2 else T.atomic_addx4
    total = offset + lanes

    @T.prim_func
    def main(
        Dst: T.Tensor((total,), dtype),
        Val: T.Tensor((total,), dtype),
        Prev: T.Tensor((total,), dtype),
    ):
        with T.Kernel(1, threads=1):
            prev_vec = atomic_add(Dst[offset : offset + lanes], Val[offset : offset + lanes], return_prev=True)
            if add_val_expr:
                Prev[offset : offset + lanes] = prev_vec + Val[offset : offset + lanes]
            else:
                Prev[offset : offset + lanes] = prev_vec

    return main


def _atomic_add_scalar_return_prev_program(dtype: str, offset: int = 0):
    total = offset + 1

    @T.prim_func
    def main(
        Dst: T.Tensor((total,), dtype),
        Val: T.Tensor((total,), dtype),
        Prev: T.Tensor((total,), dtype),
    ):
        with T.Kernel(1, threads=1):
            Prev[offset] = T.atomic_add(Dst[offset], Val[offset], return_prev=True)

    return main


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("offset", [0, 1])
def test_atomic_add_vector_return_prev(dtype, lanes, offset):
    if dtype == T.float32 and offset != 0:
        pytest.skip("Odd element offset check targets 2-byte aligned 16-bit types")
    kernel = tilelang.compile(_atomic_add_vector_return_prev_program(lanes, dtype=dtype, offset=offset), target="hip")
    assert f"AtomicAddx{lanes}Ret" in kernel.get_kernel_source()

    torch_dtype = getattr(torch, str(dtype))
    total = offset + lanes
    init_dst = torch.arange(1, total + 1, dtype=torch_dtype, device="cuda")
    dst = init_dst.clone()
    val = torch.arange(1, total + 1, dtype=torch_dtype, device="cuda") * 10
    prev = torch.full((total,), -1, dtype=torch_dtype, device="cuda")

    kernel(dst, val, prev)

    expected_dst = init_dst.clone()
    expected_dst[offset : offset + lanes] = init_dst[offset : offset + lanes] + val[offset : offset + lanes]
    torch.testing.assert_close(prev[offset : offset + lanes], init_dst[offset : offset + lanes])
    if offset > 0:
        torch.testing.assert_close(prev[:offset], torch.full((offset,), -1, dtype=torch_dtype, device="cuda"))
    torch.testing.assert_close(dst, expected_dst)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize("lanes", [2, 4])
def test_atomic_add_vector_return_prev_in_expr(dtype, lanes):
    kernel = tilelang.compile(_atomic_add_vector_return_prev_program(lanes, dtype=dtype, add_val_expr=True), target="hip")
    assert f"AtomicAddx{lanes}Ret" in kernel.get_kernel_source()

    torch_dtype = getattr(torch, str(dtype))
    init_dst = torch.arange(1, lanes + 1, dtype=torch_dtype, device="cuda")
    dst = init_dst.clone()
    val = torch.arange(1, lanes + 1, dtype=torch_dtype, device="cuda") * 10
    prev = torch.zeros(lanes, dtype=torch_dtype, device="cuda")

    kernel(dst, val, prev)

    torch.testing.assert_close(prev, init_dst + val)
    torch.testing.assert_close(dst, init_dst + val)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.int64])
@pytest.mark.parametrize("offset", [0, 1])
def test_atomic_add_scalar_return_prev_hip(dtype, offset):
    kernel = tilelang.compile(_atomic_add_scalar_return_prev_program(dtype, offset=offset), target="hip")
    assert "AtomicAddRet" in kernel.get_kernel_source()

    torch_dtype = getattr(torch, str(dtype))
    total = offset + 1
    base_val = (1 << 40) if dtype == T.int64 else 3
    add_val = -(1 << 39) if dtype == T.int64 else 7
    dst = torch.full((total,), base_val, dtype=torch_dtype, device="cuda")
    val = torch.full((total,), add_val, dtype=torch_dtype, device="cuda")
    prev = torch.zeros(total, dtype=torch_dtype, device="cuda")

    kernel(dst, val, prev)

    assert prev[offset].item() == base_val
    assert dst[offset].item() == base_val + add_val


if __name__ == "__main__":
    tilelang.testing.main()
