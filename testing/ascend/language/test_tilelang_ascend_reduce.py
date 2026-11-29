"""Ascend collective reductions across explicit fragment layouts."""

import numpy as np
import pytest
import torch
import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang.backend.target import determine_target

DTYPE_MAP = {"float32": torch.float32, "int32": torch.int32, "int64": torch.int64}


def make_reduce_kernel(extent, scale, dtype, op):
    threads = extent * scale

    @T.prim_func
    def kernel(
        A: T.Tensor((scale, extent), dtype),
        B: T.Tensor((scale,), dtype),
    ):
        with T.Kernel(1) as _, T.SimtVF(threads=threads):
            A_local = T.alloc_fragment((scale, extent), dtype)
            B_local = T.alloc_fragment((scale,), dtype)
            T.copy(A, A_local)
            T.annotate_layout(
                {
                    A_local: T.Fragment(
                        (scale, extent),
                        forward_fn=lambda g, e: (e * scale + g, 0),
                    )
                }
            )
            getattr(T, f"reduce_{op}")(A_local, B_local, dim=1)
            T.copy(B_local, B)

    return kernel


def ref_program(A, op):
    return {"sum": A.sum(dim=1), "max": A.max(dim=1).values, "min": A.min(dim=1).values}[op]


def compile_reduce_kernel(extent, scale, dtype, op):
    return tilelang.compile(
        make_reduce_kernel(extent, scale, dtype, op),
        target="ascend",
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )


def _test_one(extent, scale, dtype, op):
    td = DTYPE_MAP[dtype]
    kernel = compile_reduce_kernel(extent, scale, dtype, op)

    device = torch.device("npu")
    a = (
        torch.randn(scale, extent, dtype=td, device=device)
        if td.is_floating_point
        else torch.randint(-100, 100, (scale, extent), dtype=td, device=device)
    )
    b = kernel(a)
    torch.npu.synchronize()

    torch.testing.assert_close(b, ref_program(a, op).to(b.dtype), rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    "extent,scale,dtype,op",
    [
        # float32  — hw_reduce + ShflXor
        (32, 1, "float32", "sum"),
        (8, 4, "float32", "sum"),
        (16, 2, "float32", "sum"),
        (8, 4, "float32", "max"),
        (8, 4, "float32", "min"),
        (64, 1, "float32", "sum"),
        (16, 4, "float32", "sum"),
        (6, 5, "float32", "sum"),
        (7, 3, "float32", "sum"),
        # int32 — hw_reduce + ShflXor
        (32, 1, "int32", "sum"),
        (8, 4, "int32", "sum"),
        (8, 4, "int32", "max"),
        (8, 4, "int32", "min"),
        (64, 1, "int32", "sum"),
        (6, 5, "int32", "sum"),
        # float16: commented out — bisheng ICE (Peephole segfault)
        # (32, 1, "float16", "sum"), (6, 5, "float16", "sum"), (8, 4, "float16", "max"),
        # bfloat16: commented out — bisheng ICE (Peephole segfault)
        # (32, 1, "bfloat16", "sum"), (8, 4, "bfloat16", "min"),
        # int64 — ShflXor only, no hw_reduce
        (32, 1, "int64", "sum"),
        (8, 4, "int64", "sum"),
    ],
)
def test_reduce(extent, scale, dtype, op):
    _test_one(extent, scale, dtype, op)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("op", ["bitand", "bitor", "bitxor"])
@pytest.mark.parametrize("extent,scale,dtype", [(2, 32, "int32"), (64, 1, "int32"), (16, 1, "int16")])
def test_bitwise_reduce_explicit_layout(op, extent, scale, dtype):
    kernel = compile_reduce_kernel(extent, scale, dtype, op)
    data = np.full((scale, extent), -1 if op == "bitand" else 0, dtype=dtype)
    if extent == 2:
        # Keep identity rows and require a contribution from both warps in the other rows.
        pairs = ((-2, -3), (-5, -9)) if op == "bitand" else ((1, 2), (4, 8))
        data[1::3], data[2::3] = pairs
    else:
        data[:, 0] = -0x33
        data[:, -1] = 0x55

    result = kernel(torch.from_numpy(data).npu())
    torch.npu.synchronize()
    expected = {"bitand": np.bitwise_and, "bitor": np.bitwise_or, "bitxor": np.bitwise_xor}[op].reduce(data, axis=1)
    torch.testing.assert_close(result.cpu(), torch.from_numpy(expected))


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("op,value", [("max", -2), ("min", 2)])
def test_narrow_min_max_explicit_layout(op, value):
    kernel = compile_reduce_kernel(8, 16, "int16", op)
    data = torch.full((16, 8), value, dtype=torch.int16, device="npu")
    result = kernel(data)
    torch.npu.synchronize()
    torch.testing.assert_close(result, data[:, 0])


def make_default_layout_reduce_kernel(rows, extent, dtype, op):
    # No annotate_layout: the default layout places each row on a consecutive
    # thread range, so one allreduce call covers `rows` reduction groups.
    @T.prim_func
    def kernel(A: T.Tensor((rows, extent), dtype), B: T.Tensor((rows,), dtype)):
        with T.Kernel(1) as _, T.SimtVF(threads=rows * extent):
            a = T.alloc_fragment((rows, extent), dtype)
            b = T.alloc_fragment((rows,), dtype)
            T.copy(A, a)
            getattr(T, f"reduce_{op}")(a, b, dim=1)
            T.copy(b, B)

    return kernel


@pytest.mark.parametrize(
    "rows,extent,dtype,op",
    [
        # extent > 32: one allreduce call spans several cross-warp groups
        (2, 64, "int32", "sum"),
        (2, 64, "float32", "min"),
        (4, 64, "float32", "sum"),
        (2, 128, "int32", "max"),
    ],
)
@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
def test_reduce_default_layout_multiple_groups(target, rows, extent, dtype, op):
    kernel = tilelang.compile(
        make_default_layout_reduce_kernel(rows, extent, dtype, op),
        target=target,
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )

    device = torch.device("npu")
    td = DTYPE_MAP[dtype]
    a = (
        torch.randn(rows, extent, dtype=td, device=device)
        if td.is_floating_point
        else torch.randint(-100, 100, (rows, extent), dtype=td, device=device)
    )
    b = kernel(a)
    torch.npu.synchronize()

    torch.testing.assert_close(b, ref_program(a, op).to(b.dtype), rtol=0, atol=1e-3)


def make_multigroup_scale_kernel(rows, group_rows, extent, dtype, op):
    # Annotated layout: each group of `group_rows * extent` threads hosts `group_rows` interleaved rows (scale > 1).
    @T.prim_func
    def kernel(A: T.Tensor((rows, extent), dtype), B: T.Tensor((rows,), dtype)):
        with T.Kernel(1) as _, T.SimtVF(threads=rows * extent):
            a = T.alloc_fragment((rows, extent), dtype)
            b = T.alloc_fragment((rows,), dtype)
            T.copy(A, a)
            T.annotate_layout(
                {
                    a: T.Fragment(
                        (rows, extent),
                        forward_fn=lambda i, j: (
                            (i // group_rows) * group_rows * extent + j * group_rows + (i % group_rows),
                            0,
                        ),
                    )
                }
            )
            getattr(T, f"reduce_{op}")(a, b, dim=1)
            T.copy(b, B)

    return kernel


@pytest.mark.parametrize(
    "rows,group_rows,extent",
    [
        # threads=256: 4 groups of 64, scale=16
        (64, 16, 4),
        # threads=512: 4 groups of 128, scale=16, serial cross-warp combine
        (64, 16, 8),
    ],
)
@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
def test_reduce_multiple_groups_scale_greater_than_one(target, rows, group_rows, extent):
    kernel = tilelang.compile(
        make_multigroup_scale_kernel(rows, group_rows, extent, "int32", "sum"),
        target=target,
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )

    device = torch.device("npu")
    a = torch.arange(1, rows + 1, dtype=torch.int32, device=device).unsqueeze(1).expand(rows, extent).contiguous()
    b = kernel(a)
    torch.npu.synchronize()

    torch.testing.assert_close(b, ref_program(a, "sum").to(b.dtype), rtol=0, atol=1e-3)


@pytest.mark.parametrize("coalesced_width", [None, 2])
def test_reducer_v2_multidim_narrow_plan(coalesced_width):
    width = None if coalesced_width is None else T.int32(coalesced_width)

    @T.prim_func
    def kernel(A: T.Tensor((8, 128), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1) as _, T.SimtVF(threads=128):
            partial = T.alloc_reducer((128,), "float32", op="sum")
            T.reducer_init(partial)
            for i, j in T.Parallel(8, 128, coalesced_width=width):
                T.reducer_update(partial[j], A[i, j])
            result = T.alloc_fragment((128,), "float32")
            T.finalize_reducer(partial, result)
            T.copy(result, B)

    compiled = tilelang.compile(
        kernel,
        target="ascend",
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )
    a = torch.randn((8, 128), dtype=torch.float32, device="npu")
    actual = compiled(a)
    torch.npu.synchronize()
    torch.testing.assert_close(actual, a.sum(dim=0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("op", ["bitand", "bitor", "bitxor"])
@pytest.mark.parametrize("target", ["ascend", pytest.param("pto", marks=pytest.mark.pto)])
def test_reducer_v2_rejects_unsupported_bitwise_collectives(op, target):

    @T.prim_func
    def kernel(A: T.Tensor((32,), "int32"), B: T.Tensor((1,), "int32")):
        with T.Kernel(1) as _, T.SimtVF(threads=32):
            partial = T.alloc_reducer((1,), "int32", op=op)
            T.reducer_init(partial)
            for i in T.Parallel(32):
                T.reducer_update(partial[0], A[i])
            result = T.alloc_fragment((1,), "int32")
            T.finalize_reducer(partial, result)
            T.copy(result, B)

    # tilelang.lower expects the caller to hold the target scope; the
    # vectorize planner consults Target.current().
    with determine_target(target, return_object=True), pytest.raises(Exception, match="bitand, bitor, and bitxor are not supported"):
        tilelang.lower(kernel, target=target)


@pytest.mark.parametrize(
    "op,extent",
    [
        ("sum", 32),
        ("max", 32),
        ("min", 32),
        ("sum", 8),
        ("sum", 6),
        ("sum", 64),
    ],
)
@pytest.mark.pto
def test_pto_reducer_v2_int32(op, extent):
    @T.prim_func
    def kernel(A: T.Tensor((extent,), "int32"), B: T.Tensor((1,), "int32")):
        with T.Kernel(1) as _, T.SimtVF(threads=extent):
            partial = T.alloc_reducer((1,), "int32", op=op)
            T.reducer_init(partial)
            for i in T.Parallel(extent):
                T.reducer_update(partial[0], A[i])
            result = T.alloc_fragment((1,), "int32")
            T.finalize_reducer(partial, result)
            T.copy(result, B)

    compiled = tilelang.compile(kernel, target="pto", out_idx=-1)
    a = torch.randint(-100, 100, (extent,), dtype=torch.int32, device="npu")
    actual = compiled(a)
    torch.npu.synchronize()
    expected = {
        "sum": a.sum(dtype=torch.int32),
        "max": a.max(),
        "min": a.min(),
    }[op].reshape(1)
    torch.testing.assert_close(actual, expected)


@pytest.mark.pto
def test_pto_reducer_v2_rejects_bfloat16_allreduce():
    @T.prim_func
    def kernel(A: T.Tensor((32,), "bfloat16"), B: T.Tensor((1,), "bfloat16")):
        with T.Kernel(1) as _, T.SimtVF(threads=32):
            partial = T.alloc_reducer((1,), "bfloat16", op="sum")
            T.reducer_init(partial)
            for i in T.Parallel(32):
                T.reducer_update(partial[0], A[i])
            result = T.alloc_fragment((1,), "bfloat16")
            T.finalize_reducer(partial, result)
            T.copy(result, B)

    with determine_target("pto", return_object=True), pytest.raises(Exception, match="PTO cross-thread allreduce.*got bfloat16"):
        tilelang.lower(kernel, target="pto")


if __name__ == "__main__":
    tilelang.testing.main()
