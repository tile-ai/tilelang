"""SIMD interleave/deinterleave lane ordering."""

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.ascend.language as T
from tilelang.language.frame import clear_let_values, register_let_value
from tvm import tirx


@tilelang.testing.requires_ascend
def test_interleave_and_deinterleave():
    @T.prim_func
    def kernel(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), O: T.Tensor((4, 64), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            out = T.alloc_shared((4, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF():
                x = T.simd.vld(a[0])
                y = T.simd.vld(b[0])
                low, high = T.simd.vintlv(x, y)
                even, odd = T.simd.vdintlv(x, y)
                T.simd.vsts(out[0, 0], low)
                T.simd.vsts(out[1, 0], high)
                T.simd.vsts(out[2, 0], even)
                T.simd.vsts(out[3, 0], odd)
            T.copy(out, O)

    a = torch.arange(64, dtype=torch.float32)
    b = a + 128
    interleaved = torch.stack((a, b), dim=1).flatten().reshape(2, 64)
    joined = torch.cat((a, b))
    expected = torch.cat((interleaved, torch.stack((joined[::2], joined[1::2]))))
    result = tilelang.compile(kernel, target="ascend", out_idx=-1)(a.npu(), b.npu())
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32", "bfloat16"])
def test_dual_source_store_lane_order(dtype):
    torch_dtype = getattr(torch, dtype)
    lanes = 256 // torch.tensor([], dtype=torch_dtype).element_size()

    @T.prim_func
    def kernel(A: T.Tensor((2, lanes), dtype), O: T.Tensor((2 * lanes,), dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((2, lanes), dtype)
            dst = T.alloc_shared((2 * lanes,), dtype)
            T.copy(A, src)
            with T.SimdVF():
                first = T.simd.vld(src[0, 0])
                second = T.simd.vld(src[1, 0])
                T.simd.vst2(dst[0], first, second)
            T.copy(dst, O)

    values = (torch.arange(lanes * 2).reshape(2, lanes) % 251).to(torch_dtype)
    result = tilelang.compile(kernel, out_idx=-1)(values.npu())
    assert torch.equal(result.cpu(), values.T.contiguous().flatten())


_SCATTER_DESTINATIONS = {
    "load": lambda buffer: buffer[0],
    "data": lambda buffer: buffer.data,
    "T.access_ptr": lambda buffer: T.access_ptr(buffer[0], "w"),
    "T.address_of": lambda buffer: T.address_of(buffer[0]),
    "byte offset of T.address_of": lambda buffer: tirx.handle_add_byte_offset(T.address_of(buffer[0]), 4),
    "bound T.access_ptr": lambda buffer: T.access_ptr(buffer[0], "w"),
    "bound T.address_of": lambda buffer: T.address_of(buffer[0]),
    "bound buffer.access_ptr": lambda buffer: buffer.access_ptr("w"),
}


def _vscatter_kernel(form, buffer_of):
    """A kernel that scatters into ``buffer_of(A, work)``: A is global, work is in UB."""

    bound = form.startswith("bound ")

    @T.prim_func
    def kernel(A: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            work = T.alloc_shared((256,), "float32")
            if bound:
                pointer = _SCATTER_DESTINATIONS[form](buffer_of(A, work))
            with T.SimdVF():
                value = T.simd.vdup(T.float32(1), "float32")
                offsets = T.simd.vdup(T.uint32(8), "uint32")
                if bound:
                    T.simd.vscatter(value, pointer, offsets)
                else:
                    T.simd.vscatter(value, _SCATTER_DESTINATIONS[form](buffer_of(A, work)), offsets)

    return kernel


@pytest.mark.parametrize("form", list(_SCATTER_DESTINATIONS))
def test_vscatter_rejects_destination_outside_ub(form):
    """A scatter store writes through a UB pointer, as T.vmi.vscatter does."""

    with pytest.raises(TypeError, match=r"T\.simd\.vscatter\(\.\.\.\) requires a UB pointer, got buffer scope 'global'"):
        _vscatter_kernel(form, lambda a, work: a)


@pytest.mark.parametrize("form", list(_SCATTER_DESTINATIONS))
def test_vscatter_takes_every_ub_destination(form):
    kernel = _vscatter_kernel(form, lambda a, work: work)
    calls = []
    tirx.stmt_functor.post_order_visit(kernel.body, calls.append)
    assert [call.op.name for call in calls if isinstance(call, tirx.Call) and "vscatter" in str(call.op.name)] == ["tl.simd.vscatter"]


def test_vscatter_destination_bound_in_a_cycle_keeps_unknown_scope():
    """Two variables bound to each other name no buffer, so no scope is resolved."""
    first = tirx.Var("first", "handle")
    second = tirx.Var("second", "handle")

    try:

        @T.prim_func
        def kernel(A: T.Tensor((256,), "float32")):
            with T.Kernel(1):
                register_let_value(first, second)
                register_let_value(second, first)
                with T.SimdVF():
                    value = T.simd.vdup(T.float32(1), "float32")
                    offsets = T.simd.vdup(T.uint32(8), "uint32")
                    T.simd.vscatter(value, first, offsets)

    finally:
        clear_let_values()
    calls = []
    tirx.stmt_functor.post_order_visit(kernel.body, calls.append)
    assert [call.op.name for call in calls if isinstance(call, tirx.Call) and "vscatter" in str(call.op.name)] == ["tl.simd.vscatter"]
