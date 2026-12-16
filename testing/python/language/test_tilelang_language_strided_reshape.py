"""Strided T.reshape stride/offset preservation and CPU execution tests."""

import pytest
import torch

import tilelang as tl
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


def _strided_buffer(shape, dtype, strides, elem_offset=0, name="A", axis_separators=None):
    return tvm.tirx.decl_buffer(
        shape,
        dtype,
        name=name,
        strides=strides,
        elem_offset=elem_offset,
        axis_separators=axis_separators,
    )


def test_reshape_pitched_strided_tensor_cpu():
    """Exact #4525 reproducer on CPU: pitched (16, 16) -> (4, 4, 16) must not read padding."""

    @T.prim_func
    def reshape_pitched(
        X: T.StridedTensor((16, 16), (32, 1), "float32"),
        Out: T.Tensor((4, 4, 16), "float32"),
    ):
        with T.Kernel(1) as _:
            T.copy(T.reshape(X, (4, 4, 16)), Out)

    kernel = tl.compile(reshape_pitched, target="c")

    buf = torch.full((16, 32), float("nan"), dtype=torch.float32)
    x = buf[:, :16]
    x.fill_(2.0)
    ref = x.reshape(4, 4, 16)
    out = torch.zeros((4, 4, 16), dtype=torch.float32)
    kernel(x, out)

    assert int(torch.isnan(out).sum().item()) == 0
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "backing_shape,slice_fn,src_shape,src_strides,dst_shape",
    [
        ((16, 32), lambda b: b[:, :16], (16, 16), (32, 1), (2, 8, 16)),
        ((4, 32), lambda b: b[:, :16].reshape(4, 2, 8), (4, 2, 8), (32, 8, 1), (4, 16)),
        ((4, 32), lambda b: b[:, :16].reshape(4, 2, 8), (4, 2, 8), (32, 8, 1), (2, 2, 4, 4)),
        ((4, 8), lambda b: b.T, (8, 4), (1, 8), (2, 4, 4)),
        ((4, 8), lambda b: b.T, (8, 4), (1, 8), (8, 2, 2)),
        ((4, 8), lambda b: b[:, ::2], (4, 4), (8, 2), (2, 8)),
        ((16, 16), lambda b: b, (16, 16), (16, 1), (4, 4, 16)),
    ],
)
def test_reshape_pitched_strided_variants_cpu(backing_shape, slice_fn, src_shape, src_strides, dst_shape):
    """Valid strided reshapes must match PyTorch values exactly on CPU."""

    @T.prim_func
    def reshape_kernel(
        X: T.StridedTensor(src_shape, src_strides, "float32"),
        Out: T.Tensor(dst_shape, "float32"),
    ):
        with T.Kernel(1) as _:
            T.copy(T.reshape(X, dst_shape), Out)

    kernel = tl.compile(reshape_kernel, target="c")

    backing = torch.full(backing_shape, float("nan"), dtype=torch.float32)
    x = slice_fn(backing)
    x.copy_(torch.arange(x.numel(), dtype=torch.float32).reshape(src_shape) + 1.0)
    ref = x.reshape(dst_shape)
    out = torch.zeros(dst_shape, dtype=torch.float32)
    kernel(x, out)

    assert int(torch.isnan(out).sum().item()) == 0
    assert torch.equal(out, ref)


def test_reshape_packed_contiguous_cpu():
    """Contiguous T.Tensor reshape preserves exact dense behavior on CPU."""

    @T.prim_func
    def reshape_dense(
        X: T.Tensor((1024,), "float32"),
        Out: T.Tensor((32, 32), "float32"),
    ):
        with T.Kernel(1) as _:
            T.copy(T.reshape(X, (32, 32)), Out)

    kernel = tl.compile(reshape_dense, target="c")
    x = torch.arange(1024, dtype=torch.float32)
    out = torch.zeros((32, 32), dtype=torch.float32)
    kernel(x, out)
    assert torch.equal(out, x.reshape(32, 32))


def test_reshape_preserves_elem_offset_cpu():
    """Reshaping a strided buffer with non-zero elem_offset preserves offset and strides on CPU."""

    @T.prim_func
    def reshape_offset(
        X: T.Tensor((64,), "float32"),
        Out: T.Tensor((4, 2, 4), "float32"),
    ):
        with T.Kernel(1) as _:
            T.copy(
                T.reshape(
                    tvm.tirx.decl_buffer((4, 8), "float32", data=X.data, strides=(12, 1), elem_offset=8),
                    (4, 2, 4),
                ),
                Out,
            )

    kernel = tl.compile(reshape_offset, target="c")
    x = torch.full((64,), float("nan"), dtype=torch.float32)
    for row in range(4):
        base = 8 + row * 12
        x[base : base + 8] = torch.arange(row * 8, (row + 1) * 8, dtype=torch.float32)
    expected = torch.stack([x[8 + row * 12 : 8 + row * 12 + 8].reshape(2, 4) for row in range(4)])

    out = torch.zeros((4, 2, 4), dtype=torch.float32)
    kernel(x, out)
    assert int(torch.isnan(out).sum().item()) == 0
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "src_shape,src_strides,dst_shape,expected_strides",
    [
        ((16, 16), (32, 1), (4, 4, 16), (128, 32, 1)),
        ((16, 16), (32, 1), (2, 8, 16), (256, 32, 1)),
        ((4, 4, 16), (128, 32, 1), (16, 16), (32, 1)),
        ((16, 16), (32, 1), (16, 16), (32, 1)),
        ((16, 16), (32, 1), (1, 4, 1, 4, 16, 1), (512, 128, 128, 32, 1, 1)),
        ((4, 1, 8), (8, 999, 1), (32,), (1,)),
        ((4, 1, 8), (16, 999, 1), (2, 2, 1, 8), (32, 16, 8, 1)),
        ((1, 1), (99, 77), (), ()),
        ((), (), (1, 1), (1, 1)),
        ((4, 8), (0, 1), (2, 2, 8), (0, 0, 1)),
        ((4, 4), (1, 1), (2, 2, 4), (2, 1, 1)),
    ],
)
def test_reshape_preserves_strides_and_singleton_dims(src_shape, src_strides, dst_shape, expected_strides):
    src = _strided_buffer(src_shape, "float32", src_strides)
    reshaped = T.reshape(src, dst_shape)
    assert tuple(int(dim) for dim in reshaped.shape) == dst_shape
    assert tuple(int(stride) for stride in reshaped.strides) == expected_strides
    assert int(reshaped.elem_offset) == 0
    assert reshaped.data.same_as(src.data)


def test_reshape_preserves_elem_offset_scope_and_subbyte():
    pitched = _strided_buffer((16, 16), "float32", (32, 1), elem_offset=8)
    pitched_view = T.reshape(pitched, (4, 4, 16))
    assert tuple(int(stride) for stride in pitched_view.strides) == (128, 32, 1)
    assert int(pitched_view.elem_offset) == 8
    assert pitched_view.data.same_as(pitched.data)

    dense_offset = tvm.tirx.decl_buffer((16,), "float32", name="dense_offset", elem_offset=12)
    dense_view = T.reshape(dense_offset, (4, 4))
    assert tuple(int(stride) for stride in dense_view.strides) == (4, 1)
    assert int(dense_view.elem_offset) == 12
    assert dense_view.data.same_as(dense_offset.data)

    shared_buf = tvm.tirx.decl_buffer((4, 8), "float16", name="shared_buf", strides=(16, 1), scope="shared.dyn")
    shared_view = T.reshape(shared_buf, (2, 2, 8))
    assert shared_view.scope() == "shared.dyn"
    assert tuple(int(stride) for stride in shared_view.strides) == (32, 16, 1)

    subbyte = _strided_buffer((4, 8), "float4_e2m1fn", (16, 1), elem_offset=4)
    subbyte_view = T.reshape(subbyte, (2, 2, 8))
    assert str(subbyte_view.dtype) == "float4_e2m1fn"
    assert tuple(int(stride) for stride in subbyte_view.strides) == (32, 16, 1)
    assert int(subbyte_view.elem_offset) == 4


def test_reshape_dynamic_symbolic_strides_and_shapes():
    analyzer = tvm.arith.Analyzer()
    m = T.dynamic("M")
    n = T.dynamic("N")
    s = T.dynamic("S", dtype=T.int64)

    src_static_inner = _strided_buffer((m, 16), "float32", (32, 1))
    r1 = T.reshape(src_static_inner, (m, 4, 4))
    assert tuple(int(stride) for stride in r1.strides) == (32, 4, 1)

    src_sym_stride = _strided_buffer((m, 16), "float32", (s, 1))
    r2 = T.reshape(src_sym_stride, (m, 2, 8))
    assert analyzer.can_prove_equal(r2.strides[0], s)
    assert tuple(int(stride) for stride in r2.strides[1:]) == (8, 1)

    src_even_outer = _strided_buffer((2 * m, 16), "float32", (32, 1))
    r3 = T.reshape(src_even_outer, (m, 2, 16))
    assert tuple(int(stride) for stride in r3.strides) == (64, 32, 1)

    src_dense_sym = T.Tensor((m, n), "float32")
    r4 = T.reshape(src_dense_sym, (m * n,))
    assert tuple(int(stride) for stride in r4.strides) == (1,)

    src_singleton_sym = _strided_buffer((1, 16), "float32", (s, 1))
    r5 = T.reshape(src_singleton_sym, (4, 4))
    assert tuple(int(stride) for stride in r5.strides) == (4, 1)


@pytest.mark.parametrize(
    "src_shape,src_strides,dst_shape",
    [
        ((16, 16), (32, 1), (256,)),
        ((16, 16), (32, 1), (32, 8)),
        ((4, 2, 8), (32, 8, 1), (8, 8)),
        ((2, 12), (24, 1), (3, 8)),
        ((8, 4), (1, 8), (32,)),
        ((8, 4), (1, 8), (4, 8)),
        ((4, 8), (0, 1), (32,)),
        ((4, 4), (1, 1), (16,)),
    ],
)
def test_reshape_rejects_cross_stride_boundary(src_shape, src_strides, dst_shape):
    src = _strided_buffer(src_shape, "float32", src_strides)
    with pytest.raises(ValueError, match="without copying"):
        T.reshape(src, dst_shape)


def test_reshape_rejects_invalid_symbolic_and_metadata_cases():
    m = T.dynamic("M")
    s = T.dynamic("S", dtype=T.int64)
    src_sym = _strided_buffer((m, 16), "float32", (s, 1))
    with pytest.raises(ValueError, match="without copying"):
        T.reshape(src_sym, (2 * m, 8))
    with pytest.raises(ValueError, match="without copying"):
        T.reshape(src_sym, (m * 16,))

    src_offset = _strided_buffer((4, 8), "float32", (16, 1), elem_offset=8)
    with pytest.raises(ValueError, match="without copying"):
        T.reshape(src_offset, (8, 4))

    neg_offset = _strided_buffer((4, 4), "float32", (4, 1), elem_offset=-1)
    with pytest.raises(ValueError, match="non-negative elem_offset"):
        T.reshape(neg_offset, (16,))

    sep_buf = _strided_buffer((4, 4), "float32", (4, 1), axis_separators=[1])
    with pytest.raises(ValueError, match="axis_separators"):
        T.reshape(sep_buf, (16,))

    dense = T.Tensor((16,), "float32")
    with pytest.raises(AssertionError):
        T.reshape(dense, (3, 5))
    with pytest.raises(ValueError, match="non-negative"):
        T.reshape(dense, (-2, -8))


if __name__ == "__main__":
    tilelang.testing.main()
