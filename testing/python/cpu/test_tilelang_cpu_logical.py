"""Serial CPU lowering for T.any_of and T.all_of."""

import pytest
import torch

import tilelang
import tilelang.cpu.language as T


_TARGETS = [("c", "cython")]


def _compile(func, target, execution_backend, out_idx=-1):
    return tilelang.compile(
        func,
        target=target,
        target_host="c" if target == "c" else None,
        execution_backend=execution_backend,
        out_idx=out_idx,
    )


def _emit_logical(op, buf):
    return T.any_of(buf) if op == "any_of" else T.all_of(buf)


def _reference(a, op):
    return torch.any(a) if op == "any_of" else torch.all(a)


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize(
    "values",
    [
        [False, False, False, False, False, False, False, False],
        [False, False, False, True, False, False, False, False],
        [True, True, True, True, True, True, True, True],
    ],
    ids=["all_false", "single_true", "all_true"],
)
def test_cpu_logical_full_buffer(target, execution_backend, op, values):
    shape = (2, 4)

    @T.prim_func
    def main(A: T.Tensor(shape, "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_local(shape, "bool")
            for i, j in T.grid(*shape):
                buf[i, j] = A[i, j]
            if op == "any_of":
                if T.any_of(buf):
                    B[0] = True
                else:
                    B[0] = False
            else:
                if T.all_of(buf):
                    B[0] = True
                else:
                    B[0] = False

    a = torch.tensor(values, dtype=torch.bool).reshape(shape)
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == _reference(a, op).item()


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_last_dimension_region(target, execution_backend, op):
    n = 8

    @T.prim_func
    def main(A: T.Tensor((n,), "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_local((n,), "bool")
            for i in T.serial(n):
                buf[i] = A[i]
            B[0] = _emit_logical(op, buf[2:5])

    a = torch.tensor([False, False, True, True, True, False, False, False])
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == _reference(a[2:5], op).item()


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_shared_buffer(target, execution_backend, op):
    n = 4

    @T.prim_func
    def main(A: T.Tensor((n,), "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_shared((n,), "bool")
            for i in T.serial(n):
                buf[i] = A[i]
            B[0] = _emit_logical(op, buf)

    a = torch.tensor([False, True, True, True])
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == _reference(a, op).item()


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_dynamic_extent(target, execution_backend, op):
    n = T.dynamic("n")

    @T.prim_func
    def main(A: T.Tensor((n,), "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            B[0] = _emit_logical(op, A)

    kernel = _compile(main, target, execution_backend)
    for a in (
        torch.tensor([False]),
        torch.tensor([False, True, False, True]),
        torch.tensor([True, True, True]),
    ):
        assert kernel(a).item() == _reference(a, op).item()


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_empty_region(target, execution_backend, op):
    n = 4

    @T.prim_func
    def main(A: T.Tensor((n,), "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_local((n,), "bool")
            for i in T.serial(n):
                buf[i] = A[i]
            B[0] = _emit_logical(op, buf[0:0])

    a = torch.ones(n, dtype=torch.bool)
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == (op == "all_of")


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_numeric_truthiness(target, execution_backend, op):
    n = 4

    @T.prim_func
    def main(A: T.Tensor((n,), "int32"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_local((n,), "int32")
            for i in T.serial(n):
                buf[i] = A[i]
            B[0] = _emit_logical(op, buf)

    a = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == _reference(a, op).item()


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
def test_cpu_logical_while_condition_is_reevaluated(target, execution_backend):
    @T.prim_func
    def main(B: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            buf = T.alloc_local((1,), "bool")
            count = T.alloc_local((1,), "int32")
            buf[0] = True
            count[0] = 0
            with T.While(T.any_of(buf) and count[0] < 3):
                buf[0] = False
                count[0] += 1
            B[0] = count[0]

    kernel = _compile(main, target, execution_backend, out_idx=None)
    b = torch.empty(1, dtype=torch.int32, device="cpu")
    kernel(b)
    assert b.item() == 1


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_single_element(target, execution_backend, op):
    n = 1

    @T.prim_func
    def main(A: T.Tensor((n,), "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_local((n,), "bool")
            buf[0] = A[0]
            B[0] = _emit_logical(op, buf)

    a = torch.tensor([True])
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() is True


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_single_element_inside_grid(target, execution_backend, op):
    n = 4

    @T.prim_func
    def main(A: T.Tensor((n,), "bool"), B: T.Tensor((n,), "bool")):
        with T.Kernel(n) as bx:
            buf = T.alloc_local((1,), "bool")
            buf[0] = A[bx]
            B[bx] = _emit_logical(op, buf)

    a = torch.ones(n, dtype=torch.bool)
    kernel = _compile(main, target, execution_backend)
    torch.testing.assert_close(kernel(a), a)


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_static_empty_buffer(target, execution_backend, op):
    @T.prim_func
    def main(A: T.Tensor((0,), "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            B[0] = _emit_logical(op, A)

    kernel = _compile(main, target, execution_backend)
    assert kernel(torch.empty(0, dtype=torch.bool)).item() == (op == "all_of")


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
def test_cpu_logical_nan_truthiness(target, execution_backend, op):
    n = 4

    @T.prim_func
    def main(A: T.Tensor((n,), "float32"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            B[0] = _emit_logical(op, A)

    a = torch.full((n,), float("nan"), dtype=torch.float32)
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() is True


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("use_int64_buf", [False, True], ids=["int32_buf_int64_slice", "int64_buf_int32_slice"])
def test_cpu_logical_mixed_index_dtypes(target, execution_backend, op, use_int64_buf):
    n = T.int64(8) if use_int64_buf else 8

    @T.prim_func
    def main(A: T.Tensor((n,), "bool"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_local((n,), "bool")
            for i in T.serial(n):
                buf[i] = A[i]
            if use_int64_buf:
                B[0] = _emit_logical(op, buf[2:6])
            else:
                B[0] = _emit_logical(op, buf[0 : T.int64(4)])

    values = [True, True, False, True, False, False, True, True]
    a = torch.tensor(values, dtype=torch.bool)
    ref_slice = a[2:6] if use_int64_buf else a[0:4]
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == _reference(ref_slice, op).item()


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("use_int64_buf", [False, True], ids=["int32_buf", "int64_buf"])
def test_cpu_logical_multidim_mixed_index_dtypes(target, execution_backend, op, use_int64_buf):
    rows = T.int64(2) if use_int64_buf else 2
    cols = T.int64(4) if use_int64_buf else 4

    @T.prim_func
    def main(A: T.Tensor((rows, cols), "int32"), B: T.Tensor((1,), "bool")):
        with T.Kernel(1):
            buf = T.alloc_local((rows, cols), "int32")
            for i, j in T.grid(rows, cols):
                buf[i, j] = A[i, j]
            if use_int64_buf:
                B[0] = _emit_logical(op, buf[0, 0:4])
            else:
                B[0] = _emit_logical(op, buf[1, T.int64(0) : T.int64(4)])

    a = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1]], dtype=torch.int32)
    ref_slice = a[0, 0:4] if use_int64_buf else a[1, 0:4]
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == _reference(ref_slice, op).item()


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
def test_cpu_logical_while_condition_int64_slice(target, execution_backend):
    @T.prim_func
    def main(A: T.Tensor((8,), "bool"), B: T.Tensor((1,), "int32")):
        with T.Kernel(1):
            buf = T.alloc_local((8,), "bool")
            for i in T.serial(8):
                buf[i] = A[i]
            count = T.alloc_local((1,), "int32")
            count[0] = 0
            with T.While(T.any_of(buf[0 : T.int64(4)]) and count[0] < 3):
                buf[1] = False
                count[0] += 1
            B[0] = count[0]

    a = torch.tensor([False, True, False, False, True, True, True, True], dtype=torch.bool)
    kernel = _compile(main, target, execution_backend)
    assert kernel(a).item() == 1


@pytest.mark.parametrize("target,execution_backend", _TARGETS)
@pytest.mark.parametrize("op", ["any_of", "all_of"])
@pytest.mark.parametrize("uint_dtype", ["uint32", "uint64"])
def test_cpu_logical_unsigned_extent_above_int32_max(target, execution_backend, op, uint_dtype):
    if op == "any_of":

        @T.prim_func
        def main(A: T.Tensor((2,), "bool"), n: T.int64, B: T.Tensor((1,), "bool")):
            with T.Kernel(1):
                buf = T.alloc_local((2,), "bool")
                buf[0] = A[0]
                buf[1] = A[1]
                ext = T.uint32(n) if uint_dtype == "uint32" else T.uint64(n)
                B[0] = T.any_of(buf[0:ext])

    else:

        @T.prim_func
        def main(A: T.Tensor((2,), "bool"), n: T.int64, B: T.Tensor((1,), "bool")):
            with T.Kernel(1):
                buf = T.alloc_local((2,), "bool")
                buf[0] = A[0]
                buf[1] = A[1]
                ext = T.uint32(n) if uint_dtype == "uint32" else T.uint64(n)
                B[0] = T.all_of(buf[0:ext])

    kernel = _compile(main, target, execution_backend)
    a = torch.tensor([True, False], dtype=torch.bool)
    # 2^31 overflows signed int32; buf[0]=True stops any_of, buf[1]=False stops all_of.
    assert kernel(a, 1 << 31).item() is (op == "any_of")
    # Zero extent still returns immediately without scanning.
    assert kernel(a, 0).item() is (op == "all_of")
