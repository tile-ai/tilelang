import warnings

import tilelang
import tilelang.language as T
import tilelang.testing
import pytest


def test_alloc_var_preserves_float64_initializer_dtype() -> None:
    @T.prim_func
    def kernel(A: T.Tensor((1,), T.float64)):
        with T.Kernel(1):
            value = T.alloc_var(T.float64, init=1e300)
            A[0] = value

    initializers = []

    def collect_float64_initializer(node):
        if isinstance(node, tilelang.tvm.tirx.FloatImm) and node.dtype == T.float64:
            initializers.append(node.value)

    tilelang.tvm.tirx.stmt_functor.post_order_visit(kernel.body, collect_float64_initializer)
    assert 1e300 in initializers


def test_alloc_var_rejects_unrepresentable_float32_initializer() -> None:
    with pytest.raises(ValueError, match="exceeds maximum of float32"):

        @T.prim_func
        def kernel(A: T.Tensor((1,), T.float32)):
            with T.Kernel(1):
                value = T.alloc_var(T.float32, init=1e300)
                A[0] = value


def _collect_local_var_init_stores(kernel):
    stores = []

    def collect(node):
        if isinstance(node, tilelang.tvm.tirx.BufferStore) and node.buffer.scope() == "local.var":
            stores.append(node)

    tilelang.tvm.tirx.stmt_functor.post_order_visit(kernel.body, collect)
    return stores


def test_alloc_var_scope_and_init_forms() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)

        @T.prim_func
        def canonical_positional(A: T.Tensor((1,), T.int32)):
            with T.Kernel(1):
                value = T.alloc_var(T.int32, 1)
                A[0] = value

        @T.prim_func
        def canonical_keyword(A: T.Tensor((1,), T.int32)):
            with T.Kernel(1):
                value = T.alloc_var(T.int32, init=1)
                A[0] = value

    with pytest.warns(DeprecationWarning, match="Passing 'scope' to T.alloc_var is deprecated"):

        @T.prim_func
        def positional(A: T.Tensor((1,), T.int32)):
            with T.Kernel(1):
                value = T.alloc_var(T.int32, 1, "local.var")
                A[0] = value

    with pytest.warns(DeprecationWarning, match="Passing 'scope' to T.alloc_var is deprecated"):

        @T.prim_func
        def keywords(A: T.Tensor((1,), T.int32)):
            with T.Kernel(1):
                value = T.alloc_var(T.int32, scope="local.var", init=1)
                A[0] = value

    with pytest.warns(DeprecationWarning, match="Passing 'scope' to T.alloc_var is deprecated"):

        @T.prim_func
        def positional_scope_keyword_init(A: T.Tensor((1,), T.int32)):
            with T.Kernel(1):
                value = T.alloc_var(T.int32, "local.var", init=1)
                A[0] = value

    for kernel in (canonical_positional, canonical_keyword, positional, keywords, positional_scope_keyword_init):
        stores = _collect_local_var_init_stores(kernel)
        assert len(stores) == 1
        assert isinstance(stores[0].value, tilelang.tvm.tirx.IntImm)
        assert stores[0].value.value == 1


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (("local.var",), {"scope": "local.var"}),
        (("local.var",), {"scope": "local.var", "init": 1}),
        ((1, "local.var"), {"scope": "local.var"}),
    ],
)
def test_alloc_var_rejects_duplicate_scope(args, kwargs) -> None:
    with pytest.raises(TypeError, match="Scope specified multiple times"):
        T.alloc_var(T.int32, *args, **kwargs)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (("shared",), {}),
        (("shared",), {"init": 1}),
        ((1, "local"), {}),
        ((), {"scope": "shared"}),
        ((1,), {"scope": "local"}),
    ],
)
def test_alloc_var_rejects_non_local_var_scope(args, kwargs) -> None:
    with pytest.raises(ValueError, match="only supports scope='local.var'"):
        T.alloc_var(T.int32, *args, **kwargs)


def test_var_assign() -> None:
    @tilelang.jit(out_idx=-1)
    def jit_kernel():
        @T.prim_func
        def test_var_assign(A: T.Tensor((2,), T.int32)):
            with T.Kernel(1) as _:
                a = T.alloc_var(T.int32, init=1)
                b = T.alloc_var(T.int32, init=a)  # b gets value of a
                a = 2
                d = T.alloc_var(T.int32, init=a)  # c gets new value of a
                A[0] = b
                A[1] = d

        print(test_var_assign)
        return test_var_assign

    kernel = jit_kernel()
    print(kernel.get_kernel_source())
    res = kernel()
    assert res[0] == 1
    assert res[1] == 2


if __name__ == "__main__":
    tilelang.testing.main()
