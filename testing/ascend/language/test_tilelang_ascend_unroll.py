import pytest
import tilelang.ascend.language as T
import tilelang.testing
from tilelang.engine.lower import lower


def test_unroll_factor_codegen():
    @T.prim_func
    def main(A: T.Tensor((16,), T.float32)):
        with T.Kernel(1):
            for i in T.unroll(8, unroll_factor=4):
                A[i] = T.float32(1)
            for i in T.unroll(8):
                A[i + 8] = T.float32(2)

    source = lower(main, target="ascend").kernel_source

    assert "#pragma unroll 4\n" in source
    assert "#pragma unroll\n" in source


@pytest.mark.parametrize("explicit", ["False", "True", 1, 0, None, []])
def test_unroll_rejects_non_bool_explicit(explicit):
    """#4805: non-bool explicit must raise TypeError instead of truthiness."""
    with pytest.raises(TypeError, match="explicit"):

        @T.prim_func
        def main(A: T.Tensor((4,), T.float32)):
            with T.Kernel(1):
                for i in T.unroll(4, explicit=explicit):
                    A[i] = T.float32(1)


@pytest.mark.parametrize("explicit", [True, False])
def test_unroll_accepts_bool_explicit(explicit):
    @T.prim_func
    def main(A: T.Tensor((4,), T.float32)):
        with T.Kernel(1):
            for i in T.unroll(4, explicit=explicit):
                A[i] = T.float32(1)

    assert main is not None


if __name__ == "__main__":
    tilelang.testing.main()
