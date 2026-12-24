"""Non-finite float constants must lower to compilable Ascend C++.

Two codegen bugs are covered (issue #5273):

- ``DataType::is_float()`` is true for every ``kDLFloat`` code, including
  float16, so a float16 ``FloatImm`` used to take the float32 branch and emit
  ``tl::limits::kFloatInf`` for a ``half`` store, breaking C++ template
  argument deduction against ``half``.
- The float8/float4 branch formatted inf/nan through ``std::hexfloat``, whose
  ``inf``/``nan`` tokens are not valid C++ identifiers once the ``'f'`` suffix
  is appended (``inff``, ``nanf``).

These tests lower to source only, so they run on hosts without an NPU.
"""

import pytest
import tilelang
import tilelang.ascend.language as T
from tvm import tirx


def _lower(prim_func):
    return tilelang.lower(prim_func, target="ascend").kernel_source


def test_float16_nonfinite_uses_half_limits():
    @T.prim_func
    def kernel(Out: T.Tensor((16,), "float16")):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm("float16", float("inf"))
            Out[1] = tirx.FloatImm("float16", float("-inf"))
            Out[2] = tirx.FloatImm("float16", float("nan"))

    src = _lower(kernel)
    assert "tl::limits::kHalfInf" in src
    assert "tl::limits::kHalfNInf" in src
    assert "tl::limits::kHalfNaN" in src
    # The float32 constants must not leak into a half store.
    assert "kFloatInf" not in src
    assert "kFloatNInf" not in src
    assert "kFloatNaN" not in src


def test_bfloat16_nonfinite_uses_bf16_limits():
    @T.prim_func
    def kernel(Out: T.Tensor((16,), "bfloat16")):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm("bfloat16", float("inf"))
            Out[1] = tirx.FloatImm("bfloat16", float("-inf"))
            Out[2] = tirx.FloatImm("bfloat16", float("nan"))

    src = _lower(kernel)
    assert "tl::limits::kBf16Inf" in src
    assert "tl::limits::kBf16NInf" in src
    assert "tl::limits::kBf16NaN" in src


def test_float32_nonfinite_uses_float_limits():
    @T.prim_func
    def kernel(Out: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm("float32", float("inf"))
            Out[1] = tirx.FloatImm("float32", float("-inf"))
            Out[2] = tirx.FloatImm("float32", float("nan"))

    src = _lower(kernel)
    assert "tl::limits::kFloatInf" in src
    assert "tl::limits::kFloatNInf" in src
    assert "tl::limits::kFloatNaN" in src


def test_float8_nonfinite_uses_exact_bit_patterns():
    @T.prim_func
    def kernel(Out: T.Tensor((16,), "float8_e5m2")):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm("float8_e5m2", float("inf"))
            Out[1] = tirx.FloatImm("float8_e5m2", float("-inf"))
            Out[2] = tirx.FloatImm("float8_e5m2", float("nan"))

    src = _lower(kernel)
    # The fp8 constructor converts through a saturating intrinsic, so the
    # constants must be built from their exact e5m2 bit patterns instead.
    assert "fp8_e5_t::from_bits(0x7c)" in src
    assert "fp8_e5_t::from_bits(0xfc)" in src
    assert "fp8_e5_t::from_bits(0x7e)" in src
    # hexfloat would have emitted the undeclared identifiers inff/nanf.
    assert "inff" not in src
    assert "nanf" not in src


# float4 constants are folded during tracing and never reach PrintConst,
# so only the fp8 formats exercise the rejection path.
@pytest.mark.parametrize("dtype", ["float8_e4m3fn"])
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_unrepresentable_nonfinite_consts_are_rejected(dtype, value):
    @T.prim_func
    def kernel(Out: T.Tensor((16,), dtype)):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm(dtype, value)

    with pytest.raises(Exception, match="not supported by Ascend codegen"):
        tilelang.lower(kernel, target="ascend")


def test_finite_float_still_uses_hexfloat():
    @T.prim_func
    def half_kernel(Out: T.Tensor((16,), "float16")):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm("float16", 1.5)

    src = _lower(half_kernel)
    assert "half(0x1.8p+0f" in src

    @T.prim_func
    def fp8_kernel(Out: T.Tensor((16,), "float8_e5m2")):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm("float8_e5m2", 2.0)

    src = _lower(fp8_kernel)
    assert "fp8_e5_t(0x1p+1f" in src
