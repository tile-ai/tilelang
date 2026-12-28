"""Scope recovery is a frontend property and does not require an NPU."""

import pytest

import tilelang.ascend.language as T
from tilelang.ascend.language.frame import inside_simdvf
from tvm.script.ir_builder import IRBuilder


def test_failed_simdvf_entry_does_not_enable_vmi():
    assert not inside_simdvf()
    with pytest.raises(ValueError, match="No builder in current scope"), T.SimdVF():
        pytest.fail("A frame cannot be entered without an IRBuilder")

    assert not inside_simdvf()
    with pytest.raises(RuntimeError, match="require.*SimdVF"):
        T.vmi.require_vmi_scope()


def test_simdvf_body_exception_restores_scope():
    assert not inside_simdvf()
    with IRBuilder(), T.sblock("root"):
        with pytest.raises(RuntimeError, match="body failed"), T.SimdVF():
            assert inside_simdvf()
            raise RuntimeError("body failed")
        assert not inside_simdvf()
        T.evaluate(0)


def test_nested_simdvf_body_exception_restores_outer_scope():
    assert not inside_simdvf()
    with IRBuilder(), T.sblock("root"):
        with T.SimdVF():
            with pytest.raises(RuntimeError, match="inner failed"), T.SimdVF():
                raise RuntimeError("inner failed")
            assert inside_simdvf()
            T.evaluate(0)
        assert not inside_simdvf()
