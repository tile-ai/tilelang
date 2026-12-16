"""Numeric literal normalization for boolean typed constants in PTO codegen."""

import importlib.util

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend.language import simd as S
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names

tirx = tvm.tirx
_BUILD_PTO = tvm.ffi.get_global_func("target.build.tilelang_pto_without_compile")

pytestmark = pytest.mark.pto


def test_pto_select_and_simd_vdup_emit_numeric_bool_const(tmp_path):
    @T.prim_func
    def main(cond: T.Tensor((2,), "bool"), out: T.Tensor((2,), "bool"), vec_out: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            out[0] = T.Select(cond[0], True, cond[1])
            out[1] = T.Select(cond[0], cond[1], False)
            ub = T.alloc_shared((64,), "int32")
            with T.SimdVF():
                mask = S.pset(32)
                vec = S.vdup(T.cast(True, "int32"), "int32", mask)
                S.vsts(ub[0], vec, mask, dist="NORM_B32")
            T.copy(ub, vec_out)

    source = tilelang.lower(main, target="pto", enable_device_compile=False).kernel_source
    assert "pto.const(True" not in source
    assert "pto.const(False" not in source
    assert "pto.const(1, dtype=pto.i1)" in source
    assert "pto.const(0, dtype=pto.i1)" in source
    assert "pto.const(1, dtype=pto.si32)" in source

    if importlib.util.find_spec("ptodsl") is not None:
        pto_path = tmp_path / "kernel.pto"
        compile_ptodsl_to_pto(source, parse_pto_kernel_names(source), tmp_path / "kernel.py", pto_path)
        assert pto_path.stat().st_size > 0


def test_pto_local_var_bool_literal_store_emits_numeric_const():
    bx = tirx.IterVar((0, 1), "bx", 1, "blockIdx.x")
    flag_buf = tirx.decl_buffer((1,), "bool", name="flag", scope="local.var")
    body = tirx.SeqStmt(
        [
            tirx.AllocBuffer(flag_buf),
            tirx.BufferStore(flag_buf, tirx.const(True, "bool"), [0]),
            tirx.BufferStore(flag_buf, tirx.const(False, "bool"), [0]),
        ]
    )
    func = tirx.PrimFunc(
        [],
        tirx.AttrStmt(bx, "thread_extent", 1, body),
    ).with_attr("global_symbol", "local_bool_store_kernel")
    target = normalize_pto_target("pto")
    with target:
        source = _BUILD_PTO(tvm.IRModule({"local_bool_store_kernel": func}), target).inspect_source()
    assert "pto.const(True" not in source
    assert "pto.const(False" not in source
    assert "flag = pto.const(1, dtype=pto.i1)" in source
    assert "flag = pto.const(0, dtype=pto.i1)" in source
