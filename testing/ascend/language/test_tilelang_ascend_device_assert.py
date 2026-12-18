"""Test T.device_assert() on Ascend and PTO targets."""

import shutil
import subprocess

import pytest

import tilelang
import tilelang.ascend.debug as ascend_debug
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
import tilelang.testing


def _source(program):
    with (
        tilelang.tvm.target.Target("ascend"),
        tilelang.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}),
    ):
        return tilelang.lower(program, target="ascend").kernel_source


def _pto_source(program):
    with normalize_pto_target("pto"):
        return tilelang.lower(program, target="pto", enable_device_compile=False).kernel_source


def _maybe_emit_pto_vpto_llvm_ir(source: str, tmp_path) -> str | None:
    ptoas = shutil.which("ptoas")
    if ptoas is None:
        return None
    pto_path = tmp_path / "kernel.pto"
    llvm_path = tmp_path / "kernel.ll"
    try:
        compile_ptodsl_to_pto(source, parse_pto_kernel_names(source), tmp_path / "kernel.py", pto_path)
    except RuntimeError as err:
        if "PTODSL compiler frontend is unavailable" in str(err):
            return None
        raise
    subprocess.run(
        [ptoas, "--pto-arch=a5", "--pto-backend=vpto", "--emit-vpto-llvm-ir", str(pto_path), "-o", str(llvm_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return llvm_path.read_text(encoding="utf-8")


def test_device_assert():
    """T.device_assert(cond, no_stack_info=True) → device_assert via template."""

    @T.prim_func
    def program(Q: T.Tensor((16, 16), T.float32)):
        with T.Kernel(32) as bx:
            T.device_assert(bx >= 0)

    source = _source(program)
    assert "device_assert" in source


def test_device_assert_in_vf():
    """T.device_assert() inside T.SimtVF → device_assert via template."""

    @T.prim_func
    def program(Q: T.Tensor((4,), T.float32)):
        with T.Kernel(1) as bx:
            shared_buf = T.alloc_shared([16, 16], T.float32)
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(16, 16):
                    shared_buf[i, j] = bx
                tid = T.get_thread_binding()
                T.device_assert(tid >= 0)

    source = _source(program)
    assert "device_assert" in source


@pytest.mark.pto
@pytest.mark.parametrize("assert_kind", ["no_stack_info", "with_msg", "plain_assert"])
def test_pto_device_assert_runtime_condition_in_simtvf(monkeypatch, tmp_path, assert_kind):
    """Runtime assertions inside PTO T.SimtVF use SIMT-legal trap instead of AICore pto.trap."""
    monkeypatch.setattr(ascend_debug, "_IS_ASCEND_AVAILABLE", True)

    if assert_kind == "no_stack_info":

        @T.prim_func
        def program(x: T.Tensor((128,), "int32"), y: T.Tensor((128,), "int32")):
            with T.Kernel(1), T.SimtVF(threads=128):
                for i in T.Parallel(128):
                    value = x[i]
                    T.device_assert(value >= 0, no_stack_info=True)
                    y[i] = value

    elif assert_kind == "with_msg":

        @T.prim_func
        def program(x: T.Tensor((128,), "int32"), y: T.Tensor((128,), "int32")):
            with T.Kernel(1), T.SimtVF(threads=128):
                for i in T.Parallel(128):
                    value = x[i]
                    T.device_assert(value >= 0, "value must be non-negative")
                    y[i] = value

    else:

        @T.prim_func
        def program(x: T.Tensor((128,), "int32"), y: T.Tensor((128,), "int32")):
            with T.Kernel(1), T.SimtVF(threads=128):
                for i in T.Parallel(128):
                    value = x[i]
                    assert value >= 0, "value must be non-negative"
                    y[i] = value

    source = _pto_source(program)
    assert "with pto.simt(128, 1, 1):" in source
    assert "tl.simt_trap()" in source
    assert "pto.trap()" not in source

    llvm_ir = _maybe_emit_pto_vpto_llvm_ir(source, tmp_path)
    if llvm_ir is not None:
        assert "simt_entry" in llvm_ir
        assert "store volatile i8 0, ptr addrspace(1) inttoptr (i64 -1 to ptr addrspace(1))" in llvm_ir
        assert "@llvm.hivm.TRAP" not in llvm_ir


@pytest.mark.pto
@pytest.mark.parametrize("scope_kind", ["simdvf", "serial"])
def test_pto_device_assert_runtime_condition_outside_simtvf(monkeypatch, tmp_path, scope_kind):
    """Runtime assertions in PTO T.SimdVF and non-VF T.serial keep AICore pto.trap."""
    monkeypatch.setattr(ascend_debug, "_IS_ASCEND_AVAILABLE", True)

    if scope_kind == "simdvf":

        @T.prim_func
        def program(x: T.Tensor((128,), "int32")):
            with T.Kernel(1):
                ub = T.alloc_shared((128,), "int32")
                T.copy(x, ub)
                with T.SimdVF():
                    value = ub[0]
                    T.device_assert(value >= 0, no_stack_info=True)

    else:

        @T.prim_func
        def program(x: T.Tensor((128,), "int32")):
            with T.Kernel(1):
                ub = T.alloc_shared((128,), "int32")
                T.copy(x, ub)
                for i in T.serial(1):
                    value = ub[i]
                    T.device_assert(value >= 0, no_stack_info=True)

    source = _pto_source(program)
    assert "pto.trap()" in source
    assert "tl.simt_trap()" not in source

    llvm_ir = _maybe_emit_pto_vpto_llvm_ir(source, tmp_path)
    if llvm_ir is not None:
        assert "@llvm.hivm.TRAP()" in llvm_ir


@tilelang.testing.requires_ascend
@pytest.mark.pto
def test_pto_simtvf_runtime_device_assert_compile_and_run():
    """End-to-end compile and run for runtime T.device_assert inside PTO T.SimtVF (#5327)."""
    import torch

    @T.prim_func
    def main(x: T.Tensor((128,), "int32"), y: T.Tensor((128,), "int32")):
        with T.Kernel(1), T.SimtVF(threads=128):
            for i in T.Parallel(128):
                value = x[i]
                T.device_assert(value >= 0, no_stack_info=True)
                y[i] = value

    kernel = tilelang.compile(main, target="pto")
    x = torch.arange(128, dtype=torch.int32, device="npu")
    y = torch.empty_like(x)
    kernel(x, y)
    torch.npu.synchronize()
    assert torch.equal(y.cpu(), x.cpu())


if __name__ == "__main__":
    tilelang.testing.main()
