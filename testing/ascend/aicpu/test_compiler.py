"""Hardware-free validation of the independent AI CPU metadata compiler."""

from pathlib import Path

import pytest

import tilelang
from tilelang import tvm
from tilelang.ascend.aicpu import language as T
from tilelang.ascend import language as C
from tilelang.ascend.aicpu.toolchain import validate_options
from tilelang.ascend.target import target_is_ascend
from tilelang.backend import create_backend_context
from tilelang.backend.target import determine_target


@T.prim_func
def sequence(offsets: T.Tensor((5,), T.int64), result: T.Tensor((4, 2), T.int64)):
    with T.Kernel(1):
        for b in T.serial(4):
            result[b, 0] = offsets[b]
            result[b, 1] = offsets[b + 1] - offsets[b]


@pytest.mark.parametrize("name", ["aicpu", "ascend_aicpu"])
def test_target_and_execution(name):
    ctx = create_backend_context(name)
    assert ctx.target.kind.name == ctx.name == "ascend_aicpu"
    assert ctx.target.get_target_device_type() == 12
    assert ctx.execution_backend.name == "tvm_ffi"
    assert ctx.execution_backend.supports_callee_allocated_outputs
    assert not target_is_ascend(ctx.target)
    assert ctx.module.get_pipeline(ctx.target).name == "ascend_aicpu"
    assert ctx.module.matches(ctx.target)
    assert ctx.module.get_device_codegen(ctx.target).name == "ascend_aicpu"
    assert ctx.module.get_host_codegen(tvm.target.Target("c")).name == "c"


@pytest.mark.parametrize("name", ["ascend", "pto", "c", "cuda"])
def test_ascend_predicate_keeps_core_scope(name):
    target = determine_target({"kind": "cuda", "arch": "sm_90"} if name == "cuda" else name, return_object=True)
    core = name in ("ascend", "pto")
    assert target_is_ascend(target) == core


@pytest.mark.parametrize("backend", ["cython", "pto", "nvrtc"])
def test_reject_execution_backend(backend):
    with pytest.raises(ValueError, match="Allowed: tvm_ffi"):
        create_backend_context("aicpu", execution_backend=backend)


def test_source_generation_without_sdk(monkeypatch):
    import tilelang.ascend.aicpu.toolchain as toolchain

    def unavailable():
        raise AssertionError("source-only lowering must not probe CANN")

    monkeypatch.setattr(toolchain, "_cann_root", unavailable)
    source = tilelang.lower(sequence, target="aicpu").kernel_source
    assert "__global__ __aicpu__ uint32_t tl_aicpu_kernel_entry(void* raw)" in source
    assert "TL_AICPU_ARG_BYTES" in source
    assert "AscendC::DataStoreBarrier()" in source
    assert "__restrict" not in source


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64", "float32", "bool"])
def test_supported_buffer_types(dtype):
    @T.prim_func
    def kernel(a: T.Tensor((4,), dtype), b: T.Tensor((4,), dtype)):
        with T.Kernel(1):
            for i in T.serial(4):
                b[i] = a[i]

    assert "tl_aicpu_body" in tilelang.lower(kernel, target="aicpu").kernel_source


def test_copy_fill_and_local_storage():
    @T.prim_func
    def kernel(a: T.Tensor((4,), T.int64), b: T.Tensor((4,), T.int64)):
        with T.Kernel(1):
            tmp = T.alloc_local((4,), T.int64)
            T.fill(tmp, 0)
            T.copy(a, tmp)
            T.copy(tmp, b)

    assert "tl_aicpu_body" in tilelang.lower(kernel, target="aicpu").kernel_source


def test_negative_division_and_bounded_while():
    @T.prim_func
    def kernel(a: T.Tensor((4,), T.int64), b: T.Tensor((4,), T.int64), divisor: T.int64):
        with T.Kernel(1):
            i = T.alloc_var(T.int64, init=0)
            while i < 4:
                b[i] = a[i] // divisor + a[i] % divisor
                i += 1

    assert "while" in tilelang.lower(kernel, target="aicpu").kernel_source


@pytest.mark.parametrize("dtype", ["float16", "float64", "int8", "int16"])
def test_reject_unsupported_dtype(dtype):
    @T.prim_func
    def kernel(a: T.Tensor((4,), dtype), b: T.Tensor((4,), dtype)):
        with T.Kernel(1):
            for i in T.serial(4):
                b[i] = a[i]

    with pytest.raises(ValueError, match="unsupported buffer dtype"):
        tilelang.lower(kernel, target="aicpu")


def test_reject_parallel():
    @T.prim_func
    def kernel(a: T.Tensor((4,), T.int64)):
        with T.Kernel(1):
            for i in T.Parallel(4):
                a[i] = i

    with pytest.raises(ValueError, match="T.serial"):
        tilelang.lower(kernel, target="aicpu")


@pytest.mark.parametrize("scope", ["shared", "shared.l1", "shared.l0a", "shared.l0b", "shared.l0c"])
def test_reject_shared_memory(scope):
    @T.prim_func
    def kernel(a: T.Tensor((4,), T.int64)):
        with T.Kernel(1):
            tmp = T.alloc_buffer((4,), T.int64, scope=scope)
            T.copy(a, tmp)

    with pytest.raises(ValueError, match="unsupported scope"):
        tilelang.lower(kernel, target="aicpu")


def test_reject_large_local_array():
    @T.prim_func
    def kernel(a: T.Tensor((8192,), T.int64)):
        with T.Kernel(1):
            tmp = T.alloc_local((8192,), T.int64)
            T.copy(a, tmp)
            T.copy(tmp, a)

    with pytest.raises(ValueError, match="32768"):
        tilelang.lower(kernel, target="aicpu")


def test_reject_atomic():
    @T.prim_func
    def kernel(a: T.Tensor((4,), T.int64)):
        with T.Kernel(1):
            T.atomic_add(a[0], 1)

    with pytest.raises(ValueError, match="unsupported operation"):
        tilelang.lower(kernel, target="aicpu")


@pytest.mark.parametrize(
    "flags",
    [
        "--cce-aicpu-launch-with-interface",
        ["-O2", "--cce-aicpu-launch-with-interface=true"],
        ["-Xclang", "--cce-aicpu-launch-with-interface"],
    ],
)
def test_reject_interface_abi(flags):
    with pytest.raises(ValueError, match="acl_host_args"):
        validate_options(flags)


def test_reject_interface_compile_flags(monkeypatch):
    import tilelang.ascend.aicpu.toolchain as toolchain
    from tilelang.testing import without_kernel_cache

    monkeypatch.setattr(toolchain, "toolchain_identity", lambda: {})
    with without_kernel_cache(), pytest.raises(ValueError, match="acl_host_args"):
        tilelang.compile(sequence, target="aicpu", compile_flags=["--cce-aicpu-launch-with-interface"])


def test_reject_interface_before_outer_cache_hit(monkeypatch):
    import tilelang.ascend.aicpu.toolchain as toolchain

    monkeypatch.setattr(toolchain, "toolchain_identity", lambda: {})
    with pytest.raises(ValueError, match="acl_host_args"):
        toolchain.toolchain_stamp("tvm_ffi", {tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--cce-aicpu-launch-with-interface"]})


@pytest.mark.parametrize(
    "field,first_value,second_value",
    [
        ("compiler", "one", "two"),
        ("module_format", "so", "aibin"),
        ("abi", "raw_args_v1", "acl_host_args"),
        ("loading", "native_wrapper", "acl_cpu_kernel_mode_2"),
    ],
)
def test_toolchain_identity_changes_outer_cache(monkeypatch, field, first_value, second_value):
    from tilelang.cache.kernel_cache import KernelCache
    import tilelang.ascend.aicpu.toolchain as toolchain

    cache = KernelCache()
    monkeypatch.setattr(toolchain, "toolchain_identity", lambda: {field: first_value})
    first = toolchain.toolchain_stamp("tvm_ffi", {})
    monkeypatch.setattr(toolchain, "toolchain_identity", lambda: {field: second_value})
    second = toolchain.toolchain_stamp("tvm_ffi", {})
    assert first != second
    kwargs = dict(func=sequence, out_idx=[], args=(), target="ascend_aicpu")
    assert cache._generate_key(**kwargs, toolchain=first) != cache._generate_key(**kwargs, toolchain=second)


def test_aot_rejects_invalid_launch_contract():
    loader = tvm.ffi.get_global_func("ffi.Module.load_from_bytes.ascend_aicpu")
    with pytest.raises(Exception, match="Unsupported AI CPU module format"):
        loader(bytearray(b"not an AI CPU artifact"))


def test_toolchain_stamp_runs_before_memory_hits(monkeypatch):
    from types import SimpleNamespace
    import tilelang.ascend.aicpu.toolchain as toolchain
    import tilelang.cache.kernel_cache as kc

    identity = {"value": "first"}
    calls = []
    monkeypatch.setattr(toolchain, "toolchain_identity", lambda: {"compiler": identity["value"]})
    context = create_backend_context("aicpu")
    cache = kc.KernelCache()
    monkeypatch.setattr(cache, "_memory_cache", {})
    monkeypatch.setattr(cache, "_load_kernel_from_disk", lambda *args: None)
    monkeypatch.setattr(cache, "_save_kernel_to_disk", lambda *args: None)
    monkeypatch.setattr(kc.env, "is_cache_enabled", lambda: True)

    def build(*args, **kwargs):
        calls.append(identity["value"])
        return SimpleNamespace()

    monkeypatch.setattr(kc, "JITKernel", build)
    first = cache.cached(sequence, backend_context=context, verbose=False)
    assert cache.cached(sequence, backend_context=context, verbose=False) is first
    identity["value"] = "second"
    assert cache.cached(sequence, backend_context=context, verbose=False) is not first
    assert calls == ["first", "second"]


def test_import_without_cann_or_torch_npu():
    import os
    import subprocess
    import sys

    environment = {k: v for k, v in os.environ.items() if "ASCEND" not in k and "CANN" not in k}
    for key in ("PATH", "LD_LIBRARY_PATH"):
        environment[key] = ":".join(
            part for part in os.environ.get(key, "").split(":") if "ascend" not in part.lower() and "cann" not in part.lower()
        )
    environment["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    script = (
        "import sys, importlib.abc\n"
        "class NoNPU(importlib.abc.MetaPathFinder):\n"
        " def find_spec(self,name,*args):\n"
        "  if name == 'torch_npu' or name.startswith('torch_npu.'): raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0,NoNPU())\n"
        "import tilelang\n"
        "from tilelang.backend import create_backend_context\n"
        "assert create_backend_context('aicpu').target.kind.name == 'ascend_aicpu'\n"
        "assert 'torch_npu' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", script], env=environment, check=True, capture_output=True, text=True, timeout=60)


def test_reject_core_synchronization():
    @T.prim_func
    def kernel(a: T.Tensor((1,), T.int64)):
        with T.Kernel(1):
            T.sync_threads()
            a[0] = 1

    with pytest.raises(ValueError, match="unsupported operation"):
        tilelang.lower(kernel, target="aicpu")


def test_reject_device_sized_workspace():
    @T.prim_func
    def kernel(a: T.Tensor((1,), T.int64)):
        with T.Kernel(1):
            temporary = T.alloc_global((a[0],), T.int64)
            temporary[0] = a[0]
            a[0] = temporary[0] + 1

    with pytest.raises(ValueError, match="host-visible"):
        tilelang.lower(kernel, target="aicpu")


def test_min_max_impure_operands_are_evaluated_once_per_occurrence():
    @T.prim_func
    def kernel(output: T.Tensor((2,), T.int32)):
        with T.Kernel(1):
            output[0] = T.min(T.call_extern("int32", "next_value"), 10)
            output[1] = T.max(T.call_extern("int32", "next_value"), 0)

    source = tilelang.lower(kernel, target="ascend_aicpu").kernel_source
    assert source.count("next_value()") == 2


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64", "float32"])
def test_min_max_scalar_operands_generate_valid_cpp(dtype, tmp_path):
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a host C++ compiler is required")

    @T.prim_func
    def kernel(values: T.Tensor((2,), dtype), output: T.Tensor((2,), dtype)):
        with T.Kernel(1):
            output[0] = T.min(values[0], values[1])
            output[1] = T.max(values[0], values[1])

    source = tilelang.lower(kernel, target="ascend_aicpu").kernel_source
    # Syntax-check the scalar body on the Host; the SDK entry is separate.
    scalar_source = source.split("#define TL_AICPU_ARG_BYTES", 1)[0]
    scalar_source = scalar_source.replace('#include "aicpu_api.h"', "")
    path = tmp_path / "min_max.cc"
    path.write_text(scalar_source)
    subprocess.run([compiler, "-std=c++17", "-fsyntax-only", str(path)], check=True, capture_output=True, text=True)


@pytest.mark.parametrize(
    "frame,capability",
    [
        pytest.param(C.Cube, "T.Cube", id="cube"),
        pytest.param(lambda: C.Vector(1), "T.Vector", id="vector-1"),
        pytest.param(lambda: C.Vector(2), "T.Vector", id="vector-2"),
        pytest.param(C.SimdVF, "T.SimdVF", id="simd-vf"),
        pytest.param(lambda: C.SimtVF(1), "T.SimtVF", id="simt-vf-1"),
        pytest.param(lambda: C.SimtVF(128), "T.SimtVF", id="simt-vf-128"),
    ],
)
def test_reject_ai_core_frames(frame, capability):
    @T.prim_func
    def kernel(output: T.Tensor((1,), T.int32)):
        with T.Kernel(1), frame():
            output[0] = 7

    with pytest.raises(ValueError) as error:
        tilelang.lower(kernel, target="ascend_aicpu")
    message = str(error.value)
    assert "ascend_aicpu kernel kernel" in message
    assert capability in message
    assert "T.serial" in message


@pytest.mark.parametrize(
    "operation,intrinsic",
    [
        ("gemm", "tl.tileop.gemm"),
        ("dma", "tl.ascend_nd2nz_post_copy"),
        ("set_flag", "tl.ascend_set_flag"),
        ("wait_flag", "tl.ascend_wait_flag"),
    ],
)
def test_reject_ai_core_operations(operation, intrinsic, monkeypatch):
    # Spans are opt-in for every backend; construct the kernel after enabling them.
    monkeypatch.setenv("TILELANG_ENABLE_IR_SPAN", "1")

    @T.prim_func
    def kernel(a: T.Tensor((4, 4), T.float32), b: T.Tensor((4, 4), T.float32), output: T.Tensor((4, 4), T.float32)):
        with T.Kernel(1):
            if operation == "gemm":
                T.gemm(a, b, output)
            elif operation == "dma":
                C.ascend_nd2nz_post_copy(output[0, 0], a[0, 0], 1, 16, src_pitch=1, dst_pitch=1, dtype="float32")
            elif operation == "set_flag":
                C.ascend_set_flag("MTE2_MTE1", 0)
            else:
                C.ascend_wait_flag("MTE2_MTE1", 0)

    with pytest.raises(ValueError) as error:
        tilelang.lower(kernel, target="ascend_aicpu")
    message = str(error.value)
    assert "ascend_aicpu kernel kernel" in message
    assert intrinsic in message
    assert "scalar expressions and serial GM access" in message
    import inspect

    source, start_line = inspect.getsourcelines(kernel.orig_func)
    needle = {
        "gemm": "T.gemm(",
        "dma": "C.ascend_nd2nz_post_copy(",
        "set_flag": "C.ascend_set_flag(",
        "wait_flag": "C.ascend_wait_flag(",
    }[operation]
    line = start_line + next(i for i, text in enumerate(source) if needle in text)
    assert f" at {__file__}:{line}:" in message


@pytest.mark.parametrize(
    "first_size,second_size,accepted",
    [(4096, 0, True), (4097, 0, False), (2048, 2048, True), (2048, 2049, False)],
)
def test_local_storage_byte_limit(first_size, second_size, accepted):
    @T.prim_func
    def kernel(output: T.Tensor((2,), T.int64)):
        with T.Kernel(1):
            first = T.alloc_local((first_size,), T.int64)
            T.fill(first, 17)
            output[0] = first[first_size - 1]
            if second_size:
                second = T.alloc_local((second_size,), T.int64)
                T.fill(second, 23)
                output[1] = second[second_size - 1]
            else:
                output[1] = 0

    if accepted:
        assert "tl_aicpu_body" in tilelang.lower(kernel, target="ascend_aicpu").kernel_source
    else:
        with pytest.raises(ValueError, match="local arrays exceed 32768 bytes; use GM workspace"):
            tilelang.lower(kernel, target="ascend_aicpu")


def test_reject_dynamic_local_array():
    n = T.dynamic("n", "int64")

    @T.prim_func
    def kernel(a: T.Tensor((n,), T.int64), output: T.Tensor((n,), T.int64)):
        with T.Kernel(1):
            temporary = T.alloc_local((n,), T.int64)
            T.copy(a, temporary)
            T.copy(temporary, output)

    with pytest.raises(ValueError, match="local arrays must have static size; use GM workspace"):
        tilelang.lower(kernel, target="ascend_aicpu")


def test_dynamic_index_and_stride_keep_64_bits():
    import re

    n = T.dynamic("n", "int64")
    stride = T.dynamic("stride", "int64")

    @T.prim_func
    def kernel(a: T.StridedTensor((n,), (stride,), T.int64), output: T.Tensor((n,), T.int64)):
        with T.Kernel(1):
            for i in T.serial(n):
                output[i] = a[i]

    source = tilelang.lower(kernel, target="ascend_aicpu").kernel_source
    assert "int64_t n, int64_t stride" in source
    assert re.search(r"for \(int64_t \w+ = .*; \w+ < n;", source)
    assert re.search(r"a\[\(\w+ \* stride\)\]", source)


def test_large_index_constant_keeps_64_bits():
    @T.prim_func
    def kernel(a: T.Tensor(((1 << 33) + 2,), T.int64), output: T.Tensor((2,), T.int64)):
        with T.Kernel(1):
            for i in T.serial(T.int64(1 << 33), T.int64((1 << 33) + 2)):
                output[i - T.int64(1 << 33)] = a[i]

    source = tilelang.lower(kernel, target="ascend_aicpu").kernel_source
    assert "(int64_t)8589934592" in source
    assert "(int64_t)8589934594" in source


def test_aicpu_aibin_cache_hit_skips_device_build(monkeypatch, tmp_path):
    import subprocess
    import tilelang.ascend.aicpu.toolchain as toolchain
    from tilelang.env import CacheState, env
    from testing.ascend.aicpu.test_module import device_library

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0")
    monkeypatch.setattr(env, "TILELANG_KERNEL_CACHE_USE_LIB_STAMP", "0")
    monkeypatch.setattr(CacheState, "_enabled", True)
    root = tmp_path / "cann"
    (root / "toolkit/toolchain/hcc/aarch64-target-linux-gnu/include/c++").mkdir(parents=True)
    monkeypatch.setattr(toolchain, "_cann_root", lambda: root)
    monkeypatch.setattr(
        toolchain,
        "toolchain_identity",
        lambda: {"compiler": "fake-bisheng", "linker": "fake-hcc", "module_format": toolchain.MODULE_FORMAT, "abi": toolchain.LAUNCH_ABI},
    )
    blob = device_library()
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "-shared" in command:
            output = Path(command[command.index("-o") + 1])
            assert output.name == "kernel.aibin"
            output.write_bytes(blob)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(toolchain.subprocess, "run", run)
    target = tvm.target.Target({"kind": "ascend_aicpu", "arch": "dav-3510"})
    assert toolchain.compile_aicpu("device source", 8, target) == blob
    assert toolchain.compile_aicpu("device source", 8, target) == blob
    assert len(commands) == 2  # The second request bypasses compile and link.
    entries = list((tmp_path / "cache").glob("*/aicpu-binaries/*/kernel.aibin"))
    assert len(entries) == 1 and entries[0].read_bytes() == blob
    assert not list((tmp_path / "cache").rglob("kernel.so"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("code", "different device source"),
        ("arg_bytes", 16),
        ("compile_format", "so"),
        ("options", ["-O3"]),
        ("toolchain", {"abi": "acl_host_args", "compiler": "different compiler"}),
    ],
)
def test_aicpu_binary_cache_key_tracks_build_inputs(field, value):
    from tilelang.cache.ascend_binary_cache import AicpuBinaryCache

    inputs = {
        "code": "device source",
        "target_kind": "ascend_aicpu",
        "target_arch": "dav-3510",
        "compile_format": "aibin",
        "arg_bytes": 8,
        "options": ["-O2"],
        "toolchain": {"abi": "acl_host_args", "compiler": "compiler"},
    }
    original = AicpuBinaryCache.make_key(**inputs)
    inputs[field] = value
    assert AicpuBinaryCache.make_key(**inputs) != original


def test_scalar_fill_source():
    @T.prim_func
    def scalar_fill(a: T.Tensor((), T.int64)):
        with T.Kernel(1):
            T.fill(a, T.int64(7))

    source = tilelang.lower(scalar_fill, target="aicpu").kernel_source
    assert "tl_aicpu_kernel_entry" in source


@pytest.mark.parametrize(
    "flags",
    [
        ["-DNOTE=cce-aicpu-launch-with-interface"],
        ["-DNOTE=--cce-aicpu-launch-with-interface"],
        ["--cce-aicpu-launch-with-interface-extra"],
    ],
)
def test_interface_option_matches_complete_token(flags):
    assert validate_options(flags) == flags


def test_workspace_host_codegen_without_sdk(monkeypatch):
    import tilelang.ascend.aicpu.toolchain as toolchain

    def unavailable():
        raise AssertionError("source-only host codegen must not probe CANN")

    monkeypatch.setattr(toolchain, "_cann_root", unavailable)

    @T.prim_func
    def workspace(a: T.Tensor((4,), T.int64), b: T.Tensor((4,), T.int64)):
        with T.Kernel(1):
            temporary = T.alloc_global((4,), T.int64)
            for i in T.serial(4):
                temporary[i] = a[i] + 1
                b[i] = temporary[i]

    artifact = tilelang.lower(workspace, target="aicpu", target_host="c", enable_host_codegen=True)
    assert artifact.host_mod.kind == "ascend_aicpu_workspace"
    assert "tl_aicpu_kernel_entry" in artifact.kernel_source
    assert "tl_aicpu_alloc_workspace" in artifact.host_mod.inspect_source()
