import threading
from types import SimpleNamespace

import pytest
import torch

from tilelang import tvm
from tilelang.jit.kernel import JITKernel
from tilelang.jit.abi import prepare_tvm_ffi_callee_allocated_outputs
from tilelang.jit.adapter import tvm_ffi as tvm_ffi_adapter
from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

tirx = tvm.tirx


class _FakeKernelParam:
    shape = [1]
    dtype = SimpleNamespace(bits=32, lanes=1)

    @staticmethod
    def torch_dtype():
        return torch.float32


class _TestAdapter(TVMFFIKernelAdapter):
    @property
    def prim_func(self):
        return self._test_prim_func


def _make_adapter():
    adapter = _TestAdapter.__new__(_TestAdapter)
    tir_param = object()
    adapter.params = [_FakeKernelParam()]
    adapter.result_idx = []
    adapter._test_prim_func = SimpleNamespace(
        params=[tir_param],
        buffer_map={tir_param: SimpleNamespace(dtype="float32")},
    )
    adapter._process_dynamic_symbolic = lambda: {}
    adapter.dynamic_symbolic_map = {}
    adapter._ffi_callee_allocated_output_abi = False
    adapter.executable = None
    adapter._executable_lock = threading.Lock()

    created = []

    def make_executable():
        def executable(*args):
            return None

        created.append(executable)
        return executable

    adapter._make_executable = make_executable
    return adapter, created


@pytest.mark.parametrize("callee_allocated", [False, True])
def test_adapter_initialization_does_not_probe_runtime(monkeypatch, callee_allocated):
    adapter, _ = _make_adapter()
    adapter._ffi_callee_allocated_output_abi = callee_allocated

    def unexpected_runtime_probe(*args):
        pytest.fail("Runtime device resolution must be deferred until kernel invocation.")

    monkeypatch.setattr(adapter, "get_current_device_functor", unexpected_runtime_probe)
    monkeypatch.setattr(tvm_ffi_adapter, "_install_torch_stream_exchange", unexpected_runtime_probe)

    adapter._post_init()
    assert callable(adapter.func)


def test_cold_compiled_dispatch_does_not_probe_cuda(monkeypatch):
    adapter, created = _make_adapter()
    func = adapter._convert_torch_func()
    tensor = torch.empty(1)
    cuda_probe_count = 0

    def counted_is_available():
        nonlocal cuda_probe_count
        cuda_probe_count += 1
        return False

    monkeypatch.setattr(torch.cuda, "is_available", counted_is_available)

    for _ in range(3):
        func(tensor)

    assert cuda_probe_count == 0
    assert len(created) == 1
    assert adapter.executable is created[0]


@pytest.mark.parametrize("raise_on_call", [False, True])
def test_host_only_cuda_call_preserves_torch_stream_context(monkeypatch, raise_on_call):
    """Exercise the real FFI stream context without launching a CUDA kernel."""
    from contextlib import nullcontext

    import tvm_ffi

    adapter, _ = _make_adapter()
    buffer = tirx.decl_buffer((1,), "float32")
    adapter._test_prim_func = tirx.PrimFunc([buffer.data], tirx.Evaluate(0), buffer_map={buffer.data: buffer}).with_attr(
        "tl.host_mapped_params", [0]
    )
    adapter.target = SimpleNamespace(kind=SimpleNamespace(name="cuda"))
    tensor = torch.empty(1)
    device = tvm_ffi.device("cuda:1")
    stream = SimpleNamespace(device=torch.device("cuda:1"), cuda_stream=0)
    observed_streams = []

    def executable(*args):
        assert args == (tensor,)
        observed_streams.append(tvm_ffi.get_raw_stream(device))
        if raise_on_call:
            raise RuntimeError("launch failed")

    def unexpected_device_probe(*args):
        pytest.fail("The CUDA stream already supplies its device; do not probe another runtime.")

    adapter.executable = executable
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(adapter, "get_current_device_functor", unexpected_device_probe)
    monkeypatch.setattr(tvm_ffi_adapter, "_install_torch_stream_exchange", unexpected_device_probe)
    func = adapter._convert_torch_func()

    with tvm_ffi.use_raw_stream(device, 10):
        for handle in (11, 22):
            stream.cuda_stream = handle
            with pytest.raises(RuntimeError, match="launch failed") if raise_on_call else nullcontext():
                func(tensor)
            assert tvm_ffi.get_raw_stream(device) == 10
    assert observed_streams == [11, 22]


def test_executable_is_initialized_once_and_reused():
    adapter, created = _make_adapter()

    executable = adapter._get_executable()

    assert adapter._get_executable() is executable
    assert adapter.get_exportable_executable() is executable
    assert adapter.executable is executable
    assert len(created) == 1


def test_preloaded_executable_is_reused():
    adapter, created = _make_adapter()

    def preloaded_executable(*args):
        return None

    adapter.executable = preloaded_executable

    assert adapter._get_executable() is preloaded_executable
    assert adapter.get_exportable_executable() is preloaded_executable
    assert created == []


def test_disk_cached_library_can_be_exported(tmp_path):
    cached_library = tmp_path / "cache" / "kernel_lib.so"
    cached_library.parent.mkdir()
    cached_library.write_bytes(b"cached-library")

    kernel = JITKernel.__new__(JITKernel)
    kernel.artifact = None
    kernel.adapter = SimpleNamespace(libpath=str(cached_library))
    kernel.execution_backend = "tvm_ffi"

    exported_library = tmp_path / "export" / "kernel.so"
    kernel.export_library(str(exported_library))

    assert exported_library.read_bytes() == cached_library.read_bytes()


def test_exporting_disk_cached_library_to_its_own_path_succeeds(tmp_path):
    cached_library = tmp_path / "kernel_lib.so"
    cached_library.write_bytes(b"cached-library")

    kernel = JITKernel.__new__(JITKernel)
    kernel.artifact = None
    kernel.adapter = SimpleNamespace(libpath=str(cached_library))
    kernel.execution_backend = "tvm_ffi"

    kernel.export_library(str(cached_library))

    assert cached_library.read_bytes() == b"cached-library"


def test_callee_allocated_output_dispatch_uses_single_main_entry(monkeypatch):
    adapter, _ = _make_adapter()
    adapter.params = [_FakeKernelParam(), _FakeKernelParam()]
    adapter.result_idx = [1]
    adapter._ffi_callee_allocated_output_abi = True
    calls = []
    expected = object()

    def main(*args):
        calls.append(args)
        return expected

    adapter.executable = main
    tensor = torch.empty(1)

    def unexpected_device_probe():
        pytest.fail("Tensor inputs must provide the runtime device.")

    monkeypatch.setattr(adapter, "get_current_device_functor", unexpected_device_probe)

    assert adapter._convert_torch_func()(tensor) is expected
    assert calls == [(tensor, tensor)]


def test_subbyte_output_uses_callee_allocated_abi():
    adapter, _ = _make_adapter()
    adapter.params = [SimpleNamespace(dtype=SimpleNamespace(bits=4))]
    adapter.result_idx = [0]
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([output_param], tirx.Evaluate(0))
    adapter._test_prim_func, _ = prepare_tvm_ffi_callee_allocated_outputs(source, 0, supports_callee_allocated_outputs=True)

    assert adapter._uses_ffi_callee_allocated_output_abi()


def test_unsupported_backend_keeps_preallocated_output_abi():
    adapter, _ = _make_adapter()
    adapter.result_idx = [0]
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([output_param], tirx.Evaluate(0))
    adapter._test_prim_func, _ = prepare_tvm_ffi_callee_allocated_outputs(source, 0, supports_callee_allocated_outputs=False)

    assert not adapter._uses_ffi_callee_allocated_output_abi()


def test_capability_flag_gates_callee_allocated_attr():
    input_param = tirx.Var("input", "handle")
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([input_param, output_param], tirx.Evaluate(0))

    prepared, _ = prepare_tvm_ffi_callee_allocated_outputs(source, -1)
    assert "tilelang_callee_allocated_outputs" not in prepared.attrs

    prepared, _ = prepare_tvm_ffi_callee_allocated_outputs(source, -1, supports_callee_allocated_outputs=True)
    assert int(prepared.attrs["tilelang_callee_allocated_outputs"]) != 0
    assert list(prepared.attrs["tilelang_out_idx"]) == [-1]

    # Pre-attributed functions (e.g. eager builder) get the decision stamped
    # without disturbing the declarative out_idx attribute.
    attributed = source.with_attr("tilelang_out_idx", [-1])
    prepared, _ = prepare_tvm_ffi_callee_allocated_outputs(attributed, None, supports_callee_allocated_outputs=True)
    assert int(prepared.attrs["tilelang_callee_allocated_outputs"]) != 0
    assert list(prepared.attrs["tilelang_out_idx"]) == [-1]


def test_manual_out_idx_is_exposed_to_tvm_ffi_lowering_without_mutating_source():
    input_param = tirx.Var("input", "handle")
    output_param = tirx.Var("output", "handle")
    source = tirx.PrimFunc([input_param, output_param], tirx.Evaluate(0))

    prepared, output_indices = prepare_tvm_ffi_callee_allocated_outputs(source, -1)

    assert source.attrs is None or "tilelang_out_idx" not in source.attrs
    assert list(prepared.attrs["tilelang_out_idx"]) == [-1]
    assert output_indices == [-1]

    attributed = source.with_attr("tilelang_out_idx", [-1])
    prepared, output_indices = prepare_tvm_ffi_callee_allocated_outputs(attributed, [1])
    assert prepared.same_as(attributed)
    assert output_indices == [-1]

    with pytest.raises(ValueError, match="does not match"):
        prepare_tvm_ffi_callee_allocated_outputs(attributed, [0])


def test_extract_dynamic_smem_buf_reads_device_module_attrs():
    param = tirx.Var("x", "handle")
    dyn_n = tirx.Var("n", "int32")
    with_dyn_smem = tirx.PrimFunc([param], tirx.Evaluate(0)).with_attrs({"global_symbol": "split_kernel", "dyn_shared_memory_buf": 98304})
    with_symbolic_smem = tirx.PrimFunc([param], tirx.Evaluate(0)).with_attrs(
        {"global_symbol": "symbolic_kernel", "dyn_shared_memory_buf": dyn_n * 4}
    )
    without_dyn_smem = tirx.PrimFunc([param], tirx.Evaluate(0)).with_attr("global_symbol", "combine_kernel")
    device_mod = tvm.IRModule(
        {
            tvm.ir.GlobalVar("split_gv"): with_dyn_smem,
            tvm.ir.GlobalVar("symbolic_gv"): with_symbolic_smem,
            tvm.ir.GlobalVar("combine_kernel"): without_dyn_smem,
        }
    )

    assert TVMFFIKernelAdapter._extract_dynamic_smem_buf(None) == {}
    assert TVMFFIKernelAdapter._extract_dynamic_smem_buf(device_mod) == {
        "split_kernel": 98304,
        "symbolic_kernel": None,
        "combine_kernel": None,
    }


def test_source_wrappers_handle_symbolic_dynamic_shared_memory():
    import tilelang
    import tilelang.language as T
    from tilelang.jit.adapter.nvrtc.wrapper import TLNVRTCSourceWrapper
    from tilelang.jit.adapter.wrapper import TLCUDASourceWrapper, TLHIPSourceWrapper

    length = T.dynamic("len", dtype=T.int32)

    @T.prim_func
    def symbolic_smem(x: T.Tensor[(length,), T.int32]):
        with T.Kernel(1, threads=64):
            shared = T.alloc_shared((length,), dtype=T.int32)
            T.copy(x, shared)
            T.copy(shared, x)

    if tvm.get_global_func("target.build.tilelang_hip_without_compile", allow_missing=True) is not None:
        hip_target = tvm.target.Target({"kind": "hip", "mcpu": "gfx950"})
        hip_art = tilelang.lower(symbolic_smem, target=hip_target, enable_device_compile=False)
        hip_select_device_mod = tvm.IRModule(
            {
                g_var: func.with_attr(
                    "dyn_shared_memory_buf",
                    tirx.Select(func.params[1] > 64, tirx.Max(func.params[1] * 4, 512), 256),
                )
                for g_var, func in hip_art.device_mod.functions.items()
            }
        )
        hip_wrapper = TLHIPSourceWrapper(
            scheduled_ir_module=tvm.IRModule({"main": symbolic_smem}),
            source=hip_art.kernel_source,
            target=hip_target,
            device_mod=hip_select_device_mod,
            host_mod=hip_art.host_mod,
        )
        assert "hipFuncSetAttribute" not in hip_wrapper.lib_code
        assert "(len > 64 ? std::max<int>(len * 4, 512) : 256)" in hip_wrapper.lib_code

    if tvm.get_global_func("target.build.tilelang_cuda_without_compile", allow_missing=True) is not None:
        cuda_target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
        cuda_art = tilelang.lower(symbolic_smem, target=cuda_target, enable_device_compile=False)
        cuda_wrapper = TLCUDASourceWrapper(
            scheduled_ir_module=tvm.IRModule({"main": symbolic_smem}),
            source=cuda_art.kernel_source,
            target=cuda_target,
            device_mod=cuda_art.device_mod,
            host_mod=cuda_art.host_mod,
        )
        init_section, call_section = cuda_wrapper.lib_code.split('extern "C" TL_EXPORT int call(')
        init_body = init_section.split('extern "C" TL_EXPORT int init() {')[1]
        assert "symbolic_smem_kernel_set_dynamic_smem" not in init_body
        assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in init_section
        assert "symbolic_smem_kernel_set_dynamic_smem(len * 4)" in call_section
        assert "config.dynamicSmemBytes = len * 4;" in call_section

        select_device_mod = tvm.IRModule(
            {
                g_var: func.with_attr(
                    "dyn_shared_memory_buf",
                    tirx.Select(func.params[1] > 64, tirx.Max(func.params[1] * 4, 512), 256),
                )
                for g_var, func in cuda_art.device_mod.functions.items()
            }
        )
        cuda_select_wrapper = TLCUDASourceWrapper(
            scheduled_ir_module=tvm.IRModule({"main": symbolic_smem}),
            source=cuda_art.kernel_source,
            target=cuda_target,
            device_mod=select_device_mod,
            host_mod=cuda_art.host_mod,
        )
        assert "(len > 64 ? std::max<int>(len * 4, 512) : 256)" in cuda_select_wrapper.lib_code

        nvrtc_wrapper = TLNVRTCSourceWrapper(
            scheduled_ir_module=tvm.IRModule({"main": symbolic_smem}),
            source=cuda_art.kernel_source,
            target=cuda_target,
            device_mod=select_device_mod,
            host_mod=cuda_art.host_mod,
        )
        assert "(max((_tl_arg_1) * 4, 512) if (_tl_arg_1) > 64 else 256)" in nvrtc_wrapper.host_func
        compile(nvrtc_wrapper.host_func, "<nvrtc_symbolic_smem>", "exec")
