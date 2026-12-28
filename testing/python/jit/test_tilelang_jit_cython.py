from tilelang import tvm as tvm
import tilelang.language as T
import tilelang.testing
import tilelang
import torch
import pytest


@pytest.mark.parametrize("backend", ["cython", "pto"])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("trailing_shape", [(), (16,)])
@pytest.mark.parametrize("cached", [False, True])
def test_scalar_parameter_output_shapes(backend, rows, trailing_shape, cached, monkeypatch):
    """Explicit scalar dimensions allocate every output without extra ABI args."""
    from tilelang.engine.param import KernelParam, dump_kernel_params, load_kernel_params
    from tilelang.jit.adapter.utils import get_output_scalar_dim_map
    from tilelang.jit.adapter.libgen import LibraryGenerator

    if backend == "cython":
        from tilelang.jit.adapter.cython.adapter import CythonKernelAdapter as Adapter, CythonKernelWrapper as Wrapper
    else:
        from tilelang.jit.adapter.pto.adapter import PTOKernelAdapter as Adapter, PTOKernelWrapper as Wrapper

    size = tvm.tirx.Var("rows", "int64")
    other_size = tvm.tirx.Var("rows", "int64")
    outputs = [tvm.tirx.decl_buffer((dim, *trailing_shape), "float32", name=name) for dim, name in ((size, "first"), (other_size, "last"))]
    source = tvm.tirx.decl_buffer((16,), "float32", name="source")
    buffers = [outputs[0], source, outputs[1]]
    func = tvm.tirx.PrimFunc(
        [outputs[0].data, size, source.data, outputs[1].data, other_size],
        tvm.tirx.Evaluate(0),
        buffer_map={buffer.data: buffer for buffer in buffers},
    )
    adapter = Adapter.__new__(Adapter)
    adapter.ir_module = tvm.IRModule({"main": func})
    adapter.result_idx = [0, 3]
    adapter.target = tvm.target.Target("c")

    class CaptureLibrary:
        def __init__(self):
            self.init = lambda: 0
            self.get_last_error = lambda: b""

        def call(self, *args):
            self.args = args
            return 0

    lib = CaptureLibrary()
    params = [
        KernelParam.from_buffer(outputs[0]),
        KernelParam.from_var(size),
        KernelParam.from_buffer(source),
        KernelParam.from_buffer(outputs[1]),
        KernelParam.from_var(other_size),
    ]
    if cached:
        params = load_kernel_params(dump_kernel_params(params))
    adapter.params = params
    devices = {
        func.buffer_map[param].name: (index, torch.device("cpu")) for index, param in enumerate(func.params) if param in func.buffer_map
    }

    if cached:
        # Exercise cached adapter initialization as well as the wrapper itself.
        monkeypatch.setattr(LibraryGenerator, "load_lib", lambda *args, **kwargs: lib)
        monkeypatch.setattr(Adapter, "_process_buffer_device", lambda self: devices)
        adapter = Adapter.from_database(
            params=params,
            result_idx=[0, 3],
            target="c",
            func_or_mod=tvm.IRModule({"main": func}),
            host_kernel_source="",
            device_kernel_source="",
            kernel_lib_path="unused.so",
        )
        wrapper = adapter.cython_wrapper if backend == "cython" else adapter.runtime_wrapper
    else:
        wrapper = Wrapper([0, 3], params, lib, lambda: torch.device("cpu"), lambda device: 0)
        wrapper.set_dynamic_symbolic_map(adapter._process_dynamic_symbolic())
        wrapper.set_dynamic_symbolic_sources(adapter._process_dynamic_symbolic_sources())
        wrapper.set_output_scalar_dim_map(get_output_scalar_dim_map(func, adapter.result_idx))
        wrapper.set_ptr_map(adapter._process_ptr_map())
        wrapper.set_buffer_dtype_map(adapter._process_buffer_dtype())
        wrapper.set_buffer_device_map(devices)
        shapes, strides, contiguous, *extra = adapter._process_static_buffer_infos()
        wrapper.set_static_shape_map(shapes)
        wrapper.set_static_strides_map(strides)
        wrapper.set_static_contiguous_list(contiguous)
        if backend == "pto":
            wrapper.set_scalar_param_vars(adapter._process_scalar_param_vars())
            wrapper.set_param_storage_metadata(adapter._process_param_storage_metadata())
            wrapper.set_dynamic_strides_map(extra[0])

    results = wrapper.forward([rows, torch.empty(16), rows + 1], stream=0)
    for result, expected_rows in zip(results, (rows, rows + 1)):
        assert result.shape == (expected_rows, *trailing_shape)
        assert result.device == torch.device("cpu")
    assert len(lib.args) == 6  # Five authored parameters and the stream.
    assert lib.args[1].value == rows
    assert lib.args[4].value == rows + 1


def test_scalar_parameter_output_shape_disk_cache(tmp_path, monkeypatch):
    """Load scalar shapes through the disk cache and the real Cython adapter."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tilelang.backend import create_backend_context
    from tilelang.cache.kernel_cache import KernelCache
    from tilelang.engine.param import KernelParam
    from tilelang.env import env
    from tilelang.jit.adapter.libgen import LibraryGenerator
    from tilelang.jit.kernel import JITKernel

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path / "cache"))
    rows = tvm.tirx.Var("rows", "int64")
    output = tvm.tirx.decl_buffer((rows,), "float32", name="output")
    source = tvm.tirx.decl_buffer((1,), "float32", name="source")
    func = tvm.tirx.PrimFunc(
        [rows, output.data, source.data],
        tvm.tirx.Evaluate(0),
        buffer_map={output.data: output, source.data: source},
    ).with_attr("global_symbol", "main")
    params = [KernelParam.from_var(rows), KernelParam.from_buffer(output), KernelParam.from_buffer(source)]
    lib_path = tmp_path / "kernel.so"
    lib_path.write_bytes(b"mock launch library")
    kernel = SimpleNamespace(
        params=params,
        kernel_source="// device source",
        adapter=SimpleNamespace(libpath=str(lib_path), get_kernel_source=lambda: "// host source"),
    )
    cache = KernelCache()
    cache._save_kernel_to_disk("scalar_output", kernel)

    # Only the native launch library is mocked: cache I/O, parameter decoding,
    # JITKernel.from_database and Cython output allocation all run normally.
    lib = SimpleNamespace(init=Mock(return_value=0), get_last_error=Mock(return_value=b""), call=Mock(return_value=0))
    monkeypatch.setattr(LibraryGenerator, "load_lib", lambda *args, **kwargs: lib)

    def fail_compile(*args, **kwargs):
        pytest.fail("Loading the disk entry must not recompile the kernel")

    monkeypatch.setattr(JITKernel, "_compile_and_create_adapter", fail_compile)
    restored = cache._load_kernel_from_disk(
        "scalar_output",
        backend_context=create_backend_context("c", execution_backend="cython"),
        out_idx=[1],
        func=tvm.ir.load_json(tvm.ir.save_json(func)),
    )
    assert restored is not None
    for size in (0, 3, 5):
        result = restored(size, torch.empty(1), stream=0)
        assert result.shape == (size,)
        args = lib.call.call_args.args
        assert len(args) == 4  # Three authored parameters and the stream.
        assert args[0].value == size


def _packed_fp4_adapter(monkeypatch, buffers, result_idx, scalars=()):
    from unittest.mock import Mock

    from tilelang.engine.param import KernelParam
    from tilelang.jit.adapter.cython.adapter import CythonKernelAdapter
    from tilelang.jit.adapter.libgen import LibraryGenerator

    func = tvm.tirx.PrimFunc([b.data for b in buffers] + list(scalars), tvm.tirx.Evaluate(0), buffer_map={b.data: b for b in buffers})
    params = [KernelParam.from_buffer(b) for b in buffers] + [KernelParam.from_var(s) for s in scalars]
    lib = Mock()
    lib.init.return_value = lib.call.return_value = 0
    monkeypatch.setattr(LibraryGenerator, "load_lib", lambda *args, **kwargs: lib)
    adapter = CythonKernelAdapter.from_database(
        params=params,
        result_idx=result_idx,
        target="c",
        func_or_mod=tvm.IRModule({"main": func}),
        host_kernel_source="",
        device_kernel_source="",
        kernel_lib_path="unused.so",
    )
    return adapter, lib


@pytest.mark.parametrize("dynamic", [False, True])
def test_cython_profiler_packed_fp4(monkeypatch, dynamic):
    """Validate packed inputs while keeping output extents and launch arguments in logical units."""
    from tilelang.profiler import Profiler
    from tilelang.utils import device
    from tilelang.utils.tensor import TensorSupplyType

    monkeypatch.setattr(device, "get_current_device", lambda: torch.device("cpu"))
    width = tvm.tirx.Var("width", "int64") if dynamic else 6
    buffers = [
        tvm.tirx.decl_buffer((4, width), dtype, name=name, strides=(width, 1))
        for name, dtype in [("src", T.float4_e2m1fn), ("packed", T.float4_e2m1fn), ("unpacked", T.float16)]
    ]
    adapter, lib = _packed_fp4_adapter(monkeypatch, buffers, [1, 2])
    profiler = Profiler(adapter.params, [1, 2], TensorSupplyType.Zero)
    inputs = profiler._get_inputs(dynamic_symbolic_constraints={"width": 6})
    packed, unpacked = adapter(*inputs, stream=0)
    assert inputs[0].shape == packed.shape == (4, 3)
    assert unpacked.shape == (4, 6)
    lib.call.assert_called_once()
    if dynamic:
        assert lib.call.call_args.args[3].value == 6


@pytest.mark.parametrize("explicit", [True, False])
def test_cython_profiler_packed_fp4_output_stride(monkeypatch, explicit):
    """A result allocated with three bytes per row cannot use a larger runtime pitch."""
    pitch = tvm.tirx.Var("pitch", "int64")
    src = tvm.tirx.decl_buffer((4, 6), T.float4_e2m1fn, name="src", strides=(6 if explicit else pitch, 1))
    dst = tvm.tirx.decl_buffer((4, 6), T.float4_e2m1fn, name="dst", strides=(pitch, 1))
    adapter, lib = _packed_fp4_adapter(monkeypatch, [src, dst], [1], [pitch] if explicit else [])
    dense = torch.empty((4, 3), dtype=T.float4_e2m1fn.as_torch())
    output = adapter(*([dense, 6] if explicit else [dense]), stream=0)
    assert output.stride() == (3, 1)
    assert lib.call.call_args.args[2].value == 6

    padded = torch.empty_strided((4, 3), (4, 1), dtype=dense.dtype)
    for skip in (False, True):
        with pytest.raises(ValueError, match="stride.*dst"):
            adapter(*([dense, 8] if explicit else [padded]), stream=0, skip_tensor_validation=skip)
    lib.call.assert_called_once()


def test_cython_profiler_packed_fp4_shared_stride(monkeypatch):
    """A padded input is valid only when its logical pitch agrees with the shared extent."""
    pitch = tvm.tirx.Var("pitch", "int64")
    src = tvm.tirx.decl_buffer((4, 6), T.float4_e2m1fn, name="src", strides=(pitch, 1))
    ref = tvm.tirx.decl_buffer((pitch,), T.float32, name="ref")
    adapter, lib = _packed_fp4_adapter(monkeypatch, [src, ref], [])
    padded = torch.empty_strided((4, 3), (4, 1), dtype=T.float4_e2m1fn.as_torch())
    adapter(padded, torch.empty(8), stream=0)
    assert lib.call.call_args.args[2].value == 8
    with pytest.raises(ValueError, match="stride.*src"):
        adapter(padded, torch.empty(6), stream=0)
    lib.call.assert_called_once()


def test_cython_profiler_packed_fp4_compound_stride(monkeypatch):
    width = tvm.tirx.Var("width", "int64")
    src = tvm.tirx.decl_buffer((4, width), T.float4_e2m1fn, name="src", strides=(2 * width, 1))
    with pytest.raises(ValueError, match="stride.*src"):
        _packed_fp4_adapter(monkeypatch, [src], [])

    # A dense batch stride is valid only if the scalar agrees with the row count.
    rows = tvm.tirx.Var("rows", "int64")
    batch = tvm.tirx.decl_buffer((4, rows, 6), T.float4_e2m1fn, name="batch", strides=(6 * rows, 6, 1))
    adapter, lib = _packed_fp4_adapter(monkeypatch, [batch], [], [rows])
    value = torch.empty((4, 2, 3), dtype=T.float4_e2m1fn.as_torch())
    adapter(value, 2, stream=0)
    with pytest.raises(ValueError, match="shape.*batch"):
        adapter(value, 3, stream=0)
    lib.call.assert_called_once()


@pytest.mark.parametrize("present", [(True, True), (True, False), (False, True), (False, False)])
def test_cython_dynamic_symbol_shared_by_shape_and_stride(present):
    """Each non-null carrier must retain whether it supplies a shape or stride."""
    from tilelang.engine.param import KernelParam
    from tilelang.jit.adapter.cython.adapter import CythonKernelAdapter, CythonKernelWrapper

    size = tvm.tirx.Var("size", "int64")
    a_buffer = tvm.tirx.decl_buffer((2, 3), "float32", name="A", strides=(size, 1))
    b_buffer = tvm.tirx.decl_buffer((size,), "float32", name="B")
    func = tvm.tirx.PrimFunc(
        [a_buffer.data, b_buffer.data], tvm.tirx.Evaluate(0), buffer_map={a_buffer.data: a_buffer, b_buffer.data: b_buffer}
    )
    adapter = CythonKernelAdapter.__new__(CythonKernelAdapter)
    adapter.ir_module = tvm.IRModule({"main": func})
    adapter.result_idx = []
    adapter.target = tvm.target.Target("c")

    class CaptureLibrary:
        def call(self, *args):
            self.symbol = args[2].value
            return 0

    lib = CaptureLibrary()
    params = [KernelParam.from_buffer(buffer) for buffer in (a_buffer, b_buffer)]
    wrapper = CythonKernelWrapper([], params, lib)
    wrapper.set_dynamic_symbolic_map(adapter._process_dynamic_symbolic())
    wrapper.set_dynamic_symbolic_sources(adapter._process_dynamic_symbolic_sources())
    wrapper.set_ptr_map(adapter._process_ptr_map())
    wrapper.set_buffer_dtype_map(adapter._process_buffer_dtype())
    wrapper.set_buffer_device_map(adapter._process_buffer_device())
    shapes, strides, contiguous = adapter._process_static_buffer_infos()
    wrapper.set_static_shape_map(shapes)
    wrapper.set_static_strides_map(strides)
    wrapper.set_static_contiguous_list(contiguous)

    a = torch.empty_strided((2, 3), (4, 1)) if present[0] else None
    b = torch.empty((4,)) if present[1] else None
    wrapper.forward([a, b], stream=0)
    assert lib.symbol == (4 if any(present) else 0)


def test_host_mapped_wrapper_keeps_default_cuda_resolver(monkeypatch):
    """Existing wrapper callers may omit the newly injectable resolver."""
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock

    from tilelang.engine.param import KernelParam
    from tilelang.jit.adapter.cython.adapter import CythonKernelWrapper

    buffer = tvm.tirx.decl_buffer((1,), "float32")
    params = [KernelParam.from_buffer(buffer)]
    lookup = Mock(return_value=lambda pointer: ctypes.c_void_p(pointer.value + 128))
    monkeypatch.setattr(tvm, "get_global_func", lookup)
    lib = SimpleNamespace(call=Mock(return_value=0))
    wrapper = CythonKernelWrapper([], params, lib, host_mapped_indices=[0])
    wrapper.set_dynamic_symbolic_map({})
    wrapper.set_dynamic_symbolic_sources({})
    wrapper.set_ptr_map({})
    wrapper.set_buffer_device_map({"buffer": (0, torch.device("cpu"))})
    wrapper.set_buffer_dtype_map({"buffer": (0, torch.float32)})
    wrapper.set_static_shape_map({"buffer": (0, [(0, 1)])})
    wrapper.set_static_strides_map({})
    wrapper.set_static_contiguous_list([(0, "buffer")])

    tensor = torch.empty(1)
    wrapper.forward([tensor], stream=0)

    lookup.assert_called_once_with("tl.cuda.get_host_mapped_pointer")
    assert lib.call.call_args.args[0].value == tensor.data_ptr() + 128


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_cython_pdl():
    """Test pdl."""

    N = 64

    @tilelang.jit(execution_backend="cython")
    def multi_kernels_with_pdl(N, block_size=256, dtype=T.float32):
        @T.prim_func
        def main(
            A: T.Tensor((N,), dtype),
            B: T.Tensor((N,), dtype),
            C: T.Tensor((N,), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_size), threads=block_size) as (bx,):
                for i in T.Parallel(block_size):
                    idx = bx * block_size + i
                    if idx < N:
                        B[idx] = A[idx] + 1.0
                T.pdl_trigger()

            with T.Kernel(T.ceildiv(N, block_size), threads=block_size) as (bx2,):
                T.pdl_sync()
                for i in T.Parallel(block_size):
                    idx = bx2 * block_size + i
                    if idx < N:
                        C[idx] = B[idx] * 2.0

        return main

    # Compile the kernel
    kernel = multi_kernels_with_pdl(N)

    # Create test tensors
    a = torch.randn(N, dtype=torch.float32).cuda()
    b = torch.randn(N, dtype=torch.float32).cuda()
    c = torch.randn(N, dtype=torch.float32).cuda()

    ref_b = a + 1.0
    ref_c = ref_b * 2.0

    kernel(a, b, c)

    # Verify correctness

    tilelang.testing.torch_assert_close(b, ref_b, atol=1e-5, rtol=1e-5)
    tilelang.testing.torch_assert_close(c, ref_c, atol=1e-5, rtol=1e-5)

    print("pdl test passed!")


@tilelang.testing.requires_cuda
def test_cython_dynamic_shape_output_before_input():
    """An output may precede the input that supplies its symbolic dimension.

    The symbolic-dimension map used to be built over every parameter in signature
    order, outputs included, and the caller assembled its tensor list in a single
    pass. When the output came first it was therefore recorded as the owner of its
    own dimension and then read its own not-yet-filled slot.
    """
    N = T.dynamic("N")

    @tilelang.jit(out_idx=[0], execution_backend="cython")
    def kernel():
        @T.prim_func
        def main(
            B: T.Tensor((N,), "float32"),
            A: T.Tensor((N,), "float32"),
        ):
            with T.Kernel(1, threads=128):
                for i in T.Parallel(N):
                    B[i] = A[i] + T.float32(9)

        return main

    a = torch.arange(128, dtype=torch.float32).cuda()
    out = kernel()(a)
    tilelang.testing.torch_assert_close(out, a + 9, atol=0, rtol=0)


@tilelang.testing.requires_cuda
def test_cython_dynamic_shared_memory_on_each_device():
    """The dynamic shared memory limit is raised on every device a kernel
    launches on, not only on the one current at load time.

    See https://github.com/tile-ai/tilelang/issues/3881.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    n, smem = 1 << 16, 16384  # 64 KB, over the default 48 KB limit

    @T.prim_func
    def main(A: T.Tensor((n,), T.float32), B: T.Tensor((n,), T.float32)):
        with T.Kernel(n // 256, threads=256) as bx:
            S = T.alloc_shared((smem,), T.float32)
            for i in T.Parallel(smem):
                S[i] = A[bx * 256 + i % 256]
            for i in T.Parallel(256):
                B[bx * 256 + i] = S[i * (smem // 256)] + 1.0

    with torch.cuda.device(0):
        kernel = tilelang.compile(main, execution_backend="cython")
    j = torch.arange(n)
    for device in (1, 0):
        with torch.cuda.device(device):
            a = torch.randn(n, device=f"cuda:{device}")
            b = torch.empty_like(a)
            kernel(a, b)
            torch.testing.assert_close(b, a[(j // 256 * 256 + j % 4 * 64).to(a.device)] + 1.0, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
