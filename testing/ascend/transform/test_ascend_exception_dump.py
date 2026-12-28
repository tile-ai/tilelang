"""Exception-dump ABI and shape propagation tests that need no NPU."""

import pytest

import tilelang
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.exception_dump import EXCEPTION_DUMP_ATTR, annotate_exception_dump
from tvm import tirx


ROWS = T.dynamic("rows")


@T.prim_func
def dynamic_copy(
    source: T.Tensor((ROWS, 128), T.bfloat16),
    destination: T.Tensor((ROWS, 128), T.bfloat16),
):
    with T.Kernel(ROWS) as row:
        tile = T.alloc_shared((128,), T.bfloat16)
        T.copy(source[row, :], tile)
        T.copy(tile, destination[row, :])


@pytest.mark.parametrize("target", ["ascend", "pto", {"kind": "ascend", "keys": ["pto", "ascend"]}])
def test_exception_dump_is_opt_in(target):
    ordinary = tilelang.lower(dynamic_copy, target=target)
    assert "ExceptionDumpInfo" not in ordinary.kernel_source
    assert "__tl_dump_numel_" not in ordinary.kernel_source
    with tvm.transform.PassContext(config={"tl.ascend_exception_dump": True}):
        instrumented = tilelang.lower(dynamic_copy, target=target)
    assert "ExceptionDumpInfo" not in instrumented.kernel_source
    assert "__tl_exception_dump_info" not in instrumented.kernel_source
    assert "exception_dump.h" not in instrumented.kernel_source
    for index in range(2):
        assert any(
            declaration in instrumented.kernel_source
            for declaration in (f"uint64_t __tl_dump_numel_{index}", f"__tl_dump_numel_{index}: pto.ui64")
        )


def _split_module(dtype="float32", strides=None, tensor_count=1, elem_offset=0, shape=None):
    n = tirx.Var("n", "int32")
    kernel = tvm.ir.GlobalVar("copy_kernel")
    buffers = [
        tirx.decl_buffer((n, 8) if shape is None else shape, dtype, name=f"buffer_{i}", strides=strides, elem_offset=elem_offset)
        for i in range(tensor_count)
    ]
    handles = [tirx.Var(f"handle_{i}", "handle") for i in range(tensor_count)]
    device_params = [tirx.Var(f"device_{i}", "handle") for i in range(tensor_count)]
    callee = tirx.PrimFunc([*device_params, n], tirx.Evaluate(0)).with_attr("target", tvm.target.Target("ascend"))
    host_call = tirx.Call("void", kernel, [*(buffer.data for buffer in buffers), n])
    host = tirx.PrimFunc([*handles, n], tirx.Evaluate(host_call), buffer_map=dict(zip(handles, buffers)))
    return tvm.IRModule({kernel: callee, "main": host})


def test_host_shapes_survive_without_device_buffer_accesses():
    mod = annotate_exception_dump(_split_module())
    kernel = mod["copy_kernel"]
    assert [list(map(int, entry)) for entry in kernel.attrs[EXCEPTION_DUMP_ATTR]] == [[0, 2, 0, 32]]
    assert kernel.params[-1].dtype == "uint64"
    host_call = mod["main"].body.value
    n = mod["main"].params[-1]
    value = tirx.stmt_functor.substitute(host_call.args[-1], {n: tirx.const(7, "int32")})
    assert int(tvm.arith.Analyzer().simplify(value)) == 56


@pytest.mark.parametrize("shape,strides", [(None, (8, 1)), ((1, 8), (64, 1)), ((8, 1), (1, 64))])
def test_exception_dump_accepts_explicit_dense_strides(shape, strides):
    mod = annotate_exception_dump(_split_module(shape=shape, strides=strides))
    assert len(mod["copy_kernel"].attrs[EXCEPTION_DUMP_ATTR]) == 1


@pytest.mark.parametrize("allocation_kind", ["block", "alloc_buffer"])
def test_exception_dump_rejects_host_allocated_workspace_by_name(allocation_kind):
    mod = _split_module()
    host = mod["main"]
    workspace = next(iter(host.buffer_map.values()))
    if allocation_kind == "block":
        block = tirx.SBlock([], [], [], "root", host.body, alloc_buffers=[workspace])
        body = tirx.SBlockRealize([], True, block)
    else:
        body = tirx.SeqStmt([tirx.AllocBuffer(workspace), host.body])
    mod.update_func(mod.get_global_var("main"), tirx.PrimFunc([host.params[-1]], body))
    with pytest.raises(ValueError, match="host-allocated workspace 'buffer_0'"):
        annotate_exception_dump(mod)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"])
def test_exception_dump_preserves_unmapped_scalar_storage_as_uint8(dtype):
    mod = annotate_exception_dump(_split_module(dtype=dtype))
    assert [list(map(int, entry)) for entry in mod["copy_kernel"].attrs[EXCEPTION_DUMP_ATTR]] == [[0, 2, 4, 8]]
    call = mod["main"].body.value
    n = mod["main"].params[-1]
    size = tirx.stmt_functor.substitute(call.args[-1], {n: tirx.const(7, "int32")})
    assert int(tvm.arith.Analyzer().simplify(size)) == 56


@pytest.mark.parametrize("offset", [1, tirx.Var("offset", "int32")])
def test_exception_dump_rejects_nonzero_or_unknown_offsets(offset):
    with pytest.raises(ValueError, match="zero tensor element offset"):
        annotate_exception_dump(_split_module(elem_offset=offset))


def test_exception_dump_empty_tensor_list_still_has_marker():
    mod = annotate_exception_dump(_split_module(tensor_count=0))
    assert EXCEPTION_DUMP_ATTR in mod["copy_kernel"].attrs
    assert len(mod["copy_kernel"].attrs[EXCEPTION_DUMP_ATTR]) == 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"dtype": "float4_e2m1fn"}, "does not support tensor dtype"),
        ({"dtype": "float16x4"}, "storage byte size is unknown"),
        ({"strides": (16, 1)}, "requires contiguous"),
        ({"tensor_count": 17}, "at most 16"),
    ],
)
def test_exception_dump_rejects_unrepresentable_tensors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        annotate_exception_dump(_split_module(**kwargs))


def test_exception_dump_rejects_other_backends():
    with (
        tvm.transform.PassContext(config={"tl.ascend_exception_dump": True}),
        pytest.raises(ValueError, match="only Ascend/PTO backends"),
    ):
        tilelang.lower(dynamic_copy, target={"kind": "cuda", "arch": "sm_90a"})


@pytest.mark.parametrize(
    "attribute, value, message",
    [
        ("global_symbol", "x" * 128, "fewer than 128"),
        ("code_block_source", "extern void kernel();", "source-code kernels"),
    ],
)
def test_exception_dump_rejects_incompatible_kernel_metadata(attribute, value, message):
    mod = _split_module()
    mod.update_func(mod.get_global_var("copy_kernel"), mod["copy_kernel"].with_attr(attribute, value))
    with pytest.raises(ValueError, match=message):
        annotate_exception_dump(mod)


@pytest.mark.parametrize("target,execution_backend", [("ascend", "cython"), ("pto", "pto")])
@pytest.mark.parametrize("cache_case", ["disabled", "memory", "disk"])
def test_exception_dump_rejects_unsupported_backend_before_any_cache_hit(monkeypatch, tmp_path, cache_case, target, execution_backend):
    from tilelang.cache import _resolve_cache_dispatch
    from tilelang.env import CacheState, env
    from tilelang.jit.kernel import JITKernel

    cache_enabled = cache_case != "disabled"
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0" if cache_enabled else "1")
    monkeypatch.setattr(CacheState, "_enabled", cache_enabled)
    cache, _, _ = _resolve_cache_dispatch(target, None, execution_backend, False)
    monkeypatch.setattr(cache, "_generate_key", lambda *a, **k: "old-unsupported-dump")
    monkeypatch.setattr(cache, "_memory_cache", {"old-unsupported-dump": object()} if cache_case == "memory" else {})
    monkeypatch.setattr(cache, "_load_kernel_from_disk", lambda *a, **k: object())

    def fail_compile(*args, **kwargs):
        pytest.fail("unsupported dump backend must fail before compilation")

    monkeypatch.setattr(JITKernel, "_compile_and_create_adapter", fail_compile)
    with pytest.raises(ValueError, match="execution_backend='tvm_ffi'"):
        tilelang.compile(dynamic_copy, target=target, execution_backend=execution_backend, pass_configs={"tl.ascend_exception_dump": True})


@pytest.mark.parametrize("target,execution_backend", [("ascend", "cython"), ("pto", "pto")])
@pytest.mark.parametrize("ignore_error", [False, True])
def test_process_exception_dump_rejects_unsupported_backend_before_cache_lookup(
    monkeypatch, tmp_path, target, execution_backend, ignore_error
):
    import concurrent.futures

    from tilelang.cache import _resolve_cache_dispatch
    from tilelang.env import CacheState, env

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0")
    monkeypatch.setattr(CacheState, "_enabled", True)
    cache, _, _ = _resolve_cache_dispatch(target, None, execution_backend, False)

    def unexpected_lookup_or_worker(*args, **kwargs):
        pytest.fail("unsupported dump backend must fail before cache lookup or worker creation")

    monkeypatch.setattr(cache, "lookup", unexpected_lookup_or_worker)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", unexpected_lookup_or_worker)
    kwargs = dict(
        target=target,
        execution_backend=execution_backend,
        pass_configs={"tl.ascend_exception_dump": True},
        executor="process",
        ignore_error=ignore_error,
    )
    if ignore_error:
        assert tilelang.par_compile([dynamic_copy], **kwargs) == [None]
    else:
        with pytest.raises(ValueError, match="execution_backend='tvm_ffi'"):
            tilelang.par_compile([dynamic_copy], **kwargs)


def test_direct_lower_rejects_cython_exception_dump():
    from tilelang.backend.module import create_backend_context
    from tilelang.engine.lower import lower_with_context

    context = create_backend_context("ascend", execution_backend="cython")
    with (
        tvm.transform.PassContext(config={"tl.ascend_exception_dump": True}),
        pytest.raises(ValueError, match="execution_backend='tvm_ffi'"),
    ):
        lower_with_context(dynamic_copy, context)


@pytest.mark.parametrize("builder", ["target.build.tilelang_pto", "target.build.tilelang_pto_without_compile"])
def test_pto_codegen_preserves_exception_dump_metadata(builder):
    """Metadata is host module state; PTODSL needs only ordinary parameters."""
    import tvm_ffi

    x = tirx.Var("x", tvm.ir.PointerType(tvm.ir.PrimType("float32"), "global"))
    n = tirx.Var("n", "uint64")
    func = (
        tirx.PrimFunc([x, n], tirx.Evaluate(0))
        .with_attr("global_symbol", "pto_dump_metadata")
        .with_attr("calling_conv", 2)
        .with_attr("tirx.kernel_launch_params", ["blockIdx.x"])
        .with_attr(EXCEPTION_DUMP_ATTR, [[0, 1, 0, 32]])
    )
    target = tvm.target.Target({"kind": "ascend", "keys": ["pto", "ascend"]})
    compile_calls = []
    callback = tvm_ffi.get_global_func("tilelang_callback_pto_compile")

    def dummy_compile(*args):
        compile_calls.append(True)
        return "dummy ELF"

    tvm_ffi.register_global_func("tilelang_callback_pto_compile", dummy_compile, override=True)
    try:
        module = tvm_ffi.get_global_func(builder)(tvm.IRModule({"pto_dump_metadata": func}), target)
        source = module.inspect_source()
        assert "n: pto.ui64" in source
        assert "ExceptionDumpInfo" not in source and "__tl_exception_dump_info" not in source
        assert compile_calls == ([True] if builder == "target.build.tilelang_pto" else [])
        if compile_calls:
            # Constructing the native launch plan validates the serialized
            # pointer/numel mapping without loading the dummy ELF into CANN.
            assert module.get_function("pto_dump_metadata") is not None
    finally:
        tvm_ffi.register_global_func("tilelang_callback_pto_compile", callback, override=True)
