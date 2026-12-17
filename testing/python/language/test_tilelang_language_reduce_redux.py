import pytest
import torch

import tilelang
import tilelang.language as language
import tilelang.testing
from tilelang import tvm
from tilelang.contrib import nvcc


_REDUCERS = {
    "sum": language.reduce_sum,
    "max": language.reduce_max,
    "min": language.reduce_min,
    "bitand": language.reduce_bitand,
    "bitor": language.reduce_bitor,
    "bitxor": language.reduce_bitxor,
}


def _make_kernel(operation, dtype, width, *, scale=1, batch=1, clear=True, thread_offset=0):
    rows = 4
    threads = max(32, width * scale + thread_offset)
    reduce_fn = _REDUCERS[operation]

    @language.prim_func
    def kernel(
        inputs: language.Tensor((rows, width, scale), dtype),
        outputs: language.Tensor((rows, scale), dtype),
    ):
        with language.Kernel(1, threads=threads):
            source = language.alloc_fragment((rows, width, scale), dtype)
            result = language.alloc_fragment((rows, scale), dtype)
            language.annotate_layout(
                {
                    source: language.Fragment(
                        source.shape,
                        forward_fn=lambda row, column, subgroup: (thread_offset + column * scale + subgroup, row),
                    ),
                    result: language.Fragment(
                        result.shape,
                        forward_fn=lambda row, subgroup, replica: (thread_offset + replica * scale + subgroup, row),
                        replicate=width,
                    ),
                }
            )
            language.copy(inputs, source)
            if not clear:
                language.fill(result, 1)
            reduce_fn(source, result, dim=1, clear=clear, batch=batch)
            language.copy(result, outputs)

    return kernel


def _compile_ptx_nvcc(program, arch):
    if arch.startswith("sm_100") and nvcc.get_cuda_version() < (12, 8):
        pytest.skip("SM100 compilation requires CUDA 12.8+")
    if arch == "sm_100f" and nvcc.get_cuda_version() < (12, 9):
        pytest.skip("SM100f compilation requires CUDA 12.9+")
    if arch.startswith("sm_103") and nvcc.get_cuda_version() < (12, 9):
        pytest.skip("SM103 compilation requires CUDA 12.9+")
    target = tvm.target.Target({"kind": "cuda", "arch": arch})
    with tvm.transform.PassContext(), target:
        artifact = tilelang.lower(program, target=target)
    ptx = nvcc.compile_cuda(
        artifact.kernel_source,
        target_format="ptx",
        arch=arch,
        options=nvcc.default_compile_options(),
    )
    return artifact.kernel_source, ptx.decode()


def _compile_ptx(program, arch):
    if program.buffer_map[program.params[0]].dtype in (language.float16, language.bfloat16):
        # CUTLASS hides these std::numeric_limits specializations under __CUDACC_RTC__.
        return _compile_ptx_nvcc(program, arch)

    pytest.importorskip("cuda.bindings.nvrtc")
    from tilelang.contrib import nvrtc

    if arch.startswith("sm_100") and nvrtc.get_nvrtc_version() < (12, 8):
        pytest.skip("SM100 compilation requires CUDA 12.8+")
    if arch == "sm_100f" and nvrtc.get_nvrtc_version() < (12, 9):
        pytest.skip("SM100f compilation requires CUDA 12.9+")
    if arch.startswith("sm_103") and nvrtc.get_nvrtc_version() < (12, 9):
        pytest.skip("SM103 compilation requires CUDA 12.9+")
    target = tvm.target.Target({"kind": "cuda", "arch": arch})
    with tvm.transform.PassContext(), target:
        artifact = tilelang.lower(program, target=target)
    ptx = nvrtc.compile_cuda(
        artifact.kernel_source,
        target_format="ptx",
        arch=arch.removeprefix("sm_"),
        options=nvrtc.default_compile_options(),
        verbose=True,
    )
    return artifact.kernel_source, ptx.decode()


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    ("operation", "dtype", "width", "batch", "arch", "instruction"),
    [
        ("sum", "int32", 32, 1, "sm_80", "redux.sync.add"),
        ("max", "uint32", 64, 1, "sm_80", "redux.sync.max.u32"),
        ("min", "int32", 128, 2, "sm_80", "redux.sync.min.s32"),
        ("bitand", "int32", 32, 1, "sm_80", "redux.sync.and.b32"),
        ("bitor", "uint32", 32, 2, "sm_80", "redux.sync.or.b32"),
        ("bitxor", "int32", 64, 2, "sm_80", "redux.sync.xor.b32"),
        ("sum", "int16", 32, 1, "sm_80", "redux.sync.add"),
        ("max", "uint16", 32, 1, "sm_80", "redux.sync.max.s32"),
        ("max", "float32", 32, 1, "sm_100a", "redux.sync.max.f32"),
        ("min", "float32", 128, 1, "sm_100a", "redux.sync.min.f32"),
        ("max", "float32", 64, 1, "sm_100f", "redux.sync.max.f32"),
        ("max", "float32", 32, 1, "sm_103a", "redux.sync.max.f32"),
        ("min", "float32", 128, 1, "sm_103a", "redux.sync.min.f32"),
        ("max", "float32", 64, 1, "sm_103f", "redux.sync.max.f32"),
        ("max", "float16", 32, 1, "sm_100a", "redux.sync.max.f32"),
        ("min", "bfloat16", 32, 1, "sm_103a", "redux.sync.min.f32"),
    ],
)
def test_reduce_redux_ptx(operation, dtype, width, batch, arch, instruction):
    source, ptx = _compile_ptx(_make_kernel(operation, dtype, width, batch=batch), arch)
    assert "tl::AllReduce<" in source
    assert instruction in ptx
    assert "shfl.sync.bfly" not in ptx
    if width > 32:
        assert "bar.sync" in ptx


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    ("operation", "dtype", "width", "scale", "batch", "arch"),
    [
        ("sum", "int32", 32, 1, 1, "sm_75"),
        ("sum", "int32", 16, 1, 1, "sm_80"),
        ("sum", "int32", 32, 2, 1, "sm_80"),
        ("max", "float32", 32, 1, 1, "sm_90"),
        ("max", "float32", 32, 1, 1, "sm_100"),
        ("max", "float32", 32, 1, 1, "sm_103"),
        ("sum", "float32", 32, 1, 1, "sm_100a"),
        ("max", "int64", 32, 1, 1, "sm_100a"),
        ("max", "float64", 32, 1, 1, "sm_100a"),
        ("max", "float64", 32, 1, 1, "sm_103a"),
        ("max", "float32", 32, 1, 2, "sm_100a"),
        ("max", "float16", 32, 1, 2, "sm_100a"),
        ("min", "bfloat16", 32, 1, 2, "sm_100a"),
    ],
)
def test_reduce_redux_fallback_ptx(operation, dtype, width, scale, batch, arch):
    _, ptx = _compile_ptx(_make_kernel(operation, dtype, width, scale=scale, batch=batch), arch)
    assert "redux.sync" not in ptx
    assert "shfl.sync.bfly" in ptx


@tilelang.testing.requires_cuda
def test_warp_reduce_unsupported_operator_ptx():
    source = """
#include <tl_templates/cuda/reduce.h>

struct ProductOp {
    TL_DEVICE uint32_t operator()(uint32_t left, uint32_t right) {
        return left * right;
    }
};

extern "C" __global__ void reduce_unsupported(const uint32_t* inputs, uint32_t* outputs) {
    outputs[threadIdx.x] = tl::warp_reduce(inputs[threadIdx.x], ProductOp());
}
"""
    ptx = nvcc.compile_cuda(source, target_format="ptx", arch="sm_80", options=nvcc.default_compile_options()).decode()
    assert "redux.sync" not in ptx
    assert "shfl.sync.bfly" in ptx


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("thread_offset", [0, 16, 32])
@pytest.mark.parametrize("batch", [1, 2])
def test_reduce_redux_thread_offset_ptx(thread_offset, batch):
    source = f"""
#include <tl_templates/cuda/reduce.h>

extern "C" __global__ void reduce_offset(const int32_t* inputs, int32_t* outputs) {{
    if (threadIdx.x < {thread_offset} || threadIdx.x >= {thread_offset} + 32) {{
        return;
    }}
    using Reduction = tl::AllReduce<tl::SumOp, 32, 1, {thread_offset},
                                    tl::SyncThreadsBarrier, {batch}>;
    int32_t values[{batch}];
    #pragma unroll
    for (int index = 0; index < {batch}; ++index) {{
        values[index] = inputs[index * blockDim.x + threadIdx.x];
    }}
    if constexpr ({batch} == 1) {{
        values[0] = Reduction::run(values[0]);
    }} else {{
        Reduction::run_batch(values);
    }}
    #pragma unroll
    for (int index = 0; index < {batch}; ++index) {{
        outputs[index * blockDim.x + threadIdx.x] = values[index];
    }}
}}
"""
    ptx = nvcc.compile_cuda(source, target_format="ptx", arch="sm_80", options=nvcc.default_compile_options()).decode()
    if thread_offset % 32 == 0:
        assert "redux.sync.add" in ptx
        assert "shfl.sync.bfly" not in ptx
    else:
        assert "redux.sync" not in ptx
        assert "shfl.sync.bfly" in ptx


def _reference(inputs, operation, clear):
    values = inputs.cpu().to(torch.int64)
    if operation == "sum":
        result = values.sum(dim=1)
    elif operation == "max":
        result = values.amax(dim=1)
    elif operation == "min":
        result = values.amin(dim=1)
    else:
        combine = {"bitand": torch.bitwise_and, "bitor": torch.bitwise_or, "bitxor": torch.bitwise_xor}[operation]
        result = values[:, 0].clone()
        for column in range(1, values.shape[1]):
            result = combine(result, values[:, column])
    if not clear:
        initial = torch.ones_like(result)
        combine = {
            "sum": torch.add,
            "max": torch.maximum,
            "min": torch.minimum,
            "bitand": torch.bitwise_and,
            "bitor": torch.bitwise_or,
            "bitxor": torch.bitwise_xor,
        }[operation]
        result = combine(result, initial)
    return result.to(inputs.dtype).to(torch.int64)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    ("operation", "dtype", "width", "batch", "clear", "execution_backend"),
    [(operation, dtype, 64, 2, False, "auto") for operation in _REDUCERS for dtype in ("int32", "uint32")]
    + [("sum", "int16", 64, 2, False, "auto"), ("max", "uint16", 64, 2, False, "auto")]
    + [
        ("sum", "int32", 32, 1, True, "auto"),
        ("sum", "int32", 64, 1, False, "auto"),
        ("sum", "int32", 128, 2, True, "auto"),
        ("sum", "int32", 64, 2, False, "nvrtc"),
    ],
)
def test_reduce_redux_integer_runtime(operation, dtype, width, batch, clear, execution_backend):
    generator = torch.Generator().manual_seed(42)
    dtype_info = torch.iinfo(getattr(torch, dtype))
    lower = dtype_info.min
    upper = dtype_info.max + 1
    inputs = torch.randint(lower, upper, (4, width, 1), generator=generator, dtype=torch.int64)
    inputs[:, 0, 0] = lower
    inputs[:, 1, 0] = upper - 1
    inputs = inputs.to(getattr(torch, dtype)).cuda()
    compiled = tilelang.compile(
        _make_kernel(operation, dtype, width, batch=batch, clear=clear), out_idx=-1, execution_backend=execution_backend
    )
    actual = compiled(inputs)
    torch.testing.assert_close(actual.cpu().to(torch.int64), _reference(inputs, operation, clear), rtol=0, atol=0)


_LAYOUT_RUNTIME_CASES = [(16, 1, 0), (32, 2, 0), (64, 1, 32), (256, 1, 0), (128, 2, 0), (64, 4, 0), (32, 8, 0), (16, 16, 0), (8, 32, 0)]


def _make_layout_group_kernel():
    @language.prim_func
    def main(
        A0: language.Tensor((4, 16, 1), language.int32),
        B0: language.Tensor((4, 1), language.int32),
        A1: language.Tensor((4, 32, 2), language.int32),
        B1: language.Tensor((4, 2), language.int32),
        A2: language.Tensor((4, 64, 1), language.int32),
        B2: language.Tensor((4, 1), language.int32),
        A3: language.Tensor((4, 256, 1), language.int32),
        B3: language.Tensor((4, 1), language.int32),
        A4: language.Tensor((4, 128, 2), language.int32),
        B4: language.Tensor((4, 2), language.int32),
        A5: language.Tensor((4, 64, 4), language.int32),
        B5: language.Tensor((4, 4), language.int32),
        A6: language.Tensor((4, 32, 8), language.int32),
        B6: language.Tensor((4, 8), language.int32),
        A7: language.Tensor((4, 16, 16), language.int32),
        B7: language.Tensor((4, 16), language.int32),
        A8: language.Tensor((4, 8, 32), language.int32),
        B8: language.Tensor((4, 32), language.int32),
    ):
        buffers = [(A0, B0), (A1, B1), (A2, B2), (A3, B3), (A4, B4), (A5, B5), (A6, B6), (A7, B7), (A8, B8)]
        for index, (width, scale, thread_offset) in enumerate(_LAYOUT_RUNTIME_CASES):
            with language.Kernel(1, threads=max(32, width * scale + thread_offset)):
                source = language.alloc_fragment((4, width, scale), language.int32)
                result = language.alloc_fragment((4, scale), language.int32)
                language.annotate_layout(
                    {
                        source: language.Fragment(
                            source.shape,
                            forward_fn=lambda row, column, subgroup, scale=scale, thread_offset=thread_offset: (
                                thread_offset + column * scale + subgroup,
                                row,
                            ),
                        ),
                        result: language.Fragment(
                            result.shape,
                            forward_fn=lambda row, subgroup, replica, scale=scale, thread_offset=thread_offset: (
                                thread_offset + replica * scale + subgroup,
                                row,
                            ),
                            replicate=width,
                        ),
                    }
                )
                language.copy(buffers[index][0], source)
                language.reduce_sum(source, result, dim=1, clear=True)
                language.copy(result, buffers[index][1])

    return main


@tilelang.testing.requires_cuda
def test_reduce_redux_layout_runtime():
    compiled = tilelang.compile(_make_layout_group_kernel())
    inputs = [
        torch.arange(4 * width * scale, dtype=torch.int32).reshape(4, width, scale).cuda() for width, scale, _ in _LAYOUT_RUNTIME_CASES
    ]
    outputs = [torch.zeros((4, scale), dtype=torch.int32, device="cuda") for _, scale, _ in _LAYOUT_RUNTIME_CASES]
    args = []
    for input_tensor, output_tensor in zip(inputs, outputs):
        args.extend([input_tensor, output_tensor])
    compiled(*args)
    for actual, input_tensor in zip(outputs, inputs):
        torch.testing.assert_close(actual.cpu().to(torch.int64), _reference(input_tensor, "sum", True), rtol=0, atol=0)


_CROSS_WARP_BASELINE_PTX = {}


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    ("width", "scale", "batch"),
    [(128, 1, 1), (256, 1, 1), (64, 4, 1), (16, 16, 1), (8, 32, 1), (128, 1, 2), (64, 4, 2)],
)
def test_reduce_single_round_cross_warp_ptx(width, scale, batch):
    if batch not in _CROSS_WARP_BASELINE_PTX:
        _CROSS_WARP_BASELINE_PTX[batch] = _compile_ptx(_make_kernel("max", "float32", 64, scale=1, batch=batch), "sm_80")
    _, ptx_64 = _CROSS_WARP_BASELINE_PTX[batch]
    _, ptx = _compile_ptx(_make_kernel("max", "float32", width, scale=scale, batch=batch), "sm_80")
    assert ptx.count("bar.sync") == ptx_64.count("bar.sync")
    assert ptx.count("st.shared") == ptx_64.count("st.shared")
    if (width, scale, batch) == (128, 1, 1):
        _, nvcc_ptx = _compile_ptx_nvcc(_make_kernel("max", "float32", width, scale=scale, batch=batch), "sm_80")
        assert ptx.count("bar.sync") == nvcc_ptx.count("bar.sync")
        assert ptx.count("st.shared") == nvcc_ptx.count("st.shared")


_FLOAT_GROUP_CASES = [(language.float32, 32), (language.float32, 128), (language.float16, 32), (language.bfloat16, 128)]


def _make_float_group_kernel(operation, group_dtype):
    reduce_fn = _REDUCERS[operation]

    @language.prim_func
    def main(
        A0: language.Tensor((4, 32, 1), language.float32),
        B0: language.Tensor((4, 1), language.float32),
        A1: language.Tensor((4, 128, 1), language.float32),
        B1: language.Tensor((4, 1), language.float32),
        A2: language.Tensor((4, 32, 1), language.float16),
        B2: language.Tensor((4, 1), language.float16),
        A3: language.Tensor((4, 128, 1), language.bfloat16),
        B3: language.Tensor((4, 1), language.bfloat16),
    ):
        buffers = [(A0, B0), (A1, B1), (A2, B2), (A3, B3)]
        for index, (dtype, width) in enumerate(_FLOAT_GROUP_CASES):
            if dtype != group_dtype:
                continue
            with language.Kernel(1, threads=max(32, width)):
                source = language.alloc_fragment((4, width, 1), dtype)
                result = language.alloc_fragment((4, 1), dtype)
                language.copy(buffers[index][0], source)
                reduce_fn(source, result, dim=1, clear=True)
                language.copy(result, buffers[index][1])

    return main


def _make_float_runtime_inputs(dtype, width):
    torch_dtype = dtype.as_torch()
    inputs = torch.zeros((4, width, 1), dtype=torch_dtype, device="cuda")
    inputs[0, :, 0] = float("nan")
    inputs[0, 1, 0] = 3.0
    inputs[1, 0, 0] = float("inf")
    inputs[1, 1, 0] = -float("inf")
    inputs[2, :, 0] = -0.0
    inputs[3, :, 0] = -0.0
    inputs[3, 0, 0] = 0.0
    return inputs


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("operation", ["max", "min"])
@pytest.mark.parametrize("execution_backend", ["auto", "nvrtc"])
def test_reduce_redux_float_runtime(operation, execution_backend):
    inputs = [_make_float_runtime_inputs(dtype, width) for dtype, width in _FLOAT_GROUP_CASES]
    if execution_backend == "auto":
        outputs = [torch.zeros((4, 1), dtype=dtype.as_torch(), device="cuda") for dtype, _ in _FLOAT_GROUP_CASES]
        args = []
        for input_tensor, output_tensor in zip(inputs, outputs):
            args.extend([input_tensor, output_tensor])
        for group_dtype in dict.fromkeys(dtype for dtype, _ in _FLOAT_GROUP_CASES):
            compiled = tilelang.compile(_make_float_group_kernel(operation, group_dtype), execution_backend=execution_backend)
            compiled(*args)
    else:
        compiled = tilelang.compile(_make_kernel(operation, "float32", 32), out_idx=-1, execution_backend=execution_backend)
        outputs = [compiled(inputs[0])]
    for actual, (dtype, _) in zip(outputs, _FLOAT_GROUP_CASES):
        expected = torch.tensor(
            [[3.0], [float("inf") if operation == "max" else -float("inf")], [-0.0], [0.0]],
            dtype=dtype.as_torch(),
            device="cuda",
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.signbit(actual[2]).all()


if __name__ == "__main__":
    tilelang.testing.main()
