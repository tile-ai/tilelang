"""Real Ascend950/dav-3510 execution of independent metadata kernels."""

from concurrent.futures import ThreadPoolExecutor
import gc
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

import tilelang
from tilelang import tvm
from tilelang.ascend.aicpu import language as T
from tilelang.ascend import language as C
from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU is required")
N = T.dynamic("n", "int64")
S = T.dynamic("stride", "int64")


@T.prim_func
def sequence(
    lengths: T.Tensor((N,), T.int64),
    metadata: T.Tensor((N, 2), T.int64),
    status: T.Tensor((1,), T.int32),
):
    with T.Kernel(1):
        offset = T.alloc_var(T.int64, init=0)
        status[0] = 0
        for i in T.serial(N):
            if lengths[i] < 0:
                status[0] = 1
            metadata[i, 0] = offset
            metadata[i, 1] = T.max(lengths[i], T.int64(0))
            offset += T.max(lengths[i], T.int64(0))


@C.prim_func
def consume(
    metadata: C.Tensor((N, 2), C.int64),
    status: C.Tensor((1,), C.int32),
    output: C.Tensor((N, 128), C.float32),
):
    with C.Kernel(N) as row, C.SimtVF(threads=128):
        for col in C.Parallel(128):
            if status[0] == 0:
                output[row, col] = C.float32(metadata[row, 0] + metadata[row, 1]) + C.float32(col)
            else:
                output[row, col] = C.float32(-1)


@T.prim_func
def scalar_abi(
    ints: T.Tensor((7,), T.int64),
    floats: T.Tensor((1,), T.float32),
    small: T.int32,
    unsigned: T.uint32,
    fraction: T.float32,
    enabled: T.bool,
    wide: T.int64,
    big: T.uint64,
):
    with T.Kernel(1):
        ints[0] = T.int64(small)
        ints[1] = wide
        ints[2] = T.int64(unsigned)
        ints[3] = T.int64(big)
        ints[4] = T.int64(enabled)
        ints[5] = T.int64(T.uint64(1) << 40)
        floats[0] = fraction
        if enabled:
            ints[6] = 17
        else:
            ints[6] = -9


@T.prim_func
def divisions(a: T.Tensor((N,), T.int64), b: T.Tensor((N, 2), T.int64), divisor: T.int64):
    with T.Kernel(1):
        i = T.alloc_var(T.int64, init=0)
        while i < N:
            b[i, 0] = a[i] // divisor
            b[i, 1] = a[i] % divisor
            i += 1


@T.prim_func
def strided_copy(a: T.StridedTensor((N,), (S,), T.int64), b: T.Tensor((N,), T.int64)):
    with T.Kernel(1):
        for i in T.serial(N):
            b[i] = a[i]


@T.prim_func
def tile_copy(a: T.Tensor((7,), T.int64), b: T.Tensor((9,), T.int64)):
    with T.Kernel(1):
        tmp = T.alloc_local((9,), T.int64)
        T.fill(tmp, 37)
        T.copy(a, tmp[:7])
        T.copy(tmp, b)


@T.prim_func
def partition(
    counts: T.Tensor((N,), T.int64),
    workspace: T.Tensor((N + 1,), T.int64),
    tasks: T.Tensor((N, 2), T.int64),
    block_size: T.int64,
):
    with T.Kernel(1):
        workspace[0] = 0
        for i in T.serial(N):
            workspace[i + 1] = workspace[i] + (counts[i] + block_size - 1) // block_size
            tasks[i, 0] = workspace[i]
            tasks[i, 1] = workspace[i + 1] - workspace[i]


def compile_cpu(func, out_idx=None):
    return tilelang.compile(func, target="aicpu", out_idx=out_idx, execution_backend="tvm_ffi")


def reference(lengths):
    values = np.maximum(np.asarray(lengths, dtype=np.int64), 0)
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(values)))[:-1]
    return np.stack((starts, values), axis=1)


@pytest.mark.parametrize("lengths", [[], [0], [3, 0, 4, 5], [2**40, 2, 17], [3, -1, 7]])
def test_dynamic_outputs_and_status(lengths):
    kernel = compile_cpu(sequence, out_idx=[1, 2])
    data = torch.tensor(lengths, dtype=torch.int64, device="npu")
    metadata, status = kernel(data)
    torch.npu.synchronize()
    np.testing.assert_array_equal(metadata.cpu().numpy(), reference(lengths))
    assert status.item() == int(any(x < 0 for x in lengths))


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("nondefault", [False, True])
def test_aicore_consumes_on_caller_stream(invalid, nondefault):
    kernel = compile_cpu(sequence, out_idx=[1, 2])
    consumer = tilelang.compile(consume, target="ascend", out_idx=2, execution_backend="tvm_ffi")
    stream = torch.npu.Stream() if nondefault else torch.npu.current_stream()
    lengths = [3, -1 if invalid else 5, 0, 7]
    with torch.npu.stream(stream):
        # Producing input on the caller stream checks ordering before and after the AI CPU launch.
        data = torch.tensor(lengths, dtype=torch.int64, device="npu") + 0
        metadata, status = kernel(data)
        result = consumer(metadata, status)
        tail = result + 1
    stream.synchronize()
    expected = (
        np.full((4, 128), -1, np.float32)
        if invalid
        else (reference(lengths).sum(axis=1).astype(np.float32)[:, None] + np.arange(128, dtype=np.float32)[None, :])
    )
    np.testing.assert_array_equal(tail.cpu().numpy(), expected + 1)


@pytest.mark.parametrize("enabled", [False, True])
def test_mixed_width_and_float_bool_abi(enabled):
    kernel = compile_cpu(scalar_abi, out_idx=[0, 1])
    values, fraction = kernel(-17, (1 << 32) - 1, -1.25, enabled, (1 << 40) + 9, (1 << 62) + 5)
    torch.npu.synchronize()
    assert values.cpu().tolist() == [-17, (1 << 40) + 9, (1 << 32) - 1, (1 << 62) + 5, int(enabled), 1 << 40, 17 if enabled else -9]
    assert fraction.item() == -1.25


def test_queued_scalar_arguments_are_independent():
    kernel = compile_cpu(scalar_abi, out_idx=[0, 1])
    stream = torch.npu.Stream()
    outputs = []
    with torch.npu.stream(stream):
        for step in range(24):
            values = (-17 - step, (1 << 32) - 1 - step, -1.25 - step / 4, bool(step % 2), (1 << 40) + step, (1 << 62) + step)
            ints, fraction = kernel(*values)
            outputs.append((values, ints, fraction))
    stream.synchronize()
    for (small, unsigned, value, enabled, wide, big), ints, fraction in outputs:
        assert ints.cpu().tolist() == [small, wide, unsigned, big, int(enabled), 1 << 40, 17 if enabled else -9]
        assert fraction.item() == value


def test_zero_argument_device_entry():
    prelude = """
static int32_t tl_aicpu_noop() {
  asm volatile("" ::: "memory");
  return 0;
}
"""

    @T.prim_func
    def kernel():
        with T.Kernel(1, prelude=prelude):
            T.evaluate(T.call_extern("int32", "tl_aicpu_noop"))

    compile_cpu(kernel)()
    torch.npu.synchronize()


@pytest.mark.parametrize("divisor", [3, -3, 1 << 33])
def test_signed_division_remainder_and_while(divisor):
    values = np.array([-19, -9, -1, 0, 1, 9, 19, 1 << 40], np.int64)
    data = torch.from_numpy(values).npu()
    kernel = compile_cpu(divisions, out_idx=1)
    output = kernel(data, divisor)
    torch.npu.synchronize()
    np.testing.assert_array_equal(output.cpu().numpy(), np.stack((values // divisor, values % divisor), axis=1))


def test_strides_and_nonzero_tensor_offset():
    kernel = compile_cpu(strided_copy, out_idx=1)
    base = torch.arange(40, dtype=torch.int64, device="npu")
    view = base[3:30:3]
    result = kernel(view)
    torch.npu.synchronize()
    torch.testing.assert_close(result.cpu(), view.cpu(), rtol=0, atol=0)


def test_copy_fill_and_explicit_output():
    kernel = compile_cpu(tile_copy)
    source = torch.arange(7, dtype=torch.int64, device="npu")
    result = torch.empty((9,), dtype=torch.int64, device="npu")
    kernel(source, result)
    torch.npu.synchronize()
    expected = torch.cat((source.cpu(), torch.full((2,), 37, dtype=torch.int64)))
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_task_partition_and_gm_workspace():
    kernel = compile_cpu(partition)
    counts = torch.tensor([0, 1, 64, 65, (1 << 35) + 1], dtype=torch.int64, device="npu")
    workspace = torch.empty((6,), dtype=torch.int64, device="npu")
    output = torch.empty((5, 2), dtype=torch.int64, device="npu")
    kernel(counts, workspace, output, 64)
    torch.npu.synchronize()
    blocks = (counts.cpu().numpy() + 63) // 64
    offsets = np.concatenate(([0], np.cumsum(blocks)))
    np.testing.assert_array_equal(workspace.cpu().numpy(), offsets)
    np.testing.assert_array_equal(output.cpu().numpy(), np.stack((offsets[:-1], blocks), axis=1))


def test_concurrent_streams_and_repeat_calls():
    kernel = compile_cpu(sequence, out_idx=[1, 2])

    def worker(seed):
        torch.npu.set_device(0)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for step in range(40):
                lengths = [seed + step, 0, 2, 3]
                data = torch.tensor(lengths, dtype=torch.int64, device="npu")
                result, status = kernel(data)
        stream.synchronize()
        np.testing.assert_array_equal(result.cpu().numpy(), reference(lengths))
        assert status.item() == 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, [11, 23]))


def test_aot_relocation_lifetime_and_compiler_free_process(tmp_path):
    kernel = compile_cpu(sequence)
    artifact = tmp_path / "export" / "metadata.so"
    kernel.export_library(str(artifact))
    moved = tmp_path / "relocated.so"
    artifact.rename(moved)
    module = tvm.runtime.load_module(str(moved))

    def locate(mod):
        if mod.kind == "ascend_aicpu":
            return mod
        for child in mod.imports:
            value = locate(child)
            if value is not None:
                return value
        return None

    native = locate(module)
    assert native is not None
    install_torch_npu_stream_exchange()
    entry = module.get_function("sequence", query_imports=True)
    data = torch.tensor([1, 2, 3], dtype=torch.int64, device="npu")
    result = torch.empty((3, 2), dtype=torch.int64, device="npu")
    status = torch.empty((1,), dtype=torch.int32, device="npu")
    entry(data, result, status)
    torch.npu.synchronize()
    np.testing.assert_array_equal(result.cpu().numpy(), reference([1, 2, 3]))
    assert status.item() == 0
    del entry, native, module
    # A distinct host-library inode owns an independent deserialized device module.
    transient = tmp_path / "transient.so"
    shutil.copyfile(moved, transient)
    module = tvm.runtime.load_module(str(transient))
    entry = module.get_function("sequence", query_imports=True)
    result.fill_(-777)
    status.fill_(-777)
    entry(data, result, status)
    del entry, module
    gc.collect()
    torch.npu.synchronize()
    np.testing.assert_array_equal(result.cpu().numpy(), reference([1, 2, 3]))
    assert status.item() == 0
    workspace_library = tmp_path / "workspace.so"
    compile_cpu(automatic_workspace).export_library(str(workspace_library))
    child = tmp_path / "load.py"
    child.write_text(
        "import sys, torch, torch_npu, tilelang\n"
        "import tilelang.ascend.aicpu.toolchain as tc\n"
        "from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange\n"
        "def forbidden(*a, **k): raise AssertionError('AOT attempted to use a compiler')\n"
        "tc.compile_aicpu = tc.toolchain_identity = forbidden\n"
        "install_torch_npu_stream_exchange()\n"
        "module = tilelang.tvm.runtime.load_module(sys.argv[1])\n"
        "a=torch.tensor([2,0,5],dtype=torch.int64,device='npu')\n"
        "b=torch.empty((3,2),dtype=torch.int64,device='npu')\n"
        "s=torch.empty((1,),dtype=torch.int32,device='npu')\n"
        "module.get_function('sequence',query_imports=True)(a,b,s)\n"
        "torch.npu.synchronize()\n"
        "assert b.cpu().tolist() == [[0,2],[2,0],[2,5]] and s.item() == 0\n"
        "workspace = tilelang.tvm.runtime.load_module(sys.argv[2])\n"
        "output = torch.empty_like(a)\n"
        "workspace.get_function('automatic_workspace', query_imports=True)(a, output)\n"
        "torch.npu.synchronize()\n"
        "assert output.cpu().tolist() == [5,1,11]\n"
    )
    environment = dict(os.environ, PATH="/usr/bin:/bin")
    subprocess.run([sys.executable, str(child), str(moved), str(workspace_library)], env=environment, check=True, timeout=120)


@pytest.mark.skipif(torch.npu.device_count() < 2, reason="two NPUs are required")
def test_multiple_devices():
    kernel = compile_cpu(sequence, out_idx=[1, 2])
    for device in (0, 1, 0):
        with torch.npu.device(device):
            data = torch.tensor([1, 3], dtype=torch.int64, device=f"npu:{device}")
            result, _ = kernel(data)
            torch.npu.synchronize()
            assert result.device.index == device
            np.testing.assert_array_equal(result.cpu().numpy(), reference([1, 3]))


@T.prim_func
def automatic_workspace(a: T.Tensor((N,), T.int64), b: T.Tensor((N,), T.int64)):
    with T.Kernel(1):
        temporary = T.alloc_global((N,), T.int64)
        for i in T.serial(N):
            temporary[i] = a[i] * T.int64(2)
        for i in T.serial(N):
            b[i] = temporary[i] + T.int64(1)


@pytest.mark.parametrize("automatic_output", [True, False])
def test_runtime_allocated_gm_workspace(automatic_output):
    kernel = compile_cpu(automatic_workspace, out_idx=1 if automatic_output else None)
    assert "tl_aicpu_kernel_entry" in kernel.get_kernel_source(kernel_only=True)
    assert "tl.aicpu.alloc_workspace" in kernel.get_host_source()
    source = torch.arange(13, dtype=torch.int64, device="npu")
    if automatic_output:
        result = kernel(source)
    else:
        result = torch.empty_like(source)
        kernel(source, result)
    torch.npu.synchronize()
    torch.testing.assert_close(result.cpu(), source.cpu() * 2 + 1, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64", "float32", "bool"])
def test_supported_gm_types(dtype):
    @T.prim_func
    def copy(a: T.Tensor((4,), dtype), b: T.Tensor((4,), dtype)):
        with T.Kernel(1):
            for i in T.serial(4):
                b[i] = a[i]

    values = {
        "int32": [-7, 0, 1, (1 << 31) - 1],
        "uint32": [0, 1, 1 << 31, (1 << 32) - 1],
        "int64": [-(1 << 40), 0, 1, (1 << 40) + 3],
        "uint64": [0, 1, 1 << 63, (1 << 64) - 1],
        "float32": [-1.25, 0.0, 1.5, 123.75],
        "bool": [True, False, False, True],
    }
    reference = np.asarray(values[dtype], dtype=dtype)
    source = torch.from_numpy(reference).npu()
    output = compile_cpu(copy, out_idx=1)(source)
    torch.npu.synchronize()
    np.testing.assert_array_equal(output.cpu().numpy(), reference)


def test_min_max_materialize_each_occurrence_and_refresh_gm_reads():
    prelude = """
static int32_t tl_aicpu_next_value(int32_t* counter) {
  counter[0] += 1;
  return counter[0];
}
"""

    @T.prim_func
    def kernel(counter: T.Tensor((1,), T.int32), output: T.Tensor((6,), T.int32)):
        with T.Kernel(1, prelude=prelude):
            counter[0] = 0
            output[0] = T.min(T.call_extern("int32", "tl_aicpu_next_value", T.address_of(counter[0])), 10)
            output[1] = T.max(T.call_extern("int32", "tl_aicpu_next_value", T.address_of(counter[0])), 0)
            output[2] = T.min(counter[0], 10)
            T.evaluate(T.call_extern("int32", "tl_aicpu_next_value", T.address_of(counter[0])))
            output[3] = T.min(counter[0], 10)
            output[4] = T.max(T.min(T.call_extern("int32", "tl_aicpu_next_value", T.address_of(counter[0])), 10), 0)
            assert T.max(T.call_extern("int32", "tl_aicpu_next_value", T.address_of(counter[0])), 0) > 0
            output[5] = T.min(counter[0], 10)

    compiled = compile_cpu(kernel)
    counter = torch.empty((1,), dtype=torch.int32, device="npu")
    output = torch.empty((6,), dtype=torch.int32, device="npu")
    compiled(counter, output)
    torch.npu.synchronize()
    assert counter.item() == 5
    assert output.cpu().tolist() == [1, 2, 2, 3, 4, 5]


def test_float32_casts_comparisons_and_if_else():
    @T.prim_func
    def kernel(
        finite: T.Tensor((4,), T.float32),
        special: T.Tensor((5,), T.float32),
        integers: T.Tensor((4,), T.int32),
        to_integer: T.Tensor((4,), T.int32),
        to_float: T.Tensor((4,), T.float32),
        branches: T.Tensor((4,), T.int32),
        comparisons: T.Tensor((5, 6), T.int32),
    ):
        with T.Kernel(1):
            for i in T.serial(4):
                to_integer[i] = T.int32(finite[i])
                to_float[i] = T.float32(integers[i])
                if finite[i] < T.float32(0):
                    branches[i] = -1
                else:
                    branches[i] = 1
            for i in T.serial(5):
                comparisons[i, 0] = T.int32(special[i] < T.float32(0))
                comparisons[i, 1] = T.int32(special[i] <= T.float32(0))
                comparisons[i, 2] = T.int32(special[i] == T.float32(0))
                comparisons[i, 3] = T.int32(special[i] != T.float32(0))
                comparisons[i, 4] = T.int32(special[i] > T.float32(0))
                comparisons[i, 5] = T.int32(special[i] >= T.float32(0))

    finite = np.array([-1.75, -0.0, 0.0, 3.5], dtype=np.float32)
    special = np.array([-np.inf, -0.0, 0.0, np.inf, np.nan], dtype=np.float32)
    integers = np.array([-16777217, -3, 0, 16777217], dtype=np.int32)
    compiled = compile_cpu(kernel, out_idx=[3, 4, 5, 6])
    outputs = compiled(*(torch.from_numpy(values).npu() for values in (finite, special, integers)))
    torch.npu.synchronize()
    expected = (
        finite.astype(np.int32),
        integers.astype(np.float32),
        np.where(finite < 0, -1, 1).astype(np.int32),
        np.stack((special < 0, special <= 0, special == 0, special != 0, special > 0, special >= 0), axis=1).astype(np.int32),
    )
    for output, reference in zip(outputs, expected):
        np.testing.assert_array_equal(output.cpu().numpy(), reference)


@pytest.mark.parametrize(
    "dtype,local_value,gm_value",
    [
        ("int32", 37, -5),
        ("uint32", (1 << 31) + 3, 17),
        ("int64", -(1 << 40), (1 << 40) + 7),
        ("uint64", (1 << 62) + 3, (1 << 62) + 7),
        ("float32", -1.25, 3.5),
        ("bool", True, False),
    ],
)
def test_fill_local_and_gm_storage(dtype, local_value, gm_value):
    @T.prim_func
    def kernel(local_output: T.Tensor((7,), dtype), gm_output: T.Tensor((7,), dtype)):
        with T.Kernel(1):
            temporary = T.alloc_local((7,), dtype)
            T.fill(temporary, T.cast(local_value, dtype))
            T.copy(temporary, local_output)
            T.fill(gm_output, T.cast(gm_value, dtype))

    # Both outputs start with values different from the fill, including bool False.
    local_output = torch.from_numpy(np.zeros(7, dtype=dtype)).npu()
    gm_output = torch.from_numpy(np.ones(7, dtype=dtype)).npu()
    compile_cpu(kernel)(local_output, gm_output)
    torch.npu.synchronize()
    np.testing.assert_array_equal(local_output.cpu().numpy(), np.full(7, local_value, dtype=dtype))
    np.testing.assert_array_equal(gm_output.cpu().numpy(), np.full(7, gm_value, dtype=dtype))


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64", "float32", "bool"])
def test_scalar_and_sliced_fill(dtype):
    value = 1 if dtype == "bool" else 7

    @T.prim_func
    def fill(a: T.Tensor((), dtype), b: T.Tensor((4, 6), dtype)):
        with T.Kernel(1):
            T.fill(a, T.cast(value, dtype))
            T.fill(b[1:3, 2:5], T.cast(value, dtype))

    kernel = compile_cpu(fill)
    scalar = torch.from_numpy(np.zeros((), dtype=dtype)).to("npu")
    matrix = torch.from_numpy(np.zeros((4, 6), dtype=dtype)).to("npu")
    kernel(scalar, matrix)
    torch.npu.synchronize()
    expected = np.zeros((4, 6), dtype=dtype)
    expected[1:3, 2:5] = value
    assert scalar.item() == value
    np.testing.assert_array_equal(matrix.cpu().numpy(), expected)
