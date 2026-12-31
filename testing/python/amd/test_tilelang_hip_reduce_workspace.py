"""Tests for ROCm T.reduce / tl::AllReduce wavefront and LDS workspace behavior."""

import os
import re
import subprocess
import tempfile

import pytest
import tilelang
import tilelang.rocm.language as T
import tilelang.testing
import torch
from tilelang import tvm
from tilelang.contrib.rocm import find_hipcc
from tilelang.env import TILELANG_TEMPLATE_PATH
from tilelang.tileop.base import GemmWarpPolicy


@tilelang.jit(out_idx=[-1], target="hip")
def _row_sum(M, N, threads):
    @T.prim_func
    def main(
        A: T.Tensor((M, 32), T.float16),
        B: T.Tensor((N, 32), T.float16),
        out: T.Tensor((M,), T.float32),
    ):
        with T.Kernel(1, threads=threads):
            A_s = T.alloc_shared((M, 32), T.float16)
            B_s = T.alloc_shared((N, 32), T.float16)
            s = T.alloc_fragment((M, N), T.float32)
            r = T.alloc_fragment((M,), T.float32)
            T.copy(A[0, 0], A_s)
            T.copy(B[0, 0], B_s)
            T.clear(s)
            T.gemm(A_s, B_s, s, transpose_B=True, policy=GemmWarpPolicy.FullRow)
            T.reduce_sum(s, r, dim=1)
            for i in T.Parallel(M):
                out[i] = r[i]

    return main


def _check_no_workspace(threads, M, N):
    kernel = _row_sum(M, N, threads)
    assert "workspace" not in kernel.get_kernel_source()
    A = torch.randn(M, 32, dtype=torch.float16, device="cuda")
    B = torch.randn(N, 32, dtype=torch.float16, device="cuda")
    out = kernel(A, B)
    ref = (A.float() @ B.float().T).sum(dim=1)
    assert (out - ref).abs().max() <= 1e-2 * ref.abs().max()


# FullRow: one wavefront holds a row, so with several wavefronts the reduce stays inside one.
# A single 64-thread block is also in-wave.
@tilelang.testing.requires_rocm
@pytest.mark.parametrize(("threads", "M", "N"), [(64, 64, 64), (256, 128, 64)])
def test_in_wave_reduce_has_no_workspace(threads, M, N):
    _check_no_workspace(threads, M, N)


# 256 threads and 64 rows give one wavefront per 16 rows only with 64 lanes per wavefront.
# With 32 lanes a row spans two wavefronts and the reduce needs the workspace.
@tilelang.testing.requires_cdna
def test_in_wave_reduce_has_no_workspace_wave64():
    _check_no_workspace(256, 64, 64)


_REDUCERS = {
    "sum": T.reduce_sum,
    "max": T.reduce_max,
    "min": T.reduce_min,
}


def _make_fragment_reduce_program(operation, dtype, width, *, scale=1, batch=1):
    rows = 4
    threads = width * scale
    reduce_fn = _REDUCERS[operation]

    @T.prim_func
    def main(
        inputs: T.Tensor((rows, width, scale), dtype),
        outputs: T.Tensor((rows, scale), dtype),
    ):
        with T.Kernel(1, threads=threads):
            source = T.alloc_fragment((rows, width, scale), dtype)
            result = T.alloc_fragment((rows, scale), dtype)
            T.annotate_layout(
                {
                    source: T.Fragment(
                        source.shape,
                        forward_fn=lambda row, col, sub: (col * scale + sub, row),
                    ),
                    result: T.Fragment(
                        result.shape,
                        forward_fn=lambda row, sub, rep: (rep * scale + sub, row),
                        replicate=width,
                    ),
                }
            )
            for row, col, sub in T.Parallel(rows, width, scale):
                source[row, col, sub] = inputs[row, col, sub]
            reduce_fn(source, result, dim=1, clear=True, batch=batch)
            for row, sub in T.Parallel(rows, scale):
                outputs[row, sub] = result[row, sub]

    return main


def _count_hip_sync_and_lds_writes(program, mcpu: str) -> tuple[int, int]:
    if tvm.get_global_func("target.build.tilelang_hip_without_compile", allow_missing=True) is None:
        pytest.skip("TileLang HIP codegen is not enabled")

    target = tvm.target.Target({"kind": "hip", "mcpu": mcpu})
    with tvm.transform.PassContext(), target:
        artifact = tilelang.lower(program, target=target, enable_device_compile=False)

    assert "tl::AllReduce<" in artifact.kernel_source
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.cc")
        asm_path = os.path.join(tmpdir, "kernel.s")
        with open(src_path, "w", encoding="utf-8") as src_file:
            src_file.write(artifact.kernel_source)
        cmd = [
            find_hipcc(),
            "-O3",
            "-S",
            "--cuda-device-only",
            f"--offload-arch={mcpu}",
            "-std=c++17",
            f"-I{TILELANG_TEMPLATE_PATH}",
            "-x",
            "hip",
            src_path,
            "-o",
            asm_path,
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        with open(asm_path, encoding="utf-8") as asm_file:
            asm_text = asm_file.read()

    barriers = len(re.findall(r"^\s*s_barrier\b", asm_text, re.MULTILINE))
    lds_writes = len(re.findall(r"^\s*ds_(?:write|store)\w*\b", asm_text, re.MULTILINE))
    return barriers, lds_writes


@tilelang.testing.requires_rocm
@pytest.mark.parametrize(
    ("mcpu", "base_width", "width", "scale", "batch"),
    [
        # Wave32 (RDNA3): any reduction spanning >32 threads uses a single LDS round.
        ("gfx1100", 64, 128, 1, 1),
        ("gfx1100", 64, 256, 1, 1),
        ("gfx1100", 64, 512, 1, 1),
        ("gfx1100", 64, 64, 4, 1),
        ("gfx1100", 64, 16, 16, 1),
        ("gfx1100", 64, 16, 32, 1),
        ("gfx1100", 64, 128, 1, 2),
        ("gfx1100", 64, 64, 4, 2),
        # Wave64 (CDNA3): 64 threads stay in-wave (0 barriers); >64 threads use a single LDS round.
        ("gfx942", 128, 256, 1, 1),
        ("gfx942", 128, 512, 1, 1),
        ("gfx942", 128, 64, 4, 1),
        ("gfx942", 128, 16, 32, 1),
        ("gfx942", 128, 16, 64, 1),
        ("gfx942", 128, 256, 1, 2),
        ("gfx942", 128, 64, 4, 2),
    ],
)
def test_cross_wave_allreduce_single_lds_round_asm(mcpu, base_width, width, scale, batch):
    if mcpu == "gfx942" and width == 256 and scale == 1 and batch == 1:
        assert _count_hip_sync_and_lds_writes(_make_fragment_reduce_program("max", "float32", 64), mcpu) == (0, 0)

    base_barriers, base_lds_writes = _count_hip_sync_and_lds_writes(
        _make_fragment_reduce_program("max", "float32", base_width, scale=1, batch=batch),
        mcpu,
    )
    barriers, lds_writes = _count_hip_sync_and_lds_writes(
        _make_fragment_reduce_program("max", "float32", width, scale=scale, batch=batch),
        mcpu,
    )
    assert base_barriers > 0 and base_lds_writes > 0
    assert barriers == base_barriers
    assert lds_writes == base_lds_writes


@tilelang.testing.requires_rocm
@pytest.mark.parametrize(
    ("operation", "dtype", "width", "scale", "batch"),
    [
        ("sum", "int32", 64, 1, 1),
        ("sum", "int32", 128, 1, 1),
        ("max", "float32", 256, 1, 1),
        ("max", "bfloat16", 128, 1, 1),
        ("sum", "bfloat16", 128, 1, 1),
        ("sum", "int32", 64, 4, 1),
        ("sum", "int32", 16, 16, 1),
        ("sum", "int32", 16, 32, 1),
        ("sum", "int32", 16, 64, 1),
        ("sum", "int32", 128, 1, 2),
        ("sum", "int32", 64, 4, 2),
    ],
)
def test_cross_wave_allreduce_layouts_runtime(operation, dtype, width, scale, batch):
    torch_dtype = getattr(torch, dtype)
    program = _make_fragment_reduce_program(operation, dtype, width, scale=scale, batch=batch)
    compiled = tilelang.compile(program, out_idx=-1, target="hip")

    if torch_dtype == torch.int32:
        inputs = torch.arange(4 * width * scale, dtype=torch.int32, device="cuda").reshape(4, width, scale)
        expected = inputs.sum(dim=1).to(torch.int32)
        torch.testing.assert_close(compiled(inputs), expected, rtol=0, atol=0)
    else:
        generator = torch.Generator(device="cpu").manual_seed(0)
        inputs = torch.rand((4, width, scale), generator=generator, dtype=torch.float32).to(device="cuda", dtype=torch_dtype)
        actual = compiled(inputs)
        if operation == "sum":
            expected = inputs.float().sum(dim=1).to(torch_dtype)
            tol = 2e-2 if torch_dtype == torch.bfloat16 else 1e-4
            torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        else:
            expected = inputs.amax(dim=1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@tilelang.testing.requires_rocm
def test_scalar_allreduce_respects_thread_offset():
    """Scalar AllReduce::run must index red_buf by (threadIdx.x - thread_offset)."""

    @tilelang.jit(
        out_idx=[-2, -1],
        target="hip",
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
    )
    def make_kernel():
        @T.prim_func
        def main(
            inputs: T.Tensor((128,), T.int32),
            out: T.Tensor((128,), T.int32),
            canary_out: T.Tensor((128,), T.int32),
        ):
            with T.Kernel(1, threads=256):
                tx = T.get_thread_binding()
                smem = T.alloc_shared((256,), T.int32)
                smem[tx] = 777
                T.sync_threads()
                if tx >= 64 and tx < 192:
                    rel = tx - 64
                    reduced = T.call_extern(
                        "int32",
                        "tl::AllReduce<tl::SumOp, 128, 1, 64>::run",
                        inputs[rel],
                        T.address_of(smem[0]),
                    )
                    T.sync_threads()
                    out[rel] = reduced
                    canary_out[rel] = smem[128 + rel]

        return main

    kernel = make_kernel()
    inputs = torch.arange(1, 129, dtype=torch.int32, device="cuda")
    out, canary = kernel(inputs)
    torch.cuda.synchronize()

    expected_sum = torch.full((128,), int(inputs.sum().item()), dtype=torch.int32, device="cuda")
    expected_canary = torch.full((128,), 777, dtype=torch.int32, device="cuda")
    torch.testing.assert_close(out, expected_sum, rtol=0, atol=0)
    torch.testing.assert_close(canary, expected_canary, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
