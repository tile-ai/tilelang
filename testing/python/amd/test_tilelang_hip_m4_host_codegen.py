"""Host-runnable ROCm/HIP codegen, lowering, and stub ABI tests."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest
import tvm_tirx as tvm
from tvm_tirx import ir

import tilelang
import tilelang.language as T
import tilelang.testing

pytestmark = pytest.mark.skipif(
    not tilelang.testing.rocm_backend_compiled(),
    reason="Requires the ROCm backend to be built",
)

_HIP_TARGET_CDNA = {"kind": "hip", "mcpu": "gfx942"}
_HIP_TARGET_RDNA = {"kind": "hip", "mcpu": "gfx1200"}


def test_hip_sync_grid_sets_cooperative_launch_attrs():
    @T.prim_func
    def sync_grid_kern(A: T.Tensor((64,), T.float32)):
        with T.Kernel(2, threads=64):
            tx = T.thread_binding(64, "threadIdx.x")
            T.sync_grid()
            A[tx] = T.float32(tx)

    artifact = tilelang.lower(sync_grid_kern, target=_HIP_TARGET_CDNA)
    dev_fn = next(iter(artifact.device_mod.functions.values()))
    launch_params = [str(x) for x in dev_fn.attrs["tirx.kernel_launch_params"]]
    assert "tirx.use_cooperative_launch" in launch_params
    assert bool(dev_fn.attrs["use_cooperative_groups"]) is True
    assert "cooperative_groups::this_grid().sync();" in artifact.kernel_source
    assert "#include <hip/hip_cooperative_groups.h>" in artifact.kernel_source


@pytest.mark.parametrize(("target", "nthreads"), [(_HIP_TARGET_CDNA, 64), (_HIP_TARGET_RDNA, 32)])
def test_hip_lower_thread_allreduce_warp_codegen(target, nthreads):
    @T.prim_func
    def allreduce_kern(A: T.Tensor((nthreads,), T.float32), B: T.Tensor((1,), T.float32)):
        with T.Kernel(1, threads=nthreads):
            tx = T.thread_binding(nthreads, "threadIdx.x")
            v = T.alloc_local((1,), T.float32)
            r = T.alloc_local((1,), T.float32)
            v[0] = A[tx]
            T.gpu_thread_allreduce(
                T.Lambda([T.float32, T.float32], lambda x, y: (x + y,)),
                (T.float32(0),),
                (v[0],),
                T.bool(True),
                (r[0],),
                (tx,),
            )
            if tx == 0:
                B[0] = r[0]

    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_DISABLE_BUFFER_INIT_CHECK: True}):
        artifact = tilelang.lower(allreduce_kern, target=target)
    src = artifact.kernel_source
    assert "uint mask[" not in src, f"32-bit mask truncates wave64:\n{src}"
    assert "uint64_t mask[1];" in src
    assert "((unsigned long long)__ballot(1))" in src
    assert f"__shfl_down(red_buf0[0], {nthreads // 2}, {nthreads})" in src
    assert f"__shfl(red_buf0[0], 0, {nthreads})" in src
    assert "__shfl_down_sync(" not in src


def test_hip_direct_warp_intrinsics_codegen(tmp_path):
    @T.prim_func
    def direct_shfl_kern(A: T.Tensor((64,), T.float32)):
        with T.Kernel(1, threads=64):
            tx = T.thread_binding(64, "threadIdx.x")
            mask = T.call_intrin("uint64", ir.Op.get("tirx.gpu_warp_activemask"))
            v1 = T.call_intrin("float32", ir.Op.get("tirx.gpu_warp_shuffle_down"), mask, A[tx], 1, 64, 64)
            v2 = T.call_intrin("float32", ir.Op.get("tirx.gpu_warp_shuffle_up"), mask, v1, 1, 64, 64)
            v3 = T.call_intrin("float32", ir.Op.get("tirx.gpu_warp_shuffle"), 0, v2, 0, 64, 64)
            A[tx] = v3

    artifact = tilelang.lower(direct_shfl_kern, target=_HIP_TARGET_CDNA)
    src = artifact.kernel_source
    assert "uint64_t mask = ((unsigned long long)__ballot(1));" in src
    assert "__shfl_down(" in src
    assert "__shfl_up(" in src
    assert "__shfl(" in src
    assert "_sync(" not in src

    gxx = shutil.which("g++")
    hip_headers = Path(__file__).resolve().parents[3] / "3rdparty" / "hip-headers" / "include"
    if gxx and hip_headers.is_dir():
        probe_cpp = tmp_path / "warp_syntax.cpp"
        probe_cpp.write_text(
            textwrap.dedent(
                """\
                #include <cstdint>
                #define __device__
                #define __host__
                #define __forceinline__ inline
                #define MAYBE_UNDEF
                #define __HIPCC_RTC__
                typedef unsigned int __hip_uint32_t;
                typedef unsigned long long __hip_uint64_t;
                int __ockl_wfall_i32(int);
                int __ockl_wfany_i32(int);
                unsigned long long int __builtin_amdgcn_ballot_w64(int);
                int __builtin_amdgcn_ds_bpermute(int, int);
                int __builtin_amdgcn_ds_permute(int, int);
                int __builtin_amdgcn_ds_swizzle(int, int);
                int __builtin_amdgcn_mov_dpp(int, int, int, int, bool);
                int __builtin_amdgcn_wavefrontsize();
                unsigned int __builtin_amdgcn_mbcnt_lo(unsigned int, unsigned int);
                unsigned int __builtin_amdgcn_mbcnt_hi(unsigned int, unsigned int);
                #include "hip/amd_detail/amd_warp_functions.h"
                void check_warp(float x) {
                    uint64_t mask[1];
                    mask[0] = ((unsigned long long)__ballot(1));
                    float a = __shfl_down(x, 32, 64);
                    float b = __shfl_up(a, 1, 64);
                    float c = __shfl(b, 0, 64);
                    (void)mask;
                    (void)c;
                }
                """
            )
        )
        res = subprocess.run(
            [gxx, "-std=c++17", "-fsyntax-only", f"-I{hip_headers}", str(probe_cpp)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stdout + res.stderr


def test_hip_vectorized_fp8_and_e8m0_cast_codegen():
    @T.prim_func
    def vec_fp8_cast_kern(
        A_bf16: T.Tensor((4,), T.bfloat16),
        A_fp16: T.Tensor((16,), T.float16),
        A_i32: T.Tensor((4,), T.int32),
        B_e4: T.Tensor((12,), T.float8_e4m3fn),
        B_e8_2: T.Tensor((2,), T.float8_e8m0fnu),
        B_e8_4: T.Tensor((4,), T.float8_e8m0fnu),
        B_e8_8: T.Tensor((8,), T.float8_e8m0fnu),
        B_e8_16: T.Tensor((16,), T.float8_e8m0fnu),
    ):
        with T.Kernel(1, threads=64):
            for i in T.vectorized(4):
                B_e4[i] = T.Cast(T.float8_e4m3fn, A_bf16[i])
                B_e4[i + 4] = T.Cast(T.float8_e4m3fn, A_fp16[i])
                B_e4[i + 8] = T.Cast(T.float8_e4m3fn, A_i32[i])
                B_e8_4[i] = T.Cast(T.float8_e8m0fnu, A_fp16[i])
            for i in T.vectorized(2):
                B_e8_2[i] = T.Cast(T.float8_e8m0fnu, A_fp16[i])
            for i in T.vectorized(8):
                B_e8_8[i] = T.Cast(T.float8_e8m0fnu, A_fp16[i])
            for i in T.vectorized(16):
                B_e8_16[i] = T.Cast(T.float8_e8m0fnu, A_fp16[i])

    artifact = tilelang.lower(vec_fp8_cast_kern, target=_HIP_TARGET_CDNA)
    src = artifact.kernel_source
    assert "fp8_e4_t((float)(" in src
    assert "fp8_e8_t((float)(" in src
    assert "(fp8_e4_t)(" not in src
    assert "(fp8_e8_t)(" not in src
    for vec_ty in ("fp8_e8_2_t", "fp8_e8_4_t", "fp8_e8_8_t"):
        assert vec_ty in src


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Uses Linux LD_PRELOAD mock driver")
def test_hip_rocm_module_abi_packing_and_coop_launch(tmp_path):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available to compile mock HIP driver")

    mock_c = tmp_path / "mock_hip.c"
    mock_so = tmp_path / "libmock_hip.so"
    mock_c.write_text(
        textwrap.dedent(
            """\
            #include <stdio.h>
            #include <stdint.h>
            typedef int hipError_t;
            typedef void* hipModule_t;
            typedef void* hipFunction_t;
            typedef void* hipStream_t;
            static int g_mod = 1;
            static int g_fn = 2;
            const char* hipGetErrorName(hipError_t e) { return e == 0 ? "hipSuccess" : "hipErrorUnknown"; }
            const char* hipGetErrorString(hipError_t e) { return e == 0 ? "no error" : "unknown"; }
            hipError_t hipGetDevice(int* dev) { if (dev) *dev = 0; return 0; }
            hipError_t hipSetDevice(int dev) { (void)dev; return 0; }
            hipError_t hipGetDeviceCount(int* cnt) { if (cnt) *cnt = 1; return 0; }
            hipError_t hipModuleLoadData(hipModule_t* m, const void* p) { (void)p; *m = &g_mod; return 0; }
            hipError_t hipModuleUnload(hipModule_t m) { (void)m; return 0; }
            hipError_t hipModuleGetFunction(hipFunction_t* f, hipModule_t m, const char* n) {
                (void)m; (void)n; *f = &g_fn; return 0;
            }
            hipError_t hipPeekAtLastError(void) { return 0; }
            hipError_t hipGetLastError(void) { return 0; }
            hipError_t hipModuleLaunchKernel(hipFunction_t f,
                                             unsigned int gx, unsigned int gy, unsigned int gz,
                                             unsigned int bx, unsigned int by, unsigned int bz,
                                             unsigned int smem, hipStream_t s,
                                             void** kp, void** extra) {
                (void)f; (void)s; (void)kp;
                const uint8_t* buf = NULL;
                size_t sz = 0;
                if (extra) {
                    for (int i = 0; extra[i] != NULL; ) {
                        uintptr_t tag = (uintptr_t)extra[i];
                        if (tag == 1) { buf = (const uint8_t*)extra[i + 1]; i += 2; }
                        else if (tag == 2) { sz = *(const size_t*)extra[i + 1]; i += 2; }
                        else { break; }
                    }
                }
                printf("LAUNCH:%u,%u,%u:%u,%u,%u:%u:", gx, gy, gz, bx, by, bz, smem);
                for (size_t i = 0; i < sz; ++i) printf("%02x", buf[i]);
                printf("\\n");
                fflush(stdout);
                return 0;
            }
            hipError_t hipModuleLaunchCooperativeKernel(hipFunction_t f,
                                                        unsigned int gx, unsigned int gy, unsigned int gz,
                                                        unsigned int bx, unsigned int by, unsigned int bz,
                                                        unsigned int smem, hipStream_t s,
                                                        void** kp) {
                (void)f; (void)s;
                printf("COOP:%u,%u,%u:%u,%u,%u:%u:b=%u,h=%04x\\n",
                       gx, gy, gz, bx, by, bz, smem,
                       *(const uint8_t*)kp[1], *(const uint16_t*)kp[2]);
                fflush(stdout);
                return 0;
            }
            """
        )
    )
    comp = subprocess.run([gcc, "-shared", "-fPIC", "-O2", str(mock_c), "-o", str(mock_so)], capture_output=True, text=True)
    assert comp.returncode == 0, comp.stdout + comp.stderr

    probe_py = tmp_path / "abi_probe.py"
    probe_py.write_text(
        textwrap.dedent(
            """\
            import torch
            import tvm_ffi
            import tilelang
            import tilelang.language as T

            @tvm_ffi.register_global_func("tilelang_callback_hip_compile", override=True)
            def mock_hip_compile(code, target, config):
                return b"\\x7fELF_MOCK_HSACO"

            target = {"kind": "hip", "mcpu": "gfx942"}
            arr = torch.zeros(64, dtype=torch.float32)

            @T.prim_func
            def fp16_kern(A: T.Tensor((64,), T.float32), count: T.int32, s1: T.float16, s2: T.float16):
                with T.Kernel(1, threads=64):
                    tx = T.thread_binding(64, "threadIdx.x")
                    A[tx] = T.Cast(T.float32, s1) + T.Cast(T.float32, s2) + T.Cast(T.float32, count)

            art = tilelang.lower(fp16_kern, target=target)
            mod = tvm_ffi.get_global_func("target.build.tilelang_hip")(art.device_mod, art.target)
            mod.get_function("fp16_kern_kernel")(arr, 42, 1.5, 2.0, 1, 64, 1, 1)

            @T.prim_func
            def bf16_kern(A: T.Tensor((64,), T.float32), s1: T.bfloat16, s2: T.bfloat16):
                with T.Kernel(1, threads=64):
                    tx = T.thread_binding(64, "threadIdx.x")
                    A[tx] = T.Cast(T.float32, s1) + T.Cast(T.float32, s2)

            art = tilelang.lower(bf16_kern, target=target)
            mod = tvm_ffi.get_global_func("target.build.tilelang_hip")(art.device_mod, art.target)
            mod.get_function("bf16_kern_kernel")(arr, 1.5, -3.25, 1, 64, 1, 1)

            @T.prim_func
            def mixed_kern(A: T.Tensor((64,), T.float32), f64: T.float64, flag: T.bool, i16: T.int16, i64: T.int64, u8: T.uint8):
                with T.Kernel(2, threads=64):
                    tx = T.thread_binding(64, "threadIdx.x")
                    if flag:
                        A[tx] = T.Cast(T.float32, f64) + T.Cast(T.float32, i16) + T.Cast(T.float32, i64) + T.Cast(T.float32, u8)

            art = tilelang.lower(mixed_kern, target=target)
            mod = tvm_ffi.get_global_func("target.build.tilelang_hip")(art.device_mod, art.target)
            mod.get_function("mixed_kern_kernel")(arr, 3.25, True, 0x1234, 0x1122334455667788, 0xAB, 2, 64, 1, 1)

            @T.prim_func
            def coop_kern(A: T.Tensor((64,), T.float32), flag: T.bool, s: T.float16):
                with T.Kernel(2, threads=64):
                    tx = T.thread_binding(64, "threadIdx.x")
                    if flag:
                        A[tx] = T.Cast(T.float32, s)
                    T.sync_grid()

            art = tilelang.lower(coop_kern, target=target)
            mod = tvm_ffi.get_global_func("target.build.tilelang_hip")(art.device_mod, art.target)
            mod.get_function("coop_kern_kernel")(arr, True, 1.5, 2, 64, 1, 1)
            """
        )
    )
    env = os.environ.copy()
    env["LD_PRELOAD"] = f"{mock_so}:{env['LD_PRELOAD']}" if env.get("LD_PRELOAD") else str(mock_so)
    res = subprocess.run([sys.executable, str(probe_py)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr

    lines = [line for line in res.stdout.splitlines() if line.startswith(("LAUNCH:", "COOP:"))]
    assert len(lines) == 4, res.stdout

    # fp16_kern: ptr(8) + i32(4) + fp16(2) + fp16(2) = 16 bytes
    fp16_hex = lines[0].split(":")[-1]
    assert len(fp16_hex) == 32
    assert fp16_hex[16:] == "2a000000" + "003e" + "0040"

    # bf16_kern: ptr(8) + bf16(2) + bf16(2) = 12 bytes
    bf16_hex = lines[1].split(":")[-1]
    assert len(bf16_hex) == 24
    assert bf16_hex[16:] == "c03f" + "50c0"

    # mixed_kern: ptr(8) + f64(8) + bool(1) + pad(1) + i16(2) + pad(4) + i64(8) + u8(1) = 33 bytes
    mixed_hex = lines[2].split(":")[-1]
    assert len(mixed_hex) == 66
    assert mixed_hex[16:] == "0000000000000a40" + "01" + "00" + "3412" + "00000000" + "8877665544332211" + "ab"

    # coop_kern: launched cooperatively with bool=1 and fp16=0x3e00
    assert lines[3] == "COOP:2,1,1:64,1,1:0:b=1,h=3e00"


if __name__ == "__main__":
    tilelang.testing.main()
