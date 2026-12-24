import ctypes
import glob
import os
import re
import subprocess
import tempfile

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.contrib.hipcc import find_hipcc
from tilelang.env import TILELANG_TEMPLATE_PATH


def _shift_lane(lane: int, delta: int, width: int = 32) -> int:
    base = lane & ~(width - 1)
    shifted = lane + delta
    return shifted if base <= shifted < base + width else lane


SHFL_OPS = (
    ("__shfl", lambda lane: 31),
    ("__shfl_xor", lambda lane: lane ^ 1),
    ("__shfl_down", lambda lane: _shift_lane(lane, 1, 32)),
    ("__shfl_up", lambda lane: _shift_lane(lane, -1, 32)),
    ("__shfl", lambda lane: 0),
    ("__shfl_xor", lambda lane: lane ^ 2),
    ("__shfl_down", lambda lane: _shift_lane(lane, 2, 32)),
    ("__shfl_up", lambda lane: _shift_lane(lane, -2, 32)),
)

# 32 distinct 16-bit patterns covering +0.0, -0.0, +/-inf, signaling NaNs,
# quiet NaNs, subnormals, and normal finite encodings for both FP16 and BF16.
RAW_16BIT_PATTERNS = {
    "float16": (
        0x0000,
        0x8000,
        0x7C00,
        0xFC00,
        0x7C01,  # signaling NaN (would be quieted to 0x7E01 by float round-trip)
        0xFC01,  # negative signaling NaN
        0x7DFF,
        0x7E01,
        0xFE01,
        0x0001,
        0x8001,
        0x03FF,
        0x83FF,
        0x0400,
        0x8400,
        0x3C00,
        0xBC00,
        0x4000,
        0xC000,
        0x4200,
        0xC200,
        0x4400,
        0xC400,
        0x4800,
        0xC800,
        0x5000,
        0xD000,
        0x5555,
        0xD555,
        0x6AAA,
        0xEAAA,
        0x7BFF,
    ),
    "bfloat16": (
        0x0000,
        0x8000,
        0x7F80,
        0xFF80,
        0x7F81,  # signaling NaN (would be quieted to 0x7FC1 by float round-trip)
        0xFF81,  # negative signaling NaN
        0x7FBF,
        0x7FC1,
        0xFFC1,
        0x0001,
        0x8001,
        0x007F,
        0x807F,
        0x0080,
        0x8080,
        0x3F80,
        0xBF80,
        0x4000,
        0xC000,
        0x4040,
        0xC040,
        0x4080,
        0xC080,
        0x4100,
        0xC100,
        0x4200,
        0xC200,
        0x5555,
        0xD555,
        0x6AAA,
        0xEAAA,
        0x7F7F,
    ),
}


def _shfl_all_ops_kernel(dtype):
    @T.prim_func
    def main(
        A: T.Tensor((32,), dtype),
        B: T.Tensor((len(SHFL_OPS), 32), dtype),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            bcast = T.shfl_sync(A[tx], 31)
            swapped = T.shfl_xor(A[tx], 1)
            down = T.shfl_down(A[tx], 1)
            up = T.shfl_up(A[tx], 1)
            B[0, tx] = bcast
            B[1, tx] = swapped
            B[2, tx] = down
            B[3, tx] = up
            B[4, tx] = T.shfl_sync(A[tx], 0)
            B[5, tx] = T.shfl_xor(A[tx], 2)
            B[6, tx] = T.shfl_down(A[tx], 2)
            B[7, tx] = T.shfl_up(A[tx], 2)

    return main


def _warp_reduce_kernel(reduce_op: str, dtype):
    @T.prim_func
    def main(
        A: T.Tensor((32,), dtype),
        B: T.Tensor((32,), dtype),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            local_val = T.alloc_local([1], dtype)
            local_val[0] = A[tx]
            if reduce_op == "sum":
                B[tx] = T.warp_reduce_sum(local_val[0])
            elif reduce_op == "max":
                B[tx] = T.warp_reduce_max(local_val[0])
            elif reduce_op == "min":
                B[tx] = T.warp_reduce_min(local_val[0])
            else:
                raise ValueError(f"Unsupported reduce_op: {reduce_op}")

    return main


def _load_hip_runtime():
    _ = torch.zeros(1, device="cuda")
    candidates = []
    hipcc_path = find_hipcc()
    site_root = os.path.dirname(os.path.dirname(os.path.dirname(hipcc_path)))
    candidates.extend(sorted(glob.glob(os.path.join(site_root, "_rocm_sdk_core/lib/libamdhip64.so*"))))
    rocm_path = os.environ.get("ROCM_PATH")
    if rocm_path:
        candidates.extend(sorted(glob.glob(os.path.join(rocm_path, "lib/libamdhip64.so*"))))
    candidates.extend(["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"])

    last_err = None
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError as err:
            last_err = err
    raise RuntimeError(f"Unable to load libamdhip64.so: {last_err}")


def _get_current_gfx_arch() -> str:
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    arch = arch.split(":")[0].strip()
    assert arch.startswith("gfx"), f"Unexpected ROCm gcnArchName: {arch!r}"
    return arch


def _launch_hsaco(hsaco_path: str, symbol: str, block_x: int, ptrs: list[int]) -> None:
    hip = _load_hip_runtime()
    mod = ctypes.c_void_p()
    fun = ctypes.c_void_p()
    rc = hip.hipModuleLoad(ctypes.byref(mod), hsaco_path.encode())
    assert rc == 0, f"hipModuleLoad failed with status {rc}"
    try:
        rc = hip.hipModuleGetFunction(ctypes.byref(fun), mod, symbol.encode())
        assert rc == 0, f"hipModuleGetFunction({symbol}) failed with status {rc}"
        arg_array = (ctypes.c_uint64 * len(ptrs))(*ptrs)
        arg_size = ctypes.c_size_t(ctypes.sizeof(arg_array))
        extra = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(1),  # HIP_LAUNCH_PARAM_BUFFER_POINTER
            ctypes.cast(ctypes.byref(arg_array), ctypes.c_void_p),
            ctypes.c_void_p(2),  # HIP_LAUNCH_PARAM_BUFFER_SIZE
            ctypes.cast(ctypes.byref(arg_size), ctypes.c_void_p),
            ctypes.c_void_p(3),  # HIP_LAUNCH_PARAM_END
        )
        rc = hip.hipModuleLaunchKernel(
            fun,
            1,
            1,
            1,
            block_x,
            1,
            1,
            0,
            ctypes.c_void_p(0),
            None,
            extra,
        )
        assert rc == 0, f"hipModuleLaunchKernel({symbol}) failed with status {rc}"
        torch.cuda.synchronize()
    finally:
        hip.hipModuleUnload(mod)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_hip_shfl_16bit_bit_exact(dtype_name: str):
    tl_dtype = getattr(T, dtype_name)
    torch_dtype = getattr(torch, dtype_name)
    kernel = tilelang.compile(_shfl_all_ops_kernel(tl_dtype), target="hip")
    source = kernel.get_kernel_source()
    body = source[source.rindex("__global__") :]
    for builtin in ("__shfl", "__shfl_xor", "__shfl_down", "__shfl_up"):
        assert len(re.findall(rf"\b{builtin}\(", body)) == 2

    patterns = RAW_16BIT_PATTERNS[dtype_name]
    signed_i16 = [p - 0x10000 if p >= 0x8000 else p for p in patterns]
    a = torch.tensor(signed_i16, device="cuda", dtype=torch.int16).view(torch_dtype)
    b = torch.empty((len(SHFL_OPS), 32), device="cuda", dtype=torch_dtype)
    kernel(a, b)

    got_u16 = b.view(torch.int16).cpu().to(torch.int32) & 0xFFFF
    for row, (builtin, src_lane) in enumerate(SHFL_OPS):
        expected_u16 = torch.tensor([patterns[src_lane(lane)] for lane in range(32)], dtype=torch.int32)
        assert torch.equal(got_u16[row], expected_u16), (
            f"{builtin} on {dtype_name} altered bits at row {row}: "
            f"got {[hex(x) for x in got_u16[row].tolist()]}, "
            f"expected {[hex(x) for x in expected_u16.tolist()]}"
        )


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype_name,step", [("float16", 2**-5), ("bfloat16", 2**-4)])
@pytest.mark.parametrize("reduce_op", ["sum", "max", "min"])
def test_hip_warp_reduce_16bit(dtype_name: str, step: float, reduce_op: str):
    tl_dtype = getattr(T, dtype_name)
    torch_dtype = getattr(torch, dtype_name)
    values = (0.5 + torch.arange(1, 33, device="cuda", dtype=torch.float32) * step).to(torch_dtype)
    out = torch.empty_like(values)
    kernel = tilelang.compile(_warp_reduce_kernel(reduce_op, tl_dtype), target="hip")
    kernel(values, out)

    if reduce_op == "sum":
        ref = torch.full_like(values, values.float().sum().to(torch_dtype))
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    else:
        reduced = values.max() if reduce_op == "max" else values.min()
        ref = torch.full_like(values, reduced)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("arch", ["gfx1100", "gfx942"])
def test_hip_shfl_overloads_return_types_and_no_fp32_cvt_asm(arch: str):
    source = r"""
#include <type_traits>
#include <utility>
#include <tl_templates/hip/common.h>
#include <tl_templates/hip/hip_fp8.h>

#define TL_ASSERT_HIP_SHFL_TYPES(TYPE)                                          \
  static_assert(std::is_same_v<decltype(__shfl(std::declval<TYPE>(), 0)),       \
                               TYPE>);                                          \
  static_assert(std::is_same_v<decltype(__shfl(std::declval<TYPE>(), 0, 16)),   \
                               TYPE>);                                          \
  static_assert(std::is_same_v<decltype(__shfl_xor(std::declval<TYPE>(), 1)),   \
                               TYPE>);                                          \
  static_assert(std::is_same_v<                                                 \
                decltype(__shfl_xor(std::declval<TYPE>(), 1, 16)), TYPE>);      \
  static_assert(std::is_same_v<decltype(__shfl_down(std::declval<TYPE>(), 1)),  \
                               TYPE>);                                          \
  static_assert(std::is_same_v<                                                 \
                decltype(__shfl_down(std::declval<TYPE>(), 1, 16)), TYPE>);     \
  static_assert(std::is_same_v<decltype(__shfl_up(std::declval<TYPE>(), 1)),    \
                               TYPE>);                                          \
  static_assert(std::is_same_v<                                                 \
                decltype(__shfl_up(std::declval<TYPE>(), 1, 16)), TYPE>);       \
  static_assert(std::is_same_v<decltype(tl::shfl(std::declval<TYPE>(), 0)),     \
                               TYPE>);                                          \
  static_assert(std::is_same_v<decltype(tl::shfl(std::declval<TYPE>(), 0, 16)), \
                               TYPE>);                                          \
  static_assert(std::is_same_v<decltype(tl::shfl_xor(std::declval<TYPE>(), 1)), \
                               TYPE>);                                          \
  static_assert(std::is_same_v<                                                 \
                decltype(tl::shfl_xor(std::declval<TYPE>(), 1, 16)), TYPE>);    \
  static_assert(std::is_same_v<                                                 \
                decltype(tl::shfl_down(std::declval<TYPE>(), 1)), TYPE>);       \
  static_assert(std::is_same_v<                                                 \
                decltype(tl::shfl_down(std::declval<TYPE>(), 1, 16)), TYPE>);   \
  static_assert(std::is_same_v<decltype(tl::shfl_up(std::declval<TYPE>(), 1)),  \
                               TYPE>);                                          \
  static_assert(std::is_same_v<                                                 \
                decltype(tl::shfl_up(std::declval<TYPE>(), 1, 16)), TYPE>)

TL_ASSERT_HIP_SHFL_TYPES(int);
TL_ASSERT_HIP_SHFL_TYPES(float);
TL_ASSERT_HIP_SHFL_TYPES(double);
TL_ASSERT_HIP_SHFL_TYPES(half_t);
TL_ASSERT_HIP_SHFL_TYPES(bfloat16_t);
TL_ASSERT_HIP_SHFL_TYPES(uint1);
TL_ASSERT_HIP_SHFL_TYPES(float2);
TL_ASSERT_HIP_SHFL_TYPES(fp8_e4_t);
TL_ASSERT_HIP_SHFL_TYPES(fp8_e5_t);

#undef TL_ASSERT_HIP_SHFL_TYPES

extern "C" __global__ void shfl_16bit_asm_kernel(
    const half_t* __restrict__ h_in,
    half_t* __restrict__ h_out,
    const bfloat16_t* __restrict__ bf_in,
    bfloat16_t* __restrict__ bf_out) {
  int tid = threadIdx.x;
  h_out[tid] = tl::shfl_xor(h_in[tid], 1, 16);
  bf_out[tid] = tl::shfl_down(bf_in[tid], 2, 16);
}
"""
    hipcc_bin = find_hipcc()
    with tempfile.TemporaryDirectory() as tmpdir:
        hip_path = os.path.join(tmpdir, "shfl_check.hip")
        asm_path = os.path.join(tmpdir, "shfl_check.s")
        with open(hip_path, "w", encoding="utf-8") as f:
            f.write(source)
        subprocess.run(
            [
                hipcc_bin,
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Werror",
                f"-I{TILELANG_TEMPLATE_PATH}",
                "--genco",
                f"--offload-arch={arch}",
                "-S",
                hip_path,
                "-o",
                asm_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with open(asm_path, encoding="utf-8") as f:
            asm = f.read()

    assert "v_cvt_f32_f16" not in asm
    assert "v_cvt_f16_f32" not in asm


@tilelang.testing.requires_rocm
def test_hip_tl_shfl_carriers_and_shared_reduce_warp_runtime():
    source = r"""
#include <tl_templates/hip/common.h>
#include <tl_templates/hip/reduce.h>

extern "C" __global__ void carrier_shfl_kernel(
    const uint32_t* __restrict__ u1_in,
    uint32_t* __restrict__ u1_out,
    const float2* __restrict__ f2_in,
    float2* __restrict__ f2_out) {
  const int tid = threadIdx.x;
  uint1 u = uint1{u1_in[tid]};
  // Sub-warp width=8 shuffle across 4 independent 8-lane groups.
  uint1 u_xor = tl::shfl_xor(u, 3, 8);
  uint1 u_down = tl::shfl_down(u, 2, 8);
  uint1 u_up = tl::shfl_up(u, 1, 8);
  uint1 u_bcast = tl::shfl(u, 5, 8);
  u1_out[0 * 32 + tid] = u_xor.x;
  u1_out[1 * 32 + tid] = u_down.x;
  u1_out[2 * 32 + tid] = u_up.x;
  u1_out[3 * 32 + tid] = u_bcast.x;

  float2 f = f2_in[tid];
  f2_out[0 * 32 + tid] = tl::shfl_xor(f, 4, 16);
  f2_out[1 * 32 + tid] = tl::shfl_down(f, 3, 16);
  f2_out[2 * 32 + tid] = tl::shfl_up(f, 2, 16);
  f2_out[3 * 32 + tid] = tl::shfl(f, 7, 16);
}

extern "C" __global__ void shared_reduce_warp_kernel(
    const float* __restrict__ f_src,
    float* __restrict__ f_dst,
    const half_t* __restrict__ h_src,
    half_t* __restrict__ h_dst,
    const bfloat16_t* __restrict__ bf_src,
    bfloat16_t* __restrict__ bf_dst) {
  tl::SharedReduceWarp<tl::SumOp, 64, false, false>::run(
      f_src, f_dst, /*total_dest=*/4, /*reduce_extent=*/64, /*tail=*/2, 0.0f);
  tl::SharedReduceWarp<tl::MaxOp, 64, false, false>::run(
      h_src, h_dst, /*total_dest=*/3, /*reduce_extent=*/64, /*tail=*/1,
      half_t(-1000.0f));
  tl::SharedReduceWarp<tl::MinOp, 64, false, true>::run(
      bf_src, bf_dst, /*total_dest=*/3, /*reduce_extent=*/64, /*tail=*/1,
      bfloat16_t(1000.0f));
}
"""
    arch = _get_current_gfx_arch()
    hipcc_bin = find_hipcc()
    with tempfile.TemporaryDirectory() as tmpdir:
        hip_path = os.path.join(tmpdir, "runtime_shfl.hip")
        hsaco_path = os.path.join(tmpdir, "runtime_shfl.hsaco")
        with open(hip_path, "w", encoding="utf-8") as f:
            f.write(source)
        subprocess.run(
            [
                hipcc_bin,
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Werror",
                f"-I{TILELANG_TEMPLATE_PATH}",
                "--genco",
                f"--offload-arch={arch}",
                hip_path,
                "-o",
                hsaco_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # 1. Verify uint1 (width=8) and float2 (width=16) shuffles.
        u1_in = (torch.arange(32, device="cuda", dtype=torch.int64) * 0x01010103 + 0x12340000).to(torch.int32)
        u1_out = torch.empty((4, 32), device="cuda", dtype=torch.int32)
        f2_in = torch.stack(
            [
                torch.arange(32, device="cuda", dtype=torch.float32) + 0.25,
                -(torch.arange(32, device="cuda", dtype=torch.float32) + 10.5),
            ],
            dim=-1,
        ).contiguous()
        f2_out = torch.empty((4, 32, 2), device="cuda", dtype=torch.float32)

        _launch_hsaco(
            hsaco_path,
            "carrier_shfl_kernel",
            32,
            [u1_in.data_ptr(), u1_out.data_ptr(), f2_in.data_ptr(), f2_out.data_ptr()],
        )

        assert torch.equal(u1_out[0], u1_in[[lane ^ 3 for lane in range(32)]])
        assert torch.equal(u1_out[1], u1_in[[_shift_lane(lane, 2, 8) for lane in range(32)]])
        assert torch.equal(u1_out[2], u1_in[[_shift_lane(lane, -1, 8) for lane in range(32)]])
        assert torch.equal(u1_out[3], u1_in[[(lane & ~7) + 5 for lane in range(32)]])

        torch.testing.assert_close(f2_out[0], f2_in[[lane ^ 4 for lane in range(32)]], rtol=0, atol=0)
        torch.testing.assert_close(f2_out[1], f2_in[[_shift_lane(lane, 3, 16) for lane in range(32)]], rtol=0, atol=0)
        torch.testing.assert_close(f2_out[2], f2_in[[_shift_lane(lane, -2, 16) for lane in range(32)]], rtol=0, atol=0)
        torch.testing.assert_close(f2_out[3], f2_in[[(lane & ~15) + 7 for lane in range(32)]], rtol=0, atol=0)

        # 2. Verify tl::SharedReduceWarp across float32, float16, and bfloat16
        # (including NeedAccumulate=true and tail > 1).
        f_src = torch.arange(2 * 64 * 2, device="cuda", dtype=torch.float32).reshape(2, 64, 2) * 0.125
        f_dst = torch.zeros((2, 2), device="cuda", dtype=torch.float32)
        h_src = ((torch.arange(3 * 64, device="cuda", dtype=torch.float32) % 29) - 14.0).to(torch.float16).reshape(3, 64)
        h_dst = torch.empty((3,), device="cuda", dtype=torch.float16)
        bf_src = ((torch.arange(3 * 64, device="cuda", dtype=torch.float32) % 31) - 10.0).to(torch.bfloat16).reshape(3, 64)
        bf_init = torch.tensor([-5.0, 100.0, -20.0], device="cuda", dtype=torch.bfloat16)
        bf_dst = bf_init.clone()

        _launch_hsaco(
            hsaco_path,
            "shared_reduce_warp_kernel",
            64,
            [
                f_src.data_ptr(),
                f_dst.data_ptr(),
                h_src.data_ptr(),
                h_dst.data_ptr(),
                bf_src.data_ptr(),
                bf_dst.data_ptr(),
            ],
        )

        torch.testing.assert_close(f_dst, f_src.sum(dim=1), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(h_dst, h_src.max(dim=1).values, rtol=0, atol=0)
        torch.testing.assert_close(bf_dst, torch.minimum(bf_init, bf_src.min(dim=1).values), rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
