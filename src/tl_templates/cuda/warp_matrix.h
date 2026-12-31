#pragma once

// Register interface for warp matrix operations on 16-bit elements.
// A full converged warp supplies four 8x8 tiles. Lane 8*j+i supplies
// the aligned shared address of row i of tile j. Transpose acts within
// each tile. Supply visibility barriers before use and before reuse.
namespace tl {
template <bool Transpose = false>
__device__ __forceinline__ uint4 load_matrix_b16(const void *row) {
  unsigned p = static_cast<unsigned>(__cvta_generic_to_shared(row));
  uint4 a;
  if constexpr (Transpose)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "r"(p)
        : "memory");
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(p)
                 : "memory");
  return a;
}

// SM90+ only.
template <bool Transpose = false>
__device__ __forceinline__ void store_matrix_b16(void *row, uint4 a) {
  unsigned p = static_cast<unsigned>(__cvta_generic_to_shared(row));
  if constexpr (Transpose)
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};" ::
            "r"(p),
        "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
        : "memory");
  else
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(
            p),
        "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
        : "memory");
}

__device__ __forceinline__ float4 mma_f16(uint4 a, uint2 b, float4 c = {}) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
  return c;
}

// Store one warp's 16 x (8*Groups) FP32 tile. Supply the first row
// owned by this warp and a row stride in floats. Require 8-byte alignment.
template <int Groups>
__device__ __forceinline__ void store_mma_f32(float *dst, int stride,
                                              const float4 (&acc)[Groups]) {
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  long long row_stride = static_cast<long long>(stride);
  dst += static_cast<long long>(lane / 4) * row_stride + 2 * (lane % 4);
#pragma unroll
  for (int j = 0; j < Groups; ++j) {
    *reinterpret_cast<float2 *>(dst + j * 8) = make_float2(acc[j].x, acc[j].y);
    *reinterpret_cast<float2 *>(dst + 8LL * row_stride + j * 8) =
        make_float2(acc[j].z, acc[j].w);
  }
}

// Alternative with 16-byte stores via a swizzled warp-private shared tile.
// Provide 128*Groups floats of 16-byte aligned shared scratch per warp.
// All destination rows must be 16-byte aligned. The final sync protects
// reuse within this warp only. Cross-warp reuse requires a CTA barrier.
template <bool SingleUse = false, int Groups>
__device__ __forceinline__ void store_mma_f32(float *dst, int stride,
                                              const float4 (&acc)[Groups],
                                              void *scratch) {
  static_assert(Groups > 0 && !(Groups & (Groups - 1)));
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  auto buf = static_cast<float2 *>(scratch);
  unsigned r = lane / 4;
#pragma unroll
  for (int j = 0; j < Groups; ++j) {
    unsigned p = (r * Groups + (j ^ (r % Groups))) * 4 + lane % 4;
    buf[p] = make_float2(acc[j].x, acc[j].y);
    buf[p + 32 * Groups] = make_float2(acc[j].z, acc[j].w);
  }
  __syncwarp();
  long long row_stride = static_cast<long long>(stride);
#pragma unroll
  for (int j = 0; j < Groups; ++j) {
    unsigned i = lane + j * 32;
    unsigned row = i / (2 * Groups);
    unsigned swizzled = i ^ (2 * ((row % 8) % Groups));
    reinterpret_cast<float4 *>(dst + static_cast<long long>(row) *
                                         row_stride)[i % (2 * Groups)] =
        static_cast<float4 *>(scratch)[swizzled];
  }
  if constexpr (!SingleUse)
    __syncwarp();
}
} // namespace tl
