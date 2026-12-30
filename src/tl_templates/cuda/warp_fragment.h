#pragma once

// Register fragments for CUDA kernels and imported TileLang device code.
// These helpers require SM80+ and a converged warp for MOVM and MMA.
#include <cuda_bf16.h>

namespace tl {

// Store the first argument in the low half. Avoid pointer punning between
// BF16 pairs, integers and float fragments.
__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
  unsigned word;
  memcpy(&word, &pair, sizeof(word));
  return word;
}

__device__ __forceinline__ float2 unpack_bf16x2(unsigned word) {
  __nv_bfloat162 pair;
  memcpy(&pair, &word, sizeof(word));
  return __bfloat1622float2(pair);
}

// An 8x8 tile has one b16 pair per lane. Lane l owns row l/4,
// columns 2*(l%4) and 2*(l%4)+1.
__device__ __forceinline__ unsigned transpose_b16(unsigned pair) {
  unsigned result;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
               : "=r"(result)
               : "r"(pair));
  return result;
}

// A is in m16n8k16 order, with 8x8 quadrants TL, BL, TR, BR.
__device__ __forceinline__ uint4 transpose_b16(uint4 a) {
  return make_uint4(transpose_b16(a.x), transpose_b16(a.z), transpose_b16(a.y),
                    transpose_b16(a.w));
}

// A row-major, B column-major, C and D FP32. The first two accumulator
// elements belong to row l/4, the next two to row l/4 + 8.
__device__ __forceinline__ float4 mma_bf16(uint4 a, uint2 b, float4 c = {}) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
  return c;
}

} // namespace tl
