#pragma once

#include "common.h"

#include <cstdint>
#include <type_traits>

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
template <typename T1, typename T2>
__forceinline__ __device__ T1 AtomicAddRet(T1 *ref, T2 val,
                                           int memory_order = 0) {
  (void)memory_order;
  using RawT = std::remove_cv_t<T1>;
  if constexpr (std::is_same_v<RawT, half_t>) {
    half_t cast_val = static_cast<half_t>(val);
    __half hval;
    __builtin_memcpy(&hval, &cast_val, sizeof(hval));
    __half prev = atomicAdd(reinterpret_cast<__half *>(ref), hval);
    half_t out;
    __builtin_memcpy(&out, &prev, sizeof(out));
    return out;
  } else if constexpr (std::is_same_v<RawT, bfloat16_t>) {
    bfloat16_t cast_val = static_cast<bfloat16_t>(val);
    __hip_bfloat16 bval;
    __builtin_memcpy(&bval, &cast_val, sizeof(bval));
    __hip_bfloat16 prev =
        atomicAdd(reinterpret_cast<__hip_bfloat16 *>(ref), bval);
    bfloat16_t out;
    __builtin_memcpy(&out, &prev, sizeof(out));
    return out;
  } else if constexpr (std::is_integral_v<RawT> && sizeof(RawT) == 8 &&
                       std::is_signed_v<RawT>) {
    unsigned long long uval =
        static_cast<unsigned long long>(static_cast<int64_t>(val));
    unsigned long long prev =
        atomicAdd(reinterpret_cast<unsigned long long *>(ref), uval);
    return static_cast<T1>(prev);
  } else {
    return atomicAdd(ref, static_cast<T1>(val));
  }
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicAdd(T1 *address, T2 val,
                                          int memory_order = 0) {
  (void)AtomicAddRet(address, val, memory_order);
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
// Overload for when the first argument is a value instead of a pointer
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicAdd(T1 &address, T2 val,
                                          int memory_order = 0) {
  (void)AtomicAddRet(&address, val, memory_order);
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicMax(T1 *address, T2 val,
                                          int memory_order = 0) {
  atomicMax(reinterpret_cast<T1 *>(address), static_cast<T1>(val));
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
// Overload for when the first argument is a value instead of a pointer
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicMax(T1 &address, T2 val,
                                          int memory_order = 0) {
  atomicMax(reinterpret_cast<T1 *>(&address), static_cast<T1>(val));
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicMin(T1 *address, T2 val,
                                          int memory_order = 0) {
  atomicMin(reinterpret_cast<T1 *>(address), static_cast<T1>(val));
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
// Overload for when the first argument is a value instead of a pointer
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicMin(T1 &address, T2 val,
                                          int memory_order = 0) {
  atomicMin(reinterpret_cast<T1 *>(&address), static_cast<T1>(val));
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicOr(T1 *address, T2 val,
                                         int memory_order = 0) {
  atomicOr(reinterpret_cast<T1 *>(address), static_cast<T1>(val));
}

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
// Overload for when the first argument is a value instead of a pointer.
template <typename T1, typename T2>
__forceinline__ __device__ void AtomicOr(T1 &address, T2 val,
                                         int memory_order = 0) {
  atomicOr(reinterpret_cast<T1 *>(&address), static_cast<T1>(val));
}

template <typename T>
__forceinline__ __device__ T AtomicLoad(T *ref, int memory_order) {
  return __hip_atomic_load(ref, memory_order, __HIP_MEMORY_SCOPE_AGENT);
}

template <typename T1, typename T2>
__forceinline__ __device__ void AtomicStore(T1 *ref, T2 value,
                                            int memory_order) {
  __hip_atomic_store(ref, static_cast<T1>(value), memory_order,
                     __HIP_MEMORY_SCOPE_AGENT);
}

namespace tl_hip_atomic_detail {

TL_DEVICE __half2 ToHipHalf2(__half2 val) { return val; }

TL_DEVICE __half2 ToHipHalf2(uint1 val) {
  __half2 out;
  __builtin_memcpy(&out, &val.x, sizeof(out));
  return out;
}

TL_DEVICE __half2 ToHipHalf2(float16x2 val) {
  __half2 out;
  __builtin_memcpy(&out, &val, sizeof(out));
  return out;
}

TL_DEVICE __half2 ToHipHalf2(float2 val) { return __float22half2_rn(val); }

TL_DEVICE __half2 ToHipHalf2(const half_t *val) {
  __half2 out;
  __builtin_memcpy(&out, val, sizeof(out));
  return out;
}

TL_DEVICE __half2 ToHipHalf2(half_t *val) {
  return ToHipHalf2(static_cast<const half_t *>(val));
}

TL_DEVICE __half2 ToHipHalf2(const __half *val) {
  __half2 out;
  __builtin_memcpy(&out, val, sizeof(out));
  return out;
}

TL_DEVICE __half2 ToHipHalf2(__half *val) {
  return ToHipHalf2(static_cast<const __half *>(val));
}

TL_DEVICE __half2 ToHipHalf2(const float *val) {
  return __float22half2_rn(make_float2(val[0], val[1]));
}

TL_DEVICE __half2 ToHipHalf2(float *val) {
  return ToHipHalf2(static_cast<const float *>(val));
}

TL_DEVICE __half2 ToHipHalf2(const bfloat16_t *val) {
  return __float22half2_rn(
      make_float2(static_cast<float>(val[0]), static_cast<float>(val[1])));
}

TL_DEVICE __half2 ToHipHalf2(bfloat16_t *val) {
  return ToHipHalf2(static_cast<const bfloat16_t *>(val));
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(__hip_bfloat162 val) { return val; }

TL_DEVICE __hip_bfloat162 ToHipBfloat162(uint1 val) {
  __hip_bfloat162 out;
  __builtin_memcpy(&out, &val.x, sizeof(out));
  return out;
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(bfloat16x2 val) {
  __hip_bfloat162 out;
  __builtin_memcpy(&out, &val, sizeof(out));
  return out;
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(float2 val) {
  return __float22bfloat162_rn(val);
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(const bfloat16_t *val) {
  __hip_bfloat162 out;
  __builtin_memcpy(&out, val, sizeof(out));
  return out;
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(bfloat16_t *val) {
  return ToHipBfloat162(static_cast<const bfloat16_t *>(val));
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(const __hip_bfloat16 *val) {
  __hip_bfloat162 out;
  __builtin_memcpy(&out, val, sizeof(out));
  return out;
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(__hip_bfloat16 *val) {
  return ToHipBfloat162(static_cast<const __hip_bfloat16 *>(val));
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(const float *val) {
  return __float22bfloat162_rn(make_float2(val[0], val[1]));
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(float *val) {
  return ToHipBfloat162(static_cast<const float *>(val));
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(const half_t *val) {
  return __float22bfloat162_rn(
      make_float2(static_cast<float>(val[0]), static_cast<float>(val[1])));
}

TL_DEVICE __hip_bfloat162 ToHipBfloat162(half_t *val) {
  return ToHipBfloat162(static_cast<const half_t *>(val));
}

TL_DEVICE float2 ToHipFloat2(float2 val) { return val; }

TL_DEVICE float2 ToHipFloat2(const float *val) {
  return make_float2(val[0], val[1]);
}

TL_DEVICE float2 ToHipFloat2(float *val) {
  return ToHipFloat2(static_cast<const float *>(val));
}

TL_DEVICE float2 ToHipFloat2(const half_t *val) {
  return make_float2(static_cast<float>(val[0]), static_cast<float>(val[1]));
}

TL_DEVICE float2 ToHipFloat2(half_t *val) {
  return ToHipFloat2(static_cast<const half_t *>(val));
}

TL_DEVICE float2 ToHipFloat2(const bfloat16_t *val) {
  return make_float2(static_cast<float>(val[0]), static_cast<float>(val[1]));
}

TL_DEVICE float2 ToHipFloat2(bfloat16_t *val) {
  return ToHipFloat2(static_cast<const bfloat16_t *>(val));
}

TL_DEVICE float4 ToHipFloat4(float4 val) { return val; }

TL_DEVICE float4 ToHipFloat4(const float *val) {
  return make_float4(val[0], val[1], val[2], val[3]);
}

TL_DEVICE float4 ToHipFloat4(float *val) {
  return ToHipFloat4(static_cast<const float *>(val));
}

TL_DEVICE float4 ToHipFloat4(const half_t *val) {
  return make_float4(static_cast<float>(val[0]), static_cast<float>(val[1]),
                     static_cast<float>(val[2]), static_cast<float>(val[3]));
}

TL_DEVICE float4 ToHipFloat4(half_t *val) {
  return ToHipFloat4(static_cast<const half_t *>(val));
}

TL_DEVICE float4 ToHipFloat4(const bfloat16_t *val) {
  return make_float4(static_cast<float>(val[0]), static_cast<float>(val[1]),
                     static_cast<float>(val[2]), static_cast<float>(val[3]));
}

TL_DEVICE float4 ToHipFloat4(bfloat16_t *val) {
  return ToHipFloat4(static_cast<const bfloat16_t *>(val));
}

} // namespace tl_hip_atomic_detail

template <typename ValType>
__forceinline__ __device__ uint1 AtomicAddx2Ret(half_t *ref, ValType val,
                                                int memory_order = 0) {
  (void)memory_order;
  __half2 add_val = tl_hip_atomic_detail::ToHipHalf2(val);
  if ((reinterpret_cast<uintptr_t>(ref) & 3u) == 0u) {
    __half2 prev = atomicAdd(reinterpret_cast<__half2 *>(ref), add_val);
    uint1 ret;
    __builtin_memcpy(&ret.x, &prev, sizeof(ret.x));
    return ret;
  }
  uint32_t raw = 0;
  __builtin_memcpy(&raw, &add_val, sizeof(raw));
  uint16_t lo_bits = static_cast<uint16_t>(raw & 0xFFFFu);
  uint16_t hi_bits = static_cast<uint16_t>(raw >> 16);
  half_t lo, hi;
  __builtin_memcpy(&lo, &lo_bits, sizeof(lo));
  __builtin_memcpy(&hi, &hi_bits, sizeof(hi));
  half_t prev_lo = AtomicAddRet(ref + 0, lo);
  half_t prev_hi = AtomicAddRet(ref + 1, hi);
  return uint1{__pack_half2(prev_lo, prev_hi)};
}

template <typename ValType>
__forceinline__ __device__ void AtomicAddx2(half_t *ref, ValType val,
                                            int memory_order = 0) {
  (void)AtomicAddx2Ret(ref, val, memory_order);
}

template <typename ValType>
__forceinline__ __device__ uint1 AtomicAddx2Ret(bfloat16_t *ref, ValType val,
                                                int memory_order = 0) {
  (void)memory_order;
  __hip_bfloat162 add_val = tl_hip_atomic_detail::ToHipBfloat162(val);
  if ((reinterpret_cast<uintptr_t>(ref) & 3u) == 0u) {
    __hip_bfloat162 prev =
        atomicAdd(reinterpret_cast<__hip_bfloat162 *>(ref), add_val);
    uint1 ret;
    __builtin_memcpy(&ret.x, &prev, sizeof(ret.x));
    return ret;
  }
  uint32_t raw = 0;
  __builtin_memcpy(&raw, &add_val, sizeof(raw));
  uint16_t lo_bits = static_cast<uint16_t>(raw & 0xFFFFu);
  uint16_t hi_bits = static_cast<uint16_t>(raw >> 16);
  bfloat16_t lo, hi;
  __builtin_memcpy(&lo, &lo_bits, sizeof(lo));
  __builtin_memcpy(&hi, &hi_bits, sizeof(hi));
  bfloat16_t prev_lo = AtomicAddRet(ref + 0, lo);
  bfloat16_t prev_hi = AtomicAddRet(ref + 1, hi);
  return uint1{__pack_bfloat162(prev_lo, prev_hi)};
}

template <typename ValType>
__forceinline__ __device__ void AtomicAddx2(bfloat16_t *ref, ValType val,
                                            int memory_order = 0) {
  (void)AtomicAddx2Ret(ref, val, memory_order);
}

template <typename SrcType>
__forceinline__ __device__ uint2 AtomicAddx4Ret(half_t *ref, SrcType *val,
                                                int memory_order = 0) {
  uint1 prev_lo = AtomicAddx2Ret(ref, val, memory_order);
  uint1 prev_hi = AtomicAddx2Ret(ref + 2, val + 2, memory_order);
  return uint2{prev_lo.x, prev_hi.x};
}

__forceinline__ __device__ uint2 AtomicAddx4Ret(half_t *ref, uint2 val,
                                                int memory_order = 0) {
  uint1 prev_lo = AtomicAddx2Ret(ref, uint1{val.x}, memory_order);
  uint1 prev_hi = AtomicAddx2Ret(ref + 2, uint1{val.y}, memory_order);
  return uint2{prev_lo.x, prev_hi.x};
}

__forceinline__ __device__ uint2 AtomicAddx4Ret(half_t *ref, float4 val,
                                                int memory_order = 0) {
  uint1 prev_lo = AtomicAddx2Ret(ref, make_float2(val.x, val.y), memory_order);
  uint1 prev_hi =
      AtomicAddx2Ret(ref + 2, make_float2(val.z, val.w), memory_order);
  return uint2{prev_lo.x, prev_hi.x};
}

template <typename SrcType>
__forceinline__ __device__ void AtomicAddx4(half_t *ref, SrcType *val,
                                            int memory_order = 0) {
  (void)AtomicAddx4Ret(ref, val, memory_order);
}

__forceinline__ __device__ void AtomicAddx4(half_t *ref, uint2 val,
                                            int memory_order = 0) {
  (void)AtomicAddx4Ret(ref, val, memory_order);
}

__forceinline__ __device__ void AtomicAddx4(half_t *ref, float4 val,
                                            int memory_order = 0) {
  (void)AtomicAddx4Ret(ref, val, memory_order);
}

template <typename SrcType>
__forceinline__ __device__ uint2 AtomicAddx4Ret(bfloat16_t *ref, SrcType *val,
                                                int memory_order = 0) {
  uint1 prev_lo = AtomicAddx2Ret(ref, val, memory_order);
  uint1 prev_hi = AtomicAddx2Ret(ref + 2, val + 2, memory_order);
  return uint2{prev_lo.x, prev_hi.x};
}

__forceinline__ __device__ uint2 AtomicAddx4Ret(bfloat16_t *ref, uint2 val,
                                                int memory_order = 0) {
  uint1 prev_lo = AtomicAddx2Ret(ref, uint1{val.x}, memory_order);
  uint1 prev_hi = AtomicAddx2Ret(ref + 2, uint1{val.y}, memory_order);
  return uint2{prev_lo.x, prev_hi.x};
}

__forceinline__ __device__ uint2 AtomicAddx4Ret(bfloat16_t *ref, float4 val,
                                                int memory_order = 0) {
  uint1 prev_lo = AtomicAddx2Ret(ref, make_float2(val.x, val.y), memory_order);
  uint1 prev_hi =
      AtomicAddx2Ret(ref + 2, make_float2(val.z, val.w), memory_order);
  return uint2{prev_lo.x, prev_hi.x};
}

template <typename SrcType>
__forceinline__ __device__ void AtomicAddx4(bfloat16_t *ref, SrcType *val,
                                            int memory_order = 0) {
  (void)AtomicAddx4Ret(ref, val, memory_order);
}

__forceinline__ __device__ void AtomicAddx4(bfloat16_t *ref, uint2 val,
                                            int memory_order = 0) {
  (void)AtomicAddx4Ret(ref, val, memory_order);
}

__forceinline__ __device__ void AtomicAddx4(bfloat16_t *ref, float4 val,
                                            int memory_order = 0) {
  (void)AtomicAddx4Ret(ref, val, memory_order);
}

template <typename ValType>
__forceinline__ __device__ float2 AtomicAddx2Ret(float *ref, ValType val,
                                                 int memory_order = 0) {
  (void)memory_order;
  float2 add_val = tl_hip_atomic_detail::ToHipFloat2(val);
  float2 ret;
  ret.x = atomicAdd(ref + 0, add_val.x);
  ret.y = atomicAdd(ref + 1, add_val.y);
  return ret;
}

template <typename ValType>
__forceinline__ __device__ void AtomicAddx2(float *ref, ValType val,
                                            int memory_order = 0) {
  (void)AtomicAddx2Ret(ref, val, memory_order);
}

template <typename ValType>
__forceinline__ __device__ float4 AtomicAddx4Ret(float *ref, ValType val,
                                                 int memory_order = 0) {
  (void)memory_order;
  float4 add_val = tl_hip_atomic_detail::ToHipFloat4(val);
  float4 ret;
  ret.x = atomicAdd(ref + 0, add_val.x);
  ret.y = atomicAdd(ref + 1, add_val.y);
  ret.z = atomicAdd(ref + 2, add_val.z);
  ret.w = atomicAdd(ref + 3, add_val.w);
  return ret;
}

template <typename ValType>
__forceinline__ __device__ void AtomicAddx4(float *ref, ValType val,
                                            int memory_order = 0) {
  (void)AtomicAddx4Ret(ref, val, memory_order);
}
