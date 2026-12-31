#pragma once

#include "common.h"

#include <cstdint>
#include <type_traits>

namespace tl_hip_atomic_detail {

TL_DEVICE uint16_t HalfToBits(half_t x) {
  uint16_t u;
  __builtin_memcpy(&u, &x, sizeof(u));
  return u;
}

TL_DEVICE half_t BitsToHalf(uint16_t u) {
  half_t x;
  __builtin_memcpy(&x, &u, sizeof(x));
  return x;
}

TL_DEVICE uint16_t Bfloat16ToBits(bfloat16_t x) {
  return static_cast<uint16_t>(x.data);
}

TL_DEVICE bfloat16_t BitsToBfloat16(uint16_t u) {
  bfloat16_t x;
  x.data = u;
  return x;
}

// ROCm toolchains prior to ROCm 10 (including ROCm 7.2) do not declare plain
// atomicAdd overloads for 16-bit floating-point types. Update the addressed
// 16-bit lane inside its 4-byte aligned containing word via agent-scoped CAS,
// preserving the neighboring 16-bit lane in both global and LDS memory.
template <bool IsBf16>
TL_DEVICE uint16_t AtomicAdd16Cas(void *ref, uint16_t add_bits) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ref);
  uint32_t *word_ptr = reinterpret_cast<uint32_t *>(addr & ~uintptr_t(3u));
  const bool is_high = (addr & 2u) != 0u;
  uint32_t old_word =
      __hip_atomic_load(word_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  while (true) {
    const uint16_t old_bits = is_high
                                  ? static_cast<uint16_t>(old_word >> 16)
                                  : static_cast<uint16_t>(old_word & 0xFFFFu);
    uint16_t sum_bits;
    if constexpr (IsBf16) {
      const float sum = static_cast<float>(BitsToBfloat16(old_bits)) +
                        static_cast<float>(BitsToBfloat16(add_bits));
      sum_bits = Bfloat16ToBits(bfloat16_t(sum));
    } else {
      const half_t sum = BitsToHalf(old_bits) + BitsToHalf(add_bits);
      sum_bits = HalfToBits(sum);
    }
    const uint32_t new_word =
        is_high ? ((old_word & 0x0000FFFFu) |
                   (static_cast<uint32_t>(sum_bits) << 16))
                : ((old_word & 0xFFFF0000u) | static_cast<uint32_t>(sum_bits));
    if (__hip_atomic_compare_exchange_strong(word_ptr, &old_word, new_word,
                                             __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT)) {
      return old_bits;
    }
  }
}

template <bool IsBf16>
TL_DEVICE uint32_t AtomicAddx2Cas(uint32_t *word_ptr, uint32_t add_packed) {
  const uint16_t add_lo = static_cast<uint16_t>(add_packed & 0xFFFFu);
  const uint16_t add_hi = static_cast<uint16_t>(add_packed >> 16);
  uint32_t old_word =
      __hip_atomic_load(word_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  while (true) {
    const uint16_t old_lo = static_cast<uint16_t>(old_word & 0xFFFFu);
    const uint16_t old_hi = static_cast<uint16_t>(old_word >> 16);
    uint16_t new_lo, new_hi;
    if constexpr (IsBf16) {
      new_lo = Bfloat16ToBits(
          bfloat16_t(static_cast<float>(BitsToBfloat16(old_lo)) +
                     static_cast<float>(BitsToBfloat16(add_lo))));
      new_hi = Bfloat16ToBits(
          bfloat16_t(static_cast<float>(BitsToBfloat16(old_hi)) +
                     static_cast<float>(BitsToBfloat16(add_hi))));
    } else {
      new_lo = HalfToBits(BitsToHalf(old_lo) + BitsToHalf(add_lo));
      new_hi = HalfToBits(BitsToHalf(old_hi) + BitsToHalf(add_hi));
    }
    const uint32_t new_word =
        (static_cast<uint32_t>(new_hi) << 16) | static_cast<uint32_t>(new_lo);
    if (__hip_atomic_compare_exchange_strong(word_ptr, &old_word, new_word,
                                             __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT)) {
      return old_word;
    }
  }
}

TL_DEVICE uint32_t ToPackedHalf2Bits(uint1 val) { return val.x; }

TL_DEVICE uint32_t ToPackedHalf2Bits(float16x2 val) {
  uint32_t out;
  __builtin_memcpy(&out, &val, sizeof(out));
  return out;
}

TL_DEVICE uint32_t ToPackedHalf2Bits(__half2 val) {
  return (static_cast<uint32_t>(__half_as_ushort(val.y)) << 16) |
         static_cast<uint32_t>(__half_as_ushort(val.x));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(float2 val) {
  return __pack_half2(static_cast<half_t>(val.x), static_cast<half_t>(val.y));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(const half_t *val) {
  return __pack_half2(val[0], val[1]);
}

TL_DEVICE uint32_t ToPackedHalf2Bits(half_t *val) {
  return ToPackedHalf2Bits(static_cast<const half_t *>(val));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(const __half *val) {
  return (static_cast<uint32_t>(__half_as_ushort(val[1])) << 16) |
         static_cast<uint32_t>(__half_as_ushort(val[0]));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(__half *val) {
  return ToPackedHalf2Bits(static_cast<const __half *>(val));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(const float *val) {
  return __pack_half2(static_cast<half_t>(val[0]), static_cast<half_t>(val[1]));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(float *val) {
  return ToPackedHalf2Bits(static_cast<const float *>(val));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(const bfloat16_t *val) {
  return __pack_half2(static_cast<half_t>(static_cast<float>(val[0])),
                      static_cast<half_t>(static_cast<float>(val[1])));
}

TL_DEVICE uint32_t ToPackedHalf2Bits(bfloat16_t *val) {
  return ToPackedHalf2Bits(static_cast<const bfloat16_t *>(val));
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(uint1 val) { return val.x; }

TL_DEVICE uint32_t ToPackedBfloat162Bits(bfloat16x2 val) {
  return __pack_bfloat162(val.x, val.y);
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(float2 val) {
  return __pack_bfloat162(bfloat16_t(val.x), bfloat16_t(val.y));
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(const bfloat16_t *val) {
  return __pack_bfloat162(val[0], val[1]);
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(bfloat16_t *val) {
  return ToPackedBfloat162Bits(static_cast<const bfloat16_t *>(val));
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(const float *val) {
  return __pack_bfloat162(bfloat16_t(val[0]), bfloat16_t(val[1]));
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(float *val) {
  return ToPackedBfloat162Bits(static_cast<const float *>(val));
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(const half_t *val) {
  return __pack_bfloat162(bfloat16_t(static_cast<float>(val[0])),
                          bfloat16_t(static_cast<float>(val[1])));
}

TL_DEVICE uint32_t ToPackedBfloat162Bits(half_t *val) {
  return ToPackedBfloat162Bits(static_cast<const half_t *>(val));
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

// Add an extra unused input to accommodate the additional 'memory_order'
// argument during lowering.
template <typename T1, typename T2>
__forceinline__ __device__ T1 AtomicAddRet(T1 *ref, T2 val,
                                           int memory_order = 0) {
  (void)memory_order;
  using RawT = std::remove_cv_t<T1>;
  if constexpr (std::is_same_v<RawT, half_t>) {
    const uint16_t add_bits =
        tl_hip_atomic_detail::HalfToBits(static_cast<half_t>(val));
    const uint16_t prev_bits =
        tl_hip_atomic_detail::AtomicAdd16Cas</*IsBf16=*/false>(
            const_cast<RawT *>(ref), add_bits);
    return tl_hip_atomic_detail::BitsToHalf(prev_bits);
  } else if constexpr (std::is_same_v<RawT, bfloat16_t>) {
    const uint16_t add_bits = tl_hip_atomic_detail::Bfloat16ToBits(
        bfloat16_t(static_cast<float>(val)));
    const uint16_t prev_bits =
        tl_hip_atomic_detail::AtomicAdd16Cas</*IsBf16=*/true>(
            const_cast<RawT *>(ref), add_bits);
    return tl_hip_atomic_detail::BitsToBfloat16(prev_bits);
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

template <typename ValType>
__forceinline__ __device__ uint1 AtomicAddx2Ret(half_t *ref, ValType val,
                                                int memory_order = 0) {
  (void)memory_order;
  const uint32_t packed = tl_hip_atomic_detail::ToPackedHalf2Bits(val);
  if ((reinterpret_cast<uintptr_t>(ref) & 3u) == 0u) {
    const uint32_t prev =
        tl_hip_atomic_detail::AtomicAddx2Cas</*IsBf16=*/false>(
            reinterpret_cast<uint32_t *>(ref), packed);
    return uint1{prev};
  }
  const half_t lo =
      tl_hip_atomic_detail::BitsToHalf(static_cast<uint16_t>(packed & 0xFFFFu));
  const half_t hi =
      tl_hip_atomic_detail::BitsToHalf(static_cast<uint16_t>(packed >> 16));
  const half_t prev_lo = AtomicAddRet(ref + 0, lo);
  const half_t prev_hi = AtomicAddRet(ref + 1, hi);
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
  const uint32_t packed = tl_hip_atomic_detail::ToPackedBfloat162Bits(val);
  if ((reinterpret_cast<uintptr_t>(ref) & 3u) == 0u) {
    const uint32_t prev = tl_hip_atomic_detail::AtomicAddx2Cas</*IsBf16=*/true>(
        reinterpret_cast<uint32_t *>(ref), packed);
    return uint1{prev};
  }
  const bfloat16_t lo = tl_hip_atomic_detail::BitsToBfloat16(
      static_cast<uint16_t>(packed & 0xFFFFu));
  const bfloat16_t hi =
      tl_hip_atomic_detail::BitsToBfloat16(static_cast<uint16_t>(packed >> 16));
  const bfloat16_t prev_lo = AtomicAddRet(ref + 0, lo);
  const bfloat16_t prev_hi = AtomicAddRet(ref + 1, hi);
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
