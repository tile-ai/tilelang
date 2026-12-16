#pragma once

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cutlass/numeric_types.h>

using cutlass::bfloat16_t;
using cutlass::half_t;

#define TL_DEVICE __forceinline__ __device__
#define TL_NOT_IMPLEMENTED()                                                   \
  {                                                                            \
    printf("%s not implemented\n", __PRETTY_FUNCTION__);                       \
    asm volatile("brkpt;\n");                                                  \
  }
template <typename T> struct normalize_atomic_type {
  using type = T;
};

template <> struct normalize_atomic_type<half_t> {
  using type = half;
};

#if (defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ > 750))
template <> struct normalize_atomic_type<bfloat16_t> {
  using type = __nv_bfloat16;
};
#endif

template <> struct normalize_atomic_type<int64_t> {
  using type = unsigned long long;
};

template <typename T1, typename T2> TL_DEVICE T1 cuda_cast(T2 val) {
  return T1(val);
}

template <> TL_DEVICE half cuda_cast<half, float>(float val) {
  return __float2half(val);
}

#if (defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ > 750))
template <> TL_DEVICE __nv_bfloat16 cuda_cast<__nv_bfloat16, float>(float val) {
  return __float2bfloat16(val);
}
#endif

// CUDA only provides bf16 atomicAdd on SM80+. Use 16-bit CAS on SM70–79,
// relying on CUTLASS's fp32 fallback for bfloat16_t addition. Gate this
// non-template definition because 16-bit atomicCAS is unavailable below SM70.
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
TL_DEVICE bfloat16_t atomicAdd(bfloat16_t *address, bfloat16_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return bfloat16_t(atomicAdd(reinterpret_cast<__nv_bfloat16 *>(address),
                              val.to_nv_bfloat16()));
#else
  unsigned short *address_as_ushort =
      reinterpret_cast<unsigned short *>(address);
  unsigned short old_bits = *address_as_ushort;
  unsigned short assumed_bits;
  do {
    assumed_bits = old_bits;
    bfloat16_t sum = *reinterpret_cast<bfloat16_t *>(&assumed_bits) + val;
    old_bits = atomicCAS(address_as_ushort, assumed_bits,
                         *reinterpret_cast<unsigned short *>(&sum));
  } while (assumed_bits != old_bits);
  return *reinterpret_cast<bfloat16_t *>(&old_bits);
#endif
}
#endif

// Helpers for atomic operations

namespace tl_atomic_detail {

TL_DEVICE bool IsRelaxedMemoryOrder(int memory_order) {
  return memory_order == int(cuda::memory_order_relaxed);
}

TL_DEVICE bool IsReleaseMemoryOrder(int memory_order) {
  return memory_order == int(cuda::memory_order_release);
}

TL_DEVICE bool IsAcquireLikeMemoryOrder(int memory_order) {
  return memory_order == int(cuda::memory_order_consume) ||
         memory_order == int(cuda::memory_order_acquire);
}

TL_DEVICE bool IsAcqRelLikeMemoryOrder(int memory_order) {
  return memory_order == int(cuda::memory_order_acq_rel) ||
         memory_order == int(cuda::memory_order_seq_cst);
}

template <typename T> TL_DEVICE unsigned short PackBits16(const T &val) {
  return *reinterpret_cast<const unsigned short *>(&val);
}

template <typename T> TL_DEVICE T UnpackBits16(unsigned short val) {
  return *reinterpret_cast<T *>(&val);
}

// libcu++ before CCCL 2.8 cannot lower atomic_ref min/max for bfloat16_t.
#if (!defined(CCCL_VERSION) || CCCL_VERSION < 2008000) &&                      \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
constexpr bool kBf16MinMaxNeedsCas = true;
#else
constexpr bool kBf16MinMaxNeedsCas = false;
#endif

template <typename T>
constexpr bool kUseBf16MinMaxCas =
    kBf16MinMaxNeedsCas && std::is_same_v<T, bfloat16_t>;

template <bool IsMax>
TL_DEVICE bfloat16_t Bf16MinMaxCas(bfloat16_t *address, bfloat16_t val,
                                   int memory_order) {
  if (memory_order == int(cuda::memory_order_seq_cst)) {
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst,
                              cuda::thread_scope_device);
  } else if (IsReleaseMemoryOrder(memory_order) ||
             memory_order == int(cuda::memory_order_acq_rel)) {
    cuda::atomic_thread_fence(cuda::memory_order_release,
                              cuda::thread_scope_device);
  }
  auto *bits = reinterpret_cast<unsigned short *>(address);
  unsigned short old_bits = 0;
  unsigned short expected_bits;
  do {
    expected_bits = old_bits;
    const auto old = UnpackBits16<bfloat16_t>(expected_bits);
    const bool update = IsMax ? val > old : val < old;
    // Even an unchanged value needs an RMW to carry the requested ordering.
    old_bits = atomicCAS(bits, expected_bits,
                         update ? PackBits16(val) : expected_bits);
  } while (old_bits != expected_bits);
  if (IsAcquireLikeMemoryOrder(memory_order) ||
      IsAcqRelLikeMemoryOrder(memory_order)) {
    cuda::atomic_thread_fence(cuda::memory_order_acquire,
                              cuda::thread_scope_device);
  }
  return UnpackBits16<bfloat16_t>(old_bits);
}

TL_DEVICE void tl_atomic_add_f16(unsigned short &ret, unsigned long long addr,
                                 unsigned short val, int memory_order) {
  if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile("atom.release.gpu.global.add.noftz.f16 %0, [%1], %2;"
                 : "=h"(ret)
                 : "l"(addr), "h"(val)
                 : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acquire.gpu.global.add.noftz.f16 %0, [%1], %2;"
                 : "=h"(ret)
                 : "l"(addr), "h"(val)
                 : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acq_rel.gpu.global.add.noftz.f16 %0, [%1], %2;"
                 : "=h"(ret)
                 : "l"(addr), "h"(val)
                 : "memory");
  }
}

TL_DEVICE void tl_atomic_add_bf16(unsigned short &ret, unsigned long long addr,
                                  unsigned short val, int memory_order) {
  if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile("atom.release.gpu.global.add.noftz.bf16 %0, [%1], %2;"
                 : "=h"(ret)
                 : "l"(addr), "h"(val)
                 : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acquire.gpu.global.add.noftz.bf16 %0, [%1], %2;"
                 : "=h"(ret)
                 : "l"(addr), "h"(val)
                 : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acq_rel.gpu.global.add.noftz.bf16 %0, [%1], %2;"
                 : "=h"(ret)
                 : "l"(addr), "h"(val)
                 : "memory");
  }
}

// Packed f16x2 rather than `.v2.f16`: both encode the same pairwise add, but
// `atom` with vector operands requires sm_90 while the packed 32-bit form is
// available from sm_60, so this keeps ordered fp16 wide atomics working on
// every supported target.
TL_DEVICE void tl_atomic_add_f16x2(unsigned int &ret, unsigned long long addr,
                                   unsigned int val, int memory_order) {
  if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile("atom.release.gpu.global.add.noftz.f16x2 %0, [%1], %2;"
                 : "=r"(ret)
                 : "l"(addr), "r"(val)
                 : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acquire.gpu.global.add.noftz.f16x2 %0, [%1], %2;"
                 : "=r"(ret)
                 : "l"(addr), "r"(val)
                 : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acq_rel.gpu.global.add.noftz.f16x2 %0, [%1], %2;"
                 : "=r"(ret)
                 : "l"(addr), "r"(val)
                 : "memory");
  }
}

TL_DEVICE void tl_atomic_add_v2_bf16(unsigned short &ret_x,
                                     unsigned short &ret_y,
                                     unsigned long long addr,
                                     unsigned short val_x, unsigned short val_y,
                                     int memory_order) {
  if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile(
        "atom.release.gpu.global.add.noftz.v2.bf16 {%0,%1}, [%2], {%3,%4};"
        : "=h"(ret_x), "=h"(ret_y)
        : "l"(addr), "h"(val_x), "h"(val_y)
        : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile(
        "atom.acquire.gpu.global.add.noftz.v2.bf16 {%0,%1}, [%2], {%3,%4};"
        : "=h"(ret_x), "=h"(ret_y)
        : "l"(addr), "h"(val_x), "h"(val_y)
        : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile(
        "atom.acq_rel.gpu.global.add.noftz.v2.bf16 {%0,%1}, [%2], {%3,%4};"
        : "=h"(ret_x), "=h"(ret_y)
        : "l"(addr), "h"(val_x), "h"(val_y)
        : "memory");
  }
}

TL_DEVICE void
tl_atomic_add_v4_f16(unsigned short &ret_x, unsigned short &ret_y,
                     unsigned short &ret_z, unsigned short &ret_w,
                     unsigned long long addr, unsigned short val_x,
                     unsigned short val_y, unsigned short val_z,
                     unsigned short val_w, int memory_order) {
  if (IsRelaxedMemoryOrder(memory_order)) {
    asm volatile(
        "atom.global.v4.f16.add.noftz {%0,%1,%2,%3}, [%4], {%5,%6,%7,%8};"
        : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
        : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
        : "memory");
  } else if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile("atom.release.gpu.global.v4.f16.add.noftz {%0,%1,%2,%3}, "
                 "[%4], {%5,%6,%7,%8};"
                 : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
                 : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
                 : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acquire.gpu.global.v4.f16.add.noftz {%0,%1,%2,%3}, "
                 "[%4], {%5,%6,%7,%8};"
                 : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
                 : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
                 : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acq_rel.gpu.global.v4.f16.add.noftz {%0,%1,%2,%3}, "
                 "[%4], {%5,%6,%7,%8};"
                 : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
                 : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
                 : "memory");
  }
}

TL_DEVICE void
tl_atomic_add_v4_bf16(unsigned short &ret_x, unsigned short &ret_y,
                      unsigned short &ret_z, unsigned short &ret_w,
                      unsigned long long addr, unsigned short val_x,
                      unsigned short val_y, unsigned short val_z,
                      unsigned short val_w, int memory_order) {
  if (IsRelaxedMemoryOrder(memory_order)) {
    asm volatile(
        "atom.global.v4.bf16.add.noftz {%0,%1,%2,%3}, [%4], {%5,%6,%7,%8};"
        : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
        : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
        : "memory");
  } else if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile("atom.release.gpu.global.v4.bf16.add.noftz {%0,%1,%2,%3}, "
                 "[%4], {%5,%6,%7,%8};"
                 : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
                 : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
                 : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acquire.gpu.global.v4.bf16.add.noftz {%0,%1,%2,%3}, "
                 "[%4], {%5,%6,%7,%8};"
                 : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
                 : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
                 : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acq_rel.gpu.global.v4.bf16.add.noftz {%0,%1,%2,%3}, "
                 "[%4], {%5,%6,%7,%8};"
                 : "=h"(ret_x), "=h"(ret_y), "=h"(ret_z), "=h"(ret_w)
                 : "l"(addr), "h"(val_x), "h"(val_y), "h"(val_z), "h"(val_w)
                 : "memory");
  }
}

TL_DEVICE void tl_atomic_add_v2_f32(float &ret_x, float &ret_y,
                                    unsigned long long addr, float val_x,
                                    float val_y, int memory_order) {
  if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile("atom.release.gpu.global.add.v2.f32 {%0,%1}, [%2], {%3,%4};"
                 : "=f"(ret_x), "=f"(ret_y)
                 : "l"(addr), "f"(val_x), "f"(val_y)
                 : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acquire.gpu.global.add.v2.f32 {%0,%1}, [%2], {%3,%4};"
                 : "=f"(ret_x), "=f"(ret_y)
                 : "l"(addr), "f"(val_x), "f"(val_y)
                 : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile("atom.acq_rel.gpu.global.add.v2.f32 {%0,%1}, [%2], {%3,%4};"
                 : "=f"(ret_x), "=f"(ret_y)
                 : "l"(addr), "f"(val_x), "f"(val_y)
                 : "memory");
  }
}

TL_DEVICE void tl_atomic_add_v4_f32(float &ret_x, float &ret_y, float &ret_z,
                                    float &ret_w, unsigned long long addr,
                                    float val_x, float val_y, float val_z,
                                    float val_w, int memory_order) {
  if (IsReleaseMemoryOrder(memory_order)) {
    asm volatile(
        "atom.release.gpu.global.add.v4.f32 {%0,%1,%2,%3}, [%4], {%5,%6,%7,%8};"
        : "=f"(ret_x), "=f"(ret_y), "=f"(ret_z), "=f"(ret_w)
        : "l"(addr), "f"(val_x), "f"(val_y), "f"(val_z), "f"(val_w)
        : "memory");
  } else if (IsAcquireLikeMemoryOrder(memory_order)) {
    asm volatile(
        "atom.acquire.gpu.global.add.v4.f32 {%0,%1,%2,%3}, [%4], {%5,%6,%7,%8};"
        : "=f"(ret_x), "=f"(ret_y), "=f"(ret_z), "=f"(ret_w)
        : "l"(addr), "f"(val_x), "f"(val_y), "f"(val_z), "f"(val_w)
        : "memory");
  } else if (IsAcqRelLikeMemoryOrder(memory_order)) {
    asm volatile(
        "atom.acq_rel.gpu.global.add.v4.f32 {%0,%1,%2,%3}, [%4], {%5,%6,%7,%8};"
        : "=f"(ret_x), "=f"(ret_y), "=f"(ret_z), "=f"(ret_w)
        : "l"(addr), "f"(val_x), "f"(val_y), "f"(val_z), "f"(val_w)
        : "memory");
  }
}

// Fallback implementations: do atomicAdd sequentially.

template <typename T> TL_DEVICE void AtomicAddx2Scalar(T *ref, T x, T y) {
  atomicAdd(ref + 0, x);
  atomicAdd(ref + 1, y);
}

template <typename T>
TL_DEVICE void AtomicAddx4Scalar(T *ref, T x, T y, T z, T w) {
  atomicAdd(ref + 0, x);
  atomicAdd(ref + 1, y);
  atomicAdd(ref + 2, z);
  atomicAdd(ref + 3, w);
}

TL_DEVICE float2 AtomicAddx2ScalarRet(float *ref, float2 add_val) {
  float2 ret;
  ret.x = atomicAdd(ref + 0, add_val.x);
  ret.y = atomicAdd(ref + 1, add_val.y);
  return ret;
}

template <typename dst_dtype>
TL_DEVICE float4 AtomicAddx4ScalarRet(dst_dtype *ref, float4 add_val) {
  float4 ret;
  ret.x = atomicAdd(ref + 0, add_val.x);
  ret.y = atomicAdd(ref + 1, add_val.y);
  ret.z = atomicAdd(ref + 2, add_val.z);
  ret.w = atomicAdd(ref + 3, add_val.w);
  return ret;
}

} // namespace tl_atomic_detail

template <typename T1, typename T2>
TL_DEVICE void AtomicMax(T1 *ref, T2 val,
                         int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
  T1 *address = ref;
  if constexpr (tl_atomic_detail::kUseBf16MinMaxCas<NT1>) {
    tl_atomic_detail::Bf16MinMaxCas<true>(address, cuda_cast<T1>(val),
                                          memory_order);
  } else if constexpr (std::is_same_v<NT1, half> ||
                       std::is_same_v<NT1, __nv_bfloat16>) {
    // There is no implementation of atomicMax for half and bf16 in cuda.
    // We simulate this process by atomicCAS loop.
    unsigned short *address_as_ushort =
        reinterpret_cast<unsigned short *>(address);
    unsigned short val_as_ushort =
        tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
    unsigned short old_val_ushort = *address_as_ushort;
    while (val > *reinterpret_cast<T1 *>(&old_val_ushort)) {
      unsigned short assumed_val_ushort = old_val_ushort;
      old_val_ushort =
          atomicCAS(address_as_ushort, assumed_val_ushort, val_as_ushort);
      if (assumed_val_ushort == old_val_ushort) {
        break;
      }
    }
  } else {
#if CUDART_VERSION >= 11080
    cuda::atomic_ref<T1, cuda::thread_scope_device> aref(*address);
    aref.fetch_max(cuda_cast<T1>(val), cuda::memory_order(memory_order));
#else
    TL_NOT_IMPLEMENTED();
#endif
  }
}

template <typename T1, typename T2>
TL_DEVICE T1 AtomicMaxRet(T1 *ref, T2 val,
                          int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
  T1 *address = ref;
  if constexpr (tl_atomic_detail::kUseBf16MinMaxCas<NT1>) {
    return tl_atomic_detail::Bf16MinMaxCas<true>(address, cuda_cast<T1>(val),
                                                 memory_order);
  } else if constexpr (std::is_same_v<NT1, half> ||
                       std::is_same_v<NT1, __nv_bfloat16>) {
    unsigned short *address_as_ushort =
        reinterpret_cast<unsigned short *>(address);
    unsigned short val_as_ushort =
        tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
    unsigned short old_val_ushort = *address_as_ushort;
    while (val > *reinterpret_cast<T1 *>(&old_val_ushort)) {
      unsigned short assumed_val_ushort = old_val_ushort;
      old_val_ushort =
          atomicCAS(address_as_ushort, assumed_val_ushort, val_as_ushort);
      if (assumed_val_ushort == old_val_ushort) {
        break;
      }
    }
    return static_cast<T1>(*reinterpret_cast<T1 *>(&old_val_ushort));
  } else {
#if CUDART_VERSION >= 11080
    cuda::atomic_ref<T1, cuda::thread_scope_device> aref(*address);
    return aref.fetch_max(cuda_cast<T1>(val), cuda::memory_order(memory_order));
#else
    TL_NOT_IMPLEMENTED();
#endif
  }
}

template <typename T1, typename T2>
TL_DEVICE void AtomicMin(T1 *ref, T2 val,
                         int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
  T1 *address = ref;
  if constexpr (tl_atomic_detail::kUseBf16MinMaxCas<NT1>) {
    tl_atomic_detail::Bf16MinMaxCas<false>(address, cuda_cast<T1>(val),
                                           memory_order);
  } else if constexpr (std::is_same_v<NT1, half> ||
                       std::is_same_v<NT1, __nv_bfloat16>) {
    // There is no implementation of atomicMin for half and bf16 in cuda.
    // We simulate this process by atomicCAS loop.
    unsigned short *address_as_ushort =
        reinterpret_cast<unsigned short *>(address);
    unsigned short val_as_ushort =
        tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
    unsigned short old_val_ushort = *address_as_ushort;
    while (val < *reinterpret_cast<T1 *>(&old_val_ushort)) {
      unsigned short assumed_val_ushort = old_val_ushort;
      old_val_ushort =
          atomicCAS(address_as_ushort, assumed_val_ushort, val_as_ushort);
      if (assumed_val_ushort == old_val_ushort) {
        break;
      }
    }
  } else {
#if CUDART_VERSION >= 11080
    cuda::atomic_ref<T1, cuda::thread_scope_device> aref(*address);
    aref.fetch_min(cuda_cast<T1>(val), cuda::memory_order(memory_order));
#else
    TL_NOT_IMPLEMENTED();
#endif
  }
}

template <typename T1, typename T2>
TL_DEVICE T1 AtomicMinRet(T1 *ref, T2 val,
                          int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
  T1 *address = ref;
  if constexpr (tl_atomic_detail::kUseBf16MinMaxCas<NT1>) {
    return tl_atomic_detail::Bf16MinMaxCas<false>(address, cuda_cast<T1>(val),
                                                  memory_order);
  } else if constexpr (std::is_same_v<NT1, half> ||
                       std::is_same_v<NT1, __nv_bfloat16>) {
    unsigned short *address_as_ushort =
        reinterpret_cast<unsigned short *>(address);
    unsigned short val_as_ushort =
        tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
    unsigned short old_val_ushort = *address_as_ushort;
    while (val < *reinterpret_cast<T1 *>(&old_val_ushort)) {
      unsigned short assumed_val_ushort = old_val_ushort;
      old_val_ushort =
          atomicCAS(address_as_ushort, assumed_val_ushort, val_as_ushort);
      if (assumed_val_ushort == old_val_ushort) {
        break;
      }
    }
    return static_cast<T1>(*reinterpret_cast<T1 *>(&old_val_ushort));
  } else {
#if CUDART_VERSION >= 11080
    cuda::atomic_ref<T1, cuda::thread_scope_device> aref(*address);
    return aref.fetch_min(cuda_cast<T1>(val), cuda::memory_order(memory_order));
#else
    TL_NOT_IMPLEMENTED();
#endif
  }
}

#if (defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ > 890))
template <typename T1, typename T2>
TL_DEVICE void AtomicAdd(T1 *address, T2 val,
                         int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
  if constexpr (std::is_same_v<NT1, half> ||
                std::is_same_v<NT1, __nv_bfloat16>) {
    if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
      atomicAdd(reinterpret_cast<NT1 *>(address), static_cast<NT1>(val));
    } else {
      // Since atomic ref do not support memory order, we need to inline ptx
      // code here for each situation
      if constexpr (std::is_same_v<NT1, half>) {
        // fp16
        unsigned short ret_val_cast;
        unsigned long long ref_address =
            reinterpret_cast<unsigned long long>(address);
        unsigned short val_cast =
            tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
        tl_atomic_detail::tl_atomic_add_f16(ret_val_cast, ref_address, val_cast,
                                            memory_order);
      } else if constexpr (std::is_same_v<NT1, __nv_bfloat16>) {
        // bf16
        unsigned short ret_val_cast;
        unsigned long long ref_address =
            reinterpret_cast<unsigned long long>(address);
        unsigned short val_cast =
            tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
        tl_atomic_detail::tl_atomic_add_bf16(ret_val_cast, ref_address,
                                             val_cast, memory_order);
      }
    }
  } else {
    atomicAdd(reinterpret_cast<NT1 *>(address), cuda_cast<NT1>(val));
  }
}
#else
template <typename T1, typename T2>
TL_DEVICE void AtomicAdd(T1 *address, T2 val,
                         int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
  (void)memory_order;
  atomicAdd(reinterpret_cast<NT1 *>(address), cuda_cast<NT1>(val));
}
#endif

template <typename T1, typename T2>
TL_DEVICE T1 AtomicAddRet(T1 *address, T2 val,
                          int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
  if constexpr (std::is_same_v<NT1, bfloat16_t>) {
    // Pre-SM80 only: cuda::atomic_ref has no fetch_add for bfloat16_t, so use
    // the atomicAdd overload above. Memory order is dropped, as in AtomicAdd.
    (void)memory_order;
    return static_cast<T1>(
        atomicAdd(reinterpret_cast<NT1 *>(address), cuda_cast<NT1>(val)));
  } else if constexpr (std::is_same_v<NT1, half> ||
                       std::is_same_v<NT1, __nv_bfloat16>) {
    if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
      return static_cast<T1>(
          atomicAdd(reinterpret_cast<NT1 *>(address), static_cast<NT1>(val)));
    } else {
      if constexpr (std::is_same_v<NT1, half>) {
        // fp16
        unsigned short ret_val_cast;
        unsigned long long ref_address =
            reinterpret_cast<unsigned long long>(address);
        unsigned short val_cast =
            tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
        tl_atomic_detail::tl_atomic_add_f16(ret_val_cast, ref_address, val_cast,
                                            memory_order);
        return static_cast<T1>(
            tl_atomic_detail::UnpackBits16<__half>(ret_val_cast));
      } else if constexpr (std::is_same_v<NT1, __nv_bfloat16>) {
        // bf16
        unsigned short ret_val_cast;
        unsigned long long ref_address =
            reinterpret_cast<unsigned long long>(address);
        unsigned short val_cast =
            tl_atomic_detail::PackBits16(cuda_cast<NT1>(val));
        tl_atomic_detail::tl_atomic_add_bf16(ret_val_cast, ref_address,
                                             val_cast, memory_order);
        return static_cast<T1>(
            tl_atomic_detail::UnpackBits16<__nv_bfloat16>(ret_val_cast));
      }
    }
  } else {
#if CUDART_VERSION >= 11080
    cuda::atomic_ref<T1, cuda::thread_scope_device> aref(*address);
    return aref.fetch_add(cuda_cast<T1>(val), cuda::memory_order(memory_order));
#else
    TL_NOT_IMPLEMENTED();
#endif
  }
}

// For vectorized AtomicAdd, we maintain two versions of interfaces:
// 1. AtomicAddxN(dst_type* ref, src_type *val) // Pass pointer
// 2. AtomicAddxN(dst_type* ref, src_type val) // Pass value
template <typename T> TL_DEVICE half2 ToHalf2(T *val) {
  return *reinterpret_cast<const half2 *>(val);
}

template <typename T> TL_DEVICE half2 ToHalf2(T val) {
  return static_cast<half2>(*reinterpret_cast<const half2 *>(&val));
}

TL_DEVICE half2 ToHalf2(half2 val) { return val; }

// fp32 source: convert (round-to-nearest) instead of reinterpreting
TL_DEVICE half2 ToHalf2(float2 val) { return __float22half2_rn(val); }
TL_DEVICE half2 ToHalf2(const float *val) {
  return __float22half2_rn(make_float2(val[0], val[1]));
}
TL_DEVICE half2 ToHalf2(float *val) {
  return ToHalf2(static_cast<const float *>(val));
}

// Here ValType can be either value or value* (pointer)

template <typename ValType>
TL_DEVICE void AtomicAddx2(half_t *ref, ValType val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  half2 add_val = ToHalf2(val);
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    atomicAdd(reinterpret_cast<half2 *>(ref), add_val);
  } else {
    // Since atomicAdd does not support memory order, atomic_ref does not
    // support vectorized atomic operation we can only inline ptx code here
    // Note: Vectorized atomic operations only support global space
    unsigned int ret_val;
    tl_atomic_detail::tl_atomic_add_f16x2(
        ret_val, reinterpret_cast<unsigned long long>(ref),
        *reinterpret_cast<const unsigned int *>(&add_val), memory_order);
  }
}

template <typename ValType>
TL_DEVICE half2
AtomicAddx2Ret(half_t *ref, ValType val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  half2 add_val = ToHalf2(val);
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    return atomicAdd(reinterpret_cast<half2 *>(ref), add_val);
  } else {
    unsigned int ret_val;
    tl_atomic_detail::tl_atomic_add_f16x2(
        ret_val, reinterpret_cast<unsigned long long>(ref),
        *reinterpret_cast<const unsigned int *>(&add_val), memory_order);
    return *reinterpret_cast<const half2 *>(&ret_val);
  }
}

// No single-atomic fp16x4 exists, so this is two per-pair AtomicAddx2Ret
// (per-pair atomic, like the fp32-x4 fallback). Returns uint2 (the half4 store
// type): the two half2 packed.
template <typename SrcType>
TL_DEVICE uint2
AtomicAddx4Ret(half_t *ref, SrcType *val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  half2 prev_lo = AtomicAddx2Ret(ref, val, memory_order);
  half2 prev_hi = AtomicAddx2Ret(ref + 2, val + 2, memory_order);
  uint2 ret;
  ret.x = *reinterpret_cast<const unsigned int *>(&prev_lo);
  ret.y = *reinterpret_cast<const unsigned int *>(&prev_hi);
  return ret;
}

// Conversion only; the packed bf16 atomics below are what need SM80.
template <typename T> TL_DEVICE __nv_bfloat162 ToBfloat162(T *val) {
  return *reinterpret_cast<const __nv_bfloat162 *>(val);
}

template <typename T> TL_DEVICE __nv_bfloat162 ToBfloat162(T val) {
  return static_cast<__nv_bfloat162>(
      *reinterpret_cast<const __nv_bfloat162 *>(&val));
}

TL_DEVICE __nv_bfloat162 ToBfloat162(__nv_bfloat162 val) { return val; }

// fp32 source: convert (round-to-nearest) instead of reinterpreting
TL_DEVICE __nv_bfloat162 ToBfloat162(float2 val) {
  return __float22bfloat162_rn(val);
}
TL_DEVICE __nv_bfloat162 ToBfloat162(const float *val) {
  return __float22bfloat162_rn(make_float2(val[0], val[1]));
}
TL_DEVICE __nv_bfloat162 ToBfloat162(float *val) {
  return ToBfloat162(static_cast<const float *>(val));
}

#if (defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ > 750))
namespace tl_atomic_detail {
// Below sm_90 there is no ordered bf16 atomic add in any width: `atom` with
// vector types requires sm_90, and so does `atom.add.bf16` itself, so the
// pair cannot be decomposed into ordered scalar atomics the way the fp16 path
// does. Emulate the ordering with fences around a relaxed bf16x2 atomicAdd
// instead. `__threadfence()` lowers to `fence.sc.gpu` (MEMBAR.SC.GPU), i.e.
// device scope -- the same scope as the `.gpu` qualifier on the ordered PTX
// above -- and is a two-way barrier, strictly stronger than the one-way
// barrier release/acquire require. So this is conservative rather than lossy:
// it just costs more than the sm_90+ instruction would. One consequence worth
// knowing: for seq_cst this fallback is *stronger* than the sm_90 path, which
// maps seq_cst onto `atom.acq_rel` like the rest of this file does.
TL_DEVICE __nv_bfloat162 tl_atomic_add_v2_bf16_fenced(__nv_bfloat162 *addr,
                                                      __nv_bfloat162 val,
                                                      int memory_order) {
  const bool acq_rel = IsAcqRelLikeMemoryOrder(memory_order);
  if (acq_rel || IsReleaseMemoryOrder(memory_order)) {
    // Prior writes become visible before the add does.
    __threadfence();
  }
  __nv_bfloat162 prev = atomicAdd(addr, val);
  if (acq_rel || IsAcquireLikeMemoryOrder(memory_order)) {
    // Later reads cannot be hoisted above the add.
    __threadfence();
  }
  return prev;
}
} // namespace tl_atomic_detail

template <typename ValType>
TL_DEVICE void AtomicAddx2(bfloat16_t *ref, ValType val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  __nv_bfloat162 add_val = ToBfloat162(val);
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    atomicAdd(reinterpret_cast<__nv_bfloat162 *>(ref), add_val);
  } else {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    unsigned short add_val_x_cast = tl_atomic_detail::PackBits16(add_val.x);
    unsigned short add_val_y_cast = tl_atomic_detail::PackBits16(add_val.y);
    unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
    unsigned short ret_val_x_cast;
    unsigned short ret_val_y_cast;
    tl_atomic_detail::tl_atomic_add_v2_bf16(ret_val_x_cast, ret_val_y_cast,
                                            ref_addr, add_val_x_cast,
                                            add_val_y_cast, memory_order);
#else
    tl_atomic_detail::tl_atomic_add_v2_bf16_fenced(
        reinterpret_cast<__nv_bfloat162 *>(ref), add_val, memory_order);
#endif
  }
}

template <typename src_type>
TL_DEVICE __nv_bfloat162
AtomicAddx2Ret(bfloat16_t *ref, src_type *val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    return atomicAdd(reinterpret_cast<__nv_bfloat162 *>(ref),
                     static_cast<__nv_bfloat162>(
                         *reinterpret_cast<const __nv_bfloat162 *>(val)));
  } else {
    __nv_bfloat162 add_val = *reinterpret_cast<const __nv_bfloat162 *>(val);
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    unsigned short add_val_x_cast = tl_atomic_detail::PackBits16(add_val.x);
    unsigned short add_val_y_cast = tl_atomic_detail::PackBits16(add_val.y);
    unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
    unsigned short ret_val_x_cast;
    unsigned short ret_val_y_cast;
    tl_atomic_detail::tl_atomic_add_v2_bf16(ret_val_x_cast, ret_val_y_cast,
                                            ref_addr, add_val_x_cast,
                                            add_val_y_cast, memory_order);
    return __nv_bfloat162(
        tl_atomic_detail::UnpackBits16<__nv_bfloat16>(ret_val_x_cast),
        tl_atomic_detail::UnpackBits16<__nv_bfloat16>(ret_val_y_cast));
#else
    return tl_atomic_detail::tl_atomic_add_v2_bf16_fenced(
        reinterpret_cast<__nv_bfloat162 *>(ref), add_val, memory_order);
#endif
  }
}

#else
// Pre-SM80 has no packed bf16 atomicAdd and no `atom.*.v2.bf16`: fall back to
// scalar adds like the fp32 helpers below. Atomicity is per element and the
// memory order is dropped.
template <typename ValType>
TL_DEVICE void AtomicAddx2(bfloat16_t *ref, ValType val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  (void)memory_order;
  __nv_bfloat162 add_val = ToBfloat162(val);
  tl_atomic_detail::AtomicAddx2Scalar(ref, bfloat16_t(add_val.x),
                                      bfloat16_t(add_val.y));
}

template <typename src_type>
TL_DEVICE __nv_bfloat162
AtomicAddx2Ret(bfloat16_t *ref, src_type *val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  (void)memory_order;
  __nv_bfloat162 add_val = ToBfloat162(val);
  bfloat16_t prev_x = atomicAdd(ref + 0, bfloat16_t(add_val.x));
  bfloat16_t prev_y = atomicAdd(ref + 1, bfloat16_t(add_val.y));
  return __nv_bfloat162(prev_x.to_nv_bfloat16(), prev_y.to_nv_bfloat16());
}
#endif

// bf16 counterpart of the fp16 AtomicAddx4Ret above.
template <typename SrcType>
TL_DEVICE uint2
AtomicAddx4Ret(bfloat16_t *ref, SrcType *val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  __nv_bfloat162 prev_lo = AtomicAddx2Ret(ref, val, memory_order);
  __nv_bfloat162 prev_hi = AtomicAddx2Ret(ref + 2, val + 2, memory_order);
  uint2 ret;
  ret.x = *reinterpret_cast<const unsigned int *>(&prev_lo);
  ret.y = *reinterpret_cast<const unsigned int *>(&prev_hi);
  return ret;
}

#if (defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ >= 900))
template <typename SrcType>
TL_DEVICE void AtomicAddx4(half_t *ref, SrcType *val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  half2 add_val_lo = ToHalf2(val);
  half2 add_val_hi = ToHalf2(val + 2);
  unsigned short add_val_x_cast = tl_atomic_detail::PackBits16(add_val_lo.x);
  unsigned short add_val_y_cast = tl_atomic_detail::PackBits16(add_val_lo.y);
  unsigned short add_val_z_cast = tl_atomic_detail::PackBits16(add_val_hi.x);
  unsigned short add_val_w_cast = tl_atomic_detail::PackBits16(add_val_hi.y);
  unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
  unsigned short ret_val_x_cast;
  unsigned short ret_val_y_cast;
  unsigned short ret_val_z_cast;
  unsigned short ret_val_w_cast;
  tl_atomic_detail::tl_atomic_add_v4_f16(
      ret_val_x_cast, ret_val_y_cast, ret_val_z_cast, ret_val_w_cast, ref_addr,
      add_val_x_cast, add_val_y_cast, add_val_z_cast, add_val_w_cast,
      memory_order);
}
#else
template <typename SrcType>
TL_DEVICE void AtomicAddx4(half_t *ref, SrcType *val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  AtomicAddx2(ref, val, memory_order);
  AtomicAddx2(ref + 2, val + 2, memory_order);
}
#endif

#if (defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ >= 900))
template <typename SrcType>
TL_DEVICE void AtomicAddx4(bfloat16_t *ref, SrcType *val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  __nv_bfloat162 add_val_lo = ToBfloat162(val);
  __nv_bfloat162 add_val_hi = ToBfloat162(val + 2);
  unsigned short add_val_x_cast = tl_atomic_detail::PackBits16(add_val_lo.x);
  unsigned short add_val_y_cast = tl_atomic_detail::PackBits16(add_val_lo.y);
  unsigned short add_val_z_cast = tl_atomic_detail::PackBits16(add_val_hi.x);
  unsigned short add_val_w_cast = tl_atomic_detail::PackBits16(add_val_hi.y);
  unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
  unsigned short ret_val_x_cast;
  unsigned short ret_val_y_cast;
  unsigned short ret_val_z_cast;
  unsigned short ret_val_w_cast;
  tl_atomic_detail::tl_atomic_add_v4_bf16(
      ret_val_x_cast, ret_val_y_cast, ret_val_z_cast, ret_val_w_cast, ref_addr,
      add_val_x_cast, add_val_y_cast, add_val_z_cast, add_val_w_cast,
      memory_order);
}
#else
template <typename SrcType>
TL_DEVICE void AtomicAddx4(bfloat16_t *ref, SrcType *val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  AtomicAddx2(ref, val, memory_order);
  AtomicAddx2(ref + 2, val + 2, memory_order);
}
#endif

template <typename T> TL_DEVICE float2 ToFloat2(T *val) {
  return *reinterpret_cast<const float2 *>(val);
}

TL_DEVICE float2 ToFloat2(float2 val) { return val; }

template <typename T> TL_DEVICE float4 ToFloat4(T *val) {
  return *reinterpret_cast<const float4 *>(val);
}

TL_DEVICE float4 ToFloat4(float4 val) { return val; }

#if (defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ >= 900))
template <typename ValType>
TL_DEVICE void AtomicAddx2(float *ref, ValType val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  float2 add_val = ToFloat2(val);
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    atomicAdd(reinterpret_cast<float2 *>(ref), add_val);
  } else {
    unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
    float2 ret_val;
    tl_atomic_detail::tl_atomic_add_v2_f32(ret_val.x, ret_val.y, ref_addr,
                                           add_val.x, add_val.y, memory_order);
  }
}

template <typename ValType>
TL_DEVICE float2
AtomicAddx2Ret(float *ref, ValType val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  float2 add_val = ToFloat2(val);
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    return atomicAdd(reinterpret_cast<float2 *>(ref), add_val);
  } else {
    unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
    float2 ret_val;
    tl_atomic_detail::tl_atomic_add_v2_f32(ret_val.x, ret_val.y, ref_addr,
                                           add_val.x, add_val.y, memory_order);
    return ret_val;
  }
}

template <typename ValType>
TL_DEVICE void AtomicAddx4(float *ref, ValType val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  float4 add_val = ToFloat4(val);
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    atomicAdd(reinterpret_cast<float4 *>(ref), add_val);
  } else {
    // Since atomicAdd does not support memory order, atomic_ref does not
    // support vectorized atomic operation we can only inline ptx code here
    // Note: Vectorized atomic operations only support global space
    unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
    float4 ret_val;
    tl_atomic_detail::tl_atomic_add_v4_f32(
        ret_val.x, ret_val.y, ret_val.z, ret_val.w, ref_addr, add_val.x,
        add_val.y, add_val.z, add_val.w, memory_order);
  }
}

template <typename ValType>
TL_DEVICE float4
AtomicAddx4Ret(float *ref, ValType val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  float4 add_val = ToFloat4(val);
  if (tl_atomic_detail::IsRelaxedMemoryOrder(memory_order)) {
    return atomicAdd(reinterpret_cast<float4 *>(ref), add_val);
  } else {
    unsigned long long ref_addr = reinterpret_cast<unsigned long long>(ref);
    float4 ret_val;
    tl_atomic_detail::tl_atomic_add_v4_f32(
        ret_val.x, ret_val.y, ret_val.z, ret_val.w, ref_addr, add_val.x,
        add_val.y, add_val.z, add_val.w, memory_order);
    return ret_val;
  }
}
#else
template <typename ValType>
TL_DEVICE void AtomicAddx2(float *ref, ValType val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  (void)memory_order;
  float2 add_val = ToFloat2(val);
  tl_atomic_detail::AtomicAddx2Scalar(ref, add_val.x, add_val.y);
}

template <typename ValType>
TL_DEVICE float2
AtomicAddx2Ret(float *ref, ValType val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  (void)memory_order;
  float2 add_val = ToFloat2(val);
  return tl_atomic_detail::AtomicAddx2ScalarRet(ref, add_val);
}

template <typename ValType>
TL_DEVICE void AtomicAddx4(float *ref, ValType val,
                           int memory_order = int(cuda::memory_order_relaxed)) {
  (void)memory_order;
  float4 add_val = ToFloat4(val);
  tl_atomic_detail::AtomicAddx4Scalar(ref, add_val.x, add_val.y, add_val.z,
                                      add_val.w);
}

template <typename ValType>
TL_DEVICE float4
AtomicAddx4Ret(float *ref, ValType val,
               int memory_order = int(cuda::memory_order_relaxed)) {
  (void)memory_order;
  float4 add_val = ToFloat4(val);
  return tl_atomic_detail::AtomicAddx4ScalarRet(ref, add_val);
}
#endif

template <typename T> TL_DEVICE T AtomicLoad(T *ref, int memory_order) {
#if CUDART_VERSION >= 11080
  cuda::atomic_ref<T, cuda::thread_scope_device> aref(*ref);
  return aref.load(cuda::memory_order(memory_order));
#else
  TL_NOT_IMPLEMENTED();
#endif
}

template <typename T1, typename T2>
TL_DEVICE void AtomicStore(T1 *ref, T2 value, int memory_order) {
#if CUDART_VERSION >= 11080
  cuda::atomic_ref<T1, cuda::thread_scope_device> aref(*ref);
  aref.store(cuda_cast<T1>(value), cuda::memory_order(memory_order));
#else
  TL_NOT_IMPLEMENTED();
#endif
}

template <typename T1, typename T2>
TL_DEVICE void AtomicOr(T1 *ref, T2 value,
                        int memory_order = int(cuda::memory_order_relaxed)) {
  using NT1 = typename normalize_atomic_type<T1>::type;
#if CUDART_VERSION >= 11080
  if constexpr (std::is_same_v<NT1, int> || std::is_same_v<NT1, unsigned int>) {
    uint32_t val = static_cast<uint32_t>(value);
    auto addr = reinterpret_cast<unsigned long long>(ref);
    if (memory_order == int(cuda::memory_order_release)) {
      asm volatile("red.release.gpu.global.or.b32 [%0], %1;" ::"l"(addr),
                   "r"(val));
    } else if (memory_order == int(cuda::memory_order_acq_rel)) {
      asm volatile("red.acq_rel.gpu.global.or.b32 [%0], %1;" ::"l"(addr),
                   "r"(val));
    } else if (memory_order == int(cuda::memory_order_acquire)) {
      asm volatile("red.acquire.gpu.global.or.b32 [%0], %1;" ::"l"(addr),
                   "r"(val));
    } else if (memory_order == int(cuda::memory_order_relaxed)) {
      asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;" ::"l"(addr),
                   "r"(val));
    } else {
      cuda::atomic_ref<NT1, cuda::thread_scope_device> aref(*ref);
      aref.fetch_or(cuda_cast<NT1>(value), cuda::memory_order(memory_order));
    }
  } else if constexpr (std::is_same_v<NT1, unsigned long long>) {
    unsigned long long val = static_cast<unsigned long long>(value);
    auto addr = reinterpret_cast<unsigned long long>(ref);
    if (memory_order == int(cuda::memory_order_release)) {
      asm volatile("red.release.gpu.global.or.b64 [%0], %1;" ::"l"(addr),
                   "l"(val));
    } else if (memory_order == int(cuda::memory_order_acq_rel)) {
      asm volatile("red.acq_rel.gpu.global.or.b64 [%0], %1;" ::"l"(addr),
                   "l"(val));
    } else if (memory_order == int(cuda::memory_order_acquire)) {
      asm volatile("red.acquire.gpu.global.or.b64 [%0], %1;" ::"l"(addr),
                   "l"(val));
    } else if (memory_order == int(cuda::memory_order_relaxed)) {
      asm volatile("red.relaxed.gpu.global.or.b64 [%0], %1;" ::"l"(addr),
                   "l"(val));
    } else {
      cuda::atomic_ref<NT1, cuda::thread_scope_device> aref(*ref);
      aref.fetch_or(cuda_cast<NT1>(value), cuda::memory_order(memory_order));
    }
  } else {
    cuda::atomic_ref<NT1, cuda::thread_scope_device> aref(*ref);
    aref.fetch_or(cuda_cast<NT1>(value), cuda::memory_order(memory_order));
  }
#else
  TL_NOT_IMPLEMENTED();
#endif
}
