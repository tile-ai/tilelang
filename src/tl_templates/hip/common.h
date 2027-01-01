#pragma once

#include "atomic.h"
#include <hip/amd_detail/amd_warp_functions.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>
#include <type_traits>

#define HIPRT_INF_F __int_as_float(0x7f800000)
#define HIPRT_NEGINF_F __int_as_float(0xff800000)
#define HIPRT_NAN_F __int_as_float(0x7fffffff)
#define HIPRT_MIN_DENORM_F __int_as_float(0x00000001)
#define HIPRT_MAX_NORMAL_F __int_as_float(0x7f7fffff)
#define HIPRT_NEG_ZERO_F __int_as_float(0x80000000)
#define HIPRT_ZERO_F 0.0f
#define HIPRT_ONE_F 1.0f

/* double precision constants */
#define HIPRT_INF __hiloint2double(0x7ff00000, 0x00000000)
#define HIPRT_NAN __hiloint2double(0xfff80000, 0x00000000)

#define uint unsigned int
#define uchar unsigned char
#define ushort unsigned short

#define TL_DEVICE __forceinline__ __device__
#define TL_DEVICE_NOINLINE __noinline__ __device__

#define TILELANG_CHECK(stmt)                                                   \
  do {                                                                         \
    hipError_t __err = (stmt);                                                 \
    if (__err != hipSuccess) {                                                 \
      snprintf(error_buf, ERROR_BUF_SIZE, "%s:%d: %s - %s", __FILE__,          \
               __LINE__, hipGetErrorName(__err), hipGetErrorString(__err));    \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define TILELANG_CHECK_LAST_ERROR(kernel_name)                                 \
  do {                                                                         \
    hipError_t __err = hipGetLastError();                                      \
    if (__err != hipSuccess) {                                                 \
      snprintf(error_buf, ERROR_BUF_SIZE, "kernel_name: %s - %s",              \
               hipGetErrorName(__err), hipGetErrorString(__err));              \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define half _Float16
#define __float2half_rn(x) half(x)

using float16_t = _Float16;
using float16x2 =
    __attribute__((__vector_size__(2 * sizeof(float16_t)))) float16_t;
using float16x4 =
    __attribute__((__vector_size__(4 * sizeof(float16_t)))) float16_t;
using float16x8 =
    __attribute__((__vector_size__(8 * sizeof(float16_t)))) float16_t;
using float16x16 =
    __attribute__((__vector_size__(16 * sizeof(float16_t)))) float16_t;

using half_t = float16_t;

using bfloat16_t = hip_bfloat16;

struct bfloat16x2 {
  bfloat16_t x, y;
};

struct bfloat16x4 {
  bfloat16_t data[4];
};

struct bfloat16x8 {
  bfloat16_t data[8];
};

struct bfloat16x16 {
  bfloat16_t data[16];
};

typedef
    __attribute__((__vector_size__(4 * sizeof(short)))) short bfloat16x4_vec;
typedef
    __attribute__((__vector_size__(8 * sizeof(short)))) short bfloat16x8_vec;

using int32x4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x16 = __attribute__((__vector_size__(16 * sizeof(int)))) int;
using float32x4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using float32x16 = __attribute__((__vector_size__(16 * sizeof(float)))) float;
using float32x32 = __attribute__((__vector_size__(32 * sizeof(float)))) float;

using int8x4 = __attribute__((__vector_size__(4 * sizeof(int8_t)))) int8_t;

// Pack two half_t values.
TL_DEVICE unsigned __pack_half2(const half_t x, const half_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

// Pack two bfloat16_t values.
TL_DEVICE unsigned __pack_bfloat162(const bfloat16_t x, const bfloat16_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

TL_DEVICE int tl_dp4a_fallback(const int a, const int b, int c) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ai = static_cast<int8_t>((a >> (8 * i)) & 0xff);
    const int bi = static_cast<int8_t>((b >> (8 * i)) & 0xff);
    c += ai * bi;
  }
  return c;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||    \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define TL_AMDGPU_HAS_SUDOT4 1
#endif

#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) ||       \
    defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) ||       \
    defined(__gfx950__) || defined(__gfx1011__) || defined(__gfx1012__) ||     \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) ||    \
    defined(__gfx1034__) || defined(__gfx1035__) ||                            \
    defined(TL_AMDGPU_HAS_SUDOT4)
#define TL_AMDGPU_HAS_SDOT4 1
#endif

TL_DEVICE int tl_dp4a(const int a, const int b, const int c) {
#if defined(TL_AMDGPU_HAS_SUDOT4)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(TL_AMDGPU_HAS_SDOT4)
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  return tl_dp4a_fallback(a, b, c);
#endif
}

template <typename InDatatype, typename OutDatatype>
TL_DEVICE void DP4A(const InDatatype *a, const InDatatype *b, OutDatatype *c) {
  static_assert(sizeof(InDatatype) == 1,
                "DP4A expects a pointer to packed int8 lanes");
  static_assert(sizeof(OutDatatype) == sizeof(int),
                "DP4A expects 4-byte accumulator/output type");
  int a_int;
  int b_int;
  int c_int;
  __builtin_memcpy(&a_int, a, sizeof(a_int));
  __builtin_memcpy(&b_int, b, sizeof(b_int));
  __builtin_memcpy(&c_int, c, sizeof(c_int));
  const int out = tl_dp4a(a_int, b_int, c_int);
  __builtin_memcpy(c, &out, sizeof(out));
}

// __habs overloads for hip_bfloat16 and float16_t to resolve ambiguity on ROCm.
// hip_bfloat16 != __hip_bfloat16, and float16_t != __half, so the standard
// __habs overloads don't match exactly, causing ambiguous overload errors.
// Use __builtin_memcpy instead of reinterpret_cast to avoid strict-aliasing UB.
__device__ __forceinline__ hip_bfloat16 __habs(hip_bfloat16 a) {
  uint16_t bits;
  __builtin_memcpy(&bits, &a, sizeof(bits));
  bits &= 0x7FFFu;
  hip_bfloat16 result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
}
__device__ __forceinline__ float16_t __habs(float16_t a) {
  uint16_t bits;
  __builtin_memcpy(&bits, &a, sizeof(bits));
  bits &= 0x7FFFu;
  float16_t result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
}

// 16-bit math bridges for HIPMath's lowered h* names.
// Scalar float16 uses half_t (_Float16), vectorized float16 lane loads extract
// __half from half2, and scalar/vectorized bfloat16 use bfloat16_t
// (hip_bfloat16). Because ROCm headers overload hexp/hlog/... for __half and
// __hip_bfloat16 simultaneously, calling them with half_t or bfloat16_t is
// ambiguous without exact overloads, and ops outside <hip/hip_fp16.h> have no
// 16-bit overloads at all.
#define TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hname, f32_fn)                   \
  TL_DEVICE half_t hname(half_t x) {                                           \
    return static_cast<__half_raw>(hname(__half{__half_raw{x}})).data;         \
  }                                                                            \
  TL_DEVICE bfloat16_t hname(bfloat16_t x) {                                   \
    return bfloat16_t(f32_fn(static_cast<float>(x)));                          \
  }

TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hexp, expf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hexp2, exp2f)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hexp10, exp10f)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hlog, logf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hlog2, log2f)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hlog10, log10f)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hsin, sinf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hcos, cosf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hsqrt, sqrtf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hrsqrt, rsqrtf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hfloor, floorf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hceil, ceilf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(hrint, nearbyintf)
TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH(htrunc, truncf)

#undef TL_HIP_DEFINE_NATIVE_16BIT_UNARY_MATH

// Function templates for __half defer to any non-template __half overload that
// a ROCm toolkit header may provide while still matching vectorized half2 lanes
// when the header omits the op.
#define TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hname, f32_fn)                      \
  TL_DEVICE half_t hname(half_t x) {                                           \
    return static_cast<half_t>(f32_fn(static_cast<float>(x)));                 \
  }                                                                            \
  TL_DEVICE bfloat16_t hname(bfloat16_t x) {                                   \
    return bfloat16_t(f32_fn(static_cast<float>(x)));                          \
  }                                                                            \
  template <typename = void> TL_DEVICE __half hname(__half x) {                \
    return __float2half(f32_fn(__half2float(x)));                              \
  }

TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(htan, tanf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hsinh, sinhf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hcosh, coshf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(htanh, tanhf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hatan, atanf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(herf, erff)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hnearbyint, nearbyintf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hasin, asinf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hacos, acosf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hasinh, asinhf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hacosh, acoshf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hatanh, atanhf)
TL_HIP_DEFINE_F32_16BIT_UNARY_MATH(hlog1p, log1pf)

#undef TL_HIP_DEFINE_F32_16BIT_UNARY_MATH

template <typename T> TL_DEVICE half_t hpow(half_t x, T y) {
  return static_cast<half_t>(
      powf(static_cast<float>(x), static_cast<float>(y)));
}
template <typename T> TL_DEVICE bfloat16_t hpow(bfloat16_t x, T y) {
  return bfloat16_t(powf(static_cast<float>(x), static_cast<float>(y)));
}
template <typename T> TL_DEVICE __half hpow(__half x, T y) {
  return __float2half(powf(__half2float(x), static_cast<float>(y)));
}

template <typename T> TL_DEVICE half_t hatan2(half_t x, T y) {
  return static_cast<half_t>(
      atan2f(static_cast<float>(x), static_cast<float>(y)));
}
template <typename T> TL_DEVICE bfloat16_t hatan2(bfloat16_t x, T y) {
  return bfloat16_t(atan2f(static_cast<float>(x), static_cast<float>(y)));
}
template <typename T> TL_DEVICE __half hatan2(__half x, T y) {
  return __float2half(atan2f(__half2float(x), static_cast<float>(y)));
}

template <typename T> TL_DEVICE half_t hhypot(half_t x, T y) {
  return static_cast<half_t>(
      hypotf(static_cast<float>(x), static_cast<float>(y)));
}
template <typename T> TL_DEVICE bfloat16_t hhypot(bfloat16_t x, T y) {
  return bfloat16_t(hypotf(static_cast<float>(x), static_cast<float>(y)));
}
template <typename T> TL_DEVICE __half hhypot(__half x, T y) {
  return __float2half(hypotf(__half2float(x), static_cast<float>(y)));
}

namespace tl_hip_math_detail {

template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
TL_DEVICE int clamp_ldexp_exp(I n) {
  if constexpr (std::is_signed_v<I>) {
    const int64_t wide = static_cast<int64_t>(n);
    if (wide < -2048) {
      return -2048;
    }
    if (wide > 2048) {
      return 2048;
    }
    return static_cast<int>(wide);
  } else {
    const uint64_t wide = static_cast<uint64_t>(n);
    return wide > 2048u ? 2048 : static_cast<int>(wide);
  }
}

template <typename T> TL_DEVICE float fmod16_to_f32(float xf, T y) {
  using RawT = std::remove_cv_t<T>;
  if constexpr (std::is_same_v<RawT, double>) {
    return static_cast<float>(fmod(static_cast<double>(xf), y));
  } else if constexpr (std::is_integral_v<RawT>) {
    uint64_t abs_y = 0ull;
    if constexpr (std::is_signed_v<RawT>) {
      abs_y = y < static_cast<RawT>(0) ? (0ull - static_cast<uint64_t>(y))
                                       : static_cast<uint64_t>(y);
    } else {
      abs_y = static_cast<uint64_t>(y);
    }
    if (abs_y == 0ull || !isfinite(xf)) {
      return fmodf(xf, 0.0f);
    }
    if (abs_y <= (1ull << 53)) {
      return static_cast<float>(
          fmod(static_cast<double>(xf), static_cast<double>(abs_y)));
    }
    uint32_t x_bits = 0u;
    __builtin_memcpy(&x_bits, &xf, sizeof(x_bits));
    const int exp = static_cast<int>((x_bits >> 23) & 0xFFu) - 127;
    if (exp < 53) {
      return xf;
    }
    const uint64_t mant24 =
        (1ull << 23) | static_cast<uint64_t>(x_bits & 0x7FFFFFu);
    uint64_t rem = mant24 % abs_y;
    const int shift = exp - 23;
    for (int b = 0; b < shift; ++b) {
      rem = (rem >= abs_y - rem) ? (rem - (abs_y - rem)) : (rem + rem);
    }
    return copysignf(static_cast<float>(rem), xf);
  } else {
    return fmodf(xf, static_cast<float>(y));
  }
}

TL_DEVICE uint16_t raw_bits16(half_t x) {
  uint16_t u;
  __builtin_memcpy(&u, &x, sizeof(u));
  return u;
}
TL_DEVICE uint16_t raw_bits16(__half x) { return __half_as_ushort(x); }
TL_DEVICE uint16_t raw_bits16(bfloat16_t x) {
  return static_cast<uint16_t>(x.data);
}

TL_DEVICE half_t half_t_from_bits16(uint16_t u) {
  half_t x;
  __builtin_memcpy(&x, &u, sizeof(x));
  return x;
}
TL_DEVICE __half half_from_bits16(uint16_t u) { return __ushort_as_half(u); }
TL_DEVICE bfloat16_t bfloat16_from_bits16(uint16_t u) {
  bfloat16_t x;
  x.data = u;
  return x;
}

TL_DEVICE uint16_t sign_mask16(half_t y) { return raw_bits16(y) & 0x8000u; }
TL_DEVICE uint16_t sign_mask16(__half y) { return raw_bits16(y) & 0x8000u; }
TL_DEVICE uint16_t sign_mask16(bfloat16_t y) { return raw_bits16(y) & 0x8000u; }
TL_DEVICE uint16_t sign_mask16(float y) {
  uint32_t u;
  __builtin_memcpy(&u, &y, sizeof(u));
  return static_cast<uint16_t>((u >> 16) & 0x8000u);
}
TL_DEVICE uint16_t sign_mask16(double y) {
  uint64_t u;
  __builtin_memcpy(&u, &y, sizeof(u));
  return static_cast<uint16_t>((u >> 48) & 0x8000u);
}
template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
TL_DEVICE uint16_t sign_mask16(I y) {
  if constexpr (std::is_signed_v<I>) {
    return y < static_cast<I>(0) ? 0x8000u : 0x0000u;
  } else {
    (void)y;
    return 0x0000u;
  }
}

TL_DEVICE uint64_t f32_bits_to_f64_bits(uint32_t u) {
  const uint64_t sign = static_cast<uint64_t>(u & 0x80000000u) << 32;
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return sign | (0x7FFull << 52) | (static_cast<uint64_t>(mant) << 29);
  }
  if (exp == 0) {
    if (mant == 0) {
      return sign;
    }
    const int shift = __builtin_clz(mant) - 8;
    const uint64_t exp64 = static_cast<uint64_t>(897 - shift);
    const uint64_t frac23 = static_cast<uint64_t>((mant << shift) & 0x7FFFFFu);
    return sign | (exp64 << 52) | (frac23 << 29);
  }
  return sign | ((static_cast<uint64_t>(exp) + 896ull) << 52) |
         (static_cast<uint64_t>(mant) << 29);
}

TL_DEVICE uint64_t f16_bits_to_f64_bits(uint16_t u) {
  const uint64_t sign = static_cast<uint64_t>(u & 0x8000u) << 48;
  const uint32_t exp = (u >> 10) & 0x1Fu;
  const uint32_t mant = u & 0x3FFu;
  if (exp == 0x1Fu) {
    return sign | (0x7FFull << 52) | (static_cast<uint64_t>(mant) << 42);
  }
  if (exp == 0) {
    if (mant == 0) {
      return sign;
    }
    const int shift = __builtin_clz(mant) - 21;
    const uint64_t exp64 = static_cast<uint64_t>(1009 - shift);
    const uint64_t frac10 = static_cast<uint64_t>((mant << shift) & 0x3FFu);
    return sign | (exp64 << 52) | (frac10 << 42);
  }
  return sign | ((static_cast<uint64_t>(exp) + 1008ull) << 52) |
         (static_cast<uint64_t>(mant) << 42);
}

TL_DEVICE uint64_t to_f64_bits(half_t y) {
  return f16_bits_to_f64_bits(raw_bits16(y));
}
TL_DEVICE uint64_t to_f64_bits(__half y) {
  return f16_bits_to_f64_bits(raw_bits16(y));
}
TL_DEVICE uint64_t to_f64_bits(bfloat16_t y) {
  return f32_bits_to_f64_bits(static_cast<uint32_t>(raw_bits16(y)) << 16);
}
TL_DEVICE uint64_t to_f64_bits(float y) {
  uint32_t u;
  __builtin_memcpy(&u, &y, sizeof(u));
  return f32_bits_to_f64_bits(u);
}
TL_DEVICE uint64_t to_f64_bits(double y) {
  uint64_t u;
  __builtin_memcpy(&u, &y, sizeof(u));
  return u;
}
template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
TL_DEVICE uint64_t to_f64_bits(I y) {
  if (y == static_cast<I>(0)) {
    return 0ull;
  }
  uint64_t sign = 0ull;
  uint64_t mag = 0ull;
  if constexpr (std::is_signed_v<I>) {
    if (y < static_cast<I>(0)) {
      sign = 1ull << 63;
      mag = 0ull - static_cast<uint64_t>(y);
    } else {
      mag = static_cast<uint64_t>(y);
    }
  } else {
    mag = static_cast<uint64_t>(y);
  }
  const int msb = 63 - __builtin_clzll(mag);
  const uint64_t exp64 = static_cast<uint64_t>(1023 + msb);
  uint64_t mant52 = 0ull;
  if (msb <= 52) {
    mant52 = (mag << (52 - msb)) & 0x000FFFFFFFFFFFFFull;
  } else {
    const int shift = msb - 52;
    mant52 = (mag >> shift) & 0x000FFFFFFFFFFFFFull;
    // Sticky round-to-odd preserves exact ordering against all 16-bit floats
    // (whose binary64 significands have zeros in the low 42+ bits).
    if ((mag & ((1ull << shift) - 1ull)) != 0ull) {
      mant52 |= 1ull;
    }
  }
  return sign | (exp64 << 52) | mant52;
}

TL_DEVICE uint16_t nextafter_bits16(uint16_t ux, uint64_t bx, uint64_t by) {
  constexpr uint64_t kAbsMask = 0x7FFFFFFFFFFFFFFFull;
  constexpr uint64_t kInfBits = 0x7FF0000000000000ull;
  const uint64_t ax = bx & kAbsMask;
  const uint64_t ay = by & kAbsMask;
  if (ax > kInfBits || ay > kInfBits) {
    return 0x7FFFu;
  }
  const uint16_t y_sign16 = static_cast<uint16_t>((by >> 48) & 0x8000u);
  if ((ax | ay) == 0) {
    return y_sign16;
  }
  if (bx == by) {
    return ux;
  }
  if (ax == 0) {
    return static_cast<uint16_t>(y_sign16 | 0x0001u);
  }
  const bool x_neg = (bx >> 63) != 0;
  const bool y_neg = (by >> 63) != 0;
  const bool y_gt_x =
      (x_neg != y_neg) ? x_neg : (x_neg ? (ay < ax) : (ay > ax));
  const bool step_away = x_neg ? !y_gt_x : y_gt_x;
  return static_cast<uint16_t>(step_away ? (ux + 1u) : (ux - 1u));
}

} // namespace tl_hip_math_detail

template <typename T> TL_DEVICE half_t hfmod(half_t x, T y) {
  return static_cast<half_t>(
      tl_hip_math_detail::fmod16_to_f32(static_cast<float>(x), y));
}
template <typename T> TL_DEVICE bfloat16_t hfmod(bfloat16_t x, T y) {
  return bfloat16_t(
      tl_hip_math_detail::fmod16_to_f32(static_cast<float>(x), y));
}
template <typename T> TL_DEVICE __half hfmod(__half x, T y) {
  return __float2half(tl_hip_math_detail::fmod16_to_f32(__half2float(x), y));
}

template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
TL_DEVICE half_t hldexp(half_t x, I n) {
  return static_cast<half_t>(
      ldexpf(static_cast<float>(x), tl_hip_math_detail::clamp_ldexp_exp(n)));
}
template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
TL_DEVICE bfloat16_t hldexp(bfloat16_t x, I n) {
  return bfloat16_t(
      ldexpf(static_cast<float>(x), tl_hip_math_detail::clamp_ldexp_exp(n)));
}
template <typename I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
TL_DEVICE __half hldexp(__half x, I n) {
  return __float2half(
      ldexpf(__half2float(x), tl_hip_math_detail::clamp_ldexp_exp(n)));
}

template <typename T> TL_DEVICE half_t hcopysign(half_t x, T y) {
  const uint16_t bits = (tl_hip_math_detail::raw_bits16(x) & 0x7FFFu) |
                        tl_hip_math_detail::sign_mask16(y);
  return tl_hip_math_detail::half_t_from_bits16(bits);
}
template <typename T> TL_DEVICE bfloat16_t hcopysign(bfloat16_t x, T y) {
  const uint16_t bits = (tl_hip_math_detail::raw_bits16(x) & 0x7FFFu) |
                        tl_hip_math_detail::sign_mask16(y);
  return tl_hip_math_detail::bfloat16_from_bits16(bits);
}
template <typename T> TL_DEVICE __half hcopysign(__half x, T y) {
  const uint16_t bits = (tl_hip_math_detail::raw_bits16(x) & 0x7FFFu) |
                        tl_hip_math_detail::sign_mask16(y);
  return tl_hip_math_detail::half_from_bits16(bits);
}

template <typename T> TL_DEVICE half_t hnextafter(half_t x, T y) {
  const uint16_t ux = tl_hip_math_detail::raw_bits16(x);
  const uint16_t out = tl_hip_math_detail::nextafter_bits16(
      ux, tl_hip_math_detail::to_f64_bits(x),
      tl_hip_math_detail::to_f64_bits(y));
  return tl_hip_math_detail::half_t_from_bits16(out);
}
template <typename T> TL_DEVICE bfloat16_t hnextafter(bfloat16_t x, T y) {
  const uint16_t ux = tl_hip_math_detail::raw_bits16(x);
  const uint16_t out = tl_hip_math_detail::nextafter_bits16(
      ux, tl_hip_math_detail::to_f64_bits(x),
      tl_hip_math_detail::to_f64_bits(y));
  return tl_hip_math_detail::bfloat16_from_bits16(out);
}
template <typename T> TL_DEVICE __half hnextafter(__half x, T y) {
  const uint16_t ux = tl_hip_math_detail::raw_bits16(x);
  const uint16_t out = tl_hip_math_detail::nextafter_bits16(
      ux, tl_hip_math_detail::to_f64_bits(x),
      tl_hip_math_detail::to_f64_bits(y));
  return tl_hip_math_detail::half_from_bits16(out);
}

namespace tl {

// Scalar max/min. The float/double overloads use the fmax/fmin builtins so
// that NaN inputs follow IEEE semantics (and the compiler can fuse v_max3).
template <typename T> TL_DEVICE T max(T x, T y) { return x > y ? x : y; }
TL_DEVICE float max(float x, float y) { return __builtin_fmaxf(x, y); }
TL_DEVICE double max(double x, double y) { return __builtin_fmax(x, y); }

template <typename T> TL_DEVICE T min(T x, T y) { return x < y ? x : y; }
TL_DEVICE float min(float x, float y) { return __builtin_fminf(x, y); }
TL_DEVICE double min(double x, double y) { return __builtin_fmin(x, y); }

// Packed x2 element-wise math helpers (HIP scalar fallbacks)
//
// HIP does not expose packed-FP32x2 instructions, so we provide per-lane
// scalar fallbacks to keep the TileLang language surface portable.

TL_DEVICE float2 add2(float2 a, float2 b) {
  float2 out;
  out.x = a.x + b.x;
  out.y = a.y + b.y;
  return out;
}

TL_DEVICE float2 sub2(float2 a, float2 b) {
  float2 out;
  out.x = a.x - b.x;
  out.y = a.y - b.y;
  return out;
}

TL_DEVICE float2 mul2(float2 a, float2 b) {
  float2 out;
  out.x = a.x * b.x;
  out.y = a.y * b.y;
  return out;
}

TL_DEVICE float2 fma2(float2 a, float2 b, float2 c) {
  float2 out;
  out.x = a.x * b.x + c.x;
  out.y = a.y * b.y + c.y;
  return out;
}

TL_DEVICE float2 max2(float2 a, float2 b) {
  float2 out;
  out.x = (a.x > b.x) ? a.x : b.x;
  out.y = (a.y > b.y) ? a.y : b.y;
  return out;
}

TL_DEVICE float2 min2(float2 a, float2 b) {
  float2 out;
  out.x = (a.x < b.x) ? a.x : b.x;
  out.y = (a.y < b.y) ? a.y : b.y;
  return out;
}

TL_DEVICE float2 abs2(float2 a) {
  float2 out;
  out.x = (a.x >= 0.0f) ? a.x : -a.x;
  out.y = (a.y >= 0.0f) ? a.y : -a.y;
  return out;
}

// Packed bfloat16x2 overloads for uint1 carrier.
// On HIP, uint1 = HIP_vector_type<unsigned int, 1> (32-bit), already defined
// by ROCm via amd_hip_vector_types.h — no additional typedef needed.
// A packed bfloat16x2 word layout:
//   bits [15: 0] = first  bfloat16 (sign at bit 15)
//   bits [31:16] = second bfloat16 (sign at bit 31)
// These overloads are required by the HIP codegen's ShuffleNode packing path
// (VisitExpr_ ShuffleNode emits uint1{__pack_bfloat162(a, b)}).
TL_DEVICE uint1 abs2(uint1 val) {
  // Clear both sign bits simultaneously.
  return uint1{val.x & 0x7FFF7FFFu};
}
TL_DEVICE uint1 max2(uint1 a, uint1 b) {
  bfloat16_t a0, a1, b0, b1;
  __builtin_memcpy(&a0, &a.x, sizeof(a0));
  __builtin_memcpy(&a1, (char *)&a.x + 2, sizeof(a1));
  __builtin_memcpy(&b0, &b.x, sizeof(b0));
  __builtin_memcpy(&b1, (char *)&b.x + 2, sizeof(b1));
  bfloat16_t r0 = (float)a0 > (float)b0 ? a0 : b0;
  bfloat16_t r1 = (float)a1 > (float)b1 ? a1 : b1;
  return uint1{__pack_bfloat162(r0, r1)};
}
TL_DEVICE uint1 min2(uint1 a, uint1 b) {
  bfloat16_t a0, a1, b0, b1;
  __builtin_memcpy(&a0, &a.x, sizeof(a0));
  __builtin_memcpy(&a1, (char *)&a.x + 2, sizeof(a1));
  __builtin_memcpy(&b0, &b.x, sizeof(b0));
  __builtin_memcpy(&b1, (char *)&b.x + 2, sizeof(b1));
  bfloat16_t r0 = (float)a0 < (float)b0 ? a0 : b0;
  bfloat16_t r1 = (float)a1 < (float)b1 ? a1 : b1;
  return uint1{__pack_bfloat162(r0, r1)};
}
TL_DEVICE uint1 add2(uint1 a, uint1 b) {
  bfloat16_t a0, a1, b0, b1;
  __builtin_memcpy(&a0, &a.x, sizeof(a0));
  __builtin_memcpy(&a1, (char *)&a.x + 2, sizeof(a1));
  __builtin_memcpy(&b0, &b.x, sizeof(b0));
  __builtin_memcpy(&b1, (char *)&b.x + 2, sizeof(b1));
  bfloat16_t r0 = (bfloat16_t)((float)a0 + (float)b0);
  bfloat16_t r1 = (bfloat16_t)((float)a1 + (float)b1);
  return uint1{__pack_bfloat162(r0, r1)};
}
TL_DEVICE uint1 mul2(uint1 a, uint1 b) {
  bfloat16_t a0, a1, b0, b1;
  __builtin_memcpy(&a0, &a.x, sizeof(a0));
  __builtin_memcpy(&a1, (char *)&a.x + 2, sizeof(a1));
  __builtin_memcpy(&b0, &b.x, sizeof(b0));
  __builtin_memcpy(&b1, (char *)&b.x + 2, sizeof(b1));
  bfloat16_t r0 = (bfloat16_t)((float)a0 * (float)b0);
  bfloat16_t r1 = (bfloat16_t)((float)a1 * (float)b1);
  return uint1{__pack_bfloat162(r0, r1)};
}

// Any
template <typename T> TL_DEVICE bool Any(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (a[i]) {
      return true;
    }
  }
  return false;
}

// All
template <typename T> TL_DEVICE bool All(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (!a[i]) {
      return false;
    }
  }
  return true;
}

// TODO(gong): support shfl_sync(rocm 7.1.1 provide shfl_sync)
// shfl_sync func
template <typename T> TL_DEVICE T shfl_xor(T val, int delta) {
  return __shfl_xor(val, delta);
}

template <typename T> TL_DEVICE T shfl_down(T val, int delta) {
  return __shfl_down(val, delta);
}

template <typename T> TL_DEVICE T shfl_up(T val, int delta) {
  return __shfl_up(val, delta);
}

template <typename T> TL_DEVICE T shfl(T val, int srcLane) {
  return __shfl(val, srcLane);
}

// specialize half_t
template <> TL_DEVICE half_t shfl_xor(half_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_xor(f, delta);
  return half_t(r);
}

template <> TL_DEVICE half_t shfl_down(half_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_down(f, delta);
  return half_t(r);
}

template <> TL_DEVICE half_t shfl_up(half_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_up(f, delta);
  return half_t(r);
}

template <> TL_DEVICE half_t shfl(half_t val, int srcLane) {
  float f = static_cast<float>(val);
  float r = __shfl(f, srcLane);
  return half_t(r);
}

// specialize bfloat16_t
template <> TL_DEVICE bfloat16_t shfl_xor(bfloat16_t val, int laneMask) {
  float f = static_cast<float>(val);
  float r = __shfl_xor(f, laneMask);
  return bfloat16_t(r);
}

template <> TL_DEVICE bfloat16_t shfl_down(bfloat16_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_down(f, delta);
  return bfloat16_t(r);
}

template <> TL_DEVICE bfloat16_t shfl_up(bfloat16_t val, int delta) {
  float f = static_cast<float>(val);
  float r = __shfl_up(f, delta);
  return bfloat16_t(r);
}

template <> TL_DEVICE bfloat16_t shfl(bfloat16_t val, int srcLane) {
  float f = static_cast<float>(val);
  float r = __shfl(f, srcLane);
  return bfloat16_t(r);
}

TL_DEVICE half_t RoundTiesAwayFromZero(half_t x) {
  return half_t(roundf(static_cast<float>(x)));
}

TL_DEVICE float RoundTiesAwayFromZero(float x) { return roundf(x); }

TL_DEVICE double RoundTiesAwayFromZero(double x) { return round(x); }

TL_DEVICE bfloat16_t RoundTiesAwayFromZero(bfloat16_t x) {
  return bfloat16_t(roundf(static_cast<float>(x)));
}

} // namespace tl
