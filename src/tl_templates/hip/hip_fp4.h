#pragma once

#include "common.h"

// FP4 E2M1 support for AMD gfx950 (CDNA4 / MI350).
// All device types and conversion helpers are guarded by __gfx950__ so that
// this header is safe to include on any ROCm target but only activates on
// CDNA4.  The CUDA equivalent is tl_templates/cuda/cuda_fp4.h.
#if defined(__gfx950__)

#include <stdint.h>
#include <type_traits>

// Float to E2M1 bits (bit3 = sign): round to nearest, ties to even, saturate
// to +-6, and NaN (E2M1 has none) to +6, as
// __nv_cvt_float_to_fp4(x, __NV_E2M1, cudaRoundNearest) does.
TL_DEVICE uint8_t __tl_float_to_fp4_bits(float x) {
  const float fp4_vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  bool is_nan = x != x;
  uint8_t sign = (signbit(x) && !is_nan) ? 1u : 0u;
  x = fminf(fabsf(x), 6.0f); // fminf returns 6 for NaN
  uint8_t best = 0u;
  float best_diff = x;
  for (uint8_t i = 1u; i < 8u; ++i) {
    float diff = fabsf(x - fp4_vals[i]);
    // Codes are ordered by value, so a tie is between neighbours i - 1 and i;
    // the even code has the mantissa bit clear.
    if (diff < best_diff || (diff == best_diff && (i & 1u) == 0u)) {
      best_diff = diff;
      best = i;
    }
  }
  return (uint8_t)((sign << 3u) | best);
}

// ---------------------------------------------------------------------------
// Scalar FP4 type  (fp4_e2_t)
// Stores one E2M1 value in the low 4 bits of a uint8_t.
// Layout: bit3 = sign, bits[2:1] = exponent, bit0 = mantissa.
// ---------------------------------------------------------------------------
struct fp4_e2_t {
  uint8_t __x; // only low 4 bits are used

  TL_DEVICE fp4_e2_t() = default;
  // Numeric conversion from any scalar (float, half, bfloat16 or an integer),
  // as for CUDA's __nv_fp4_e2m1: generated code casts values with
  // `(fp4_e2_t)x`. Integers may pass through float: those it cannot hold
  // exactly all saturate to 6.
  template <typename T,
            typename = typename std::enable_if<!std::is_same<
                typename std::decay<T>::type, fp4_e2_t>::value>::type>
  TL_DEVICE explicit fp4_e2_t(T x)
      : __x(__tl_float_to_fp4_bits(static_cast<float>(x))) {}
  // Raw E2M1 bits in the low nibble, e.g. when unpacking packed storage.
  TL_DEVICE static fp4_e2_t from_bits(uint8_t bits) {
    fp4_e2_t value;
    value.__x = bits & 0x0Fu;
    return value;
  }

  // Convert FP4 E2M1 to float (pure bit manipulation, no hardware intrinsic).
  // E2M1 encoding: value = (-1)^s * 2^(e-1) * (1 + m*0.5)  for e != 0
  //                value = (-1)^s * 0.5 * m                 for e == 0
  TL_DEVICE operator float() const {
    uint8_t bits = __x & 0x0Fu;
    if (bits == 0u)
      return 0.0f;
    uint32_t sign = (bits >> 3u) & 0x1u;
    uint32_t exp = (bits >> 1u) & 0x3u;
    uint32_t mant = bits & 0x1u;
    float result;
    if (exp == 0u) {
      // Denormal: value = (-1)^s * 0.5 * m  (mant==1 => 0.5, matching encoder
      // nibble 1)
      result = mant ? 0.5f : 0.0f;
    } else {
      // Normal: value = (-1)^s * 2^(e-1) * (1 + m*0.5)
      float mantissa = 1.0f + mant * 0.5f;
      float scale = 1.0f;
      int e = (int)exp - 1;
      if (e >= 0) {
        for (int i = 0; i < e; ++i)
          scale *= 2.0f;
      } else {
        scale = 0.5f;
      }
      result = mantissa * scale;
    }
    return sign ? -result : result;
  }

  TL_DEVICE operator half_t() const { return (half_t)(float)(*this); }
  TL_DEVICE operator bfloat16_t() const { return (bfloat16_t)(float)(*this); }
};

// Convert float to FP4 E2M1 (round to nearest even, saturate).
TL_DEVICE fp4_e2_t __tl_float_to_fp4(float x) { return fp4_e2_t(x); }

// ---------------------------------------------------------------------------
// Packed 2xFP4 type  (fp4_e2_2_t)
// Two FP4 values stored in one byte: low nibble = first, high nibble = second.
// ---------------------------------------------------------------------------
class fp4_e2_2_t {
public:
  uint8_t __x; // packed storage

  TL_DEVICE fp4_e2_2_t() = default;
  TL_DEVICE explicit fp4_e2_2_t(uint8_t data) : __x(data) {}

  TL_DEVICE fp4_e2_t x() const {
    return fp4_e2_t::from_bits(static_cast<uint8_t>(__x & 0x0Fu));
  }
  TL_DEVICE fp4_e2_t y() const {
    return fp4_e2_t::from_bits(static_cast<uint8_t>(__x >> 4u));
  }

  TL_DEVICE void set_x(fp4_e2_t val) {
    __x = (__x & 0xF0u) | (val.__x & 0x0Fu);
  }
  TL_DEVICE void set_y(fp4_e2_t val) {
    __x = (__x & 0x0Fu) | ((val.__x & 0x0Fu) << 4u);
  }
};

// ---------------------------------------------------------------------------
// Vector FP4 types  (fp4_e2_4_t  ..  fp4_e2_32_t)
// Each stores 2*N elements in N bytes via nested fp4_e2_2_t.
// ---------------------------------------------------------------------------
struct __attribute__((aligned(2))) fp4_e2_4_t {
  fp4_e2_2_t x;
  fp4_e2_2_t y;
};

struct __attribute__((aligned(4))) fp4_e2_8_t {
  fp4_e2_4_t x;
  fp4_e2_4_t y;
};

struct __attribute__((aligned(8))) fp4_e2_16_t {
  fp4_e2_8_t x;
  fp4_e2_8_t y;
};

struct __attribute__((aligned(16))) fp4_e2_32_t {
  fp4_e2_16_t x;
  fp4_e2_16_t y;
};

// The gfx950 scaled MFMA takes a 256-bit carrier even for 32 logical FP4
// values, whose packed representation occupies only the low 128 bits.  Keep
// the high half explicitly zero rather than reading past the packed fragment.
TL_DEVICE int32x8 tl_mfma_fp4_operand(const void *src) {
  int32x8 result = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_memcpy(&result, src, 16);
  return result;
}

// ---------------------------------------------------------------------------
// Pack helpers
// ---------------------------------------------------------------------------
TL_DEVICE fp4_e2_2_t make_fp4_e2_2_t(fp4_e2_t x, fp4_e2_t y) {
  return fp4_e2_2_t((uint8_t)((x.__x & 0x0Fu) | ((y.__x & 0x0Fu) << 4u)));
}

TL_DEVICE fp4_e2_4_t make_fp4_e2_4_t(fp4_e2_t x0, fp4_e2_t x1, fp4_e2_t x2,
                                     fp4_e2_t x3) {
  fp4_e2_4_t r;
  r.x = make_fp4_e2_2_t(x0, x1);
  r.y = make_fp4_e2_2_t(x2, x3);
  return r;
}

TL_DEVICE fp4_e2_8_t make_fp4_e2_8_t(fp4_e2_t x0, fp4_e2_t x1, fp4_e2_t x2,
                                     fp4_e2_t x3, fp4_e2_t x4, fp4_e2_t x5,
                                     fp4_e2_t x6, fp4_e2_t x7) {
  fp4_e2_8_t r;
  r.x = make_fp4_e2_4_t(x0, x1, x2, x3);
  r.y = make_fp4_e2_4_t(x4, x5, x6, x7);
  return r;
}

// ---------------------------------------------------------------------------
// FP4 <-> Half2 conversions
// half2 on HIP is __hip_fp16x2 / float16x2 but is accessed as uint1 (packed).
// We work through float as the intermediate type for correctness.
// ---------------------------------------------------------------------------

// fp4x2 (1 packed byte) -> 2 x half_t, returned as uint1 (HIP half2 storage)
TL_DEVICE uint1 __tl_cvt_fp4x2_to_half2(uint8_t src) {
  fp4_e2_2_t packed(src);
  half_t lo = (half_t)(float)packed.x();
  half_t hi = (half_t)(float)packed.y();
  return uint1{__pack_half2(lo, hi)};
}

// 2 x half_t (as uint1) -> fp4x2 packed byte
TL_DEVICE uint8_t __tl_cvt_half2_to_fp4x2(uint1 src) {
  half_t lo, hi;
  // unpack via reinterpret: HIP stores half2 as two consecutive 16-bit values
  const uint32_t raw = src.x;
  lo = *reinterpret_cast<const half_t *>(&raw);
  const uint16_t raw_hi = (uint16_t)(raw >> 16u);
  hi = *reinterpret_cast<const half_t *>(&raw_hi);
  fp4_e2_t fp4_lo = __tl_float_to_fp4((float)lo);
  fp4_e2_t fp4_hi = __tl_float_to_fp4((float)hi);
  return make_fp4_e2_2_t(fp4_lo, fp4_hi).__x;
}

// ---------------------------------------------------------------------------
// FP4 <-> Float2 conversions
// ---------------------------------------------------------------------------

TL_DEVICE float2 __tl_cvt_fp4x2_to_float2(uint8_t src) {
  fp4_e2_2_t packed(src);
  return float2{(float)packed.x(), (float)packed.y()};
}

TL_DEVICE uint8_t __tl_cvt_float2_to_fp4x2(float2 src) {
  fp4_e2_t lo = __tl_float_to_fp4(src.x);
  fp4_e2_t hi = __tl_float_to_fp4(src.y);
  return make_fp4_e2_2_t(lo, hi).__x;
}

// ---------------------------------------------------------------------------
// FP4 <-> Double2 conversions
// ---------------------------------------------------------------------------

TL_DEVICE double2 __tl_cvt_fp4x2_to_double2(uint8_t src) {
  float2 f = __tl_cvt_fp4x2_to_float2(src);
  return double2{(double)f.x, (double)f.y};
}

TL_DEVICE uint8_t __tl_cvt_double2_to_fp4x2(double2 src) {
  return __tl_cvt_float2_to_fp4x2(float2{(float)src.x, (float)src.y});
}

// ---------------------------------------------------------------------------
// FP4 <-> BFloat162 conversions
// bfloat162 on HIP: we use uint1 (same as half2 storage pattern)
// ---------------------------------------------------------------------------

TL_DEVICE uint1 __tl_cvt_fp4x2_to_bfloat162(uint8_t src) {
  fp4_e2_2_t packed(src);
  bfloat16_t lo = (bfloat16_t)(float)packed.x();
  bfloat16_t hi = (bfloat16_t)(float)packed.y();
  return uint1{__pack_bfloat162(lo, hi)};
}

TL_DEVICE uint8_t __tl_cvt_bfloat162_to_fp4x2(uint1 src) {
  const uint32_t raw = src.x;
  bfloat16_t lo = *reinterpret_cast<const bfloat16_t *>(&raw);
  const uint16_t raw_hi = (uint16_t)(raw >> 16u);
  bfloat16_t hi = *reinterpret_cast<const bfloat16_t *>(&raw_hi);
  fp4_e2_t fp4_lo = __tl_float_to_fp4((float)lo);
  fp4_e2_t fp4_hi = __tl_float_to_fp4((float)hi);
  return make_fp4_e2_2_t(fp4_lo, fp4_hi).__x;
}

// ---------------------------------------------------------------------------
// Packed buffer access helpers
// Mirrors tl_fp4_packed_load / tl_fp4_packed_store from cuda_fp4.h.
// ---------------------------------------------------------------------------

// Load a single FP4 element from a packed fp4_e2_2_t array.
// idx is the logical index of the FP4 element (2 elements per array entry).
TL_DEVICE fp4_e2_t tl_fp4_packed_load(fp4_e2_2_t *packed, int idx) {
  return (idx & 1) ? packed[idx >> 1].y() : packed[idx >> 1].x();
}

// Store a single FP4 element into a packed fp4_e2_2_t array.
TL_DEVICE void tl_fp4_packed_store(fp4_e2_2_t *packed, int idx, fp4_e2_t val) {
  if (idx & 1) {
    packed[idx >> 1].set_y(val);
  } else {
    packed[idx >> 1].set_x(val);
  }
}

#endif // defined(__gfx950__)
