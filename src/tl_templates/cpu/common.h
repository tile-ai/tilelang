#pragma once

// Guard half.hpp behind TL_ENABLE_FP16 to avoid its compile-time cost when
// unused.
#if defined(TL_ENABLE_FP16)
#include "half.hpp"
#endif
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(TL_ENABLE_FP16)
using half_float::half;
#endif

// Fallback vector struct for `half` (a C++ class, not a scalar arithmetic type
// for vector_size) and compilers without GNU vector extensions (e.g. MSVC).
template <typename T, int N> struct vec_type {
  T data[N];
  vec_type() = default;
  explicit vec_type(T v) {
    for (int i = 0; i < N; i++)
      data[i] = v;
  }
  T &operator[](int i) { return data[i]; }
  const T &operator[](int i) const { return data[i]; }
  vec_type operator-() const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = -data[i];
    return r;
  }
  vec_type operator~() const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = ~data[i];
    return r;
  }
  vec_type operator+(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] + o.data[i];
    return r;
  }
  vec_type operator-(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] - o.data[i];
    return r;
  }
  vec_type operator*(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] * o.data[i];
    return r;
  }
  vec_type operator/(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] / o.data[i];
    return r;
  }
  vec_type operator&(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] & o.data[i];
    return r;
  }
  vec_type operator|(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] | o.data[i];
    return r;
  }
  vec_type operator^(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] ^ o.data[i];
    return r;
  }
  vec_type operator<<(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] << o.data[i];
    return r;
  }
  vec_type operator>>(const vec_type &o) const {
    vec_type r;
    for (int i = 0; i < N; i++)
      r.data[i] = data[i] >> o.data[i];
    return r;
  }
  // Compound assignment — avoids temporary vec_type objects.
  vec_type &operator+=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] += o.data[i];
    return *this;
  }
  vec_type &operator-=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] -= o.data[i];
    return *this;
  }
  vec_type &operator*=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] *= o.data[i];
    return *this;
  }
  vec_type &operator/=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] /= o.data[i];
    return *this;
  }
  vec_type &operator&=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] &= o.data[i];
    return *this;
  }
  vec_type &operator|=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] |= o.data[i];
    return *this;
  }
  vec_type &operator^=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] ^= o.data[i];
    return *this;
  }
  vec_type &operator<<=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] <<= o.data[i];
    return *this;
  }
  vec_type &operator>>=(const vec_type &o) {
    for (int i = 0; i < N; i++)
      data[i] >>= o.data[i];
    return *this;
  }
};

template <typename Vec> struct tl_vec_traits;

#define TL_REP2(x) x, x
#define TL_REP4(x) TL_REP2(x), TL_REP2(x)
#define TL_REP8(x) TL_REP4(x), TL_REP4(x)
#define TL_REP16(x) TL_REP8(x), TL_REP8(x)

#define TL_DECL2(T) T v0, T v1
#define TL_DECL4(T) TL_DECL2(T), T v2, T v3
#define TL_DECL8(T) TL_DECL4(T), T v4, T v5, T v6, T v7
#define TL_DECL16(T)                                                           \
  TL_DECL8(T), T v8, T v9, T v10, T v11, T v12, T v13, T v14, T v15

#define TL_NAMES2() v0, v1
#define TL_NAMES4() TL_NAMES2(), v2, v3
#define TL_NAMES8() TL_NAMES4(), v4, v5, v6, v7
#define TL_NAMES16() TL_NAMES8(), v8, v9, v10, v11, v12, v13, v14, v15

// Native SIMD vector types for GCC/Clang: maps directly to hardware vector
// registers (SSE/AVX2/AVX-512 on x86-64, NEON on arm64) and preserves alias
// disambiguation under -O2. Unaligned-safe memory accesses go through
// `tl_vec_load` / `tl_vec_store` (fixed-size `__builtin_memcpy`), which compile
// to single unaligned vector loads/stores (`movups` / `vmovups`) while staying
// safe on element-aligned (e.g. 4-byte-offset) contiguous tensor views.
#define TL_DEFINE_NATIVE_VEC_TYPE(T, N)                                        \
  typedef T T##N __attribute__((vector_size(sizeof(T) * N)));                  \
  template <> struct tl_vec_traits<T##N> {                                     \
    using elem_type = T;                                                       \
    static constexpr int lanes = N;                                            \
    static constexpr bool is_native = true;                                    \
  };

#define TL_DEFINE_STRUCT_VEC_TYPE(T, N)                                        \
  using T##N = vec_type<T, N>;                                                 \
  template <> struct tl_vec_traits<T##N> {                                     \
    using elem_type = T;                                                       \
    static constexpr int lanes = N;                                            \
    static constexpr bool is_native = false;                                   \
  };                                                                           \
  static inline T##N tl_vec_splat_##T##N(T v) { return T##N(v); }              \
  static inline T##N tl_vec_make_##T##N(TL_DECL##N(T)) {                       \
    T vals[N] = {TL_NAMES##N()};                                               \
    T##N r{};                                                                  \
    for (int i = 0; i < N; ++i) {                                              \
      r.data[i] = vals[i];                                                     \
    }                                                                          \
    return r;                                                                  \
  }                                                                            \
  static inline T##N tl_vec_min_##T##N(T##N a, T##N b) {                       \
    T##N r{};                                                                  \
    for (int i = 0; i < N; ++i)                                                \
      r.data[i] = (a.data[i] < b.data[i]) ? a.data[i] : b.data[i];             \
    return r;                                                                  \
  }                                                                            \
  static inline T##N tl_vec_max_##T##N(T##N a, T##N b) {                       \
    T##N r{};                                                                  \
    for (int i = 0; i < N; ++i)                                                \
      r.data[i] = (a.data[i] > b.data[i]) ? a.data[i] : b.data[i];             \
    return r;                                                                  \
  }                                                                            \
  static inline T##N tl_vec_select_##T##N(T##N m, T##N a, T##N b) {            \
    T##N r{};                                                                  \
    for (int i = 0; i < N; ++i)                                                \
      r.data[i] = m.data[i] ? a.data[i] : b.data[i];                           \
    return r;                                                                  \
  }

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define TL_DEFINE_VEC_TYPE(T, N) TL_DEFINE_NATIVE_VEC_TYPE(T, N)
#else
#define TL_DEFINE_VEC_TYPE(T, N) TL_DEFINE_STRUCT_VEC_TYPE(T, N)
#endif

#define TL_DEFINE_VEC_TYPES(T)                                                 \
  TL_DEFINE_VEC_TYPE(T, 2)                                                     \
  TL_DEFINE_VEC_TYPE(T, 4)                                                     \
  TL_DEFINE_VEC_TYPE(T, 8)                                                     \
  TL_DEFINE_VEC_TYPE(T, 16)

TL_DEFINE_VEC_TYPES(float)
TL_DEFINE_VEC_TYPES(double)
#if defined(TL_ENABLE_FP16)
TL_DEFINE_STRUCT_VEC_TYPE(half, 2)
TL_DEFINE_STRUCT_VEC_TYPE(half, 4)
TL_DEFINE_STRUCT_VEC_TYPE(half, 8)
TL_DEFINE_STRUCT_VEC_TYPE(half, 16)
#endif
TL_DEFINE_VEC_TYPES(int8_t)
TL_DEFINE_VEC_TYPES(int16_t)
TL_DEFINE_VEC_TYPES(int32_t)
TL_DEFINE_VEC_TYPES(int64_t)
TL_DEFINE_VEC_TYPES(uint8_t)
TL_DEFINE_VEC_TYPES(uint16_t)
TL_DEFINE_VEC_TYPES(uint32_t)
TL_DEFINE_VEC_TYPES(uint64_t)

#undef TL_DEFINE_VEC_TYPES
#undef TL_DEFINE_VEC_TYPE
#undef TL_DEFINE_STRUCT_VEC_TYPE
#undef TL_DEFINE_NATIVE_VEC_TYPE
#undef TL_DECL16
#undef TL_DECL8
#undef TL_DECL4
#undef TL_DECL2
#undef TL_NAMES16
#undef TL_NAMES8
#undef TL_NAMES4
#undef TL_NAMES2
#undef TL_REP16
#undef TL_REP8
#undef TL_REP4
#undef TL_REP2

// Unaligned-safe vector memory helpers for native SIMD vector types.
template <typename Vec, typename T>
static inline Vec tl_vec_load(const T *ptr) {
  Vec v;
  __builtin_memcpy(&v, ptr, sizeof(Vec));
  return v;
}

template <typename Vec, typename T>
static inline void tl_vec_store(T *ptr, Vec v) {
  __builtin_memcpy(ptr, &v, sizeof(Vec));
}

// Vector lane-type conversion for `half` and non-native vector types.
template <typename Dst, typename Src> static inline Dst tl_vec_convert(Src v) {
  Dst r{};
  constexpr int N = tl_vec_traits<Dst>::lanes;
  for (int i = 0; i < N; ++i) {
    r[i] = static_cast<typename tl_vec_traits<Dst>::elem_type>(v[i]);
  }
  return r;
}

// Truthiness conversion to a 0/1 bool vector (`uint32_tN`) for struct vectors
// (e.g. `half` or non-GNU/Clang compilers), avoiding UB on NaN or truncation.
template <typename Dst, typename Src> static inline Dst tl_vec_to_bool(Src v) {
  Dst r{};
  constexpr int N = tl_vec_traits<Dst>::lanes;
  for (int i = 0; i < N; ++i) {
    r[i] = (v[i] != static_cast<typename tl_vec_traits<Src>::elem_type>(0))
               ? static_cast<typename tl_vec_traits<Dst>::elem_type>(1)
               : static_cast<typename tl_vec_traits<Dst>::elem_type>(0);
  }
  return r;
}

// General vector select when condition and value lanes have different types.
template <typename Vec, typename Mask>
static inline Vec tl_vec_select_convert(Mask m, Vec a, Vec b) {
  Vec r{};
  constexpr int N = tl_vec_traits<Vec>::lanes;
  for (int i = 0; i < N; ++i) {
    r[i] = m[i] ? a[i] : b[i];
  }
  return r;
}
