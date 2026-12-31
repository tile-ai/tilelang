/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#ifdef __CUDACC_RTC__

// Disable problematic CUDA standard library headers in NVRTC environment.
// Vector types (float4, uchar, etc.) are built-in to NVRTC and don't need
// these headers. CCCL renamed the include guard between releases:
//   * libcudacxx (CUDA <=12): _LIBCUDACXX___TUPLE_VECTOR_TYPES_H
//   * CCCL (CUDA 13+):        _CUDA_STD___TUPLE_VECTOR_TYPES_H  (header now
//                             lives at
//                             cccl/cuda/std/__tuple_dir/vector_types.h)
// Define both so the inclusion is suppressed regardless of toolkit version.
#define _LIBCUDACXX___TUPLE_VECTOR_TYPES_H
#define _CUDA_STD___TUPLE_VECTOR_TYPES_H

// CUDA 13+ CCCL ships ``cuda/std/__tuple_dir/structured_bindings.h`` which
// forward-declares ``std::tuple_size<class _Tp>`` / ``std::tuple_element<...>``
// using a single-type parameter. Cutlass's ``cute/container/tuple.hpp``
// independently forward-declares the same names with variadic packs under
// ``__CUDACC_RTC__``, producing an ODR template-parameter mismatch. By
// predefining CCCL's include guard before any cute header is parsed, CCCL's
// header becomes a no-op and cute's variadic declarations win — cute is what
// the kernel templates rely on under NVRTC.
#define _CUDA_STD___TUPLE_STRUCTURED_BINDINGS_H

using int8_t = signed char;
using uint8_t = unsigned char;
using int16_t = signed short;
using uint16_t = unsigned short;
using int32_t = signed int;
using uint32_t = unsigned int;
using int64_t = signed long long;
using uint64_t = unsigned long long;
using cuuint64_t = unsigned long long;

#ifndef CU_TENSOR_MAP_NUM_QWORDS
#define CU_TENSOR_MAP_NUM_QWORDS 16

struct CUtensorMap_st {
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  alignas(64)
#elif __STDC_VERSION__ >= 201112L
  _Alignas(64)
#endif
      cuuint64_t opaque[CU_TENSOR_MAP_NUM_QWORDS];
};

using CUtensorMap = CUtensorMap_st;
#endif

namespace std {

template <class T, T v> struct integral_constant {
  static constexpr T value = v;

  using value_type = T;
  using type = integral_constant;

  __device__ constexpr operator value_type() const noexcept { return value; }

  __device__ constexpr value_type operator()() const noexcept { return value; }
};

using false_type = integral_constant<bool, false>;
using true_type = integral_constant<bool, true>;

template <class T, class U> struct is_same : false_type {};

template <class T> struct is_same<T, T> : true_type {};

template <class T, class U>
inline constexpr bool is_same_v = is_same<T, U>::value;

template <class T> struct is_integral : false_type {};

template <> struct is_integral<bool> : true_type {};
template <> struct is_integral<char> : true_type {};
template <> struct is_integral<signed char> : true_type {};
template <> struct is_integral<unsigned char> : true_type {};
template <> struct is_integral<wchar_t> : true_type {};
template <> struct is_integral<char16_t> : true_type {};
template <> struct is_integral<char32_t> : true_type {};
#ifdef __cpp_char8_t
template <> struct is_integral<char8_t> : true_type {};
#endif
template <> struct is_integral<short> : true_type {};
template <> struct is_integral<unsigned short> : true_type {};
template <> struct is_integral<int> : true_type {};
template <> struct is_integral<unsigned int> : true_type {};
template <> struct is_integral<long> : true_type {};
template <> struct is_integral<unsigned long> : true_type {};
template <> struct is_integral<long long> : true_type {};
template <> struct is_integral<unsigned long long> : true_type {};

template <class T> struct is_integral<const T> : is_integral<T> {};
template <class T> struct is_integral<volatile T> : is_integral<T> {};
template <class T> struct is_integral<const volatile T> : is_integral<T> {};

template <class T> inline constexpr bool is_integral_v = is_integral<T>::value;

template <class T> struct is_void : false_type {};

template <> struct is_void<void> : true_type {};
template <> struct is_void<const void> : true_type {};
template <> struct is_void<volatile void> : true_type {};
template <> struct is_void<const volatile void> : true_type {};

template <class T> inline constexpr bool is_void_v = is_void<T>::value;

template <class T> struct is_pointer : false_type {};

template <class T> struct is_pointer<T *> : true_type {};
template <class T> struct is_pointer<T *const> : true_type {};
template <class T> struct is_pointer<T *volatile> : true_type {};
template <class T> struct is_pointer<T *const volatile> : true_type {};

template <class T> inline constexpr bool is_pointer_v = is_pointer<T>::value;

namespace index_sequence_impl {

// Based on https://stackoverflow.com/a/32223343/11717224
template <size_t... Ints> struct index_sequence {
  using type = index_sequence;
  using value_type = size_t;
  static constexpr size_t size() noexcept { return sizeof...(Ints); }
};

template <class Sequence1, class Sequence2> struct _merge_and_renumber;

template <size_t... I1, size_t... I2>
struct _merge_and_renumber<index_sequence<I1...>, index_sequence<I2...>>
    : index_sequence<I1..., (sizeof...(I1) + I2)...> {};

template <size_t N>
struct make_index_sequence
    : _merge_and_renumber<typename make_index_sequence<N / 2>::type,
                          typename make_index_sequence<N - N / 2>::type> {};

template <> struct make_index_sequence<0> : index_sequence<> {};
template <> struct make_index_sequence<1> : index_sequence<0> {};

} // namespace index_sequence_impl

template <size_t... Ns>
using index_sequence = index_sequence_impl::index_sequence<Ns...>;

template <size_t N>
using make_index_sequence = index_sequence_impl::make_index_sequence<N>;

template <typename T> constexpr T min(T a, T b) { return a < b ? a : b; }

template <typename T> constexpr T max(T a, T b) { return a > b ? a : b; }

template <bool B, class T, class F> struct conditional {
  using type = T;
};

template <class T, class F> struct conditional<false, T, F> {
  using type = F;
};

template <bool B, class T, class F>
using conditional_t = typename conditional<B, T, F>::type;

template <bool B, class T = void> struct enable_if {};

template <class T> struct enable_if<true, T> {
  using type = T;
};

template <class T> struct remove_extent {
  using type = T;
};

template <class T> struct remove_extent<T[]> {
  using type = T;
};

template <class T, size_t N> struct remove_extent<T[N]> {
  using type = T;
};

template <class T> using remove_extent_t = typename remove_extent<T>::type;

template <class T, unsigned I = 0>
struct extent : integral_constant<size_t, 0> {};

template <class T> struct extent<T[], 0> : integral_constant<size_t, 0> {};

template <class T, unsigned I> struct extent<T[], I> : extent<T, I - 1> {};

template <class T, size_t N>
struct extent<T[N], 0> : integral_constant<size_t, N> {};

template <class T, size_t N, unsigned I>
struct extent<T[N], I> : extent<T, I - 1> {};

template <class T, unsigned I = 0>
inline constexpr size_t extent_v = extent<T, I>::value;
} // namespace std

// Standalone NVRTC kernels may use this shim without a CUDA include path.
#if __has_include(<cuda/std/limits>)
#include <cuda/std/limits>

namespace cutlass::platform {
template <class T> struct numeric_limits;
} // namespace cutlass::platform

namespace std {
// CUTLASS exposes its half_t and bfloat16_t limits only in cutlass::platform
// under NVRTC. This header precedes CUTLASS, so defer lookup until use.
template <class T>
struct numeric_limits
    : conditional_t<cuda::std::numeric_limits<T>::is_specialized,
                    cuda::std::numeric_limits<T>,
                    cutlass::platform::numeric_limits<T>> {};
} // namespace std
#endif

// Programmatic dependent launch. CUDA 13's cuda_device_runtime_api.h cannot be
// compiled by NVRTC: it needs types from driver_types.h, whose body is skipped
// when NVRTC defines __CUDACC_RTC_MINIMAL__. Both entry points are a single PTX
// instruction, so provide them here (matching the header's definitions).
#if !defined(__CUDA_DEVICE_RUNTIME_API_H__)
static __inline__ __device__ void cudaGridDependencySynchronize(void) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

static __inline__ __device__ void
cudaTriggerProgrammaticLaunchCompletion(void) {
  asm volatile("griddepcontrol.launch_dependents;" :::);
}
#endif

#endif // __CUDACC_RTC__
