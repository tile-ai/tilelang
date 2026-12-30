#pragma once

// SM90a warpgroup fragments for CUDA and imported TileLang device code.
// Each float4 contains two adjacent values in each of two rows. All 128
// threads must execute the same group. See instruction/wgmma.h for the
// underlying CuTe instruction selection and supported N values.
#include "instruction/wgmma.h"
#include "warp_matrix.h"

namespace tl::wg {

// Byte offset of a 16-byte pack in a tile of 128-byte rows. Use a
// 1024-byte aligned shared base, with pack in [0,8).
TL_DEVICE unsigned sw128(unsigned row, unsigned pack) {
  return row * 128 + (pack ^ (row & 7)) * 16;
}

// A single 128-byte swizzle atom per row. The base argument is the
// 32-bit shared address at the start of a swizzle cycle. Displacement
// is in 16-byte units, e.g. 2 per K16 step along a BF16 row or 128
// per K16 step down rows. Keep the start address in the low 14 bits.
TL_DEVICE uint64_t desc128(unsigned base, unsigned displacement = 0) {
  return ((base >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62)) +
         displacement;
}

namespace detail {
template <size_t Index> TL_DEVICE float &reg(float4 *acc) {
  float4 &v = acc[Index / 4];
  if constexpr (Index % 4 == 0)
    return v.x;
  if constexpr (Index % 4 == 1)
    return v.y;
  if constexpr (Index % 4 == 2)
    return v.z;
  return v.w;
}

template <int Groups> TL_DEVICE void fence_regs(float4 (&acc)[Groups]) {
#pragma unroll
  for (int i = 0; i < Groups; ++i) {
    asm volatile(""
                 : "+f"(acc[i].x), "+f"(acc[i].y), "+f"(acc[i].z),
                   "+f"(acc[i].w));
  }
}

template <class Op, class Left, size_t... I>
TL_DEVICE void issue(Left a, uint64_t b, float4 *acc, bool add,
                     std::index_sequence<I...>) {
  using Scale = cute::SM90::GMMA::ScaleOut;
  auto scale = add ? Scale::One : Scale::Zero;
  if constexpr (std::is_same_v<Left, uint4>)
    Op::fma(a.x, a.y, a.z, a.w, b, reg<I>(acc)..., scale);
  else
    Op::fma(a, b, reg<I>(acc)..., scale);
}
} // namespace detail

// Initialize acc before begin, even if the first issue discards it.
// For RS also fence the register A packs. These compiler fences do not
// publish shared data. The caller owns proxy fences and producer waits.
template <int Groups> TL_DEVICE void begin(float4 (&acc)[Groups]) {
  detail::fence_regs(acc);
  cute::warpgroup_arrive();
}

template <int Groups, int Packs>
TL_DEVICE void begin(float4 (&acc)[Groups], uint4 (&a)[Packs]) {
#pragma unroll
  for (int i = 0; i < Packs; ++i) {
    cute::warpgroup_fence_operand(a[i].x);
    cute::warpgroup_fence_operand(a[i].y);
    cute::warpgroup_fence_operand(a[i].z);
    cute::warpgroup_fence_operand(a[i].w);
  }
  begin(acc);
}

// m64n(8*Groups)k16. K-major by default, true selects MN-major.
template <bool MnA = false, bool MnB = false, int Groups>
TL_DEVICE void ss_bf16(uint64_t a, uint64_t b, float4 (&acc)[Groups],
                       bool add = true) {
  using Op = typename WgmmaSSImpl<DataType::kBFloat16, DataType::kBFloat16,
                                  DataType::kFloat32, 64, Groups * 8, 16, MnA,
                                  MnB, 1, 1>::Impl;
  detail::issue<Op>(a, b, acc, add, std::make_index_sequence<Groups * 4>{});
}

// Start a fresh SS group without extending old accumulator lifetimes
// across the fence. Supply a zero-initialized register array for the
// CuTe read/write constraints. The first instruction discards its value.
template <bool MnA = false, bool MnB = false, int Groups>
TL_DEVICE void start_ss_bf16(uint64_t a, uint64_t b, float4 (&acc)[Groups]) {
  cute::warpgroup_arrive();
  ss_bf16<MnA, MnB>(a, b, acc, false);
}

template <bool MnB = false, int Groups>
TL_DEVICE void rs_bf16(uint4 a, uint64_t b, float4 (&acc)[Groups],
                       bool add = true) {
  using Op = typename WgmmaRSImpl<DataType::kBFloat16, DataType::kBFloat16,
                                  DataType::kFloat32, 64, Groups * 8, 16, false,
                                  MnB, 1, 1>::Impl;
  detail::issue<Op>(a, b, acc, add, std::make_index_sequence<Groups * 4>{});
}

// m64n(8*Groups)k16. K-major by default, true selects MN-major.
template <bool MnA = false, bool MnB = false, int Groups>
TL_DEVICE void ss_f16(uint64_t a, uint64_t b, float4 (&acc)[Groups],
                      bool add = true) {
  using Op = typename WgmmaSSImpl<DataType::kFloat16, DataType::kFloat16,
                                  DataType::kFloat32, 64, Groups * 8, 16, MnA,
                                  MnB, 1, 1>::Impl;
  detail::issue<Op>(a, b, acc, add, std::make_index_sequence<Groups * 4>{});
}

// Start a fresh SS group without extending old accumulator lifetimes
// across the fence. Supply a zero-initialized register array for the
// CuTe read/write constraints. The first instruction discards its value.
template <bool MnA = false, bool MnB = false, int Groups>
TL_DEVICE void start_ss_f16(uint64_t a, uint64_t b, float4 (&acc)[Groups]) {
  cute::warpgroup_arrive();
  ss_f16<MnA, MnB>(a, b, acc, false);
}

template <bool MnB = false, int Groups>
TL_DEVICE void rs_f16(uint4 a, uint64_t b, float4 (&acc)[Groups],
                      bool add = true) {
  using Op = typename WgmmaRSImpl<DataType::kFloat16, DataType::kFloat16,
                                  DataType::kFloat32, 64, Groups * 8, 16, false,
                                  MnB, 1, 1>::Impl;
  detail::issue<Op>(a, b, acc, add, std::make_index_sequence<Groups * 4>{});
}

TL_DEVICE void commit() { cute::warpgroup_commit_batch(); }

// Wait for all committed groups. Fence each accumulator before reuse.
template <int Groups> TL_DEVICE void wait(float4 (&acc)[Groups]) {
  cute::warpgroup_wait<0>();
  detail::fence_regs(acc);
}

// Run a complete constant-trip SS group and wait for its result.
// Branch *outside* this function for different K lengths. Partial,
// conditionally executed steps can serialize the entire group in ptxas.
// Supply shared descriptors directly. Steps are 16 K elements, deltas
// are descriptor units (16 bytes). Defaults assume desc128 layout.
template <int Steps, bool MnA = false, bool MnB = false, bool BF16 = false,
          int DeltaA = MnA ? 128 : 2, int DeltaB = MnB ? 128 : 2, int Groups>
TL_DEVICE void product_ss(uint64_t a, uint64_t b, float4 (&acc)[Groups]) {
  static_assert(Steps > 0);
  // A new product discards the old accumulator on its first issue.
  if constexpr (BF16)
    start_ss_bf16<MnA, MnB>(a, b, acc);
  else
    start_ss_f16<MnA, MnB>(a, b, acc);
#pragma unroll
  for (int j = 1; j < Steps; ++j) {
    if constexpr (BF16)
      ss_bf16<MnA, MnB>(a + j * DeltaA, b + j * DeltaB, acc);
    else
      ss_f16<MnA, MnB>(a + j * DeltaA, b + j * DeltaB, acc);
  }
  commit();
  wait(acc);
}

// Issue one SS stage into live accumulators. The caller owns begin,
// commit, waits and the lifetime of both shared tiles. For a complete
// isolated stage, use accumulate_ss below.
template <int Steps, bool MnA = false, bool MnB = false, bool BF16 = false,
          int DeltaA = MnA ? 128 : 2, int DeltaB = MnB ? 128 : 2, int Groups>
TL_DEVICE void issue_ss(uint64_t a, uint64_t b, float4 (&acc)[Groups]) {
  static_assert(Steps > 0);
#pragma unroll
  for (int j = 0; j < Steps; ++j) {
    if constexpr (BF16)
      ss_bf16<MnA, MnB>(a + j * DeltaA, b + j * DeltaB, acc);
    else
      ss_f16<MnA, MnB>(a + j * DeltaA, b + j * DeltaB, acc);
  }
}

// Add to initialized FP32 registers. Wait before exposing the result.
template <int Steps, bool MnA = false, bool MnB = false, bool BF16 = false,
          int DeltaA = MnA ? 128 : 2, int DeltaB = MnB ? 128 : 2, int Groups>
TL_DEVICE void accumulate_ss(uint64_t a, uint64_t b, float4 (&acc)[Groups]) {
  begin(acc);
  issue_ss<Steps, MnA, MnB, BF16, DeltaA, DeltaB>(a, b, acc);
  commit();
  wait(acc);
}

// Add a register/shared product to initialized FP32 accumulators.
// Keep the register operands live until the group completes.
template <int Steps, bool MnB = false, bool BF16 = false,
          int DeltaB = MnB ? 128 : 2, int Packs, int Groups>
TL_DEVICE void accumulate_rs(uint4 (&a)[Packs], uint64_t b,
                             float4 (&acc)[Groups]) {
  static_assert(Steps > 0 && Steps <= Packs);
  begin(acc, a);
#pragma unroll
  for (int j = 0; j < Steps; ++j) {
    if constexpr (BF16)
      rs_bf16<MnB>(a[j], b + j * DeltaB, acc);
    else
      rs_f16<MnB>(a[j], b + j * DeltaB, acc);
  }
  commit();
  wait(acc);
}

// Hopper FP8 uses K32, K-major operands and FP32 accumulators. Keep A and
// B formats independent for mixed E4M3 and E5M2 products. As with the K16
// primitives, the caller owns operand fences, commit, wait and shared reuse.
template <bool E5A = false, bool E5B = false, int Groups>
TL_DEVICE void rs_fp8(uint4 a, uint64_t b, float4 (&acc)[Groups],
                      bool add = true) {
  using Op = typename WgmmaRSImpl<
      E5A ? DataType::kFloat8_e5m2 : DataType::kFloat8_e4m3,
      E5B ? DataType::kFloat8_e5m2 : DataType::kFloat8_e4m3, DataType::kFloat32,
      64, Groups * 8, 32, false, false, 1, 1>::Impl;
  detail::issue<Op>(a, b, acc, add, std::make_index_sequence<Groups * 4>{});
}

template <bool E5A = false, bool E5B = false, int Groups>
TL_DEVICE void ss_fp8(uint64_t a, uint64_t b, float4 (&acc)[Groups],
                      bool add = true) {
  using Op = typename WgmmaSSImpl<
      E5A ? DataType::kFloat8_e5m2 : DataType::kFloat8_e4m3,
      E5B ? DataType::kFloat8_e5m2 : DataType::kFloat8_e4m3, DataType::kFloat32,
      64, Groups * 8, 32, false, false, 1, 1>::Impl;
  detail::issue<Op>(a, b, acc, add, std::make_index_sequence<Groups * 4>{});
}

namespace detail {
template <int RowBytes, int SplitRows, bool ForStore>
TL_DEVICE uint4 transpose_fp8_pack(unsigned base, unsigned pack) {
  static_assert(RowBytes == 64 || RowBytes == 128);
  static_assert(SplitRows == 0 || (SplitRows >= 16 && SplitRows % 16 == 0));
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  unsigned r;
  unsigned flip = 0;
  if constexpr (SplitRows)
    r = lane % 8 + (lane / 8 % 2) * SplitRows + lane / 16 * 8;
  else if constexpr (RowBytes == 128 || ForStore) {
    // Exchange K-pairs for the second half of each group of eight
    // supplying lanes. With 128-byte rows the matrix now uses all
    // eight 16-byte bank groups. Undo the exchange in the output PRMT.
    r = (lane % 8 / 2) * 4 + lane % 2 + ((lane / 8 % 2) ^ (lane / 4 % 2)) * 2 +
        lane / 16 * 16;
    flip = (lane / 2 % 2) * 0x4444;
  } else
    r = (lane % 8 / 2) * 4 + lane % 2 + (lane / 8 % 2) * 2 + lane / 16 * 16;
  if constexpr (ForStore)
    flip ^= lane / 16 * 0x1111;
  unsigned sw = (r / (128 / RowBytes)) & (RowBytes / 16 - 1);
  unsigned p = base + r * RowBytes + (pack ^ sw) * 16;
  uint4 v;
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(p)
      : "memory");
  return make_uint4(__byte_perm(v.x, v.y, 0x6420 ^ flip),
                    __byte_perm(v.x, v.y, 0x7531 ^ flip),
                    __byte_perm(v.z, v.w, 0x6420 ^ flip),
                    __byte_perm(v.z, v.w, 0x7531 ^ flip));
}

} // namespace detail

// Read a [32,16] byte tile as an RS A fragment of its transpose. Base is
// the 32-bit shared address of the first physical row of this K32 step,
// starting on a complete swizzle cycle. Each physical row is one TMA
// swizzle atom. Pack is the logical 16-byte column owned by this warp.
// For SplitRows > 0, rows 4i,4i+1 are at 2i,2i+1 and rows 4i+2,4i+3
// at SplitRows+2i,SplitRows+2i+1, as produced by two strided TMA boxes.
template <int RowBytes, int SplitRows = 0>
TL_DEVICE uint4 load_rs_fp8_transposed(unsigned base, unsigned pack) {
  return detail::transpose_fp8_pack<RowBytes, SplitRows, false>(base, pack);
}

// Transpose one warp's 16 columns of a [128, RowBytes] FP8 tile to
// [RowBytes, 128] shared for SS. Use disjoint, swizzled, 1024-aligned
// tiles. Supply a unique pack in [0,RowBytes/16) per converged warp.
// Publish the result via proxy fence and CTA barrier before WGMMA.
template <int RowBytes>
TL_DEVICE void transpose_fp8_to_shared(void *dst, unsigned base,
                                       unsigned pack) {
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  unsigned r = pack * 16 + 2 * (lane % 8) + ((lane / 8 % 2) ^ (lane / 4 % 2));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint4 v = detail::transpose_fp8_pack<RowBytes, 0, true>(
        base + j * 32 * RowBytes, pack);
    store_matrix_b16(
        static_cast<unsigned char *>(dst) + sw128(r, j * 2 + lane / 16), v);
  }
}

namespace detail {
TL_DEVICE unsigned pack_rn_bf16(float x, float y) {
  unsigned word;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(word) : "f"(x), "f"(y));
  return word;
}
} // namespace detail

// Ordinary (unpermuted) FP32 accumulator to a 64x64 BF16 tile with
// 128-byte swizzle. Each lane supplies multipliers for its two rows.
// The caller handles synchronization and any proxy fence.
TL_DEVICE void stage_bf16(void *dst, const float4 (&acc)[8], float scale0,
                          float scale1) {
  unsigned t =
      threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  unsigned row = (t / 32 % 4) * 16 + t % 16;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    uint4 v;
    v.x = detail::pack_rn_bf16(acc[i].x * scale0, acc[i].y * scale0);
    v.y = detail::pack_rn_bf16(acc[i].z * scale1, acc[i].w * scale1);
    v.z = detail::pack_rn_bf16(acc[i + 1].x * scale0, acc[i + 1].y * scale0);
    v.w = detail::pack_rn_bf16(acc[i + 1].z * scale1, acc[i + 1].w * scale1);
    store_matrix_b16(
        static_cast<unsigned char *>(dst) + sw128(row, i + (t / 16 % 2)), v);
  }
}

// Only for load_rs_fp8_transposed: the first 8 rows per warp
// represent even logical columns and the next 8 represent odd ones.
// Both RS epilogues below undo this permutation.
// Stage [8*Groups,64] BF16 at a distinct 1024-byte aligned swizzled
// shared base per warpgroup. Follow with a proxy fence and CTA barrier.
template <int Groups>
TL_DEVICE void stage_rs_fp8_bf16(void *dst, const float4 (&acc)[Groups],
                                 float scale = 1.f) {
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  unsigned t =
      threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  unsigned col = (t / 32 % 4) * 8 + lane / 4;
  auto *buf = static_cast<unsigned *>(dst);
#pragma unroll
  for (int i = 0; i < Groups; ++i) {
    unsigned r = i * 8 + (lane % 4) * 2;
    unsigned lo = detail::pack_rn_bf16(acc[i].x * scale, acc[i].z * scale);
    unsigned hi = detail::pack_rn_bf16(acc[i].y * scale, acc[i].w * scale);
    buf[r * 32 + (col ^ ((r % 8) * 4))] = lo;
    buf[(r + 1) * 32 + (col ^ (((r + 1) % 8) * 4))] = hi;
  }
}

// Alternative for aligned global destinations. Stage even and odd columns
// separately via STSM.T, then zip each pair of 8-byte loads for STG.128.
// Every CTA thread participates. Provide 8*Groups rows of 128 bytes of
// 16-byte aligned shared scratch per warpgroup. Stride is in BF16 elements.
// SingleUse permits omitting the final barrier for terminal output.
template <bool SingleUse = false, int Groups>
TL_DEVICE void store_rs_fp8_bf16(void *dst, long long stride, void *scratch,
                                 const float4 (&acc)[Groups],
                                 float scale = 1.f) {
  static_assert(Groups > 0 && Groups % 2 == 0);
  unsigned t =
      (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) %
      128;
  unsigned lane = t % 32;
  unsigned row = lane % 8 + (lane / 16) * 8;
  unsigned pack = t / 32 + (lane / 8 % 2) * 4;
  auto *buf = static_cast<unsigned char *>(scratch);
#pragma unroll
  for (int i = 0; i < Groups; i += 2) {
    uint4 v;
    v.x = detail::pack_rn_bf16(acc[i].x * scale, acc[i].y * scale);
    v.y = detail::pack_rn_bf16(acc[i].z * scale, acc[i].w * scale);
    v.z = detail::pack_rn_bf16(acc[i + 1].x * scale, acc[i + 1].y * scale);
    v.w = detail::pack_rn_bf16(acc[i + 1].z * scale, acc[i + 1].w * scale);
    store_matrix_b16<true>(buf + sw128(row + i * 8, pack), v);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < Groups; i += 2) {
    unsigned r = t / 8 + i * 8, col = t % 8;
    unsigned offset = sw128(r, col / 2) + 8 * (col % 2);
    uint2 a = *reinterpret_cast<uint2 *>(buf + offset);
    uint2 b = *reinterpret_cast<uint2 *>(buf + (offset ^ 64));
    auto *out = static_cast<unsigned char *>(dst) + r * stride * 2;
    reinterpret_cast<uint4 *>(out)[col] = make_uint4(
        __byte_perm(a.x, b.x, 0x5410), __byte_perm(a.x, b.x, 0x7632),
        __byte_perm(a.y, b.y, 0x5410), __byte_perm(a.y, b.y, 0x7632));
  }
  if constexpr (!SingleUse)
    __syncthreads();
}

// Fence just the fresh A packs. Unlike begin(acc,a), this does not induce
// ordinary reads of an accumulator that is still owned by the async proxy.
// For consecutive RS groups accumulating into the same untouched C only.
// Initialize C before the first group, which must overwrite or use begin.
template <int Packs> TL_DEVICE void begin_rs(uint4 (&a)[Packs]) {
#pragma unroll
  for (int j = 0; j < Packs; ++j)
    asm volatile("" : "+r"(a[j].x), "+r"(a[j].y), "+r"(a[j].z), "+r"(a[j].w));
  cute::warpgroup_arrive();
}

// Commit and drain all but the newest Keep groups. Only reuse operands
// from completed groups. Finish with wait(acc) before ordinary access.
template <int Keep> TL_DEVICE void commit_keep() {
  static_assert(Keep >= 0 && Keep <= 7);
  cute::warpgroup_commit_batch();
  cute::warpgroup_wait<Keep>();
}
} // namespace tl::wg
