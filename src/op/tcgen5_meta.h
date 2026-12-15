#ifndef TVM_TL_OP_TCGEN5_META_H_
#define TVM_TL_OP_TCGEN5_META_H_

#include <cstdint>
#include <utility>
#include <vector>

#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/logging.h>

#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

struct TCGEN5MMAMeta {
  int atom_m, atom_n, atom_k;
  bool enable_ws, enable_2cta;
};

namespace detail {

inline bool IsTcgen5Float16(const PrimType &dt) {
  return dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
}

inline bool IsTcgen5BFloat16(const PrimType &dt) {
  return dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
}

inline bool IsTcgen5Float32(const PrimType &dt) {
  return dt.MatchesElementType(DLDataTypeCode::kDLFloat, 32);
}

inline bool IsTcgen5Float8(const PrimType &dt) {
  return dt.MatchesCode(
      DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
      DLDataTypeCode::kDLFloat8_e4m3b11fnuz, DLDataTypeCode::kDLFloat8_e4m3fn,
      DLDataTypeCode::kDLFloat8_e4m3fnuz, DLDataTypeCode::kDLFloat8_e5m2,
      DLDataTypeCode::kDLFloat8_e5m2fnuz, DLDataTypeCode::kDLFloat8_e8m0fnu);
}

inline bool IsTcgen5Float4(const PrimType &dt,
                           const ffi::Optional<ffi::String> &tag) {
  return dt.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) ||
         IsFloat4E2M1UnpackedTag(tag);
}

} // namespace detail

inline std::pair<bool, TCGEN5MMAMeta>
GetTCGEN5MMAMeta(int M, int N, int K, PrimType ab_dtype, PrimType c_dtype,
                 bool disable_2cta = false, bool disable_ws = false,
                 const ffi::Optional<ffi::String> &ab_tag = std::nullopt) {
// TODO (lei) Currently not all shapes / dtypes are supported for TCGEN5MMA.
// TODO (wt): Add more 2cta-preferred shapes
// NOTE:
// 1. In case that other tcgen5mma in the same kernel must use 1-cta,
//    we should disable 2cta for the current tcgen5mma.
// 2. For blockscaled gemm, we should disable ws for the current tcgen5mma.
// 3. Note that the datatypes of A and B may differ, e.g. .f8f6f4/.mxf8f6f4,
//    but only considering A is still correct.
#define FAIL                                                                   \
  return {                                                                     \
    false, TCGEN5MMAMeta { 0, 0, 0, false, false }                             \
  }
#define SUCCESS(atom_m, atom_n, atom_k, use_ws, use_2cta)                      \
  return {                                                                     \
    true, TCGEN5MMAMeta { atom_m, atom_n, atom_k, use_ws, use_2cta }           \
  }
  std::vector<int> ws_valid_atom_ns = {256, 128, 64};
  if ((detail::IsTcgen5BFloat16(ab_dtype) ||
       detail::IsTcgen5Float16(ab_dtype)) &&
      detail::IsTcgen5Float32(c_dtype)) {
    if (K % 16 != 0)
      FAIL;
    if (!disable_2cta) {
      if (M % 128 == 0) {
        for (int atom_n = 256; atom_n >= 16; atom_n -= 16)
          if (N % atom_n == 0)
            SUCCESS(256, atom_n, 16, false, true);
      } else if (M % 64 == 0) {
        for (int atom_n = 256; atom_n >= 16; atom_n -= 16)
          if (N % atom_n == 0)
            SUCCESS(128, atom_n, 16, false, true);
      }
    }
    if (M % 128 == 0) {
      for (int atom_n = 256; atom_n >= 8; atom_n -= 8)
        if (N % atom_n == 0)
          SUCCESS(128, atom_n, 16, false, false);
      FAIL;
    } else if (M % 64 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(64, atom_n, 16, true, false);
      }
      FAIL;
    } else if (M % 32 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(32, atom_n, 16, true, false);
      }
      FAIL;
    } else {
      FAIL;
    }
  } else if ((detail::IsTcgen5Float8(ab_dtype) ||
              ab_dtype.MatchesCode(DLDataTypeCode::kDLFloat6_e2m3fn) ||
              ab_dtype.MatchesCode(DLDataTypeCode::kDLFloat6_e3m2fn) ||
              detail::IsTcgen5Float4(ab_dtype, ab_tag)) &&
             (detail::IsTcgen5Float32(c_dtype) ||
              detail::IsTcgen5Float16(c_dtype))) {
    if (K % 32 != 0)
      FAIL;
    if (!disable_2cta) {
      if (M % 128 == 0) {
        for (int atom_n = 256; atom_n >= 16; atom_n -= 16)
          if (N % atom_n == 0)
            SUCCESS(256, atom_n, 32, false, true);
      } else if (M % 64 == 0) {
        for (int atom_n = 256; atom_n >= 16; atom_n -= 16)
          if (N % atom_n == 0)
            SUCCESS(128, atom_n, 32, false, true);
      }
    }
    if (M % 128 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(128, atom_n, 32, true, false);
      }
      for (int atom_n = 256; atom_n >= 8; atom_n -= 8)
        if (N % atom_n == 0)
          SUCCESS(128, atom_n, 32, false, false);
      FAIL;
    } else if (M % 64 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(64, atom_n, 32, true, false);
      }
      for (int atom_n = 256; atom_n >= 8; atom_n -= 8)
        if (N % atom_n == 0)
          SUCCESS(64, atom_n, 32, false, false);
      FAIL;
    } else if (M % 32 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(32, atom_n, 32, true, false);
      }
      FAIL;
    } else {
      FAIL;
    }
  } else if ((IsIntType(ab_dtype) || IsUIntType(ab_dtype)) &&
             ab_dtype.bits() == 8 && IsIntType(c_dtype) &&
             c_dtype.bits() == 32) {
    if (K % 32 != 0)
      FAIL;
    if (!disable_2cta) {
      if (M % 128 == 0) {
        for (int atom_n = 256; atom_n >= 32; atom_n -= 32)
          if (N % atom_n == 0)
            SUCCESS(256, atom_n, 32, false, true);
      } else if (M % 64 == 0) {
        for (int atom_n = 256; atom_n >= 32; atom_n -= 32)
          if (N % atom_n == 0)
            SUCCESS(128, atom_n, 32, false, true);
      }
    }
    if (M % 128 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(128, atom_n, 32, true, false);
      }
      for (int atom_n = 256; atom_n >= 8; atom_n -= (atom_n > 32 ? 16 : 8))
        // steps of 16 after N > 32
        if (N % atom_n == 0)
          SUCCESS(128, atom_n, 32, false, false);
      FAIL;
    } else if (M % 64 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(64, atom_n, 32, true, false);
      }
      for (int atom_n = 256; atom_n >= 8; atom_n -= (atom_n > 32 ? 16 : 8))
        // steps of 16 after N > 32
        if (N % atom_n == 0)
          SUCCESS(64, atom_n, 32, false, false);
      FAIL;
    } else if (M % 32 == 0) {
      if (!disable_ws) {
        for (int atom_n : ws_valid_atom_ns)
          if (N % atom_n == 0)
            SUCCESS(32, atom_n, 32, true, false);
      }
      FAIL;
    } else {
      FAIL;
    }
  }
  FAIL;
#undef FAIL
#undef SUCCESS
}

inline uint32_t
GetTCGEN5InstrDesc(int atom_m, int atom_n, int atom_k, PrimType a_dtype,
                   PrimType b_dtype, PrimType c_dtype, bool a_is_k_major,
                   bool b_is_k_major, int scale_in_a, int scale_in_b,
                   const ffi::Optional<ffi::String> &a_tag = std::nullopt,
                   const ffi::Optional<ffi::String> &b_tag = std::nullopt) {
  ICHECK(atom_m % 16 == 0) << "atom_m must be divisible by 16";
  ICHECK(atom_n % 8 == 0) << "atom_n must be divisible by 8";
  ICHECK(atom_k == 16 || atom_k == 32)
      << "Unsupported atom_k for TCGEN5MMA descriptor: " << atom_k;
  ICHECK(scale_in_a == 1 || scale_in_a == -1)
      << "scale_in_a must be +/-1 for TCGEN5MMA";
  ICHECK(scale_in_b == 1 || scale_in_b == -1)
      << "scale_in_b must be +/-1 for TCGEN5MMA";

  auto encode_dtype = [&](PrimType dtype,
                          const ffi::Optional<ffi::String> &tag) -> uint32_t {
    if (detail::IsTcgen5Float4(dtype, tag)) {
      return static_cast<uint32_t>(5);
    } else if (detail::IsTcgen5Float16(dtype)) {
      return static_cast<uint32_t>(0);
    } else if (detail::IsTcgen5BFloat16(dtype)) {
      return static_cast<uint32_t>(1);
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fn,
                                 DLDataTypeCode::kDLFloat8_e4m3fnuz,
                                 DLDataTypeCode::kDLFloat8_e4m3)) {
      return static_cast<uint32_t>(0);
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2fnuz,
                                 DLDataTypeCode::kDLFloat8_e5m2)) {
      return static_cast<uint32_t>(1);
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat6_e2m3fn)) {
      return static_cast<uint32_t>(3);
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat6_e3m2fn)) {
      return static_cast<uint32_t>(4);
    } else if (IsIntType(dtype) && dtype.bits() == 8) {
      return static_cast<uint32_t>(1);
    } else if (IsUIntType(dtype) && dtype.bits() == 8) {
      return static_cast<uint32_t>(0);
    }
    LOG(FATAL) << "Unsupported dtype for TCGEN5MMA descriptor: " << dtype;
    return 0u;
  };

  uint32_t a_format = encode_dtype(a_dtype, a_tag);
  uint32_t b_format = encode_dtype(b_dtype, b_tag);

  uint32_t c_format = 0;
  if (detail::IsTcgen5Float16(c_dtype)) {
    c_format = 0;
  } else if (c_dtype.MatchesCode(DLDataTypeCode::kDLFloat)) {
    c_format = 1;
  } else if (IsIntType(c_dtype) && c_dtype.bits() == 32) {
    c_format = 2;
  } else {
    LOG(FATAL) << "Unsupported accumulator dtype for TCGEN5MMA descriptor: "
               << c_dtype;
  }

  auto set_bits = [](uint32_t value, int start, int width) -> uint32_t {
    uint32_t mask = (width == 32) ? 0xFFFFFFFFu : ((1u << width) - 1);
    return (value & mask) << start;
  };

  uint32_t desc = 0;
  desc |= set_bits(0, 0, 2); // sparse_id2
  desc |= set_bits(0, 2, 1); // sparse_flag
  desc |= set_bits(0, 3, 1); // saturate
  desc |= set_bits(c_format, 4, 2);

  desc |= set_bits(a_format, 7, 3);
  desc |= set_bits(b_format, 10, 3);

  uint32_t a_neg = (scale_in_a == -1) ? 1u : 0u;
  uint32_t b_neg = (scale_in_b == -1) ? 1u : 0u;
  desc |= set_bits(a_neg, 13, 1);
  desc |= set_bits(b_neg, 14, 1);

  uint32_t a_major = a_is_k_major ? 0u : 1u;
  uint32_t b_major = b_is_k_major ? 0u : 1u;
  desc |= set_bits(a_major, 15, 1);
  desc |= set_bits(b_major, 16, 1);

  uint32_t n_dim = static_cast<uint32_t>(atom_n >> 3);
  uint32_t m_dim = static_cast<uint32_t>(atom_m >> 4);
  desc |= set_bits(n_dim, 17, 6);
  desc |= set_bits(0, 23, 1);
  desc |= set_bits(m_dim, 24, 5);
  desc |= set_bits(0, 29, 1);

  uint32_t max_shift = 0u;
  desc |= set_bits(max_shift, 30, 2);

  return desc;
}

// Build block-scaled instruction descriptor for mxf8f6f4.block_scale
// Bit layout: InstrDescriptorBlockScaled (see CUTLASS mma_sm100_desc.hpp)
// TODO: Support nv-style block-scaled descriptor.
inline uint32_t GetTCGEN5BlockScaledInstrDesc(
    int atom_m, int atom_n, PrimType a_dtype, PrimType b_dtype,
    bool a_is_k_major, bool b_is_k_major, int scale_in_a, int scale_in_b,
    int a_sf_id, int b_sf_id,
    const ffi::Optional<ffi::String> &a_tag = std::nullopt,
    const ffi::Optional<ffi::String> &b_tag = std::nullopt) {
  ICHECK(atom_m % 16 == 0) << "atom_m must be divisible by 16";
  ICHECK(atom_n % 8 == 0) << "atom_n must be divisible by 8";
  ICHECK(scale_in_a == 1 || scale_in_a == -1);
  ICHECK(scale_in_b == 1 || scale_in_b == -1);

  // a_format / b_format for MXF8F6F4: E4M3=0, E5M2=1
  auto encode_mxfp_dtype =
      [&](PrimType dtype, const ffi::Optional<ffi::String> &tag) -> uint32_t {
    if (detail::IsTcgen5Float4(dtype, tag)) {
      return 5u; // E2M1 (packed or f8f6f4/mxf8f6f4 unpacked storage)
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fn,
                                 DLDataTypeCode::kDLFloat8_e4m3fnuz,
                                 DLDataTypeCode::kDLFloat8_e4m3)) {
      return 0u; // E4M3
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2fnuz,
                                 DLDataTypeCode::kDLFloat8_e5m2)) {
      return 1u; // E5M2
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat6_e2m3fn)) {
      return 3u; // E2M3
    } else if (dtype.MatchesCode(DLDataTypeCode::kDLFloat6_e3m2fn)) {
      return 4u; // E3M2
    }
    LOG(FATAL) << "Unsupported dtype for block-scaled mxf8f6f4 descriptor: "
               << dtype;
    return 0u;
  };

  auto set_bits = [](uint32_t value, int start, int width) -> uint32_t {
    uint32_t mask = (width == 32) ? 0xFFFFFFFFu : ((1u << width) - 1);
    return (value & mask) << start;
  };

  uint32_t a_format = encode_mxfp_dtype(a_dtype, a_tag);
  uint32_t b_format = encode_mxfp_dtype(b_dtype, b_tag);
  uint32_t a_neg = (scale_in_a == -1) ? 1u : 0u;
  uint32_t b_neg = (scale_in_b == -1) ? 1u : 0u;
  uint32_t a_major = a_is_k_major ? 0u : 1u;
  uint32_t b_major = b_is_k_major ? 0u : 1u;
  uint32_t n_dim = static_cast<uint32_t>(atom_n >> 3);
  uint32_t m_dim = static_cast<uint32_t>(atom_m >> 4);

  uint32_t desc = 0;
  desc |= set_bits(0, 0, 2); // sparse_id2
  desc |= set_bits(0, 2, 1); // sparse_flag
  // bit 3 reserved
  desc |= set_bits(static_cast<uint32_t>(b_sf_id), 4, 2); // b_sf_id
  // bit 6 reserved
  desc |= set_bits(a_format, 7, 3);  // a_format
  desc |= set_bits(b_format, 10, 3); // b_format
  desc |= set_bits(a_neg, 13, 1);    // a_negate
  desc |= set_bits(b_neg, 14, 1);    // b_negate
  desc |= set_bits(a_major, 15, 1);  // a_major
  desc |= set_bits(b_major, 16, 1);  // b_major
  desc |= set_bits(n_dim, 17, 6);    // n_dim
  desc |= set_bits(1, 23, 1);        // scale_format = 1 (E8M0)
  desc |= set_bits(m_dim, 24, 5);    // m_dim
  desc |= set_bits(static_cast<uint32_t>(a_sf_id), 29, 2); // a_sf_id
  desc |= set_bits(0, 31, 1);                              // k_size = 0 (K32)

  return desc;
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_TCGEN5_META_H_
