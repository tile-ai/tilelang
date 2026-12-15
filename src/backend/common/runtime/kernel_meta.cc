/*!
 * \file backend/common/runtime/kernel_meta.cc
 * \brief Shared kernel launch metadata serialization and 16-bit float scalar
 * conversion.
 */
#include "backend/common/runtime/kernel_meta.h"

#include <cstring>
#include <utility>

#include "support/check.h"

namespace tvm {
namespace tl {

namespace {

template <typename T> inline void WritePOD(std::string *buf, const T &val) {
  const char *p = reinterpret_cast<const char *>(&val);
  buf->append(p, sizeof(T));
}

inline void WriteBlob(std::string *buf, const char *data, size_t len) {
  uint64_t n = static_cast<uint64_t>(len);
  WritePOD(buf, n);
  if (len > 0) {
    buf->append(data, len);
  }
}

template <typename T>
inline bool ReadPOD(const char *data, size_t size, size_t *pos, T *out) {
  if (*pos > size || sizeof(T) > size - *pos) {
    return false;
  }
  std::memcpy(out, data + *pos, sizeof(T));
  *pos += sizeof(T);
  return true;
}

inline bool ReadBlob(const char *data, size_t size, size_t *pos,
                     std::string *out) {
  uint64_t n = 0;
  if (!ReadPOD(data, size, pos, &n)) {
    return false;
  }
  if (*pos > size || n > size - *pos) {
    return false;
  }
  out->assign(data + *pos, static_cast<size_t>(n));
  *pos += static_cast<size_t>(n);
  return true;
}

} // namespace

std::vector<KernelMetaEntry>
ToKernelMetaEntries(const std::vector<TLKernelMeta> &kernels) {
  std::vector<KernelMetaEntry> entries;
  entries.reserve(kernels.size());
  for (const auto &k : kernels) {
    KernelMetaEntry e;
    e.name = static_cast<std::string>(k.name);
    e.arg_types.reserve(k.arg_types.size());
    for (const DLDataType &dt : k.arg_types) {
      e.arg_types.push_back(dt);
    }
    e.launch_param_tags.reserve(k.launch_param_tags.size());
    for (const ffi::String &t : k.launch_param_tags) {
      e.launch_param_tags.push_back(static_cast<std::string>(t));
    }
    e.arg_extra_tags.reserve(k.arg_extra_tags.size());
    for (const ffi::String &t : k.arg_extra_tags) {
      e.arg_extra_tags.push_back(static_cast<std::string>(t));
    }
    entries.push_back(std::move(e));
  }
  return entries;
}

ffi::Bytes SerializeDeviceModuleBytes(
    const ffi::String &fmt, const ffi::Bytes &code,
    const std::unordered_map<std::string, KernelMetaEntry> &kernels) {
  // Payload shape: [fmt][code][kernels].
  std::string buf;
  WriteBlob(&buf, fmt.data(), fmt.size());
  WriteBlob(&buf, code.data(), code.size());
  uint64_t num_kernels = static_cast<uint64_t>(kernels.size());
  WritePOD(&buf, num_kernels);
  for (const auto &[kname, k] : kernels) {
    (void)kname;
    WriteBlob(&buf, k.name.data(), k.name.size());
    uint64_t nargs = static_cast<uint64_t>(k.arg_types.size());
    WritePOD(&buf, nargs);
    for (const DLDataType &dt : k.arg_types) {
      WritePOD(&buf, dt.code);
      WritePOD(&buf, dt.bits);
      WritePOD(&buf, dt.lanes);
    }
    uint64_t ntags = static_cast<uint64_t>(k.launch_param_tags.size());
    WritePOD(&buf, ntags);
    for (const std::string &t : k.launch_param_tags) {
      WriteBlob(&buf, t.data(), t.size());
    }
    uint64_t nextra = static_cast<uint64_t>(k.arg_extra_tags.size());
    WritePOD(&buf, nextra);
    for (const std::string &t : k.arg_extra_tags) {
      WriteBlob(&buf, t.data(), t.size());
    }
  }
  return ffi::Bytes(std::move(buf));
}

DeserializedDeviceModule DeserializeDeviceModuleBytes(const ffi::Bytes &bytes) {
  const char *data = bytes.data();
  const size_t size = bytes.size();
  size_t pos = 0;
  std::string fmt_str;
  std::string code_str;
  uint64_t num_kernels = 0;
  TVM_FFI_ICHECK(ReadBlob(data, size, &pos, &fmt_str));
  TVM_FFI_ICHECK(ReadBlob(data, size, &pos, &code_str));
  TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &num_kernels));

  // Minimum kernel entry: name blob len (8) + nargs (8) + ntags (8) + nextra
  // (8).
  constexpr size_t kMinKernelEntryBytes = 4 * sizeof(uint64_t);
  TVM_FFI_ICHECK_LE(num_kernels, (size - pos) / kMinKernelEntryBytes);

  std::vector<KernelMetaEntry> kernels;
  kernels.reserve(num_kernels);
  for (uint64_t i = 0; i < num_kernels; ++i) {
    KernelMetaEntry entry;
    TVM_FFI_ICHECK(ReadBlob(data, size, &pos, &entry.name));
    uint64_t nargs = 0;
    TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &nargs));
    // Each DLDataType writes code (1) + bits (1) + lanes (2) = 4 bytes.
    constexpr size_t kArgTypeBytes =
        sizeof(uint8_t) + sizeof(uint8_t) + sizeof(uint16_t);
    TVM_FFI_ICHECK_LE(nargs, (size - pos) / kArgTypeBytes);
    entry.arg_types.resize(nargs);
    for (uint64_t j = 0; j < nargs; ++j) {
      TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &entry.arg_types[j].code));
      TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &entry.arg_types[j].bits));
      TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &entry.arg_types[j].lanes));
    }
    uint64_t ntags = 0;
    TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &ntags));
    TVM_FFI_ICHECK_LE(ntags, (size - pos) / sizeof(uint64_t));
    entry.launch_param_tags.reserve(ntags);
    for (uint64_t j = 0; j < ntags; ++j) {
      std::string t;
      TVM_FFI_ICHECK(ReadBlob(data, size, &pos, &t));
      entry.launch_param_tags.push_back(std::move(t));
    }
    uint64_t nextra = 0;
    TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &nextra));
    TVM_FFI_ICHECK_LE(nextra, (size - pos) / sizeof(uint64_t));
    entry.arg_extra_tags.reserve(nextra);
    for (uint64_t j = 0; j < nextra; ++j) {
      std::string t;
      TVM_FFI_ICHECK(ReadBlob(data, size, &pos, &t));
      entry.arg_extra_tags.push_back(std::move(t));
    }
    kernels.push_back(std::move(entry));
  }
  TVM_FFI_ICHECK_EQ(pos, size);

  DeserializedDeviceModule out;
  out.fmt = ffi::String(std::move(fmt_str));
  out.code = ffi::Bytes(std::move(code_str));
  out.kernels = std::move(kernels);
  return out;
}

uint16_t DoubleToFloat16(double d) {
  uint64_t bits = 0;
  std::memcpy(&bits, &d, sizeof(bits));
  uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
  uint64_t exp_bits = (bits >> 52) & 0x7FFu;
  uint64_t mant = bits & 0xFFFFFFFFFFFFFull;
  if (exp_bits == 0x7FFu) {
    if (mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  int exp = static_cast<int>(exp_bits) - 1008; // 1023 -> 15
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint64_t sig = mant | (exp_bits != 0 ? (uint64_t{1} << 52) : 0);
  if (exp <= 0) {
    int shift = 42 + (1 - exp);
    if (shift >= 54) {
      return sign;
    }
    uint64_t round_bit = uint64_t{1} << (shift - 1);
    uint64_t rem = sig & ((uint64_t{1} << shift) - 1);
    uint64_t lsb = (sig >> shift) & 1u;
    uint64_t fp16_sig = sig >> shift;
    if (rem > round_bit || (rem == round_bit && lsb != 0)) {
      ++fp16_sig;
    }
    return static_cast<uint16_t>(sign | fp16_sig);
  }
  uint64_t round_bit = uint64_t{1} << 41;
  uint64_t rem = sig & ((uint64_t{1} << 42) - 1);
  uint64_t lsb = (sig >> 42) & 1u;
  uint16_t res =
      static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) |
                            static_cast<uint16_t>((sig >> 42) & 0x3FFu));
  if (rem > round_bit || (rem == round_bit && lsb != 0)) {
    ++res;
  }
  return res;
}

uint16_t DoubleToBFloat16(double d) {
  uint64_t bits = 0;
  std::memcpy(&bits, &d, sizeof(bits));
  uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
  uint64_t exp_bits = (bits >> 52) & 0x7FFu;
  uint64_t mant = bits & 0xFFFFFFFFFFFFFull;
  if (exp_bits == 0x7FFu) {
    if (mant != 0) {
      return static_cast<uint16_t>(sign | 0x7FC0u);
    }
    return static_cast<uint16_t>(sign | 0x7F80u);
  }
  int exp = static_cast<int>(exp_bits) - 896; // 1023 -> 127
  if (exp >= 255) {
    return static_cast<uint16_t>(sign | 0x7F80u);
  }
  uint64_t sig = mant | (exp_bits != 0 ? (uint64_t{1} << 52) : 0);
  if (exp <= 0) {
    int shift = 45 + (1 - exp);
    if (shift >= 54) {
      return sign;
    }
    uint64_t round_bit = uint64_t{1} << (shift - 1);
    uint64_t rem = sig & ((uint64_t{1} << shift) - 1);
    uint64_t lsb = (sig >> shift) & 1u;
    uint64_t bf_sig = sig >> shift;
    if (rem > round_bit || (rem == round_bit && lsb != 0)) {
      ++bf_sig;
    }
    return static_cast<uint16_t>(sign | bf_sig);
  }
  uint64_t round_bit = uint64_t{1} << 44;
  uint64_t rem = sig & ((uint64_t{1} << 45) - 1);
  uint64_t lsb = (sig >> 45) & 1u;
  uint16_t res =
      static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 7) |
                            static_cast<uint16_t>((sig >> 45) & 0x7Fu));
  if (rem > round_bit || (rem == round_bit && lsb != 0)) {
    ++res;
  }
  return res;
}

} // namespace tl
} // namespace tvm
