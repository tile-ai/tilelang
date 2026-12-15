/*!
 * \file backend/common/runtime/kernel_meta.h
 * \brief Shared kernel launch metadata, binary serialization, and 16-bit float
 *        scalar packing utilities for TileLang's device runtime modules.
 */
#ifndef TILELANG_BACKEND_COMMON_RUNTIME_KERNEL_META_H_
#define TILELANG_BACKEND_COMMON_RUNTIME_KERNEL_META_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/string.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

/*! \brief Per-kernel launch metadata passed into TileLang device module
 * constructors. */
struct TLKernelMeta {
  ffi::String name;
  ffi::Array<DLDataType> arg_types;
  ffi::Array<ffi::String> launch_param_tags;
  ffi::Array<ffi::String> arg_extra_tags;
};

/*! \brief STL-owned kernel launch metadata stored inside runnable device
 * modules. */
struct KernelMetaEntry {
  std::string name;
  std::vector<DLDataType> arg_types;
  std::vector<std::string> launch_param_tags;
  std::vector<std::string> arg_extra_tags;
};

/*! \brief Decoded payload returned by DeserializeDeviceModuleBytes. */
struct DeserializedDeviceModule {
  ffi::String fmt;
  ffi::Bytes code;
  std::vector<KernelMetaEntry> kernels;
};

/*! \brief Convert FFI-container kernel metadata into STL-owned runtime entries.
 */
TL_DLL std::vector<KernelMetaEntry>
ToKernelMetaEntries(const std::vector<TLKernelMeta> &kernels);

/*! \brief Serialize a device module's format, binary payload, and kernel
 * metadata. */
TL_DLL ffi::Bytes SerializeDeviceModuleBytes(
    const ffi::String &fmt, const ffi::Bytes &code,
    const std::unordered_map<std::string, KernelMetaEntry> &kernels);

/*!
 * \brief Deserialize a device module produced by SerializeDeviceModuleBytes.
 *
 * Performs overflow-safe bounds checks and rejects trailing bytes.
 */
TL_DLL DeserializedDeviceModule
DeserializeDeviceModuleBytes(const ffi::Bytes &bytes);

/*! \brief Round an IEEE-754 binary64 value to binary16 (round-to-nearest-even).
 */
TL_DLL uint16_t DoubleToFloat16(double d);

/*! \brief Round an IEEE-754 binary64 value to bfloat16 (round-to-nearest-even).
 */
TL_DLL uint16_t DoubleToBFloat16(double d);

} // namespace tl
} // namespace tvm

#endif // TILELANG_BACKEND_COMMON_RUNTIME_KERNEL_META_H_
