/*!
 * \file attr.h
 * \brief TileLang region and attribute key constants.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_ATTR_H_
#define TVM_TL_TRANSFORM_COMMON_ATTR_H_

#include <tvm/ir/stmt.h>

#include <string>

#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

constexpr const char* HostMainBlockName = "root";
constexpr const char* DeviceMainBlockName = "tilelang_root";
constexpr const char* kBlockNameAttr = "tl.block_name";

inline bool IsKernelRootRegion(const RegionStmtObj* node) {
  return node != nullptr && node->op.same_as(region_op::kernel_root());
}

inline ffi::Optional<ffi::String> GetKernelRootBlockName(const RegionStmtObj* node) {
  if (!IsKernelRootRegion(node)) return std::nullopt;
  if (auto val = node->attrs->dict.Get(kBlockNameAttr)) {
    return val.value().try_cast<ffi::String>();
  }
  return std::nullopt;
}

inline bool IsHostMainBlock(const RegionStmtObj* node) {
  auto name = GetKernelRootBlockName(node);
  return name.has_value() && name.value() == HostMainBlockName;
}

inline bool IsDeviceMainBlock(const RegionStmtObj* node) {
  auto name = GetKernelRootBlockName(node);
  return name.has_value() && name.value() == DeviceMainBlockName;
}

namespace attr {
constexpr const char* kHasTriggerLaunch = "has_cuda_pdl_trigger";
constexpr const char* kHasGridSync = "has_cuda_pdl_sync";

constexpr const char* volatile_scope = "volatile_scope";
constexpr const char* coproc_scope = "coproc_scope";
constexpr const char* pipeline_exec_scope = "pipeline_exec_scope";
constexpr const char* kAssumeRequiresRuntimeCheck = "tl.assume_requires_runtime_check";
constexpr const char* kBufferVersion = "tl.buffer_version";
constexpr const char* kAscendBufferAddresses = "tl.ascend_buffer_addresses";
constexpr const char* kAivStorageMap = "tl.aiv_storage_map";
constexpr const char* kBufferAliasMap = "tl.buffer_alias_map";
constexpr const char* kCodeBlockSource = "code_block_source";
constexpr const char* kCodeBlockEntryName = "code_block_entry_name";
constexpr const char* kKernelName = "tl.kernel_name";

inline bool IsCodeBlockKey(const std::string& attr_key) {
  return attr_key.compare(0, 11, "code_block_") == 0;
}

}  // namespace attr

}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_TRANSFORM_COMMON_ATTR_H_
