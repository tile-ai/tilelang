/*!
 * \file ascend_exception_dump.cc
 * \brief Save tensor inputs when CANN reports an AI Core exception.
 */
#include "ascend_exception_dump.h"

#include "ascend/stubs/ascendcl.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <dlfcn.h>

namespace tvm {
namespace ascend {

namespace {

using ::tl::ascend::ExceptionDumpInfo;
using ::tl::ascend::kExceptionDumpMagic;
using ::tl::ascend::kExceptionDumpVersion;
using ::tl::ascend::kMaxExceptionDumpTensors;

constexpr int32_t kAclMemcpyDeviceToHost = 2;
constexpr int32_t kAclDumpTensorInput = 0;
constexpr int32_t kAclDumpAddrRaw = 2;
constexpr int32_t kAclDumpPlacementDevice = 0;
constexpr int32_t kAclFormatND = 2;
// Kernel argument buffers are small. Bound allocations in a fault callback in
// case a broken runtime returns corrupt argument metadata.
constexpr size_t kMaxExceptionArgsBytes = 16 * 1024 * 1024;

// ABI of acldumpTensorInfo from CANN 9.2+ acl/acl_dump.h. Keep the enums as
// int32_t and the fixed-size shape arrays intact; no SDK headers are needed.
struct DumpTensorInfo {
  int32_t type;
  size_t tensor_size;
  int32_t format;
  int32_t data_type;
  int64_t *tensor_addr;
  int32_t addr_type;
  int32_t placement;
  uint32_t args_offset;
  uint32_t shape_num;
  uint32_t origin_shape_num;
  uint64_t shape[25];
  uint64_t origin_shape[25];
};
static_assert(sizeof(DumpTensorInfo) == 456, "CANN dump tensor ABI");
static_assert(offsetof(DumpTensorInfo, shape) == 56, "CANN dump shape ABI");

// These APIs are optional for ordinary Ascend launches. Keep their CANN ABI
// and lazy resolution local to exception dumping, including direct-link builds.
struct ExceptionDumpAPI {
  int32_t (*register_callback)(void (*)(void *));
  int32_t (*get_args)(const void *, void **, uint32_t *);
  int32_t (*memcpy)(void *, size_t, const void *, size_t, int32_t);
  int32_t (*save)(const char *, const char *, const DumpTensorInfo *, size_t);
};

const ExceptionDumpAPI *GetExceptionDumpAPI() {
  static const auto api = []() {
    ExceptionDumpAPI result{};
#if TILELANG_ASCEND_USE_STUBS
    // Use the stub's actual library handle: torch_npu may have loaded CANN
    // locally, where RTLD_DEFAULT cannot see its symbols.
    void *handle = tl::ascendcl::AscendCLAPI::get_handle();
    if (handle == nullptr)
      return result;
#else
    // libascendcl is already linked for ordinary launches. Its dependency
    // libascend_dump supplies acldumpSaveExceptionInfo.
    void *handle = RTLD_DEFAULT;
#endif
    result.register_callback =
        reinterpret_cast<decltype(result.register_callback)>(
            dlsym(handle, "aclrtExceptionInfoCallbackRegister"));
    result.get_args = reinterpret_cast<decltype(result.get_args)>(
        dlsym(handle, "aclrtGetArgsFromExceptionInfo"));
    result.memcpy =
        reinterpret_cast<decltype(result.memcpy)>(dlsym(handle, "aclrtMemcpy"));
    result.save = reinterpret_cast<decltype(result.save)>(
        dlsym(handle, "acldumpSaveExceptionInfo"));
    return result;
  }();
  return &api;
}

void ExceptionDumpCallback(void *exception_info) noexcept {
  if (exception_info == nullptr) {
    return;
  }
  try {
    void *device_args = nullptr;
    uint32_t args_size = 0;
    const auto *api = GetExceptionDumpAPI();
    const int32_t result =
        api->get_args(exception_info, &device_args, &args_size);
    if (result != 0 || device_args == nullptr ||
        args_size < sizeof(ExceptionDumpInfo) ||
        args_size > kMaxExceptionArgsBytes) {
      return;
    }
    std::vector<uint8_t> host_args(args_size);
    // CANN supplies device memory, not a host argument-array pointer. Copy it
    // first; the decoder only reads this bounded host-owned snapshot.
    if (api->memcpy(host_args.data(), host_args.size(), device_args, args_size,
                    kAclMemcpyDeviceToHost) != 0) {
      std::fprintf(stderr,
                   "TileLang: failed to copy AI Core exception arguments\n");
      return;
    }
    const int32_t dump_result =
        DumpExceptionHostArgs(host_args.data(), host_args.size());
    if (dump_result > 0) {
      std::fprintf(stderr,
                   "TileLang: acldumpSaveExceptionInfo failed with error %d\n",
                   dump_result);
    }
  } catch (...) {
    // CANN invokes this on its own reporting thread. In particular, an
    // allocation failure must not replace the original device exception.
    std::fprintf(stderr, "TileLang: AI Core exception dump callback failed\n");
  }
}

} // namespace

ExceptionDumpPlan MakeExceptionDumpPlan(
    const std::vector<DLDataType> &arg_types, const std::string &function_name,
    const std::vector<std::string> &extra_tags, size_t *buffer_size) {
  ExceptionDumpPlan plan;
  if (extra_tags.empty())
    return plan;
  if (extra_tags[0] != "tl.ascend_exception_dump.v1") {
    throw std::runtime_error(
        "Ascend runtime does not support extra kernel argument tag " +
        extra_tags[0]);
  }
  if (extra_tags.size() - 1 > kMaxExceptionDumpTensors) {
    throw std::runtime_error("Ascend exception dump supports at most " +
                             std::to_string(kMaxExceptionDumpTensors) +
                             " tensors");
  }
  if (function_name.size() >= sizeof(ExceptionDumpInfo::kernel_name)) {
    throw std::runtime_error("Ascend exception dump kernel name is too long: " +
                             function_name);
  }
  for (size_t i = 1; i < extra_tags.size(); ++i) {
    std::istringstream fields(extra_tags[i]);
    ExceptionDumpPlan::Tensor tensor{};
    char sep1 = 0, sep2 = 0, sep3 = 0;
    fields >> tensor.pointer_index >> sep1 >> tensor.elements_index >> sep2 >>
        tensor.dtype >> sep3 >> tensor.element_bits;
    const auto bytes = ::tl::ascend::ExceptionDumpElementBytes(tensor.dtype);
    if (fields.fail() || fields.peek() != EOF || sep1 != ':' || sep2 != ':' ||
        sep3 != ':' || tensor.pointer_index >= arg_types.size() ||
        tensor.elements_index >= arg_types.size() || bytes == 0 ||
        tensor.element_bits != bytes * 8) {
      throw std::runtime_error(
          "Invalid Ascend exception dump tensor metadata: " + extra_tags[i]);
    }
    const auto pointer = arg_types[tensor.pointer_index];
    const auto elements = arg_types[tensor.elements_index];
    if (pointer.code != kDLOpaqueHandle || pointer.lanes != 1 ||
        elements.code != kDLUInt || elements.bits != 64 ||
        elements.lanes != 1) {
      throw std::runtime_error(
          "Ascend exception dump expects a pointer and a uint64 element count");
    }
    plan.tensors.push_back(tensor);
  }
  // The ordinary layout already includes uint64 lengths and is 8-byte aligned.
  // CANN's HostArgs path copies the supplied byte count. Append the record
  // after the formal arguments; no extra kernel parameter or host pointer is
  // needed. Preserve the v1 layout for existing serialized modules.
  plan.enabled = true;
  plan.kernel_name = function_name;
  plan.offset = *buffer_size;
  *buffer_size += sizeof(ExceptionDumpInfo);
  return plan;
}

void PackExceptionDumpInfo(const ExceptionDumpPlan &plan,
                           const TVMFFIAny *raw_args, uint8_t *destination) {
  using ::tl::ascend::ExceptionDumpInfo;
  // Capture addresses and lengths for this launch, not for the function's first
  // invocation: dynamic shapes and input allocations can change on every call.
  ExceptionDumpInfo info{};
  info.magic = ::tl::ascend::kExceptionDumpMagic;
  info.version = ::tl::ascend::kExceptionDumpVersion;
  info.count = static_cast<uint32_t>(plan.tensors.size());
  std::memcpy(info.kernel_name, plan.kernel_name.c_str(),
              plan.kernel_name.size() + 1);
  for (size_t i = 0; i < plan.tensors.size(); ++i) {
    const auto &metadata = plan.tensors[i];
    const uint64_t elements =
        static_cast<uint64_t>(raw_args[metadata.elements_index].v_int64);
    const uint64_t element_bytes = metadata.element_bits / 8;
    if (elements > std::numeric_limits<uint64_t>::max() / element_bytes) {
      throw std::runtime_error(
          "Ascend exception dump tensor byte size overflows for " +
          plan.kernel_name);
    }
    auto &tensor = info.tensors[i];
    tensor.address =
        reinterpret_cast<uintptr_t>(raw_args[metadata.pointer_index].v_ptr);
    tensor.elements = elements;
    tensor.size = elements * element_bytes;
    tensor.dtype = metadata.dtype;
  }
  // Copy the complete inline record; retaining a pointer to this stack object
  // would not survive the asynchronous launch and exception-reporting delay.
  std::memcpy(destination, &info, sizeof(info));
}

bool FindExceptionDumpInfo(const void *args, size_t size,
                           ExceptionDumpInfo *info) noexcept {
  if (args == nullptr || info == nullptr || size < sizeof(ExceptionDumpInfo)) {
    return false;
  }
  const auto *bytes = static_cast<const uint8_t *>(args);
  // Registration is process-wide, so other kernels may reach this callback.
  // Probe aligned ABI positions with memcpy: the host buffer itself need not
  // be aligned, and foreign/truncated records must be ignored safely.
  for (size_t offset = 0; offset <= size - sizeof(ExceptionDumpInfo);
       offset += alignof(ExceptionDumpInfo)) {
    uint64_t magic;
    std::memcpy(&magic, bytes + offset, sizeof(magic));
    if (magic != kExceptionDumpMagic) {
      continue;
    }
    ExceptionDumpInfo candidate;
    std::memcpy(&candidate, bytes + offset, sizeof(candidate));
    if (candidate.version != kExceptionDumpVersion || candidate.count == 0 ||
        candidate.count > kMaxExceptionDumpTensors ||
        candidate.kernel_name[0] == '\0' ||
        std::memchr(candidate.kernel_name, '\0',
                    sizeof(candidate.kernel_name)) == nullptr) {
      // A user scalar can happen to equal MAGIC. Keep looking for a complete,
      // valid record instead of treating the first match as authoritative.
      continue;
    }
    bool valid_tensors = true;
    for (uint32_t i = 0; i < candidate.count; ++i) {
      const auto &tensor = candidate.tensors[i];
      if (tensor.address == 0 || tensor.size == 0 || tensor.elements == 0) {
        continue;
      }
      const uint32_t bytes =
          ::tl::ascend::ExceptionDumpElementBytes(tensor.dtype);
      if (bytes == 0 || tensor.reserved != 0 ||
          tensor.elements > std::numeric_limits<uint64_t>::max() / bytes ||
          tensor.size != tensor.elements * bytes) {
        valid_tensors = false;
        break;
      }
    }
    if (!valid_tensors) {
      continue;
    }
    *info = candidate;
    return true;
  }
  return false;
}

int32_t DumpExceptionHostArgs(const void *args, size_t size) noexcept {
  try {
    ExceptionDumpInfo info;
    if (!FindExceptionDumpInfo(args, size, &info)) {
      return -1;
    }
    std::array<DumpTensorInfo, kMaxExceptionDumpTensors> tensors{};
    size_t count = 0;
    for (uint32_t i = 0; i < info.count; ++i) {
      const auto &source = info.tensors[i];
      if (source.address == 0 || source.size == 0 || source.elements == 0) {
        continue;
      }
      auto &tensor = tensors[count++];
      // The compiler currently has no input/output classification for these
      // buffer parameters. Compact valid buffers as INPUT; dump indices may
      // therefore differ from original parameter/metadata indices.
      tensor.type = kAclDumpTensorInput;
      tensor.tensor_size = source.size;
      tensor.format = kAclFormatND;
      tensor.data_type = source.dtype;
      tensor.tensor_addr = reinterpret_cast<int64_t *>(source.address);
      tensor.addr_type = kAclDumpAddrRaw;
      tensor.placement = kAclDumpPlacementDevice;
      tensor.shape_num = 1;
      tensor.origin_shape_num = 1;
      // Describe a flat ND tensor in elements, while tensor_size is bytes.
      // CANN 9.2+ also requires RAW device addresses and explicit dimension
      // counts.
      tensor.shape[0] = source.elements;
      tensor.origin_shape[0] = source.elements;
    }
    if (count == 0) {
      return -2;
    }
    const auto *api = GetExceptionDumpAPI();
    if (api->save == nullptr) {
      return -3;
    }
    return api->save(info.kernel_name, "tilelang", tensors.data(), count);
  } catch (...) {
    return -3;
  }
}

void EnsureExceptionDumpCallback() {
  static std::once_flag registered;
  // call_once retries if the callable throws. A failed registration must not
  // permanently mark the callback as installed or allow an unprotected launch.
  std::call_once(registered, []() {
    const auto *api = GetExceptionDumpAPI();
    if (api->register_callback == nullptr || api->get_args == nullptr ||
        api->memcpy == nullptr || api->save == nullptr) {
      throw std::runtime_error(
          "tl.ascend_exception_dump requires CANN 9.2+ with "
          "aclrtExceptionInfoCallbackRegister, aclrtGetArgsFromExceptionInfo, "
          "aclrtMemcpy and acldumpSaveExceptionInfo; source CANN's set_env.sh "
          "before starting Python");
    }
    const int32_t result = api->register_callback(ExceptionDumpCallback);
    if (result != 0) {
      throw std::runtime_error(
          "aclrtExceptionInfoCallbackRegister failed with ACL error " +
          std::to_string(result));
    }
  });
}

} // namespace ascend
} // namespace tvm
