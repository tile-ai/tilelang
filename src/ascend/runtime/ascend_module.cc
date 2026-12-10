/*!
 * \file ascend_module.cc
 * \brief Runnable tvm_ffi runtime module for executable Ascend device ELFs.
 *
 * The module mirrors CUDA's binary runtime module: codegen stores executable
 * device bytes and launch metadata, while the runtime loads functions and
 * launches them on the stream supplied by TVM-FFI's DLPack Exchange API.
 * CANN symbols are resolved lazily by the ascendcl stub library
 * (src/ascend/stubs/) so TileLang keeps no CANN build-time dependency.
 * The Ascend backend is Linux-only.
 */
#include "ascend/runtime/ascend_module.h"
#include "ascend/stubs/ascendcl.h"

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/base.h>
#include <tvm/runtime/logging.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "support/check.h"

#if TILELANG_ASCEND_PROFILER
#include "ascend_profiling.h"
#endif

namespace tvm {
namespace ascend {

namespace {

using AclError = int32_t;
using AclBinHandle = void *;
using AclFuncHandle = void *;
using AclStream = void *;

constexpr AclError kAclSuccess = 0;
constexpr int32_t kAclLaunchKernelAttrDynUbufSize = 2;
constexpr size_t kAclArgMinAlignment = 4;
constexpr size_t kAclArgBufferAlignment = 8;

size_t AlignUp(size_t value, size_t alignment) {
  TVM_FFI_ICHECK_NE(alignment, 0U);
  TVM_FFI_ICHECK_EQ(alignment & (alignment - 1), 0U);
  return (value + alignment - 1) & ~(alignment - 1);
}

enum class AclArgKind {
  kInt8,
  kInt16,
  kInt32,
  kInt64,
  kUInt8,
  kUInt16,
  kUInt32,
  kUInt64,
  kFloat32,
  kFloat64,
  kHandle,
};

struct AclArgLayout {
  AclArgKind kind;
  size_t offset;
};

struct AclArgPackPlan {
  std::vector<AclArgLayout> args;
  size_t buffer_size{0};
};

AclArgKind GetAclArgKind(DLDataType dtype, size_t index,
                         const std::string &function_name) {
  if (dtype.lanes != 1) {
    TVM_FFI_THROW(RuntimeError)
        << "Ascend kernel `" << function_name << "` argument " << index
        << " has " << dtype.lanes
        << " lanes; aclrtLaunchKernelWithHostArgs only supports scalar "
           "kernel arguments";
  }
  if (dtype.code == kDLOpaqueHandle) {
    return AclArgKind::kHandle;
  }
  if (dtype.code == kDLInt) {
    switch (dtype.bits) {
    case 8:
      return AclArgKind::kInt8;
    case 16:
      return AclArgKind::kInt16;
    case 32:
      return AclArgKind::kInt32;
    case 64:
      return AclArgKind::kInt64;
    default:
      break;
    }
  } else if (dtype.code == kDLUInt) {
    switch (dtype.bits) {
    case 8:
      return AclArgKind::kUInt8;
    case 16:
      return AclArgKind::kUInt16;
    case 32:
      return AclArgKind::kUInt32;
    case 64:
      return AclArgKind::kUInt64;
    default:
      break;
    }
  } else if (dtype.code == kDLFloat) {
    if (dtype.bits == 32) {
      return AclArgKind::kFloat32;
    }
    if (dtype.bits == 64) {
      return AclArgKind::kFloat64;
    }
  }
  TVM_FFI_THROW(RuntimeError)
      << "Ascend kernel `" << function_name << "` argument " << index
      << " has unsupported type code=" << static_cast<int>(dtype.code)
      << ", bits=" << static_cast<int>(dtype.bits) << ", lanes=" << dtype.lanes;
  TVM_FFI_UNREACHABLE();
}

size_t GetAclArgSize(AclArgKind kind) {
  switch (kind) {
  case AclArgKind::kInt8:
    return sizeof(int8_t);
  case AclArgKind::kInt16:
    return sizeof(int16_t);
  case AclArgKind::kInt32:
    return sizeof(int32_t);
  case AclArgKind::kInt64:
    return sizeof(int64_t);
  case AclArgKind::kUInt8:
    return sizeof(uint8_t);
  case AclArgKind::kUInt16:
    return sizeof(uint16_t);
  case AclArgKind::kUInt32:
    return sizeof(uint32_t);
  case AclArgKind::kUInt64:
    return sizeof(uint64_t);
  case AclArgKind::kFloat32:
    return sizeof(float);
  case AclArgKind::kFloat64:
    return sizeof(double);
  case AclArgKind::kHandle:
    return sizeof(void *);
  }
  TVM_FFI_UNREACHABLE();
}

size_t GetAclArgAlignment(AclArgKind kind) {
  size_t alignment = 0;
  switch (kind) {
  case AclArgKind::kInt8:
    alignment = alignof(int8_t);
    break;
  case AclArgKind::kInt16:
    alignment = alignof(int16_t);
    break;
  case AclArgKind::kInt32:
    alignment = alignof(int32_t);
    break;
  case AclArgKind::kInt64:
    alignment = alignof(int64_t);
    break;
  case AclArgKind::kUInt8:
    alignment = alignof(uint8_t);
    break;
  case AclArgKind::kUInt16:
    alignment = alignof(uint16_t);
    break;
  case AclArgKind::kUInt32:
    alignment = alignof(uint32_t);
    break;
  case AclArgKind::kUInt64:
    alignment = alignof(uint64_t);
    break;
  case AclArgKind::kFloat32:
    alignment = alignof(float);
    break;
  case AclArgKind::kFloat64:
    alignment = alignof(double);
    break;
  case AclArgKind::kHandle:
    alignment = alignof(void *);
    break;
  }
  return std::max(alignment, kAclArgMinAlignment);
}

AclArgPackPlan MakeAclArgPackPlan(const std::vector<DLDataType> &arg_types,
                                  const std::string &function_name) {
  AclArgPackPlan plan;
  plan.args.reserve(arg_types.size());
  size_t offset = 0;
  for (size_t i = 0; i < arg_types.size(); ++i) {
    AclArgKind kind = GetAclArgKind(arg_types[i], i, function_name);
    offset = AlignUp(offset, GetAclArgAlignment(kind));
    plan.args.push_back({kind, offset});
    offset += GetAclArgSize(kind);
  }
  plan.buffer_size = AlignUp(offset, kAclArgBufferAlignment);
  return plan;
}

template <typename T, typename U>
void StoreAclArg(uint8_t *destination, U value) {
  T converted = static_cast<T>(value);
  std::memcpy(destination, &converted, sizeof(converted));
}

void PackAclArg(const TVMFFIAny &source, ffi::AnyView arg, AclArgKind kind,
                uint8_t *destination) {
  switch (kind) {
  case AclArgKind::kInt8:
    return StoreAclArg<int8_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kInt16:
    return StoreAclArg<int16_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kInt32:
    return StoreAclArg<int32_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kInt64:
    return StoreAclArg<int64_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kUInt8:
    return StoreAclArg<uint8_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kUInt16:
    return StoreAclArg<uint16_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kUInt32:
    return StoreAclArg<uint32_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kUInt64:
    return StoreAclArg<uint64_t>(destination, arg.cast<int64_t>());
  case AclArgKind::kFloat32:
    return StoreAclArg<float>(destination, arg.cast<double>());
  case AclArgKind::kFloat64:
    return StoreAclArg<double>(destination, arg.cast<double>());
  case AclArgKind::kHandle: {
    void *ptr = nullptr;
    if (source.type_index == ffi::TypeIndex::kTVMFFIOpaquePtr) {
      ptr = source.v_ptr;
    } else if (source.type_index == ffi::TypeIndex::kTVMFFINone) {
      ptr = nullptr;
    } else if (auto opt_tensor = arg.try_cast<DLTensor *>()) {
      TVM_FFI_ICHECK_NOTNULL(opt_tensor.value());
      ptr = opt_tensor.value()->data;
    } else {
      ptr = arg.cast<void *>();
    }
    std::memcpy(destination, &ptr, sizeof(ptr));
    return;
  }
  }
  TVM_FFI_UNREACHABLE();
}

template <size_t kNumWords> class AclArgBuffer {
public:
  explicit AclArgBuffer(size_t num_words) {
    TVM_FFI_ICHECK_LE(num_words, kNumWords);
  }

  uint8_t *data() { return reinterpret_cast<uint8_t *>(storage_.data()); }

private:
  alignas(kAclArgBufferAlignment) std::array<uint64_t, kNumWords> storage_{};
};

template <> class AclArgBuffer<0> {
public:
  explicit AclArgBuffer(size_t num_words) : storage_(num_words, 0) {}

  uint8_t *data() { return reinterpret_cast<uint8_t *>(storage_.data()); }

private:
  std::vector<uint64_t> storage_;
};

template <size_t kNumWords, typename F>
ffi::Function PackFuncAclHostArgs_(F function, AclArgPackPlan plan) {
  size_t num_words = plan.buffer_size / sizeof(uint64_t);
  auto wrapped = [function = std::move(function), plan = std::move(plan),
                  num_words](ffi::PackedArgs args, ffi::Any *return_value) {
    TVM_FFI_CHECK_GE(static_cast<size_t>(args.size()), plan.args.size(),
                     ValueError)
        << "Ascend kernel expected at least " << plan.args.size()
        << " arguments, got " << args.size();
    AclArgBuffer<kNumWords> buffer(num_words);
    const TVMFFIAny *raw_args =
        reinterpret_cast<const TVMFFIAny *>(args.data());
    for (size_t i = 0; i < plan.args.size(); ++i) {
      const AclArgLayout &layout = plan.args[i];
      PackAclArg(raw_args[i], args[static_cast<int>(i)], layout.kind,
                 buffer.data() + layout.offset);
    }
    function(args, return_value, buffer.data(), plan.buffer_size);
  };
  return ffi::Function(wrapped);
}

template <typename F>
ffi::Function PackFuncAclHostArgs(F function,
                                  const std::vector<DLDataType> &arg_types,
                                  const std::string &function_name) {
  AclArgPackPlan plan = MakeAclArgPackPlan(arg_types, function_name);
  size_t num_words = plan.buffer_size / sizeof(uint64_t);
  if (num_words <= 4) {
    return PackFuncAclHostArgs_<4>(std::move(function), std::move(plan));
  }
  if (num_words <= 8) {
    return PackFuncAclHostArgs_<8>(std::move(function), std::move(plan));
  }
  if (num_words <= 16) {
    return PackFuncAclHostArgs_<16>(std::move(function), std::move(plan));
  }
  return PackFuncAclHostArgs_<0>(std::move(function), std::move(plan));
}

union AclLaunchKernelAttrValue {
  uint8_t schem_mode;
  uint32_t dyn_ubuf_size;
  uint32_t engine_type;
  uint32_t block_dim_offset;
  uint8_t is_block_task_prefetch;
  uint8_t is_data_dump;
  uint16_t timeout;
  uint32_t reserved[4];
};

struct AclLaunchKernelAttr {
  int32_t id;
  AclLaunchKernelAttrValue value;
};

struct AclLaunchKernelCfg {
  AclLaunchKernelAttr *attrs;
  size_t num_attrs;
};

void CheckAcl(AclError result, const char *operation) {
  if (result == kAclSuccess) {
    return;
  }
  const char *message = aclGetRecentErrMsg();
  TVM_FFI_THROW(RuntimeError)
      << operation << " failed with ACL error " << result
      << (message == nullptr ? "" : std::string(": ") + message);
}

#if TILELANG_ASCEND_PROFILER
// Values mirrored from the public aclrtFuncAttribute / aclrtKernelType enums
// in CANN's acl/acl_rt.h. They are spelled out (rather than included) so the
// build still works on CANN versions whose headers predate KERNEL_RATIO; the
// stub resolves the symbols at runtime and profiling degrades gracefully.
enum class AclKernelType : int64_t {
  kAiCore = 0,
  kCube = 1,
  kVector = 2,
  kMix = 3,
  kAiCpu = 100,
};
constexpr int32_t kAclFuncAttrKernelType = 1;
constexpr int32_t kAclFuncAttrKernelRatio = 2;

bool TryGetLogicDeviceId(int32_t user_device_id, int32_t *logic_device_id) {
  // The user-to-logic mapping is stable for the process lifetime, so cache it
  // and avoid an ioctl plus a redundant ACL API report on every launch.
  static std::mutex cache_mutex;
  static std::unordered_map<int32_t, int32_t> cache;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(user_device_id);
    if (it != cache.end()) {
      *logic_device_id = it->second;
      return true;
    }
  }
  const AclError result =
      aclrtGetLogicDevIdByUserDevId(user_device_id, logic_device_id);
  if (result != kAclSuccess) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      LOG(WARNING) << "Ascend profiling could not map user device "
                   << user_device_id << " to a logic device: " << result
                   << "; skipping native reports";
    }
    return false;
  }
  std::lock_guard<std::mutex> lock(cache_mutex);
  cache[user_device_id] = *logic_device_id;
  return true;
}

AscendProfiler::KernelInfo QueryKernelInfo(AclFuncHandle function,
                                           const std::string &kernel_name) {
  AscendProfiler::KernelInfo info;
  if (function == nullptr) {
    return info;
  }
  int64_t kernel_type = 0;
  if (aclrtGetFunctionAttribute(function, kAclFuncAttrKernelType,
                                &kernel_type) != kAclSuccess) {
    return info;
  }
  switch (static_cast<AclKernelType>(kernel_type)) {
  case AclKernelType::kAiCore:
  case AclKernelType::kCube:
    info.task_type = MSPROF_GE_TASK_TYPE_AI_CORE;
    break;
  case AclKernelType::kVector:
    info.task_type = MSPROF_GE_TASK_TYPE_AIV;
    break;
  case AclKernelType::kAiCpu:
    info.task_type = MSPROF_GE_TASK_TYPE_AI_CPU;
    break;
  case AclKernelType::kMix: {
    info.is_mix = true;
    int64_t ratio = 0;
    const AclError result =
        aclrtGetFunctionAttribute(function, kAclFuncAttrKernelRatio, &ratio);
    if (result == kAclSuccess) {
      // ACL encodes AIC:AIV as two uint16_t values, AIC in the high half.
      const uint32_t aic_ratio =
          (static_cast<uint64_t>(ratio) >> 16) & UINT16_MAX;
      const uint32_t aiv_ratio = static_cast<uint64_t>(ratio) & UINT16_MAX;
      if (aic_ratio == 1 && (aiv_ratio == 0 || aiv_ratio == 2)) {
        info.task_type = MSPROF_GE_TASK_TYPE_MIX_AIC;
        info.mix_ratio = aiv_ratio;
      } else if (aiv_ratio == 1 && (aic_ratio == 0 || aic_ratio == 2)) {
        info.task_type = MSPROF_GE_TASK_TYPE_MIX_AIV;
        info.mix_ratio = aic_ratio;
      }
    }
    if (info.task_type == MSPROF_GE_TASK_TYPE_INVALID) {
      LOG(WARNING)
          << "Ascend profiling could not determine the MIX task type and "
             "core ratio for "
          << kernel_name
          << ": aclrtGetFunctionAttribute(ACL_FUNC_ATTR_KERNEL_RATIO) "
             "returned "
          << result << ", ratio=" << ratio
          << "; check runtime support for this attribute and the kernel core "
             "ratio. Reporting unspecified taskType and blockDim in basic "
             "metadata";
    }
    break;
  }
  default:
    break;
  }
  return info;
}
#endif

struct KernelMetaEntry {
  std::string name;
  std::vector<DLDataType> arg_types;
  std::vector<std::string> launch_param_tags;
  std::vector<std::string> arg_extra_tags;
};

template <typename T>
inline void WritePOD(std::string *buf, const T &val) {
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

struct AscendThreadWorkLoad {
  std::array<size_t, 3> grid_dim{1, 1, 1};
  size_t dyn_shmem_size{0};
};

class AscendLaunchConfig {
public:
  void Init(size_t base_arg_count,
            const std::vector<std::string> &launch_param_tags) {
    base_arg_count_ = base_arg_count;
    tags_ = launch_param_tags;
  }

  AscendThreadWorkLoad Extract(ffi::PackedArgs args,
                               const std::string &function_name) const {
    AscendThreadWorkLoad workload;
    size_t arg_cursor = base_arg_count_;
    for (const std::string &tag : tags_) {
      if (tag == "tirx.use_cooperative_launch" ||
          tag == "use_cooperative_launch") {
        // Flag-only tag; consumes no positional argument.
        continue;
      }
      TVM_FFI_CHECK_LT(arg_cursor, static_cast<size_t>(args.size()),
                       ValueError)
          << "Ascend kernel `" << function_name
          << "` missing launch parameter for tag `" << tag << "`";
      int64_t val = args[static_cast<int>(arg_cursor++)].cast<int64_t>();
      if (tag == "blockIdx.x") {
        TVM_FFI_CHECK(val > 0 && val <= std::numeric_limits<uint32_t>::max(),
                      RuntimeError)
            << "Ascend launch grid.x out of uint32 range for kernel "
            << function_name << ": " << val;
        workload.grid_dim[0] = static_cast<size_t>(val);
      } else if (tag == "blockIdx.y") {
        TVM_FFI_CHECK(val > 0 && val <= std::numeric_limits<uint32_t>::max(),
                      RuntimeError)
            << "Ascend launch grid.y out of uint32 range for kernel "
            << function_name << ": " << val;
        workload.grid_dim[1] = static_cast<size_t>(val);
      } else if (tag == "blockIdx.z") {
        TVM_FFI_CHECK(val > 0 && val <= std::numeric_limits<uint32_t>::max(),
                      RuntimeError)
            << "Ascend launch grid.z out of uint32 range for kernel "
            << function_name << ": " << val;
        workload.grid_dim[2] = static_cast<size_t>(val);
      } else if (tag == "tirx.use_dyn_shared_memory" ||
                 tag == "use_dyn_shared_memory") {
        TVM_FFI_CHECK(val >= 0 && val <= std::numeric_limits<uint32_t>::max(),
                      RuntimeError)
            << "Ascend dynamic UBUF size out of uint32 range for kernel "
            << function_name << ": " << val;
        workload.dyn_shmem_size = static_cast<size_t>(val);
      } else if (tag == "cthread" || tag == "threadIdx.x" ||
                 tag == "threadIdx.y" || tag == "threadIdx.z") {
        // Region-local thread dimensions are ignored on Ascend launch,
        // but their positional argument (if emitted) is still consumed.
      } else {
        TVM_FFI_THROW(InternalError)
            << "Unsupported Ascend launch parameter tag: " << tag;
      }
    }
    return workload;
  }

private:
  size_t base_arg_count_{0};
  std::vector<std::string> tags_;
};

} // namespace

class AscendModuleNode : public ffi::ModuleObj {
public:
  AscendModuleNode(ffi::Bytes code, ffi::String fmt,
                   std::vector<KernelMetaEntry> kernels,
                   ffi::Map<ffi::String, ffi::String> source)
      : code_(std::move(code)), fmt_(std::move(fmt)),
        source_(std::move(source)) {
    for (auto &k : kernels) {
      kernels_[k.name] = std::move(k);
    }
  }

  ~AscendModuleNode() {
    if (device_modules_.empty()) {
      return;
    }
    for (const auto &[device_id, device_module] : device_modules_) {
      if (device_module.binary != nullptr) {
        // binary != nullptr implies a prior successful stub call, so the
        // lazy-loaded library is guaranteed to be present here.
        AclError result = aclrtBinaryUnLoad(device_module.binary);
        if (result != kAclSuccess) {
          LOG(WARNING) << "aclrtBinaryUnLoad failed for Ascend device "
                       << device_id << " with error " << result;
        }
      }
    }
  }

  const char *kind() const final { return "asc"; }

  int GetPropertyMask() const final {
    return ffi::Module::kBinarySerializable | ffi::Module::kRunnable;
  }

  ffi::Optional<ffi::Function> GetFunction(const ffi::String &name) final;

  ffi::Bytes SaveToBytes() const final {
    // Payload shape: [fmt][code][kernels].
    std::string buf;
    WriteBlob(&buf, fmt_.data(), fmt_.size());
    WriteBlob(&buf, code_.data(), code_.size());
    uint64_t num_kernels = static_cast<uint64_t>(kernels_.size());
    WritePOD(&buf, num_kernels);
    for (const auto &[kname, k] : kernels_) {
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

  ffi::String InspectSource(const ffi::String &format) const final {
    if (format == fmt_) {
      return ffi::String(code_.data(), code_.size());
    }
    if (auto source = source_.Get(format)) {
      return source.value();
    }
    if (format.empty()) {
      if (auto source = source_.Get("asc")) {
        return source.value();
      }
    }
    return ffi::String();
  }

  AclFuncHandle GetFunctionHandle(int32_t device_id, const std::string &name) {
    std::lock_guard<std::mutex> lock(mutex_);
    DeviceModule &device_module = device_modules_[device_id];
    if (device_module.binary == nullptr) {
      CheckAcl(aclrtBinaryLoadFromData(code_.data(), code_.size(), nullptr,
                                       &device_module.binary),
               "aclrtBinaryLoadFromData");
    }

    auto cached = device_module.functions.find(name);
    if (cached != device_module.functions.end()) {
      return cached->second;
    }

    AclFuncHandle function{nullptr};
    CheckAcl(
        aclrtBinaryGetFunction(device_module.binary, name.c_str(), &function),
        "aclrtBinaryGetFunction");
    device_module.functions.emplace(name, function);
    return function;
  }

private:
  struct DeviceModule {
    AclBinHandle binary{nullptr};
    std::unordered_map<std::string, AclFuncHandle> functions;
  };

  ffi::Bytes code_;
  ffi::String fmt_;
  std::unordered_map<std::string, KernelMetaEntry> kernels_;
  ffi::Map<ffi::String, ffi::String> source_;

  std::mutex mutex_;
  std::unordered_map<int32_t, DeviceModule> device_modules_;
};

struct DirectLaunchPolicy {
  template <typename Launch>
  AclError operator()(Launch &&launch, const std::string &, AclFuncHandle,
                      int32_t, uint32_t) const {
    return launch();
  }
};

#if TILELANG_ASCEND_PROFILER
class ProfiledLaunchPolicy {
public:
  explicit ProfiledLaunchPolicy(AscendProfiler *profiler)
      : profiler_(profiler),
        metadata_cache_(std::make_shared<KernelMetadataCache>()) {}

  template <typename Launch>
  AclError operator()(Launch &&launch, const std::string &kernel_name,
                      AclFuncHandle function, int32_t device_id,
                      uint32_t num_blocks) const {
    if (!profiler_->IsCollecting()) {
      return launch();
    }
    // ACL launches use user IDs, while Msprof callbacks report logic IDs.
    int32_t logic_device_id = 0;
    if (!TryGetLogicDeviceId(device_id, &logic_device_id)) {
      return launch();
    }
    const uint64_t flags = profiler_->GetCollectionFlags(logic_device_id);
    if (flags == 0) {
      return launch();
    }
    const auto kernel = GetOrQueryKernelInfo(function, kernel_name);
    const uint64_t begin = profiler_->GetCycleTime();
    const AclError result = launch();
    const uint64_t end = profiler_->GetCycleTime();
    if (result == kAclSuccess) {
      profiler_->ReportLaunch(kernel_name, begin, end, flags, kernel,
                              num_blocks);
    }
    return result;
  }

private:
  struct KernelMetadataCache {
    std::mutex mutex;
    std::unordered_map<AclFuncHandle, AscendProfiler::KernelInfo> kernels;
  };

  AscendProfiler::KernelInfo
  GetOrQueryKernelInfo(AclFuncHandle function,
                       const std::string &kernel_name) const {
    std::lock_guard<std::mutex> lock(metadata_cache_->mutex);
    auto it = metadata_cache_->kernels.find(function);
    if (it != metadata_cache_->kernels.end()) {
      return it->second;
    }
    auto info = QueryKernelInfo(function, kernel_name);
    if (info.task_type == MSPROF_GE_TASK_TYPE_INVALID && !info.is_mix) {
      LOG(WARNING) << "Ascend profiling could not determine the task type and "
                      "core ratio for "
                   << kernel_name << "; reporting unspecified basic metadata";
    }
    metadata_cache_->kernels.emplace(function, info);
    return info;
  }

  AscendProfiler *profiler_;
  std::shared_ptr<KernelMetadataCache> metadata_cache_;
};
#endif

template <typename LaunchPolicy> class AscendWrappedFunc {
public:
  explicit AscendWrappedFunc(LaunchPolicy launch_policy)
      : launch_policy_(std::move(launch_policy)) {}

  void Init(AscendModuleNode *module, ffi::ObjectPtr<ffi::Object> module_ref,
            std::string function_name, size_t num_kernel_args,
            const std::vector<std::string> &launch_param_tags) {
    module_ = module;
    module_ref_ = std::move(module_ref);
    function_name_ = std::move(function_name);
    launch_param_config_.Init(num_kernel_args, launch_param_tags);
  }

  void operator()(ffi::PackedArgs args, ffi::Any *return_value,
                  void *packed_args, size_t packed_args_size) const {
    (void)return_value;
    AscendThreadWorkLoad workload =
        launch_param_config_.Extract(args, function_name_);
    size_t num_blocks = 1;
    for (size_t extent : workload.grid_dim) {
      TVM_FFI_CHECK(extent > 0, RuntimeError)
          << "Ascend launch grid must be positive for kernel "
          << function_name_;
      TVM_FFI_CHECK(extent <= std::numeric_limits<uint32_t>::max() / num_blocks,
                    RuntimeError)
          << "Ascend launch grid exceeds uint32 range for kernel "
          << function_name_;
      num_blocks *= extent;
    }
    TVM_FFI_CHECK(workload.dyn_shmem_size <=
                      std::numeric_limits<uint32_t>::max(),
                  RuntimeError)
        << "Ascend dynamic UBUF size exceeds uint32 range for kernel "
        << function_name_;

    int32_t device_id = 0;
    CheckAcl(aclrtGetDevice(&device_id), "aclrtGetDevice");
    AclFuncHandle function =
        module_->GetFunctionHandle(device_id, function_name_);
    AclStream stream = TVMFFIEnvGetStream(kDLExtDev, device_id);

    AclLaunchKernelAttr attribute{};
    AclLaunchKernelCfg config{};
    AclLaunchKernelCfg *config_ptr = nullptr;
    if (workload.dyn_shmem_size != 0) {
      attribute.id = kAclLaunchKernelAttrDynUbufSize;
      attribute.value.dyn_ubuf_size =
          static_cast<uint32_t>(workload.dyn_shmem_size);
      config.attrs = &attribute;
      config.num_attrs = 1;
      config_ptr = &config;
    }

    auto launch = [&]() {
      return aclrtLaunchKernelWithHostArgs(
          function, static_cast<uint32_t>(num_blocks), stream, config_ptr,
          packed_args, packed_args_size, nullptr, 0);
    };
    const AclError result =
        launch_policy_(launch, function_name_, function, device_id,
                       static_cast<uint32_t>(num_blocks));
    if (result != kAclSuccess) {
      const char *message = aclGetRecentErrMsg();
      std::ostringstream error;
      error << "aclrtLaunchKernelWithHostArgs failed for " << function_name_
            << " with ACL error " << result << ", grid=" << num_blocks
            << ", dyn_ubuf_bytes=" << workload.dyn_shmem_size;
      if (message != nullptr) {
        error << ": " << message;
      }
      ffi::String source = module_->InspectSource("asc");
      if (!source.empty()) {
        error << "\n// Ascend Source\n" << source;
      }
      TVM_FFI_THROW(RuntimeError) << error.str();
    }
  }

private:
  AscendModuleNode *module_{nullptr};
  ffi::ObjectPtr<ffi::Object> module_ref_;
  std::string function_name_;
  AscendLaunchConfig launch_param_config_;
  LaunchPolicy launch_policy_;
};

ffi::Optional<ffi::Function>
AscendModuleNode::GetFunction(const ffi::String &name) {
  auto it = kernels_.find(static_cast<std::string>(name));
  if (it == kernels_.end()) {
    return std::nullopt;
  }
  ffi::ObjectPtr<ffi::Object> module_ref = ffi::GetObjectPtr<ffi::Object>(this);
  const KernelMetaEntry &meta = it->second;
  for (const std::string &tag : meta.arg_extra_tags) {
    TVM_FFI_CHECK(tag.empty(), RuntimeError)
        << "Ascend runtime does not support extra kernel argument tags";
  }
#if TILELANG_ASCEND_PROFILER
  if (auto *profiler = AscendProfiler::GetIfEnabled()) {
    AscendWrappedFunc<ProfiledLaunchPolicy> function{
        ProfiledLaunchPolicy(profiler)};
    function.Init(this, std::move(module_ref), meta.name,
                  meta.arg_types.size(), meta.launch_param_tags);
    return PackFuncAclHostArgs(std::move(function), meta.arg_types, meta.name);
  }
#endif
  AscendWrappedFunc<DirectLaunchPolicy> function{DirectLaunchPolicy()};
  function.Init(this, std::move(module_ref), meta.name, meta.arg_types.size(),
                meta.launch_param_tags);
  return PackFuncAclHostArgs(std::move(function), meta.arg_types, meta.name);
}

ffi::Module AscendModuleCreate(ffi::Bytes code, ffi::String fmt,
                               std::vector<tl::TLKernelMeta> kernels,
                               ffi::Map<ffi::String, ffi::String> source) {
  std::vector<KernelMetaEntry> entries;
  entries.reserve(kernels.size());
  for (const auto &k : kernels) {
    KernelMetaEntry entry;
    entry.name = static_cast<std::string>(k.name);
    for (const DLDataType &dt : k.arg_types) {
      entry.arg_types.push_back(dt);
    }
    for (const ffi::String &t : k.launch_param_tags) {
      entry.launch_param_tags.push_back(static_cast<std::string>(t));
    }
    for (const ffi::String &t : k.arg_extra_tags) {
      entry.arg_extra_tags.push_back(static_cast<std::string>(t));
    }
    entries.push_back(std::move(entry));
  }
  auto module = ffi::make_object<AscendModuleNode>(
      std::move(code), std::move(fmt), std::move(entries), std::move(source));
  return ffi::Module(module);
}

static ffi::Module AscendModuleLoadFromBytes(const ffi::Bytes &bytes) {
  const char *data = bytes.data();
  const size_t size = bytes.size();
  size_t pos = 0;
  std::string fmt_str;
  std::string code_str;
  uint64_t num_kernels = 0;
  TVM_FFI_ICHECK(ReadBlob(data, size, &pos, &fmt_str));
  TVM_FFI_ICHECK(ReadBlob(data, size, &pos, &code_str));
  TVM_FFI_ICHECK(ReadPOD(data, size, &pos, &num_kernels));
  // Minimum kernel entry: name blob len (8) + nargs (8) + ntags (8) + nextra (8).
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
  TVM_FFI_CHECK(fmt_str == "aibin", RuntimeError)
      << "Unsupported Ascend module format `" << fmt_str
      << "`. This is likely a legacy source-only cache entry; remove it and "
         "recompile.";
  auto module = ffi::make_object<AscendModuleNode>(
      ffi::Bytes(std::move(code_str)), ffi::String(std::move(fmt_str)),
      std::move(kernels), ffi::Map<ffi::String, ffi::String>());
  return ffi::Module(module);
}

TVM_FFI_STATIC_INIT_BLOCK() {
#if TILELANG_ASCEND_PROFILER
  // Register when the library loads, before a later profiler.start(). CANN
  // replays state asynchronously if registration is deferred until launch.
  AscendProfiler::GetIfEnabled();
#endif
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("ffi.Module.load_from_bytes.asc", AscendModuleLoadFromBytes)
      .def("tl.ascend.ModuleCreate",
           [](ffi::Bytes code, ffi::String fmt,
              ffi::Array<ffi::Map<ffi::String, ffi::Any>> kernels,
              ffi::Map<ffi::String, ffi::String> source) {
             std::vector<tl::TLKernelMeta> meta_vec;
             meta_vec.reserve(kernels.size());
             for (const auto &item : kernels) {
               tl::TLKernelMeta meta;
               auto name_opt = item.Get("name");
               TVM_FFI_CHECK(name_opt.has_value() && *name_opt != nullptr,
                             ValueError)
                   << "tl.ascend.ModuleCreate kernel metadata missing required "
                      "`name`";
               meta.name = name_opt->cast<ffi::String>();
               if (auto arg_types = item.Get("arg_types");
                   arg_types.has_value() && *arg_types != nullptr) {
                 meta.arg_types =
                     arg_types.value().cast<ffi::Array<DLDataType>>();
               }
               if (auto tags = item.Get("launch_param_tags");
                   tags.has_value() && *tags != nullptr) {
                 meta.launch_param_tags =
                     tags.value().cast<ffi::Array<ffi::String>>();
               }
               if (auto extra = item.Get("arg_extra_tags");
                   extra.has_value() && *extra != nullptr) {
                 meta.arg_extra_tags =
                     extra.value().cast<ffi::Array<ffi::String>>();
               }
               meta_vec.push_back(std::move(meta));
             }
             return AscendModuleCreate(std::move(code), std::move(fmt),
                                       std::move(meta_vec), std::move(source));
           });
}

} // namespace ascend
} // namespace tvm
