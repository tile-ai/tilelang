/*!
 * \file ascend/runtime/ascend_aicpu_module.cc
 * \brief Serializable, asynchronous TVM-FFI module for ACL-loaded AI CPU device
 * binaries.
 */
#include "ascend/stubs/ascendcl.h"
#include "ascend_aicpu_arg_pack.h"
#include "runtime/metadata.h"
#include "support/bytes_io.h"
#include "support/check.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <elf.h>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tvm/ffi/container/tensor.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

namespace tvm {
namespace ascend {
namespace {

constexpr size_t kAicpuArgMinAlignment = 4;
constexpr size_t kAicpuArgBufferAlignment = 8;

size_t AlignUp(size_t value, size_t alignment) {
  TVM_FFI_ICHECK_NE(alignment, 0U);
  TVM_FFI_ICHECK_EQ(alignment & (alignment - 1), 0U);
  return (value + alignment - 1) & ~(alignment - 1);
}

AicpuArgKind GetAicpuArgKind(DLDataType dtype, size_t index,
                             const std::string &function_name) {
  if (dtype.lanes != 1) {
    TVM_FFI_THROW(RuntimeError)
        << "Ascend kernel `" << function_name << "` argument " << index
        << " has " << dtype.lanes
        << " lanes; aclrtLaunchKernelWithHostArgs only supports scalar "
           "kernel arguments";
  }
  if ((dtype.code == kDLBool && dtype.bits == 8) ||
      (dtype.code == kDLUInt && dtype.bits == 1)) {
    return AicpuArgKind::kBool;
  }
  if (dtype.code == kDLOpaqueHandle) {
    return AicpuArgKind::kHandle;
  }
  if (dtype.code == kDLInt) {
    switch (dtype.bits) {
    case 32:
      return AicpuArgKind::kInt32;
    case 64:
      return AicpuArgKind::kInt64;
    default:
      break;
    }
  } else if (dtype.code == kDLUInt) {
    switch (dtype.bits) {
    case 32:
      return AicpuArgKind::kUInt32;
    case 64:
      return AicpuArgKind::kUInt64;
    default:
      break;
    }
  } else if (dtype.code == kDLFloat) {
    if (dtype.bits == 32) {
      return AicpuArgKind::kFloat32;
    }
  }
  TVM_FFI_THROW(RuntimeError)
      << "Ascend kernel `" << function_name << "` argument " << index
      << " has unsupported type code=" << static_cast<int>(dtype.code)
      << ", bits=" << static_cast<int>(dtype.bits) << ", lanes=" << dtype.lanes;
  TVM_FFI_UNREACHABLE();
}

size_t GetAicpuArgSize(AicpuArgKind kind) {
  switch (kind) {
  case AicpuArgKind::kBool:
    return sizeof(uint8_t);
  case AicpuArgKind::kInt32:
    return sizeof(int32_t);
  case AicpuArgKind::kInt64:
    return sizeof(int64_t);
  case AicpuArgKind::kUInt32:
    return sizeof(uint32_t);
  case AicpuArgKind::kUInt64:
    return sizeof(uint64_t);
  case AicpuArgKind::kFloat32:
    return sizeof(float);
  case AicpuArgKind::kHandle:
    return sizeof(void *);
  }
  TVM_FFI_UNREACHABLE();
}

size_t GetAicpuArgAlignment(AicpuArgKind kind) {
  size_t alignment = 0;
  switch (kind) {
  case AicpuArgKind::kBool:
    alignment = alignof(uint8_t);
    break;
  case AicpuArgKind::kInt32:
    alignment = alignof(int32_t);
    break;
  case AicpuArgKind::kInt64:
    alignment = alignof(int64_t);
    break;
  case AicpuArgKind::kUInt32:
    alignment = alignof(uint32_t);
    break;
  case AicpuArgKind::kUInt64:
    alignment = alignof(uint64_t);
    break;
  case AicpuArgKind::kFloat32:
    alignment = alignof(float);
    break;
  case AicpuArgKind::kHandle:
    alignment = alignof(void *);
    break;
  }
  return std::max(alignment, kAicpuArgMinAlignment);
}

} // namespace

AicpuArgPackPlan MakeAicpuArgPackPlan(const ffi::Array<DLDataType> &arg_types,
                                      const std::string &function_name) {
  AicpuArgPackPlan plan;
  plan.args.reserve(arg_types.size());
  size_t offset = 0;
  for (size_t i = 0; i < arg_types.size(); ++i) {
    AicpuArgKind kind = GetAicpuArgKind(arg_types[i], i, function_name);
    offset = AlignUp(offset, GetAicpuArgAlignment(kind));
    plan.args.push_back({kind, offset});
    offset += GetAicpuArgSize(kind);
  }
  plan.buffer_size = std::max(kAicpuArgBufferAlignment,
                              AlignUp(offset, kAicpuArgBufferAlignment));
  return plan;
}

namespace {

template <typename T, typename U>
void StoreAicpuArg(uint8_t *destination, U value) {
  T converted = static_cast<T>(value);
  std::memcpy(destination, &converted, sizeof(converted));
}

void PackAicpuArg(const TVMFFIAny &source, AicpuArgKind kind,
                  uint8_t *destination) {
  switch (kind) {
  case AicpuArgKind::kBool:
    return StoreAicpuArg<uint8_t>(destination, source.v_int64 != 0);
  case AicpuArgKind::kInt32:
    return StoreAicpuArg<int32_t>(destination, source.v_int64);
  case AicpuArgKind::kInt64:
    return StoreAicpuArg<int64_t>(destination, source.v_int64);
  case AicpuArgKind::kUInt32:
    return StoreAicpuArg<uint32_t>(destination, source.v_int64);
  case AicpuArgKind::kUInt64:
    return StoreAicpuArg<uint64_t>(destination, source.v_int64);
  case AicpuArgKind::kFloat32:
    return StoreAicpuArg<float>(destination, source.v_float64);
  case AicpuArgKind::kHandle:
    std::memcpy(destination, &source.v_ptr, sizeof(source.v_ptr));
    return;
  }
  TVM_FFI_UNREACHABLE();
}

template <size_t kNumWords> class AicpuArgBuffer {
public:
  explicit AicpuArgBuffer(size_t num_words) {
    TVM_FFI_ICHECK_LE(num_words, kNumWords);
  }

  uint8_t *data() { return reinterpret_cast<uint8_t *>(storage_.data()); }

private:
  alignas(kAicpuArgBufferAlignment) std::array<uint64_t, kNumWords> storage_{};
};

template <> class AicpuArgBuffer<0> {
public:
  explicit AicpuArgBuffer(size_t num_words) : storage_(num_words, 0) {}

  uint8_t *data() { return reinterpret_cast<uint8_t *>(storage_.data()); }

private:
  std::vector<uint64_t> storage_;
};

template <size_t kNumWords, typename F>
ffi::Function PackFuncAicpuHostArgs_(F function, AicpuArgPackPlan plan) {
  size_t num_words = plan.buffer_size / sizeof(uint64_t);
  auto wrapped = [function = std::move(function), plan = std::move(plan),
                  num_words](ffi::PackedArgs args, ffi::Any *return_value) {
    TVM_FFI_CHECK(args.size() >= plan.args.size(), RuntimeError)
        << "Missing AI CPU arguments";
    AicpuArgBuffer<kNumWords> buffer(num_words);
    const TVMFFIAny *raw_args =
        reinterpret_cast<const TVMFFIAny *>(args.data());
    for (size_t i = 0; i < plan.args.size(); ++i) {
      const AicpuArgLayout &layout = plan.args[i];
      PackAicpuArg(raw_args[i], layout.kind, buffer.data() + layout.offset);
    }
    function(args, return_value, buffer.data(), plan.buffer_size);
  };
  return ffi::Function(wrapped);
}

template <typename F>
ffi::Function PackFuncAicpuHostArgs(F function,
                                    const ffi::Array<DLDataType> &arg_types,
                                    const std::string &function_name) {
  AicpuArgPackPlan plan = MakeAicpuArgPackPlan(arg_types, function_name);
  size_t num_words = plan.buffer_size / sizeof(uint64_t);
  if (num_words <= 4) {
    return PackFuncAicpuHostArgs_<4>(std::move(function), std::move(plan));
  }
  if (num_words <= 8) {
    return PackFuncAicpuHostArgs_<8>(std::move(function), std::move(plan));
  }
  if (num_words <= 16) {
    return PackFuncAicpuHostArgs_<16>(std::move(function), std::move(plan));
  }
  return PackFuncAicpuHostArgs_<0>(std::move(function), std::move(plan));
}

constexpr char kAicpuModuleFormat[] = "aibin";
// CANN may finalize before late FFI/module destructors at process exit.
std::atomic<bool> aicpu_runtime_stopping{false};

void CheckAcl(int32_t error, const char *operation) {
  if (error != 0) {
    const char *detail = aclGetRecentErrMsg();
    TVM_FFI_THROW(RuntimeError)
        << operation << " failed with ACL error " << error
        << (detail ? std::string(": ") + detail : "");
  }
}

// Read ELF metadata without loading or executing Host code. The section is the
// device entry's parameter contract, independent of the module's "aibin"
// format.
void ValidateAicpuDeviceLibrary(const ffi::Bytes &bytes, size_t arg_bytes) {
  auto read = [&](size_t offset, void *output, size_t size) {
    TVM_FFI_CHECK(offset <= bytes.size() && size <= bytes.size() - offset,
                  RuntimeError)
        << "AI CPU artifact has truncated ELF metadata";
    std::memcpy(output, bytes.data() + offset, size);
  };
  Elf64_Ehdr header{};
  read(0, &header, sizeof(header));
  TVM_FFI_CHECK(std::memcmp(header.e_ident, "\177ELF\002\001", 6) == 0 &&
                    header.e_type == ET_DYN && header.e_machine == EM_AARCH64,
                RuntimeError)
      << "AI CPU artifact must be a little-endian AArch64 device ELF64 shared "
         "library";
  TVM_FFI_CHECK(header.e_shentsize == sizeof(Elf64_Shdr) &&
                    header.e_shstrndx < header.e_shnum &&
                    header.e_shoff <= bytes.size() &&
                    header.e_shnum <=
                        (bytes.size() - header.e_shoff) / sizeof(Elf64_Shdr),
                RuntimeError)
      << "AI CPU artifact has invalid ELF section metadata";
  auto section = [&](size_t index) {
    Elf64_Shdr value{};
    read(header.e_shoff + index * sizeof(value), &value, sizeof(value));
    return value;
  };
  Elf64_Shdr names = section(header.e_shstrndx);
  TVM_FFI_CHECK(names.sh_offset <= bytes.size() &&
                    names.sh_size <= bytes.size() - names.sh_offset,
                RuntimeError)
      << "AI CPU artifact has truncated ELF section names";
  const char *table = bytes.data() + names.sh_offset;
  for (size_t i = 0; i < header.e_shnum; ++i) {
    Elf64_Shdr info = section(i);
    TVM_FFI_CHECK(info.sh_name < names.sh_size, RuntimeError)
        << "AI CPU artifact has invalid ELF section names";
    const char *name = table + info.sh_name;
    const void *end = std::memchr(name, 0, names.sh_size - info.sh_name);
    TVM_FFI_CHECK(end != nullptr, RuntimeError)
        << "AI CPU artifact has unterminated ELF section names";
    if (std::strcmp(name, ".tl_aicpu_abi") != 0)
      continue;
    // Fixed little-endian layout: char abi[16], uint64_t arg_bytes.
    char abi[16]{};
    uint64_t size = 0;
    TVM_FFI_CHECK(info.sh_type == SHT_PROGBITS && info.sh_size == 24,
                  RuntimeError)
        << "AI CPU device ABI/argument layout mismatch";
    read(info.sh_offset, abi, sizeof(abi));
    read(info.sh_offset + sizeof(abi), &size, sizeof(size));
    constexpr char expected[16] = "acl_host_args";
    TVM_FFI_CHECK(std::memcmp(abi, expected, sizeof(abi)) == 0 &&
                      size == arg_bytes,
                  RuntimeError)
        << "AI CPU device ABI/argument layout mismatch";
    return;
  }
  TVM_FFI_THROW(RuntimeError)
      << "AI CPU device library is missing .tl_aicpu_abi; recompile the kernel";
}

// Host workspace references span the packed invocation; submitted kernels also
// acquire leases, independent of host cleanup and caller object destruction.
using WorkspaceOwners = std::unordered_map<void *, ffi::Tensor>;
thread_local WorkspaceOwners workspace_owners;

class AicpuContextGuard {
public:
  AicpuContextGuard() {
    CheckAcl(aclrtGetCurrentContext(&saved_), "aclrtGetCurrentContext");
  }
  void Restore() {
    if (saved_) {
      CheckAcl(aclrtSetCurrentContext(saved_),
               "aclrtSetCurrentContext(restore)");
      saved_ = nullptr;
    }
  }
  ~AicpuContextGuard() {
    try {
      if (saved_)
        aclrtSetCurrentContext(saved_);
    } catch (...) {
    }
  }

private:
  void *saved_{nullptr};
};

// One lazily loaded binary/function per Device ID, matching AscendModuleNode.
// The loading context is retained as an identity for correct unload, while each
// completion event remembers the context of its own submission.
class AicpuDeviceModule {
public:
  AicpuDeviceModule(ffi::Bytes bytes, void *context)
      : bytes_(std::move(bytes)), load_context_(context) {
    // Mirror aclrtBinaryLoadOption/Options without requiring CANN build
    // headers.
    struct Option {
      int32_t type;
      union {
        int32_t cpu_kernel_mode;
        uint32_t reserved[4];
      } value;
    } option{};
    struct Options {
      Option *options;
      size_t count;
    } options{&option, 1};
    option.type = 3; // ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE
    option.value.cpu_kernel_mode = 2;
    CheckAcl(aclrtBinaryLoadFromData(bytes_.data(), bytes_.size(), &options,
                                     &binary_),
             "aclrtBinaryLoadFromData(AI CPU)");
    try {
      CheckAcl(aclrtRegisterCpuFunc(binary_, "tl_aicpu_kernel_entry",
                                    "TileLangMetadata", &function_),
               "aclrtRegisterCpuFunc");
    } catch (...) {
      aclrtBinaryUnLoad(binary_);
      throw;
    }
  }

  ~AicpuDeviceModule() {
    // Retainer owns every module with pending or uncertain device work.
    // Late process-exit cleanup must not reenter a finalized CANN runtime.
    if (aicpu_runtime_stopping.load())
      return;
    try {
      AicpuContextGuard restore;
      if (binary_ && !poisoned_ && pending_.empty() &&
          aclrtSetCurrentContext(load_context_) == 0)
        aclrtBinaryUnLoad(binary_);
    } catch (...) {
      // Runtime/context teardown must not throw from a destructor.
    }
  }

  void BeginSubmission() { submitting_.fetch_add(1); }
  void EndSubmission() { submitting_.fetch_sub(1); }

  void SubmitKernel(void *args, size_t args_size, void *stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    TVM_FFI_CHECK(!poisoned_, RuntimeError)
        << "AI CPU device has failed; recreate the execution context";
    CollectCompleted_();
    TVM_FFI_CHECK(pending_.size() < 256, RuntimeError)
        << "AI CPU module has 256 in-flight tasks on this device; synchronize "
           "streams with outstanding work for this module/device before "
           "retrying";
    void *context = nullptr;
    CheckAcl(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext");
    Ticket ticket{context, nullptr, {}};
    for (const auto &entry : workspace_owners)
      ticket.workspaces.push_back(entry.second);
    pending_.push_back(std::move(ticket));
    Ticket *current = &pending_.back();
    try {
      CheckAcl(aclrtCreateEventExWithFlag(&current->done, 1), // ACL_EVENT_SYNC
               "aclrtCreateEventExWithFlag");
    } catch (...) {
      // No launch was attempted. Roll back only this ticket and its leases.
      pending_.pop_back();
      throw;
    }
    try {
      CheckAcl(aclrtLaunchKernelWithHostArgs(function_, 1, stream, nullptr,
                                             args, args_size, nullptr, 0),
               "aclrtLaunchKernelWithHostArgs(AI CPU)");
      CheckAcl(aclrtRecordEvent(current->done, stream), "aclrtRecordEvent");
    } catch (...) {
      poisoned_ = true; // Never release resources after a partial submission.
      throw;
    }
  }

  int Poll() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (aicpu_runtime_stopping.load() || poisoned_)
      return -1;
    if (submitting_.load() != 0)
      return 1;
    try {
      // The retainer owns this thread; it has no caller context to preserve.
      // A fresh ACL thread must select a context before querying/saving one.
      CheckAcl(aclrtSetCurrentContext(load_context_),
               "aclrtSetCurrentContext(poll)");
      CollectCompleted_();
      return static_cast<int>(pending_.size());
    } catch (...) {
      poisoned_ = true;
      return -1;
    }
  }

private:
  struct Ticket {
    void *context{nullptr};
    void *done{nullptr};
    std::vector<ffi::Tensor> workspaces;
  };
  void CollectCompleted_() {
    if (pending_.empty())
      return;
    AicpuContextGuard restore;
    for (auto it = pending_.begin(); it != pending_.end();) {
      int32_t status = 0;
      try {
        CheckAcl(aclrtSetCurrentContext(it->context), "aclrtSetCurrentContext");
        CheckAcl(aclrtQueryEventStatus(it->done, &status),
                 "aclrtQueryEventStatus");
        if (status != 1) { // ACL_EVENT_RECORDED_STATUS_COMPLETE
          ++it;
          continue;
        }
        CheckAcl(aclrtDestroyEvent(it->done), "aclrtDestroyEvent");
        it = pending_.erase(it);
      } catch (...) {
        poisoned_ = true;
        throw;
      }
    }
    // A failed restore must stop the caller before another launch.
    restore.Restore();
  }

  ffi::Bytes bytes_;
  void *load_context_{nullptr};
  void *binary_{nullptr};
  void *function_{nullptr};
  std::atomic<uint32_t> submitting_{0};
  std::mutex mutex_;
  bool poisoned_{false};
  std::deque<Ticket> pending_;
};

// The worker is intentionally process-lived: CANN and Torch may finalize in
// either order. Failed contexts quarantine their device module instead of
// freeing instructions, arguments, or events that a device may still reference.
class AicpuRetainer {
public:
  static AicpuRetainer *Get() {
    static auto *retainer = new AicpuRetainer;
    return retainer;
  }
  void Retain(std::shared_ptr<AicpuDeviceModule> device_module) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto &live : modules_)
      if (live == device_module)
        return;
    modules_.push_back(std::move(device_module));
  }

private:
  AicpuRetainer() {
    // Registered after ACL loading: stop polling before CANN's native exit
    // handlers, and retain completed binaries during later FFI teardown.
    std::atexit([] {
      auto *retainer = Get();
      std::lock_guard<std::mutex> lock(retainer->mutex_);
      aicpu_runtime_stopping.store(true);
    });
    std::thread([this] {
      for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        std::lock_guard<std::mutex> lock(mutex_);
        if (aicpu_runtime_stopping.load())
          return;
        for (auto it = modules_.begin(); it != modules_.end();) {
          if ((*it)->Poll() == 0)
            it = modules_.erase(it);
          else
            ++it;
        }
      }
    }).detach();
  }
  std::mutex mutex_;
  std::vector<std::shared_ptr<AicpuDeviceModule>> modules_;
};

} // namespace

class AicpuModuleNode : public ffi::ModuleObj {
public:
  AicpuModuleNode(ffi::Bytes bytes, ffi::String fmt,
                  ffi::Map<ffi::String, runtime::FunctionInfo> functions,
                  ffi::String source)
      : bytes_(std::move(bytes)), fmt_(std::move(fmt)),
        functions_(std::move(functions)), source_(std::move(source)) {
    TVM_FFI_CHECK(fmt_ == kAicpuModuleFormat, RuntimeError)
        << "Unsupported AI CPU module format: recompile for "
        << kAicpuModuleFormat;
    TVM_FFI_CHECK(functions_.size() == 1, RuntimeError)
        << "AI CPU requires one function";
    const auto &info = (*functions_.begin()).second;
    TVM_FFI_CHECK(info->arg_extra_tags.empty(), RuntimeError)
        << "AI CPU does not support extra kernel argument tags";
    // launch_grid_only permits grid dimensions, each constrained to one at call
    // time. Reject metadata for thread axes, shared memory or other launch
    // modes.
    constexpr std::array<const char *, 3> kGridTags{"blockIdx.x", "blockIdx.y",
                                                    "blockIdx.z"};
    std::array<bool, 3> seen{};
    for (const auto &tag : info->launch_param_tags) {
      auto axis = std::find_if(kGridTags.begin(), kGridTags.end(),
                               [&](const char *name) { return tag == name; });
      TVM_FFI_CHECK(axis != kGridTags.end(), RuntimeError)
          << "AI CPU unsupported launch tag: " << tag;
      size_t index = axis - kGridTags.begin();
      TVM_FFI_CHECK(!seen[index], RuntimeError)
          << "AI CPU duplicate launch tag: " << tag;
      seen[index] = true;
    }
    const auto &types = info->arg_types;
    for (const auto &dtype : types) {
      const bool supported =
          dtype.lanes == 1 &&
          ((dtype.code == kDLOpaqueHandle && dtype.bits == 64) ||
           (dtype.code == kDLBool && dtype.bits == 8) ||
           (dtype.code == kDLUInt && dtype.bits == 1) ||
           ((dtype.code == kDLInt || dtype.code == kDLUInt) &&
            (dtype.bits == 32 || dtype.bits == 64)) ||
           (dtype.code == kDLFloat && dtype.bits == 32));
      TVM_FFI_CHECK(supported, RuntimeError)
          << "Unsupported AI CPU acl_host_args argument type";
    }
    size_t arg_bytes =
        MakeAicpuArgPackPlan(types, (*functions_.begin()).first).buffer_size;
    ValidateAicpuDeviceLibrary(bytes_, arg_bytes);
  }

  const char *kind() const final { return "ascend_aicpu"; }
  int GetPropertyMask() const final {
    return ffi::Module::kBinarySerializable | ffi::Module::kRunnable;
  }
  ffi::Bytes SaveToBytes() const final {
    std::string data;
    support::BytesOutStream stream(&data);
    stream.Write(fmt_);
    stream.Write(functions_);
    stream.Write(bytes_);
    return ffi::Bytes(std::move(data));
  }
  ffi::String InspectSource(const ffi::String &format) const final {
    if (format == fmt_)
      return ffi::String(bytes_.data(), bytes_.size());
    if (format.empty() || format == "aicpu")
      return source_;
    return ffi::String();
  }
  ffi::Optional<ffi::Function> GetFunction(const ffi::String &name) final {
    auto found = functions_.Get(name);
    if (!found.has_value())
      return ffi::Function();
    auto self = ffi::GetObjectPtr<AicpuModuleNode>(this);
    runtime::FunctionInfo info = found.value();
    auto launch = [self, info](ffi::PackedArgs args, ffi::Any *,
                               void *packed_args, size_t packed_args_size) {
      // Legacy AOT hosts lack the enclosing invocation scope.
      struct CleanupOnError {
        int exceptions = std::uncaught_exceptions();
        ~CleanupOnError() {
          if (std::uncaught_exceptions() > exceptions)
            workspace_owners.clear();
        }
      } cleanup;
      const size_t n = info->arg_types.size();
      TVM_FFI_CHECK(args.size() == n + info->launch_param_tags.size(),
                    RuntimeError)
          << "AI CPU launch argument count mismatch: expected "
          << info->launch_param_tags.size() << " grid arguments";
      // Validated grid tags map one-to-one to the remaining unit extents.
      for (size_t i = n; i < args.size(); ++i)
        TVM_FFI_CHECK(args[i].cast<int64_t>() == 1, RuntimeError)
            << "AI CPU only supports T.Kernel(1)";
      int32_t device;
      CheckAcl(aclrtGetDevice(&device), "aclrtGetDevice");
      auto device_module = self->GetDeviceModule_(device);
      struct SubmissionGuard {
        AicpuDeviceModule *device_module;
        ~SubmissionGuard() { device_module->EndSubmission(); }
      };
      device_module->BeginSubmission();
      SubmissionGuard guard{device_module.get()};
      AicpuRetainer::Get()->Retain(device_module);
      void *stream = TVMFFIEnvGetStream(kDLExtDev, device);
      // Retention precedes launch, including any partial submission failure.
      // Host argument storage follows the same submit-call lifetime as AI Core.
      device_module->SubmitKernel(packed_args, packed_args_size, stream);
    };
    return PackFuncAicpuHostArgs(std::move(launch), info->arg_types, name);
  }

private:
  std::shared_ptr<AicpuDeviceModule> GetDeviceModule_(int32_t device) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto &device_module = device_modules_[device];
    if (!device_module) {
      void *context = nullptr;
      CheckAcl(aclrtGetCurrentContext(&context), "aclrtGetCurrentContext");
      TVM_FFI_CHECK(context != nullptr, RuntimeError)
          << "AI CPU launch requires a current ACL context";
      device_module = std::make_shared<AicpuDeviceModule>(bytes_, context);
    }
    return device_module;
  }
  ffi::Bytes bytes_;
  ffi::String fmt_;
  ffi::Map<ffi::String, runtime::FunctionInfo> functions_;
  ffi::String source_;
  std::mutex mutex_;
  std::unordered_map<int32_t, std::shared_ptr<AicpuDeviceModule>>
      device_modules_;
};

ffi::Module
AicpuModuleCreate(ffi::Bytes binary, ffi::String fmt,
                  ffi::Map<ffi::String, runtime::FunctionInfo> functions,
                  ffi::String source) {
  return ffi::Module(ffi::make_object<AicpuModuleNode>(
      std::move(binary), std::move(fmt), std::move(functions),
      std::move(source)));
}

// Wrap the complete packed host invocation, not just the device launch.
// The standard module import graph carries this scope through JIT and AOT.
class AicpuWorkspaceModuleNode : public ffi::ModuleObj {
public:
  const char *kind() const final { return "ascend_aicpu_workspace"; }
  int GetPropertyMask() const final {
    return ffi::Module::kBinarySerializable | ffi::Module::kRunnable;
  }
  ffi::Bytes SaveToBytes() const final {
    std::string data;
    support::BytesOutStream stream(&data);
    stream.Write(uint64_t{0}); // The host module occupies import slot zero.
    return ffi::Bytes(std::move(data));
  }
  ffi::String InspectSource(const ffi::String &format) const final {
    return HostModule()->InspectSource(format);
  }
  void ImportModule(const ffi::Module &other) final {
    if (imports_.empty()) {
      ffi::ModuleObj::ImportModule(other);
      return;
    }
    // Imports must remain host -> device for standard AOT packing. Generated
    // host calls look up their device functions through this host's imports.
    HostModule()->ImportModule(other);
  }
  ffi::Optional<ffi::Function> GetFunction(const ffi::String &name) final {
    auto function = HostModule()->GetFunction(name, true);
    if (!function.has_value())
      return std::nullopt;
    auto self = ffi::GetObjectPtr<AicpuWorkspaceModuleNode>(this);
    return ffi::Function::FromPacked([self, function = function.value()](
                                         ffi::PackedArgs args, ffi::Any *rv) {
      struct Scope {
        // Nested submissions may consume an outer invocation's workspace.
        WorkspaceOwners previous = workspace_owners;
        ~Scope() { workspace_owners = std::move(previous); }
      } scope;
      function.CallPacked(args, rv);
    });
  }
  ffi::Optional<ffi::String>
  GetFunctionMetadata(const ffi::String &name) final {
    return HostModule()->GetFunctionMetadata(name, true);
  }

private:
  ffi::Module HostModule() const {
    TVM_FFI_CHECK(!imports_.empty(), RuntimeError)
        << "AI CPU workspace host module is missing";
    return imports_[0].cast<ffi::Module>();
  }
};

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::GlobalDef()
      .def("tl.aicpu.alloc_workspace",
           [](int64_t bytes) -> void * {
             try {
               TVM_FFI_CHECK(bytes >= 0, RuntimeError)
                   << "Negative AI CPU workspace size";
               int32_t device;
               TVM_FFI_CHECK(aclrtGetDevice(&device) == 0, RuntimeError)
                   << "Cannot select AI CPU workspace device";
               int64_t shape = std::max<int64_t>(1, bytes);
               auto tensor = ffi::Tensor::FromEnvAlloc(
                   TVMFFIEnvTensorAlloc, ffi::ShapeView(&shape, 1),
                   DLDataType{kDLUInt, 8, 1}, DLDevice{kDLExtDev, device});
               void *pointer = static_cast<char *>(tensor.data_ptr()) +
                               tensor.byte_offset();
               workspace_owners.insert_or_assign(pointer, std::move(tensor));
               return pointer;
             } catch (...) {
               workspace_owners.clear();
               throw;
             }
           })
      .def("tl.aicpu.free_workspace",
           [](void *pointer) { workspace_owners.erase(pointer); });
  // Keep the tail-cleanup callback above for previously exported Host code.
  refl::GlobalDef()
      .def("tl.aicpu.wrap_workspace_host",
           [](ffi::Module host) {
             auto scope = ffi::make_object<AicpuWorkspaceModuleNode>();
             scope->ImportModule(host);
             return ffi::Module(scope);
           })
      .def("ffi.Module.load_from_bytes.ascend_aicpu_workspace",
           [](const ffi::Bytes &bytes) {
             support::BytesInStream stream(bytes);
             uint64_t host_slot = 0;
             TVM_FFI_CHECK(stream.Read(&host_slot) && host_slot == 0,
                           RuntimeError)
                 << "Invalid AI CPU workspace host module";
             return ffi::Module(ffi::make_object<AicpuWorkspaceModuleNode>());
           });
  refl::GlobalDef().def(
      "ffi.Module.load_from_bytes.ascend_aicpu", [](const ffi::Bytes &data) {
        support::BytesInStream stream(data);
        // Read the short format tag with a bound before allocating its string.
        // In particular, legacy TLAICPU1 bytes are not a string-length prefix.
        uint64_t length = 0;
        constexpr size_t expected = sizeof(kAicpuModuleFormat) - 1;
        TVM_FFI_CHECK(stream.Read(&length) && length == expected, RuntimeError)
            << "Unsupported AI CPU module format: recompile for "
            << kAicpuModuleFormat;
        std::string format(expected, '\0');
        TVM_FFI_CHECK(stream.Read(format.data(), expected) == expected,
                      RuntimeError)
            << "Truncated AI CPU artifact";
        TVM_FFI_CHECK(format == kAicpuModuleFormat, RuntimeError)
            << "Unsupported AI CPU module format: recompile for "
            << kAicpuModuleFormat;
        ffi::Map<ffi::String, runtime::FunctionInfo> functions;
        ffi::Bytes bytes;
        TVM_FFI_CHECK(stream.Read(&functions) && stream.Read(&bytes),
                      RuntimeError)
            << "Truncated AI CPU artifact";
        return AicpuModuleCreate(std::move(bytes), ffi::String(format),
                                 std::move(functions), "");
      });
}
} // namespace ascend
} // namespace tvm
