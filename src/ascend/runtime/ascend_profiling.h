#ifndef TVM_TL_ASCEND_RUNTIME_ASCEND_PROFILING_H_
#define TVM_TL_ASCEND_RUNTIME_ASCEND_PROFILING_H_

#include <dlfcn.h>

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include <tvm/runtime/logging.h>

#if defined(TILELANG_ASCEND_PROFILER) && TILELANG_ASCEND_PROFILER
#include <aprof_pub.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>
#endif

namespace tvm {
namespace ascend {

// Values mirrored from CANN's aprof_pub.h so ACLGraph op-info caching still
// compiles without CANN headers; static_asserts below verify exact ABI match
// whenever CANN profiling headers are present.
constexpr uint32_t kGeTaskTypeAiCore = 0;
constexpr uint32_t kGeTaskTypeAiCpu = 1;
constexpr uint32_t kGeTaskTypeAiv = 2;
constexpr uint32_t kGeTaskTypeMixAic = 4;
constexpr uint32_t kGeTaskTypeMixAiv = 5;
constexpr uint32_t kGeTaskTypeInvalid = 11;
constexpr size_t kGeTensorShapeLen = 8;

struct KernelMetadata {
  uint32_t task_type{kGeTaskTypeInvalid};
  uint32_t mix_ratio{0};
  bool is_mix{false};
};

#pragma pack(push, 1)
struct AclOpTensorData {
  uint32_t tensor_type;
  uint32_t format;
  uint32_t data_type;
  uint32_t shape[kGeTensorShapeLen];
};

struct AclCachedOpInfoHeader {
  uint32_t task_type;
  uint32_t block_dim;
  uint64_t op_name;
  uint64_t op_type;
  uint64_t hash_id;
  uint64_t reserve;
  uint32_t op_flag;
  uint32_t tensor_num;
};
#pragma pack(pop)

static_assert(sizeof(AclOpTensorData) == 44,
              "AclOpTensorData must match CANN MsrofTensorData size");
static_assert(sizeof(AclCachedOpInfoHeader) == 48,
              "AclCachedOpInfoHeader must match CANN RuntimeOpInfo payload");

#if defined(TILELANG_ASCEND_PROFILER) && TILELANG_ASCEND_PROFILER
static_assert(kGeTaskTypeAiCore == MSPROF_GE_TASK_TYPE_AI_CORE);
static_assert(kGeTaskTypeAiCpu == MSPROF_GE_TASK_TYPE_AI_CPU);
static_assert(kGeTaskTypeAiv == MSPROF_GE_TASK_TYPE_AIV);
static_assert(kGeTaskTypeMixAic == MSPROF_GE_TASK_TYPE_MIX_AIC);
static_assert(kGeTaskTypeMixAiv == MSPROF_GE_TASK_TYPE_MIX_AIV);
static_assert(kGeTaskTypeInvalid == MSPROF_GE_TASK_TYPE_INVALID);
static_assert(kGeTensorShapeLen == MSPROF_GE_TENSOR_DATA_SHAPE_LEN);
static_assert(sizeof(AclOpTensorData) == sizeof(MsrofTensorData));
static_assert(offsetof(AclOpTensorData, tensor_type) ==
              offsetof(MsrofTensorData, tensorType));
static_assert(offsetof(AclOpTensorData, format) ==
              offsetof(MsrofTensorData, format));
static_assert(offsetof(AclOpTensorData, data_type) ==
              offsetof(MsrofTensorData, dataType));
static_assert(offsetof(AclOpTensorData, shape) ==
              offsetof(MsrofTensorData, shape));
#endif

// Msprof packs the block count and secondary-core ratio into 16 bits each.
// When the block count exceeds UINT16_MAX, clear the low half but keep the
// high-half mix ratio, which stays representable.
inline uint32_t PackBlockDim(const KernelMetadata &kernel,
                             uint32_t num_blocks) {
  if (kernel.task_type == kGeTaskTypeInvalid) {
    return 0;
  }
  const uint32_t block = num_blocks <= UINT16_MAX ? num_blocks : 0;
  return block | (kernel.mix_ratio << 16);
}

inline bool IsAscendProfileEnabledByEnv() {
  const char *raw = std::getenv("TILELANG_ASCEND_PROFILE");
  if (raw == nullptr) {
    return false;
  }
  std::string value(raw);
  const size_t first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return false;
  }
  value = value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
  for (char &character : value) {
    character =
        static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
  }
  return value == "1" || value == "true" || value == "yes" || value == "on";
}

struct ProfApiLibrary {
  void *handle{nullptr};
  bool available{false};
};

inline const ProfApiLibrary &GetLibProfApi() {
  static const ProfApiLibrary lib = []() -> ProfApiLibrary {
    if (dlsym(RTLD_DEFAULT, "MsprofGetHashId") != nullptr) {
      return {RTLD_DEFAULT, true};
    }
    void *dl = dlopen("libprofapi.so", RTLD_LAZY | RTLD_LOCAL);
    return {dl, dl != nullptr};
  }();
  return lib;
}

template <typename FunctionType>
inline FunctionType LoadProfApiSymbol(const ProfApiLibrary &lib,
                                      const char *name) {
  if (!lib.available) {
    return nullptr;
  }
  return reinterpret_cast<FunctionType>(dlsym(lib.handle, name));
}

using MsprofGetHashIdFn = uint64_t (*)(const char *, size_t);

inline MsprofGetHashIdFn ResolveMsprofGetHashId() {
  static const MsprofGetHashIdFn fn =
      LoadProfApiSymbol<MsprofGetHashIdFn>(GetLibProfApi(), "MsprofGetHashId");
  return fn;
}

inline bool TryGetMsprofHashId(const std::string &name, uint64_t *hash_id) {
  const MsprofGetHashIdFn fn = ResolveMsprofGetHashId();
  if (fn == nullptr) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      LOG(WARNING) << "Ascend profiling could not resolve MsprofGetHashId from "
                      "libprofapi.so; skipping op hash reporting";
    }
    return false;
  }
  *hash_id = fn(name.data(), name.size());
  return true;
}

#if defined(TILELANG_ASCEND_PROFILER) && TILELANG_ASCEND_PROFILER

class AscendProfiler {
public:
  struct LaunchReport {
    uint64_t item_id{0};
    uint32_t thread_id{0};
    uint64_t timestamp{0};
  };

  static AscendProfiler *GetIfEnabled() {
    if (!IsAscendProfileEnabledByEnv()) {
      return nullptr;
    }
    static auto *profiler = new AscendProfiler();
    return profiler->available_ ? profiler : nullptr;
  }

  uint64_t GetCycleTime() const { return sys_cycle_time_(); }

  bool IsCollecting() const {
    return State().active.load(std::memory_order_acquire);
  }

  uint64_t GetCollectionFlags(int32_t logic_device_id) const {
    auto &state = State();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto it = state.device_flags.find(logic_device_id);
    return it == state.device_flags.end() ? 0 : it->second;
  }

  LaunchReport ReportLaunch(const std::string &kernel_name, uint64_t begin,
                            uint64_t end, uint64_t flags,
                            const KernelMetadata &kernel,
                            uint32_t num_blocks) const {
    const uint32_t thread_id = static_cast<uint32_t>(syscall(SYS_gettid));
    const uint64_t item_id =
        get_hash_id_(kernel_name.data(), kernel_name.size());

    MsprofApi event{};
    event.level = MSPROF_REPORT_NODE_LEVEL;
    event.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
    event.threadId = thread_id;
    event.beginTime = begin;
    event.endTime = end;
    event.itemId = item_id;
    WarnOnReportFailure(report_api_(1, &event), "MsprofReportApi");
    // Place metadata timestamps within the Node launch interval for
    // correlation.
    const uint64_t timestamp = begin < end ? begin + 1 : begin;
    if (kernel.is_mix) {
      ReportContextId(item_id, thread_id, timestamp);
    }
    if (flags & PROF_TASK_TIME_L1_MASK) {
      ReportBasicInfo(item_id, thread_id, timestamp, kernel, num_blocks);
    }
    return LaunchReport{item_id, thread_id, timestamp};
  }

  // CANN does not propagate ACL_PROF_AICORE_SHAPE to module-0 callbacks and
  // filters MSPROF_REPORT_NODE_TENSOR_INFO_TYPE internally, so callers report
  // tensor info whenever ReportLaunch emitted a launch event.
  void ReportTensorInfo(uint64_t item_id, uint32_t thread_id,
                        uint64_t timestamp, const void *tensor_data,
                        size_t num_tensors) const {
    if (tensor_data == nullptr || num_tensors == 0) {
      return;
    }
    const auto *tensors = static_cast<const MsrofTensorData *>(tensor_data);
    for (size_t offset = 0; offset < num_tensors;
         offset += MSPROF_GE_TENSOR_DATA_NUM) {
      const size_t chunk =
          std::min<size_t>(MSPROF_GE_TENSOR_DATA_NUM, num_tensors - offset);
      MsprofTensorInfo info{};
      info.opName = item_id;
      info.tensorNum = static_cast<uint32_t>(chunk);
      std::memcpy(info.tensorData, tensors + offset,
                  chunk * sizeof(MsrofTensorData));
      ReportAdditionalInfo(MSPROF_REPORT_NODE_TENSOR_INFO_TYPE, thread_id,
                           timestamp, info,
                           "MsprofReportAdditionalInfo(tensor)");
    }
  }

private:
  using SysCycleTimeFn = decltype(&MsprofSysCycleTime);
  using ReportApiFn = decltype(&MsprofReportApi);
  using ReportCompactInfoFn = decltype(&MsprofReportCompactInfo);
  using ReportAdditionalInfoFn = decltype(&MsprofReportAdditionalInfo);

  struct CollectionState {
    std::atomic<bool> active{false};
    std::mutex mutex;
    // MsprofCommandHandle::devIdList contains logic device IDs.
    std::unordered_map<int32_t, uint64_t> device_flags;
  };

  static CollectionState &State() {
    // CANN retains the callback; keep its state alive until process exit.
    static auto *state = new CollectionState();
    return *state;
  }

  static int32_t ControlCallback(uint32_t type, void *data,
                                 uint32_t len) noexcept {
    if (type != PROF_CTRL_SWITCH) {
      return 0;
    }
    try {
      if (data == nullptr || len < sizeof(MsprofCommandHandle)) {
        LOG(WARNING) << "Ascend profiling rejected a control callback: size="
                     << len;
        return -1;
      }
      const auto &command = *static_cast<const MsprofCommandHandle *>(data);
      if (command.devNums > MSPROF_MAX_DEV_NUM) {
        LOG(WARNING) << "Ascend profiling rejected a control callback: devices="
                     << command.devNums;
        return -1;
      }
      auto &state = State();
      std::lock_guard<std::mutex> lock(state.mutex);
      if (command.type == PROF_COMMANDHANDLE_TYPE_FINALIZE) {
        state.device_flags.clear();
      } else if (command.type == PROF_COMMANDHANDLE_TYPE_START ||
                 command.type == PROF_COMMANDHANDLE_TYPE_STOP) {
        for (uint32_t i = 0; i < command.devNums; ++i) {
          const int32_t device_id = static_cast<int32_t>(command.devIdList[i]);
          if (command.type == PROF_COMMANDHANDLE_TYPE_START) {
            // Only enable collection flags the tool actually requested.
            const uint64_t flags =
                command.profSwitch &
                (PROF_TASK_TIME_MASK | PROF_TASK_TIME_L1_MASK);
            if (flags != 0) {
              state.device_flags[device_id] |= flags;
            }
          } else {
            // STOP stops collection for this device; it must not depend on the
            // profSwitch bits the tool carries. erase() is idempotent and
            // matches FINALIZE.
            state.device_flags.erase(device_id);
          }
        }
      }
      state.active.store(!state.device_flags.empty(),
                         std::memory_order_release);
      return 0;
    } catch (...) {
      // Never let a C++ exception escape into the CANN control callback.
      return -1;
    }
  }

  void WarnOnReportFailure(int32_t result, const char *api) const {
    if (result != 0 &&
        !report_failure_warned_.exchange(true, std::memory_order_relaxed)) {
      LOG(WARNING) << "Ascend profiling " << api << " failed: " << result
                   << "; further report failures are suppressed";
    }
  }

  template <typename Payload>
  void ReportAdditionalInfo(uint32_t type, uint32_t thread_id,
                            uint64_t timestamp, const Payload &payload,
                            const char *api_label) const {
    MsprofAdditionalInfo event{};
    event.level = MSPROF_REPORT_NODE_LEVEL;
    event.type = type;
    event.threadId = thread_id;
    event.timeStamp = timestamp;
    event.dataLen = static_cast<uint32_t>(sizeof(payload));
    static_assert(sizeof(payload) <= sizeof(event.data),
                  "Msprof additional-info payload exceeds event buffer");
    std::memcpy(event.data, &payload, sizeof(payload));
    WarnOnReportFailure(report_additional_info_(
                            1, &event, static_cast<uint32_t>(sizeof(event))),
                        api_label);
  }

  void ReportContextId(uint64_t item_id, uint32_t thread_id,
                       uint64_t timestamp) const {
    MsprofContextIdInfo context{};
    context.opName = item_id;
    context.ctxIdNum = 1;
    context.ctxIds[0] = 0;
    ReportAdditionalInfo(MSPROF_REPORT_NODE_CONTEXT_ID_INFO_TYPE, thread_id,
                         timestamp, context,
                         "MsprofReportAdditionalInfo(context)");
  }

  void ReportBasicInfo(uint64_t item_id, uint32_t thread_id, uint64_t timestamp,
                       const KernelMetadata &kernel,
                       uint32_t num_blocks) const {
    MsprofCompactInfo info{};
    info.level = MSPROF_REPORT_NODE_LEVEL;
    info.type = MSPROF_REPORT_NODE_BASIC_INFO_TYPE;
    info.threadId = thread_id;
    info.timeStamp = timestamp;
    auto &basic = info.data.nodeBasicInfo;
    basic.opName = item_id;
    basic.opType = item_id;
    basic.taskType = kernel.task_type;
    basic.blockDim = PackBlockDim(kernel, num_blocks);
    WarnOnReportFailure(
        report_compact_info_(1, &info, static_cast<uint32_t>(sizeof(info))),
        "MsprofReportCompactInfo(basic)");
  }

  AscendProfiler() {
    const auto &lib = GetLibProfApi();
    if (!lib.available) {
      const char *err = dlerror();
      LOG(WARNING) << "Ascend native profiling could not load libprofapi.so: "
                   << (err != nullptr ? err : "unknown error");
      return;
    }
    sys_cycle_time_ =
        LoadProfApiSymbol<SysCycleTimeFn>(lib, "MsprofSysCycleTime");
    get_hash_id_ = ResolveMsprofGetHashId();
    report_api_ = LoadProfApiSymbol<ReportApiFn>(lib, "MsprofReportApi");
    report_compact_info_ =
        LoadProfApiSymbol<ReportCompactInfoFn>(lib, "MsprofReportCompactInfo");
    report_additional_info_ = LoadProfApiSymbol<ReportAdditionalInfoFn>(
        lib, "MsprofReportAdditionalInfo");
    const auto register_callback =
        LoadProfApiSymbol<decltype(&MsprofRegisterCallback)>(
            lib, "MsprofRegisterCallback");
    if (sys_cycle_time_ == nullptr || get_hash_id_ == nullptr ||
        report_api_ == nullptr || report_compact_info_ == nullptr ||
        report_additional_info_ == nullptr || register_callback == nullptr) {
      LOG(WARNING)
          << "Ascend native profiling disabled: incomplete libprofapi API";
      return;
    }
    // Module 0 is shared by external frameworks; registration adds a callback.
    available_ = register_callback(0, ControlCallback) == 0;
    if (!available_) {
      LOG(WARNING) << "Ascend native profiling callback registration failed";
    }
  }

  bool available_{false};
  mutable std::atomic<bool> report_failure_warned_{false};
  SysCycleTimeFn sys_cycle_time_{nullptr};
  MsprofGetHashIdFn get_hash_id_{nullptr};
  ReportApiFn report_api_{nullptr};
  ReportCompactInfoFn report_compact_info_{nullptr};
  ReportAdditionalInfoFn report_additional_info_{nullptr};
};

#endif // defined(TILELANG_ASCEND_PROFILER) && TILELANG_ASCEND_PROFILER

} // namespace ascend
} // namespace tvm
#endif // TVM_TL_ASCEND_RUNTIME_ASCEND_PROFILING_H_
