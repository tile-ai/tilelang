/*!
 * \file rocm/rocm_device_api.cc
 * \brief Self-hosted ROCm DeviceAPI for TileLang.
 *
 * Prebuilt external `apache-tvm-tirx` wheels do not bundle a ROCm runtime
 * sidecar, so `libtvm_runtime` does not register `device_api.rocm` or
 * `device_api.rocm_host`. Register a self-hosted implementation backed by
 * TileLang's HIP stub/runtime library whenever those globals are absent.
 */
#include <tvm/ffi/any.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/memory_scope.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <string>

#include "rocm/stubs/hip.h"

namespace tvm {
namespace runtime {
namespace {

#define TL_ROCM_CALL(x)                                                        \
  do {                                                                         \
    hipError_t err = (x);                                                      \
    if (err != hipSuccess && err != hipErrorDeinitialized) {                   \
      const char *err_name = hipGetErrorName(err);                             \
      const char *err_str = hipGetErrorString(err);                            \
      TVM_FFI_THROW(InternalError)                                             \
          << #x " failed with error: " << (err_name ? err_name : "unknown")    \
          << " - " << (err_str ? err_str : "");                                \
    }                                                                          \
  } while (0)

class TLROCmDeviceAPI final : public DeviceAPI {
public:
  void SetDevice(Device dev) final {
    TL_ROCM_CALL(hipSetDevice(dev.device_id));
  }

  int GetDeviceIndex() final {
    int dev_id = 0;
    TL_ROCM_CALL(hipGetDevice(&dev_id));
    return dev_id;
  }

  ffi::Any GetAttr(DLDevice device, const ffi::String &name) final {
    ffi::Any rv;
    int value = 0;
    if (name == "exist") {
      int count = 0;
      hipError_t status = hipGetDeviceCount(&count);
      return status == hipSuccess && device.device_id >= 0 &&
             device.device_id < count;
    }
    if (name == "max_threads_per_block") {
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &value, hipDeviceAttributeMaxThreadsPerBlock, device.device_id));
      return value;
    }
    if (name == "warp_size") {
      TL_ROCM_CALL(hipDeviceGetAttribute(&value, hipDeviceAttributeWarpSize,
                                         device.device_id));
      return value;
    }
    if (name == "max_shared_memory_per_block") {
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &value, hipDeviceAttributeMaxSharedMemoryPerBlock, device.device_id));
      return value;
    }
    if (name == "compute_version") {
      std::ostringstream os;
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &value, hipDeviceAttributeComputeCapabilityMajor, device.device_id));
      os << value << ".";
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &value, hipDeviceAttributeComputeCapabilityMinor, device.device_id));
      os << value;
      return os.str();
    }
    if (name == "device_name") {
      std::string dev_name(256, '\0');
      TL_ROCM_CALL(
          hipDeviceGetName(&dev_name[0], dev_name.size(), device.device_id));
      dev_name.resize(std::strlen(dev_name.c_str()));
      return dev_name;
    }
    if (name == "max_clock_rate") {
      TL_ROCM_CALL(hipDeviceGetAttribute(&value, hipDeviceAttributeClockRate,
                                         device.device_id));
      return value;
    }
    if (name == "multi_processor_count") {
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &value, hipDeviceAttributeMultiprocessorCount, device.device_id));
      return value;
    }
    if (name == "max_thread_dimensions") {
      int dims[3];
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &dims[0], hipDeviceAttributeMaxBlockDimX, device.device_id));
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &dims[1], hipDeviceAttributeMaxBlockDimY, device.device_id));
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &dims[2], hipDeviceAttributeMaxBlockDimZ, device.device_id));
      std::ostringstream ss;
      ss << "[" << dims[0] << ", " << dims[1] << ", " << dims[2] << "]";
      return ss.str();
    }
    if (name == "max_registers_per_block") {
      TL_ROCM_CALL(hipDeviceGetAttribute(
          &value, hipDeviceAttributeMaxRegistersPerBlock, device.device_id));
      return value;
    }
    if (name == "gcn_arch") {
      hipDeviceProp_t prop;
      TL_ROCM_CALL(hipGetDeviceProperties(&prop, device.device_id));
      return std::string(prop.gcnArchName);
    }
#ifdef HIP_VERSION
    if (name == "api_version") {
      return HIP_VERSION;
    }
#endif
    if (name == "l2_cache_size_bytes") {
      TL_ROCM_CALL(hipDeviceGetAttribute(&value, hipDeviceAttributeL2CacheSize,
                                         device.device_id));
      return value;
    }
    if (name == "total_global_memory") {
      hipDeviceProp_t prop;
      TL_ROCM_CALL(hipGetDeviceProperties(&prop, device.device_id));
      return static_cast<int64_t>(prop.totalGlobalMem);
    }
    if (name == "available_global_memory") {
      return nullptr;
    }
    return rv;
  }

  ffi::Tensor Empty(ffi::ShapeView shape, DLDataType dtype, DLDevice device,
                    ffi::Optional<MemoryScope> mem_scope = std::nullopt) final {
    TVM_FFI_CHECK(!mem_scope.has_value() ||
                      mem_scope.value() == MemoryScope::Global(),
                  ValueError)
        << "Unsupported memory scope: "
        << mem_scope.value_or(MemoryScope::Global()).name();
    struct Allocator {
      TLROCmDeviceAPI *api;
      void AllocData(DLTensor *tensor) {
        size_t alignment =
            std::max(static_cast<size_t>(kAllocAlignment),
                     static_cast<size_t>((tensor->dtype.bits / 8) *
                                         tensor->dtype.lanes));
        tensor->data =
            api->AllocDataSpace(tensor->device, ffi::GetDataSize(*tensor),
                                alignment, tensor->dtype);
      }
      void FreeData(DLTensor *tensor) {
        api->FreeDataSpace(tensor->device, tensor->data);
      }
    };
    return ffi::Tensor::FromNDAlloc(Allocator{this}, shape, dtype, device);
  }

  TVMStreamHandle CreateStream(Device dev) final {
    TL_ROCM_CALL(hipSetDevice(dev.device_id));
    hipStream_t stream = nullptr;
    TL_ROCM_CALL(hipStreamCreate(&stream));
    return static_cast<TVMStreamHandle>(stream);
  }

  void FreeStream(Device dev, TVMStreamHandle stream) final {
    TL_ROCM_CALL(hipSetDevice(dev.device_id));
    TL_ROCM_CALL(hipStreamDestroy(static_cast<hipStream_t>(stream)));
  }

  void StreamSync(Device dev, TVMStreamHandle stream) final {
    TL_ROCM_CALL(hipSetDevice(dev.device_id));
    TL_ROCM_CALL(hipStreamSynchronize(static_cast<hipStream_t>(stream)));
  }

  void *AllocWorkspace(Device dev, size_t size,
                       DLDataType type_hint = {}) final {
    return AllocDataSpace(dev, size, kTempAllocaAlignment, type_hint);
  }

  void FreeWorkspace(Device dev, void *data) final { FreeDataSpace(dev, data); }

  static TLROCmDeviceAPI *Global() {
    static auto *inst = new TLROCmDeviceAPI();
    return inst;
  }

protected:
  void CopyDataFromTo(const void *from, size_t from_offset, void *to,
                      size_t to_offset, size_t size, Device dev_from,
                      Device dev_to, DLDataType type_hint,
                      TVMStreamHandle stream) final {
    (void)type_hint;
    auto hip_stream = static_cast<hipStream_t>(stream);
    from = static_cast<const char *>(from) + from_offset;
    to = static_cast<char *>(to) + to_offset;

    if (dev_from.device_type == kDLROCMHost) {
      dev_from.device_type = kDLCPU;
    }
    if (dev_to.device_type == kDLROCMHost) {
      dev_to.device_type = kDLCPU;
    }

    if (dev_to.device_type == kDLCPU && dev_from.device_type == kDLCPU) {
      std::memcpy(to, from, size);
      return;
    }

    if (dev_from.device_type == kDLROCM && dev_to.device_type == kDLROCM) {
      TL_ROCM_CALL(hipSetDevice(dev_from.device_id));
      if (dev_from.device_id == dev_to.device_id) {
        GPUCopy(from, to, size, hipMemcpyDeviceToDevice, hip_stream);
      } else {
        TL_ROCM_CALL(hipMemcpyPeerAsync(to, dev_to.device_id, from,
                                        dev_from.device_id, size, hip_stream));
      }
    } else if (dev_from.device_type == kDLROCM &&
               dev_to.device_type == kDLCPU) {
      TL_ROCM_CALL(hipSetDevice(dev_from.device_id));
      GPUCopy(from, to, size, hipMemcpyDeviceToHost, hip_stream);
    } else if (dev_from.device_type == kDLCPU &&
               dev_to.device_type == kDLROCM) {
      TL_ROCM_CALL(hipSetDevice(dev_to.device_id));
      GPUCopy(from, to, size, hipMemcpyHostToDevice, hip_stream);
    } else {
      TVM_FFI_THROW(InternalError) << "expect copy from/to GPU or between GPU";
    }
  }

private:
  void *AllocDataSpace(Device dev, size_t nbytes, size_t alignment,
                       DLDataType type_hint) {
    (void)type_hint;
    TVM_FFI_ICHECK_EQ(256 % alignment, 0U)
        << "ROCM space is aligned at 256 bytes";
    void *ret = nullptr;
    if (dev.device_type == kDLROCMHost) {
      TL_ROCM_CALL(hipHostMalloc(&ret, nbytes, 0));
    } else {
      TL_ROCM_CALL(hipSetDevice(dev.device_id));
      TL_ROCM_CALL(hipMalloc(&ret, nbytes));
    }
    return ret;
  }

  void FreeDataSpace(Device dev, void *ptr) {
    if (dev.device_type == kDLROCMHost) {
      TL_ROCM_CALL(hipHostFree(ptr));
    } else {
      TL_ROCM_CALL(hipSetDevice(dev.device_id));
      TL_ROCM_CALL(hipFree(ptr));
    }
  }

  static void GPUCopy(const void *from, void *to, size_t size,
                      hipMemcpyKind kind, hipStream_t stream) {
    if (stream != nullptr) {
      TL_ROCM_CALL(hipMemcpyAsync(to, from, size, kind, stream));
    } else {
      TL_ROCM_CALL(hipMemcpy(to, from, size, kind));
    }
  }
};

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  if (!ffi::Function::GetGlobal("device_api.rocm").has_value()) {
    refl::GlobalDef().def_packed("device_api.rocm",
                                 [](ffi::PackedArgs, ffi::Any *rv) {
                                   DeviceAPI *ptr = TLROCmDeviceAPI::Global();
                                   *rv = static_cast<void *>(ptr);
                                 });
  }
  if (!ffi::Function::GetGlobal("device_api.rocm_host").has_value()) {
    refl::GlobalDef().def_packed("device_api.rocm_host",
                                 [](ffi::PackedArgs, ffi::Any *rv) {
                                   DeviceAPI *ptr = TLROCmDeviceAPI::Global();
                                   *rv = static_cast<void *>(ptr);
                                 });
  }
}

} // namespace runtime
} // namespace tvm
