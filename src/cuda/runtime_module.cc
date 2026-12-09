/*!
 * \file cuda/runtime_module.cc
 * \brief Stubbed CUDA runtime Module implementation for TileLang (Option B).
 */
#include "cuda/runtime_module.h"

#include <cuda_runtime_api.h>
#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/stubs/cuda.h"
#include "support/check.h"

namespace tvm {
namespace tl {

namespace {

static constexpr int kMaxNumGPUs = 32;
static constexpr uint8_t kDLGridConstantCode = 128;

#define TL_CUDA_DRIVER_CALL(x)                                            \
  do {                                                                    \
    CUresult result = (x);                                                \
    if (result != CUDA_SUCCESS && result != CUDA_ERROR_DEINITIALIZED) {   \
      const char* msg = nullptr;                                          \
      cuGetErrorName(result, &msg);                                       \
      TVM_FFI_THROW(CUDAError) << #x " failed with error: "               \
                               << (msg ? msg : "unknown");                \
    }                                                                     \
  } while (0)

#define TL_CUDART_CALL(x)                                                 \
  do {                                                                    \
    cudaError_t err = (x);                                                \
    if (err != cudaSuccess && err != cudaErrorCudartUnloading) {          \
      TVM_FFI_THROW(CUDAError) << #x " failed with error: "               \
                               << cudaGetErrorString(err);                \
    }                                                                     \
  } while (0)

inline void EnsureCurrentDeviceContext(int device_id) {
  TL_CUDART_CALL(cudaSetDevice(device_id));
}

struct LaunchConfig {
  uint32_t grid_x{1}, grid_y{1}, grid_z{1};
  uint32_t block_x{1}, block_y{1}, block_z{1};
  uint32_t cluster_x{1}, cluster_y{1}, cluster_z{1};
  uint32_t dyn_smem_bytes{0};
  bool use_cluster{false};
  bool use_cooperative{false};
  bool use_pdl{false};
};

struct KernelMetaEntry {
  std::string name;
  std::vector<DLDataType> arg_types;
  std::vector<std::string> launch_param_tags;
  std::vector<std::string> arg_extra_tags;
};

template <typename T>
inline void WritePOD(std::string* buf, const T& val) {
  const char* p = reinterpret_cast<const char*>(&val);
  buf->append(p, sizeof(T));
}

inline void WriteBlob(std::string* buf, const char* data, size_t len) {
  uint64_t n = static_cast<uint64_t>(len);
  WritePOD(buf, n);
  if (len > 0) buf->append(data, len);
}

template <typename T>
inline bool ReadPOD(const char* data, size_t size, size_t* pos, T* out) {
  if (*pos + sizeof(T) > size) return false;
  std::memcpy(out, data + *pos, sizeof(T));
  *pos += sizeof(T);
  return true;
}

inline bool ReadBlob(const char* data, size_t size, size_t* pos, std::string* out) {
  uint64_t n = 0;
  if (!ReadPOD(data, size, pos, &n)) return false;
  if (*pos + n > size) return false;
  out->assign(data + *pos, static_cast<size_t>(n));
  *pos += static_cast<size_t>(n);
  return true;
}

class TLCUDAModuleObj : public ffi::ModuleObj {
 public:
  TLCUDAModuleObj(ffi::Bytes code, ffi::String fmt, std::vector<KernelMetaEntry> kernels,
                  ffi::Map<ffi::String, ffi::String> source)
      : code_(std::move(code)), fmt_(std::move(fmt)), source_(std::move(source)) {
    std::fill(modules_.begin(), modules_.end(), nullptr);
    for (auto& k : kernels) {
      kernels_[k.name] = std::move(k);
    }
  }

  ~TLCUDAModuleObj() {
    if (!cuda::CUDADriverAPI::is_available()) return;
    int prev_dev = -1;
    cudaError_t get_err = cudaGetDevice(&prev_dev);
    for (size_t i = 0; i < modules_.size(); ++i) {
      if (modules_[i] != nullptr) {
        cudaError_t set_err = cudaSetDevice(static_cast<int>(i));
        if (set_err != cudaSuccess && set_err != cudaErrorCudartUnloading) continue;
        (void)cuModuleUnload(modules_[i]);
      }
    }
    if (get_err == cudaSuccess) {
      (void)cudaSetDevice(prev_dev);
    }
  }

  const char* kind() const final { return "tl_cuda"; }

  int GetPropertyMask() const final {
    return ffi::Module::kBinarySerializable | ffi::Module::kRunnable;
  }

  ffi::Optional<ffi::Function> GetFunction(const ffi::String& name) final;

  ffi::Bytes SaveToBytes() const final {
    std::string buf;
    WriteBlob(&buf, fmt_.data(), fmt_.size());
    WriteBlob(&buf, code_.data(), code_.size());
    uint64_t num_kernels = static_cast<uint64_t>(kernels_.size());
    WritePOD(&buf, num_kernels);
    for (const auto& [kname, k] : kernels_) {
      WriteBlob(&buf, k.name.data(), k.name.size());
      uint64_t nargs = static_cast<uint64_t>(k.arg_types.size());
      WritePOD(&buf, nargs);
      for (const DLDataType& dt : k.arg_types) {
        WritePOD(&buf, dt.code);
        WritePOD(&buf, dt.bits);
        WritePOD(&buf, dt.lanes);
      }
      uint64_t ntags = static_cast<uint64_t>(k.launch_param_tags.size());
      WritePOD(&buf, ntags);
      for (const std::string& t : k.launch_param_tags) {
        WriteBlob(&buf, t.data(), t.size());
      }
      uint64_t nextra = static_cast<uint64_t>(k.arg_extra_tags.size());
      WritePOD(&buf, nextra);
      for (const std::string& t : k.arg_extra_tags) {
        WriteBlob(&buf, t.data(), t.size());
      }
    }
    return ffi::Bytes(std::move(buf));
  }

  ffi::String InspectSource(const ffi::String& format) const final {
    if (format == fmt_) {
      return ffi::String(code_.data(), code_.size());
    }
    if (auto it = source_.find(format); it != source_.end()) {
      return (*it).second;
    }
    if (format.empty()) {
      if (auto it = source_.find("cuda"); it != source_.end()) {
        return (*it).second;
      }
      if (fmt_ == "ptx" || fmt_ == "cuda") {
        return ffi::String(code_.data(), code_.size());
      }
    }
    return ffi::String();
  }

  CUfunction GetFunc(int device_id, const std::string& func_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    EnsureCurrentDeviceContext(device_id);
    if (modules_[device_id] == nullptr) {
      TL_CUDA_DRIVER_CALL(cuModuleLoadData(&(modules_[device_id]), code_.data()));
      static auto nvshmem_init_hook = ffi::Function::GetGlobal("runtime.nvshmem.cumodule_init");
      if (nvshmem_init_hook.has_value()) {
        (*nvshmem_init_hook)(static_cast<void*>(modules_[device_id]));
      }
    }
    CUfunction func = nullptr;
    CUresult result = cuModuleGetFunction(&func, modules_[device_id], func_name.c_str());
    if (result != CUDA_SUCCESS) {
      const char* msg = nullptr;
      cuGetErrorName(result, &msg);
      TVM_FFI_THROW(CUDAError) << "cuModuleGetFunction " << func_name
                               << " failed with error: " << (msg ? msg : "unknown");
    }
    return func;
  }

  struct SmemState {
    bool initialized{false};
    uint32_t static_bytes{0};
    uint32_t portable_bytes{0};
    uint32_t configured{0};
  };

  void PrepareDynamicSmem(int device_id, CUfunction func, const std::string& func_name,
                          uint32_t dyn_smem_bytes) {
    if (dyn_smem_bytes == 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    SmemState& state = smem_state_[device_id][func_name];
    if (!state.initialized) {
      int static_bytes = 0;
      int portable_bytes = 48 * 1024;
      CUdevice cu_dev = 0;
      TL_CUDA_DRIVER_CALL(cuCtxGetDevice(&cu_dev));
      TL_CUDA_DRIVER_CALL(cuFuncGetAttribute(
          &static_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func));
      TL_CUDA_DRIVER_CALL(cuDeviceGetAttribute(
          &portable_bytes, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, cu_dev));
      state.static_bytes = static_bytes > 0 ? static_cast<uint32_t>(static_bytes) : 0U;
      state.portable_bytes =
          portable_bytes > 0 ? static_cast<uint32_t>(portable_bytes) : 48U * 1024U;
      state.initialized = true;
    }
    uint64_t total_smem =
        static_cast<uint64_t>(dyn_smem_bytes) + static_cast<uint64_t>(state.static_bytes);
    if (total_smem > state.portable_bytes && dyn_smem_bytes > state.configured) {
      TL_CUDA_DRIVER_CALL(cuFuncSetAttribute(
          func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          static_cast<int>(dyn_smem_bytes)));
      state.configured = dyn_smem_bytes;
    }
  }

 private:
  ffi::Bytes code_;
  ffi::String fmt_;
  ffi::Map<ffi::String, ffi::String> source_;
  std::unordered_map<std::string, KernelMetaEntry> kernels_;
  std::array<CUmodule, kMaxNumGPUs> modules_;
  std::array<std::unordered_map<std::string, SmemState>, kMaxNumGPUs> smem_state_;
  std::mutex mutex_;
};

class TLCUDAWrappedFunc {
 public:
  TLCUDAWrappedFunc(TLCUDAModuleObj* mod, ffi::ObjectPtr<ffi::Object> keep_alive,
                    KernelMetaEntry meta)
      : mod_(mod), keep_alive_(std::move(keep_alive)), meta_(std::move(meta)) {
    funcs_ = std::make_shared<std::array<CUfunction, kMaxNumGPUs>>();
    funcs_->fill(nullptr);
    func_mutex_ = std::make_shared<std::mutex>();
  }

  void operator()(ffi::PackedArgs args, ffi::Any* rv) const {
    const size_t n_kernel_args = meta_.arg_types.size();
    const size_t n_tags = meta_.launch_param_tags.size();
    TVM_FFI_CHECK_GE(static_cast<size_t>(args.size()), n_kernel_args, ValueError)
        << meta_.name << ": expected at least " << n_kernel_args << " kernel args, got "
        << args.size();

    // Unpack kernel arguments into raw pointer storage for cuLaunchKernelEx.
    std::vector<uint64_t> scalar_storage(n_kernel_args, 0);
    std::vector<void*> void_args(n_kernel_args, nullptr);

    for (size_t i = 0; i < n_kernel_args; ++i) {
      const DLDataType& dt = meta_.arg_types[i];
      const bool is_grid_const =
          (dt.code == kDLGridConstantCode) ||
          (i < meta_.arg_extra_tags.size() && meta_.arg_extra_tags[i] == "tensormap");
      if (is_grid_const) {
        // CUtensorMap is passed as an opaque pointer to the 128-byte descriptor.
        void* desc_ptr = args[static_cast<int>(i)].cast<void*>();
        void_args[i] = desc_ptr;
      } else if (dt.code == kDLOpaqueHandle) {
        void* ptr = nullptr;
        if (auto opt_tensor = args[static_cast<int>(i)].try_cast<DLTensor*>()) {
          ptr = opt_tensor.value()->data;
        } else {
          ptr = args[static_cast<int>(i)].cast<void*>();
        }
        std::memcpy(&scalar_storage[i], &ptr, sizeof(void*));
        void_args[i] = &scalar_storage[i];
      } else if (dt.code == kDLInt || dt.code == kDLUInt || dt.code == kDLBool) {
        int64_t val = args[static_cast<int>(i)].cast<int64_t>();
        std::memcpy(&scalar_storage[i], &val, sizeof(int64_t));
        void_args[i] = &scalar_storage[i];
      } else if (dt.code == kDLFloat) {
        double dval = args[static_cast<int>(i)].cast<double>();
        if (dt.bits == 32) {
          float fval = static_cast<float>(dval);
          std::memcpy(&scalar_storage[i], &fval, sizeof(float));
        } else if (dt.bits == 64) {
          std::memcpy(&scalar_storage[i], &dval, sizeof(double));
        } else {
          // 16-bit float passed as raw bits or converted via float
          float fval = static_cast<float>(dval);
          std::memcpy(&scalar_storage[i], &fval, sizeof(float));
        }
        void_args[i] = &scalar_storage[i];
      } else {
        int64_t val = args[static_cast<int>(i)].cast<int64_t>();
        std::memcpy(&scalar_storage[i], &val, sizeof(int64_t));
        void_args[i] = &scalar_storage[i];
      }
    }

    // Parse launch parameter tags following the kernel arguments.
    LaunchConfig cfg;
    size_t arg_cursor = n_kernel_args;
    for (size_t i = 0; i < n_tags; ++i) {
      const std::string& tag = meta_.launch_param_tags[i];
      if (tag == "tirx.use_cooperative_launch" || tag == "use_cooperative_launch") {
        cfg.use_cooperative = true;
        continue;
      }
      if (tag == "tirx.use_programatic_dependent_launch" ||
          tag == "use_programatic_dependent_launch") {
        cfg.use_pdl = true;
        continue;
      }
      if (arg_cursor >= static_cast<size_t>(args.size())) break;
      int64_t v = args[static_cast<int>(arg_cursor++)].cast<int64_t>();
      uint32_t u = v > 0 ? static_cast<uint32_t>(v) : 1U;
      if (tag == "blockIdx.x") {
        cfg.grid_x = u;
      } else if (tag == "blockIdx.y") {
        cfg.grid_y = u;
      } else if (tag == "blockIdx.z") {
        cfg.grid_z = u;
      } else if (tag == "threadIdx.x") {
        cfg.block_x = u;
      } else if (tag == "threadIdx.y") {
        cfg.block_y = u;
      } else if (tag == "threadIdx.z") {
        cfg.block_z = u;
      } else if (tag == "clusterCtaIdx.x" || tag == "clusterIdx.x") {
        cfg.cluster_x = u;
        cfg.use_cluster = true;
      } else if (tag == "clusterCtaIdx.y" || tag == "clusterIdx.y") {
        cfg.cluster_y = u;
        cfg.use_cluster = true;
      } else if (tag == "clusterCtaIdx.z" || tag == "clusterIdx.z") {
        cfg.cluster_z = u;
        cfg.use_cluster = true;
      } else if (tag == "tirx.use_dyn_shared_memory" || tag == "use_dyn_shared_memory") {
        cfg.dyn_smem_bytes = v > 0 ? static_cast<uint32_t>(v) : 0U;
      }
    }

    int device_id = 0;
    TL_CUDART_CALL(cudaGetDevice(&device_id));
    TVM_FFI_CHECK_GE(device_id, 0, ValueError);
    TVM_FFI_CHECK_LT(device_id, kMaxNumGPUs, ValueError);
    EnsureCurrentDeviceContext(device_id);

    CUfunction func = (*funcs_)[device_id];
    if (func == nullptr) {
      std::lock_guard<std::mutex> lock(*func_mutex_);
      func = (*funcs_)[device_id];
      if (func == nullptr) {
        func = mod_->GetFunc(device_id, meta_.name);
        (*funcs_)[device_id] = func;
      }
    }

    mod_->PrepareDynamicSmem(device_id, func, meta_.name, cfg.dyn_smem_bytes);
    CUstream stream = static_cast<CUstream>(TVMFFIEnvGetStream(kDLCUDA, device_id));

    CUresult result = CUDA_SUCCESS;
    if (cfg.use_cluster || cfg.use_pdl || cfg.use_cooperative) {
      CUlaunchConfig launch_cfg{};
      launch_cfg.gridDimX = cfg.grid_x;
      launch_cfg.gridDimY = cfg.grid_y;
      launch_cfg.gridDimZ = cfg.grid_z;
      launch_cfg.blockDimX = cfg.block_x;
      launch_cfg.blockDimY = cfg.block_y;
      launch_cfg.blockDimZ = cfg.block_z;
      launch_cfg.sharedMemBytes = cfg.dyn_smem_bytes;
      launch_cfg.hStream = stream;

      std::array<CUlaunchAttribute, 4> attrs{};
      unsigned int num_attrs = 0;
      if (cfg.use_cluster) {
        attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attrs[num_attrs].value.clusterDim.x = cfg.cluster_x;
        attrs[num_attrs].value.clusterDim.y = cfg.cluster_y;
        attrs[num_attrs].value.clusterDim.z = cfg.cluster_z;
        ++num_attrs;
        if (cfg.cluster_x * cfg.cluster_y * cfg.cluster_z > 8) {
          TL_CUDA_DRIVER_CALL(cuFuncSetAttribute(
              func, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1));
        }
      }
      if (cfg.use_cooperative) {
        attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attrs[num_attrs].value.cooperative = 1;
        ++num_attrs;
      }
      if (cfg.use_pdl) {
        attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attrs[num_attrs].value.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
      }
      launch_cfg.attrs = attrs.data();
      launch_cfg.numAttrs = num_attrs;
      result = cuLaunchKernelEx(&launch_cfg, func, void_args.data(), nullptr);
    } else {
      result = cuLaunchKernel(func, cfg.grid_x, cfg.grid_y, cfg.grid_z, cfg.block_x, cfg.block_y,
                              cfg.block_z, cfg.dyn_smem_bytes, stream, void_args.data(), nullptr);
    }

    if (result != CUDA_SUCCESS && result != CUDA_ERROR_DEINITIALIZED) {
      const char* msg = nullptr;
      cuGetErrorName(result, &msg);
      std::ostringstream os;
      os << "CUDALaunch Error: " << (msg ? msg : "unknown") << "\n"
         << " grid=(" << cfg.grid_x << "," << cfg.grid_y << "," << cfg.grid_z << "), block=("
         << cfg.block_x << "," << cfg.block_y << "," << cfg.block_z << "), smem="
         << cfg.dyn_smem_bytes << "\n";
      ffi::String src = mod_->InspectSource("");
      if (!src.empty()) {
        os << "// func_name=" << meta_.name << "\n" << src;
      }
      TVM_FFI_THROW(CUDAError) << os.str();
    }

    if (result == CUDA_SUCCESS) {
      cudaError_t last_err = cudaPeekAtLastError();
      if (last_err != cudaSuccess) {
        const char* err_name = nullptr;
        cuGetErrorName(static_cast<CUresult>(last_err), &err_name);
        const char* err_str = cudaGetErrorString(last_err);
        (void)cudaGetLastError();
        TVM_FFI_THROW(CUDAError) << meta_.name << ": " << (err_name ? err_name : "unknown")
                                 << " - " << (err_str ? err_str : "");
      }
    }
  }

 private:
  TLCUDAModuleObj* mod_;
  ffi::ObjectPtr<ffi::Object> keep_alive_;
  KernelMetaEntry meta_;
  std::shared_ptr<std::array<CUfunction, kMaxNumGPUs>> funcs_;
  std::shared_ptr<std::mutex> func_mutex_;
};

ffi::Optional<ffi::Function> TLCUDAModuleObj::GetFunction(const ffi::String& name) {
  auto it = kernels_.find(static_cast<std::string>(name));
  if (it == kernels_.end()) {
    return std::nullopt;
  }
  ffi::ObjectPtr<ffi::Object> self_ptr = ffi::GetObjectPtr<ffi::Object>(this);
  TLCUDAWrappedFunc wrapper(this, std::move(self_ptr), it->second);
  return ffi::Function::FromPacked(
      [wrapper = std::move(wrapper)](ffi::PackedArgs args, ffi::Any* rv) { wrapper(args, rv); });
}

ffi::Module TLCUDAModuleLoadFromBytes(const ffi::Bytes& bytes) {
  const char* data = bytes.data();
  const size_t size = bytes.size();
  size_t pos = 0;
  std::string fmt_str, code_str;
  uint64_t num_kernels = 0;
  ICHECK(ReadBlob(data, size, &pos, &fmt_str));
  ICHECK(ReadBlob(data, size, &pos, &code_str));
  ICHECK(ReadPOD(data, size, &pos, &num_kernels));
  std::vector<KernelMetaEntry> kernels;
  kernels.reserve(num_kernels);
  for (uint64_t i = 0; i < num_kernels; ++i) {
    KernelMetaEntry entry;
    ICHECK(ReadBlob(data, size, &pos, &entry.name));
    uint64_t nargs = 0;
    ICHECK(ReadPOD(data, size, &pos, &nargs));
    entry.arg_types.resize(nargs);
    for (uint64_t j = 0; j < nargs; ++j) {
      ICHECK(ReadPOD(data, size, &pos, &entry.arg_types[j].code));
      ICHECK(ReadPOD(data, size, &pos, &entry.arg_types[j].bits));
      ICHECK(ReadPOD(data, size, &pos, &entry.arg_types[j].lanes));
    }
    uint64_t ntags = 0;
    ICHECK(ReadPOD(data, size, &pos, &ntags));
    entry.launch_param_tags.reserve(ntags);
    for (uint64_t j = 0; j < ntags; ++j) {
      std::string t;
      ICHECK(ReadBlob(data, size, &pos, &t));
      entry.launch_param_tags.push_back(std::move(t));
    }
    uint64_t nextra = 0;
    ICHECK(ReadPOD(data, size, &pos, &nextra));
    entry.arg_extra_tags.reserve(nextra);
    for (uint64_t j = 0; j < nextra; ++j) {
      std::string t;
      ICHECK(ReadBlob(data, size, &pos, &t));
      entry.arg_extra_tags.push_back(std::move(t));
    }
    kernels.push_back(std::move(entry));
  }
  auto obj = ffi::make_object<TLCUDAModuleObj>(ffi::Bytes(std::move(code_str)),
                                               ffi::String(std::move(fmt_str)), std::move(kernels),
                                               ffi::Map<ffi::String, ffi::String>{});
  return ffi::Module(std::move(obj));
}

}  // namespace

ffi::Module CreateTLCUDAModule(ffi::Bytes code, ffi::String fmt,
                               std::vector<TLKernelMeta> kernels,
                               ffi::Map<ffi::String, ffi::String> source) {
  std::vector<KernelMetaEntry> entries;
  entries.reserve(kernels.size());
  for (const auto& k : kernels) {
    KernelMetaEntry e;
    e.name = static_cast<std::string>(k.name);
    for (const DLDataType& dt : k.arg_types) e.arg_types.push_back(dt);
    for (const ffi::String& t : k.launch_param_tags) {
      e.launch_param_tags.push_back(static_cast<std::string>(t));
    }
    for (const ffi::String& t : k.arg_extra_tags) {
      e.arg_extra_tags.push_back(static_cast<std::string>(t));
    }
    entries.push_back(std::move(e));
  }
  auto obj = ffi::make_object<TLCUDAModuleObj>(std::move(code), std::move(fmt),
                                               std::move(entries), std::move(source));
  return ffi::Module(std::move(obj));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef().def("ffi.Module.load_from_bytes.tl_cuda", TLCUDAModuleLoadFromBytes);
}

}  // namespace tl
}  // namespace tvm
