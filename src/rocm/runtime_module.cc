/*!
 * \file rocm/runtime_module.cc
 * \brief Stubbed ROCm runtime Module implementation for TileLang (Option B).
 */
#include "rocm/runtime_module.h"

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

#include "rocm/stubs/hip.h"
#include "support/check.h"

namespace tvm {
namespace tl {

namespace {

static constexpr int kMaxNumGPUs = 32;

#define TL_HIP_CALL(x)                                                     \
  do {                                                                     \
    hipError_t err = (x);                                                  \
    if (err != hipSuccess && err != hipErrorDeinitialized) {               \
      const char* err_name = hipGetErrorName(err);                         \
      const char* err_str = hipGetErrorString(err);                        \
      TVM_FFI_THROW(InternalError)                                         \
          << #x " failed with error: " << (err_name ? err_name : "unknown") \
          << " - " << (err_str ? err_str : "");                            \
    }                                                                      \
  } while (0)

struct LaunchConfig {
  uint32_t grid_x{1}, grid_y{1}, grid_z{1};
  uint32_t block_x{1}, block_y{1}, block_z{1};
  uint32_t dyn_smem_bytes{0};
  bool use_cooperative{false};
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

inline uint16_t DoubleToFloat16(double d) {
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
  int exp = static_cast<int>(exp_bits) - 1008;  // 1023 -> 15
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
  uint16_t res = static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) |
                                       static_cast<uint16_t>((sig >> 42) & 0x3FFu));
  if (rem > round_bit || (rem == round_bit && lsb != 0)) {
    ++res;
  }
  return res;
}

inline uint16_t DoubleToBFloat16(double d) {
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
  int exp = static_cast<int>(exp_bits) - 896;  // 1023 -> 127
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
  uint16_t res = static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 7) |
                                       static_cast<uint16_t>((sig >> 45) & 0x7Fu));
  if (rem > round_bit || (rem == round_bit && lsb != 0)) {
    ++res;
  }
  return res;
}

class TLROCmModuleObj : public ffi::ModuleObj {
 public:
  TLROCmModuleObj(ffi::Bytes code, ffi::String fmt, std::vector<KernelMetaEntry> kernels,
                  ffi::Map<ffi::String, ffi::String> source)
      : code_(std::move(code)), fmt_(std::move(fmt)), source_(std::move(source)) {
    std::fill(modules_.begin(), modules_.end(), nullptr);
    for (auto& k : kernels) {
      kernels_[k.name] = std::move(k);
    }
  }

  ~TLROCmModuleObj() {
    if (!hip::HIPDriverAPI::is_available()) return;
    int prev_dev = -1;
    hipError_t get_err = hipGetDevice(&prev_dev);
    for (size_t i = 0; i < modules_.size(); ++i) {
      if (modules_[i] != nullptr) {
        hipError_t set_err = hipSetDevice(static_cast<int>(i));
        if (set_err != hipSuccess && set_err != hipErrorDeinitialized) continue;
        (void)hipModuleUnload(modules_[i]);
      }
    }
    if (get_err == hipSuccess) {
      (void)hipSetDevice(prev_dev);
    }
  }

  const char* kind() const final { return "tl_rocm"; }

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
      if (auto it = source_.find("hip"); it != source_.end()) {
        return (*it).second;
      }
      if (fmt_ == "hsaco" || fmt_ == "hip" || fmt_ == "ptx") {
        return ffi::String(code_.data(), code_.size());
      }
    }
    return ffi::String();
  }

  hipFunction_t GetFunc(int device_id, const std::string& func_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    TL_HIP_CALL(hipSetDevice(device_id));
    if (modules_[device_id] == nullptr) {
      TL_HIP_CALL(hipModuleLoadData(&(modules_[device_id]), code_.data()));
    }
    hipFunction_t func = nullptr;
    hipError_t result = hipModuleGetFunction(&func, modules_[device_id], func_name.c_str());
    if (result != hipSuccess) {
      const char* err_name = hipGetErrorName(result);
      const char* err_str = hipGetErrorString(result);
      TVM_FFI_THROW(InternalError)
          << "hipModuleGetFunction " << func_name << " failed with error: "
          << (err_name ? err_name : "unknown") << " - " << (err_str ? err_str : "");
    }
    return func;
  }

 private:
  ffi::Bytes code_;
  ffi::String fmt_;
  ffi::Map<ffi::String, ffi::String> source_;
  std::unordered_map<std::string, KernelMetaEntry> kernels_;
  std::array<hipModule_t, kMaxNumGPUs> modules_;
  std::mutex mutex_;
};

class TLROCmWrappedFunc {
 public:
  TLROCmWrappedFunc(TLROCmModuleObj* mod, ffi::ObjectPtr<ffi::Object> keep_alive,
                    KernelMetaEntry meta)
      : mod_(mod), keep_alive_(std::move(keep_alive)), meta_(std::move(meta)) {
    funcs_ = std::make_shared<std::array<hipFunction_t, kMaxNumGPUs>>();
    funcs_->fill(nullptr);
    func_mutex_ = std::make_shared<std::mutex>();
  }

  void operator()(ffi::PackedArgs args, ffi::Any* rv) const {
    const size_t n_kernel_args = meta_.arg_types.size();
    const size_t n_tags = meta_.launch_param_tags.size();
    TVM_FFI_CHECK_GE(static_cast<size_t>(args.size()), n_kernel_args, ValueError)
        << meta_.name << ": expected at least " << n_kernel_args << " kernel args, got "
        << args.size();

    // Parse launch parameter tags following the kernel arguments.
    LaunchConfig cfg;
    size_t arg_cursor = n_kernel_args;
    for (size_t i = 0; i < n_tags; ++i) {
      const std::string& tag = meta_.launch_param_tags[i];
      if (tag == "tirx.use_cooperative_launch" || tag == "use_cooperative_launch") {
        cfg.use_cooperative = true;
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
      } else if (tag == "tirx.use_dyn_shared_memory" || tag == "use_dyn_shared_memory") {
        cfg.dyn_smem_bytes = v > 0 ? static_cast<uint32_t>(v) : 0U;
      }
    }

    // Pack kernel arguments both as naturally-aligned contiguous bytes (for
    // hipModuleLaunchKernel extra[]) and as kernelParams[] (for
    // hipModuleLaunchCooperativeKernel).
    std::vector<uint8_t> packed_buf;
    packed_buf.reserve(n_kernel_args * sizeof(uint64_t));
    std::vector<uint64_t> scalar_storage(n_kernel_args, 0);
    std::vector<void*> void_args(n_kernel_args, nullptr);

    auto append_aligned = [&](size_t align, const void* src, size_t nbytes) {
      size_t cur = packed_buf.size();
      size_t aligned = (cur + align - 1) & ~(align - 1);
      if (aligned > cur) {
        packed_buf.resize(aligned, 0);
      }
      size_t offset = packed_buf.size();
      packed_buf.resize(offset + nbytes);
      std::memcpy(packed_buf.data() + offset, src, nbytes);
    };

    for (size_t i = 0; i < n_kernel_args; ++i) {
      const DLDataType& dt = meta_.arg_types[i];
      if (dt.code == kDLOpaqueHandle) {
        void* ptr = nullptr;
        if (auto opt_tensor = args[static_cast<int>(i)].try_cast<DLTensor*>()) {
          ptr = opt_tensor.value()->data;
        } else {
          ptr = args[static_cast<int>(i)].cast<void*>();
        }
        std::memcpy(&scalar_storage[i], &ptr, sizeof(void*));
        void_args[i] = &scalar_storage[i];
        append_aligned(alignof(void*), &ptr, sizeof(void*));
      } else if (dt.code == kDLBool) {
        int64_t val = args[static_cast<int>(i)].cast<int64_t>();
        uint8_t bval = (val != 0) ? 1 : 0;
        std::memcpy(&scalar_storage[i], &bval, sizeof(uint8_t));
        void_args[i] = &scalar_storage[i];
        append_aligned(1, &bval, sizeof(uint8_t));
      } else if (dt.code == kDLInt || dt.code == kDLUInt) {
        int64_t val = args[static_cast<int>(i)].cast<int64_t>();
        std::memcpy(&scalar_storage[i], &val, sizeof(int64_t));
        void_args[i] = &scalar_storage[i];
        if (dt.bits == 64) {
          append_aligned(8, &val, sizeof(int64_t));
        } else if (dt.bits == 16) {
          int16_t v16 = static_cast<int16_t>(val);
          append_aligned(2, &v16, sizeof(int16_t));
        } else if (dt.bits == 8) {
          int8_t v8 = static_cast<int8_t>(val);
          append_aligned(1, &v8, sizeof(int8_t));
        } else {
          int32_t v32 = static_cast<int32_t>(val);
          append_aligned(4, &v32, sizeof(int32_t));
        }
      } else if (dt.code == kDLFloat) {
        double dval = args[static_cast<int>(i)].cast<double>();
        if (dt.bits == 64) {
          std::memcpy(&scalar_storage[i], &dval, sizeof(double));
          append_aligned(8, &dval, sizeof(double));
        } else if (dt.bits == 16) {
          uint16_t hval = DoubleToFloat16(dval);
          std::memcpy(&scalar_storage[i], &hval, sizeof(uint16_t));
          append_aligned(2, &hval, sizeof(uint16_t));
        } else {
          float fval = static_cast<float>(dval);
          std::memcpy(&scalar_storage[i], &fval, sizeof(float));
          append_aligned(4, &fval, sizeof(float));
        }
        void_args[i] = &scalar_storage[i];
      } else if (dt.code == kDLBfloat) {
        TVM_FFI_CHECK_EQ(dt.bits, 16, ValueError)
            << meta_.name << ": unsupported bfloat bit width " << static_cast<int>(dt.bits);
        double dval = args[static_cast<int>(i)].cast<double>();
        uint16_t bfval = DoubleToBFloat16(dval);
        std::memcpy(&scalar_storage[i], &bfval, sizeof(uint16_t));
        append_aligned(2, &bfval, sizeof(uint16_t));
        void_args[i] = &scalar_storage[i];
      } else {
        int64_t val = args[static_cast<int>(i)].cast<int64_t>();
        std::memcpy(&scalar_storage[i], &val, sizeof(int64_t));
        void_args[i] = &scalar_storage[i];
        append_aligned(8, &val, sizeof(int64_t));
      }
    }

    int device_id = 0;
    TL_HIP_CALL(hipGetDevice(&device_id));
    TVM_FFI_CHECK_GE(device_id, 0, ValueError);
    TVM_FFI_CHECK_LT(device_id, kMaxNumGPUs, ValueError);
    TL_HIP_CALL(hipSetDevice(device_id));

    hipFunction_t func = (*funcs_)[device_id];
    if (func == nullptr) {
      std::lock_guard<std::mutex> lock(*func_mutex_);
      func = (*funcs_)[device_id];
      if (func == nullptr) {
        func = mod_->GetFunc(device_id, meta_.name);
        (*funcs_)[device_id] = func;
      }
    }

    hipStream_t strm = static_cast<hipStream_t>(TVMFFIEnvGetStream(kDLROCM, device_id));

    hipError_t result = hipSuccess;
    if (cfg.use_cooperative) {
      result = hipModuleLaunchCooperativeKernel(
          func, cfg.grid_x, cfg.grid_y, cfg.grid_z, cfg.block_x, cfg.block_y, cfg.block_z,
          cfg.dyn_smem_bytes, strm, void_args.empty() ? nullptr : void_args.data());
    } else {
      size_t packed_nbytes = packed_buf.size();
      void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                        packed_buf.empty() ? nullptr : packed_buf.data(),
                        HIP_LAUNCH_PARAM_BUFFER_SIZE, &packed_nbytes, HIP_LAUNCH_PARAM_END};
      result = hipModuleLaunchKernel(func, cfg.grid_x, cfg.grid_y, cfg.grid_z, cfg.block_x,
                                     cfg.block_y, cfg.block_z, cfg.dyn_smem_bytes, strm, nullptr,
                                     reinterpret_cast<void**>(&config));
    }

    if (result != hipSuccess && result != hipErrorDeinitialized) {
      const char* err_name = hipGetErrorName(result);
      const char* err_str = hipGetErrorString(result);
      std::ostringstream os;
      os << "HIP Launch Error: " << (err_name ? err_name : "unknown") << " - "
         << (err_str ? err_str : "") << "\n"
         << " grid=(" << cfg.grid_x << "," << cfg.grid_y << "," << cfg.grid_z << "), block=("
         << cfg.block_x << "," << cfg.block_y << "," << cfg.block_z << "), smem="
         << cfg.dyn_smem_bytes << "\n";
      ffi::String src = mod_->InspectSource("");
      if (!src.empty()) {
        os << "// func_name=" << meta_.name << "\n" << src;
      }
      TVM_FFI_THROW(InternalError) << os.str();
    }

    if (result == hipSuccess) {
      hipError_t last_err = hipPeekAtLastError();
      if (last_err != hipSuccess) {
        const char* err_name = hipGetErrorName(last_err);
        const char* err_str = hipGetErrorString(last_err);
        (void)hipGetLastError();
        TVM_FFI_THROW(InternalError)
            << meta_.name << ": " << (err_name ? err_name : "unknown") << " - "
            << (err_str ? err_str : "");
      }
    }
  }

 private:
  TLROCmModuleObj* mod_;
  ffi::ObjectPtr<ffi::Object> keep_alive_;
  KernelMetaEntry meta_;
  std::shared_ptr<std::array<hipFunction_t, kMaxNumGPUs>> funcs_;
  std::shared_ptr<std::mutex> func_mutex_;
};

ffi::Optional<ffi::Function> TLROCmModuleObj::GetFunction(const ffi::String& name) {
  auto it = kernels_.find(static_cast<std::string>(name));
  if (it == kernels_.end()) {
    return std::nullopt;
  }
  ffi::ObjectPtr<ffi::Object> self_ptr = ffi::GetObjectPtr<ffi::Object>(this);
  TLROCmWrappedFunc wrapper(this, std::move(self_ptr), it->second);
  return ffi::Function::FromPacked(
      [wrapper = std::move(wrapper)](ffi::PackedArgs args, ffi::Any* rv) { wrapper(args, rv); });
}

ffi::Module TLROCmModuleLoadFromBytes(const ffi::Bytes& bytes) {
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
  auto obj = ffi::make_object<TLROCmModuleObj>(ffi::Bytes(std::move(code_str)),
                                               ffi::String(std::move(fmt_str)), std::move(kernels),
                                               ffi::Map<ffi::String, ffi::String>{});
  return ffi::Module(std::move(obj));
}

}  // namespace

ffi::Module CreateTLROCmModule(ffi::Bytes code, ffi::String fmt,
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
  auto obj = ffi::make_object<TLROCmModuleObj>(std::move(code), std::move(fmt),
                                               std::move(entries), std::move(source));
  return ffi::Module(std::move(obj));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef().def("ffi.Module.load_from_bytes.tl_rocm", TLROCmModuleLoadFromBytes);
}

}  // namespace tl
}  // namespace tvm
