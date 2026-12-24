/**
 * \file nvrtc.cc
 * \brief NVRTC stub library for lazy loading libnvrtc.so at runtime.
 *
 * Motivation
 * ----------
 * Similar to cudart, the primary purpose is to resolve SONAME mismatches,
 * allowing a single build to work across different CUDA versions. This is
 * achieved by reusing the NVRTC library already loaded by frameworks like
 * PyTorch.
 *
 * This stub exports a minimal set of NVRTC C API entrypoints used by
 * TVM/TileLang. The actual libnvrtc is loaded lazily via dlopen() on first API
 * call, and symbols are resolved via dlsym().
 */

#include "dynlib.h"
#include <nvrtc.h>

#include <atomic>
#include <mutex>
#include <stddef.h>

#include <string>

#if defined(_WIN32) || defined(__CYGWIN__)
#define TILELANG_NVRTC_STUB_API
#else
#define TILELANG_NVRTC_STUB_API __attribute__((visibility("default")))
#endif

namespace {

#ifndef TILELANG_CUDA_TOOLKIT_VERSION_MAJOR
#error "TILELANG_CUDA_TOOLKIT_VERSION_MAJOR is not defined by the build system."
#endif
#ifndef TILELANG_CUDA_TOOLKIT_VERSION_MINOR
#error "TILELANG_CUDA_TOOLKIT_VERSION_MINOR is not defined by the build system."
#endif

constexpr int kCudaToolkitMajor = TILELANG_CUDA_TOOLKIT_VERSION_MAJOR;
constexpr int kCudaToolkitMinor = TILELANG_CUDA_TOOLKIT_VERSION_MINOR;

#if defined(_WIN32) && !defined(__CYGWIN__)
std::string CurrentNvrtcLibraryName() {
  constexpr int major = kCudaToolkitMajor;
  constexpr int minor = kCudaToolkitMinor;
  if constexpr (major > 11) {
    return "nvrtc64_" + std::to_string(major) + "0_0.dll";
  } else if constexpr (major == 11) {
    constexpr int abi_minor = minor >= 3 ? 2 : minor;
    return "nvrtc64_11" + std::to_string(abi_minor) + "_0.dll";
  }
  return std::string();
}
#else
std::string CurrentNvrtcLibraryName() {
  constexpr int major = kCudaToolkitMajor;
  constexpr int minor = kCudaToolkitMinor;
  if constexpr (major > 11) {
    return "libnvrtc.so." + std::to_string(major);
  } else if constexpr (major == 11) {
    constexpr int abi_minor = minor >= 3 ? 2 : minor;
    return "libnvrtc.so.11." + std::to_string(abi_minor);
  }
  return std::string();
}
#endif

// Internal-linkage anchor used to identify this stub's own loaded module
// without taking addresses of GOT-interposable extern "C" symbols.
const int kStubModuleAnchor = 0;

bool IsSelfSymbol(const void *sym) {
  if (sym == nullptr) {
    return false;
  }
  static void *self_base =
      tvm::tl::stubs::dynlib_module_base_from_address(&kStubModuleAnchor);
  if (self_base == nullptr) {
    return false;
  }
  return tvm::tl::stubs::dynlib_module_base_from_address(sym) == self_base;
}

template <typename T> T GetSymbol(void *handle, const char *name) {
  void *sym = tvm::tl::stubs::dynlib_sym(handle, name);
  if (IsSelfSymbol(sym)) {
    return nullptr;
  }
  return reinterpret_cast<T>(sym);
}

struct NVRTCAPI {
  decltype(&::nvrtcGetErrorString) nvrtcGetErrorString_{nullptr};
  decltype(&::nvrtcVersion) nvrtcVersion_{nullptr};
  decltype(&::nvrtcCreateProgram) nvrtcCreateProgram_{nullptr};
  decltype(&::nvrtcDestroyProgram) nvrtcDestroyProgram_{nullptr};
  decltype(&::nvrtcCompileProgram) nvrtcCompileProgram_{nullptr};
  decltype(&::nvrtcGetPTXSize) nvrtcGetPTXSize_{nullptr};
  decltype(&::nvrtcGetPTX) nvrtcGetPTX_{nullptr};
  decltype(&::nvrtcGetProgramLogSize) nvrtcGetProgramLogSize_{nullptr};
  decltype(&::nvrtcGetProgramLog) nvrtcGetProgramLog_{nullptr};
};

bool TryPopulateNVRTCAPI(void *handle, NVRTCAPI *out_api) {
  NVRTCAPI api{};
#define LOOKUP_REQUIRED(name)                                                  \
  api.name##_ = GetSymbol<decltype(api.name##_)>(handle, #name);               \
  if (api.name##_ == nullptr) {                                                \
    return false;                                                              \
  }

  LOOKUP_REQUIRED(nvrtcGetErrorString)
  LOOKUP_REQUIRED(nvrtcVersion)
  LOOKUP_REQUIRED(nvrtcCreateProgram)
  LOOKUP_REQUIRED(nvrtcDestroyProgram)
  LOOKUP_REQUIRED(nvrtcCompileProgram)
  LOOKUP_REQUIRED(nvrtcGetPTXSize)
  LOOKUP_REQUIRED(nvrtcGetPTX)
  LOOKUP_REQUIRED(nvrtcGetProgramLogSize)
  LOOKUP_REQUIRED(nvrtcGetProgramLog)

#undef LOOKUP_REQUIRED

  *out_api = api;
  return true;
}

bool TryLoadNVRTCAPI(void **out_handle, NVRTCAPI *out_api) {
  auto validate = [out_api](void *candidate) {
    return TryPopulateNVRTCAPI(candidate, out_api);
  };

#if defined(_WIN32) && !defined(__CYGWIN__)
  if (tvm::tl::stubs::dynlib_find_loaded_by_basename_prefix_if(
          "nvrtc64_", "nvrtcVersion", nullptr, validate, out_handle)) {
    return true;
  }

  if (tvm::tl::stubs::dynlib_open_first_if(
          {CurrentNvrtcLibraryName()}, "nvrtcVersion", validate, out_handle)) {
    return true;
  }

  if (tvm::tl::stubs::dynlib_open_matching_if("nvrtc64_*.dll", "nvrtcVersion",
                                              validate, out_handle)) {
    return true;
  }
#else
  if (tvm::tl::stubs::dynlib_find_loaded_by_basename_prefix_if(
          "libnvrtc.so", "nvrtcVersion", nullptr, validate, out_handle)) {
    return true;
  }
#endif

  // Check if symbols are already available (e.g. loaded by PyTorch).
  if (tvm::tl::stubs::dynlib_find_loaded_if("nvrtcVersion", nullptr, validate,
                                            out_handle)) {
    return true;
  }

#if !defined(_WIN32) || defined(__CYGWIN__)
  if (tvm::tl::stubs::dynlib_open_first_if(
          {CurrentNvrtcLibraryName(), "libnvrtc.so"}, "nvrtcVersion", validate,
          out_handle)) {
    return true;
  }

  if (tvm::tl::stubs::dynlib_open_matching_if("libnvrtc.so*", "nvrtcVersion",
                                              validate, out_handle)) {
    return true;
  }
#endif

  return false;
}

struct NVRTCState {
  std::atomic<bool> loaded{false};
  std::mutex mu;
  void *handle{nullptr};
  NVRTCAPI api{};
};

const NVRTCAPI *GetNVRTCAPI() {
  // Intentionally leaked process-lifetime singleton so static destructors
  // calling into the stub during process exit never lock a destroyed mutex.
  static auto &state = *new NVRTCState();
  if (state.loaded.load(std::memory_order_acquire)) {
    return &state.api;
  }
  std::lock_guard<std::mutex> lock(state.mu);
  // Retry loading until libnvrtc is resolved so an early probe before a
  // framework loads NVRTC does not permanently poison the stub.
  if (!state.loaded.load(std::memory_order_relaxed)) {
    void *handle = nullptr;
    NVRTCAPI api{};
    if (TryLoadNVRTCAPI(&handle, &api)) {
      state.handle = handle;
      state.api = api;
      state.loaded.store(true, std::memory_order_release);
      return &state.api;
    }
    static const NVRTCAPI kEmptyApi{};
    return &kEmptyApi;
  }
  return &state.api;
}

// Provide a stable error string even if libnvrtc cannot be loaded.
const char *FallbackNvrtcErrorString(nvrtcResult result) {
  switch (result) {
  case NVRTC_SUCCESS:
    return "NVRTC_SUCCESS";
  case NVRTC_ERROR_INTERNAL_ERROR:
    return "NVRTC_ERROR_INTERNAL_ERROR (NVRTC stub: libnvrtc not found)";
  default:
    return "NVRTC_ERROR (NVRTC stub: libnvrtc not found)";
  }
}

nvrtcResult MissingLibraryError() { return NVRTC_ERROR_INTERNAL_ERROR; }

} // namespace

extern "C" {

TILELANG_NVRTC_STUB_API const char *nvrtcGetErrorString(nvrtcResult result) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcGetErrorString_ != nullptr) {
    return api->nvrtcGetErrorString_(result);
  }
  return FallbackNvrtcErrorString(result);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcVersion(int *major, int *minor) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcVersion_ == nullptr) {
    if (major != nullptr) {
      *major = 0;
    }
    if (minor != nullptr) {
      *minor = 0;
    }
    return MissingLibraryError();
  }
  return api->nvrtcVersion_(major, minor);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcCreateProgram(
    nvrtcProgram *prog, const char *src, const char *name, int numHeaders,
    const char *const *headers, const char *const *includeNames) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcCreateProgram_ == nullptr) {
    if (prog != nullptr) {
      *prog = nullptr;
    }
    return MissingLibraryError();
  }
  return api->nvrtcCreateProgram_(prog, src, name, numHeaders, headers,
                                  includeNames);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcDestroyProgram(nvrtcProgram *prog) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcDestroyProgram_ == nullptr) {
    return MissingLibraryError();
  }
  return api->nvrtcDestroyProgram_(prog);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcCompileProgram(
    nvrtcProgram prog, int numOptions, const char *const *options) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcCompileProgram_ == nullptr) {
    return MissingLibraryError();
  }
  return api->nvrtcCompileProgram_(prog, numOptions, options);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcGetPTXSize(nvrtcProgram prog,
                                                    size_t *ptxSizeRet) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcGetPTXSize_ == nullptr) {
    if (ptxSizeRet != nullptr) {
      *ptxSizeRet = 0;
    }
    return MissingLibraryError();
  }
  return api->nvrtcGetPTXSize_(prog, ptxSizeRet);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcGetPTX(nvrtcProgram prog, char *ptx) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcGetPTX_ == nullptr) {
    return MissingLibraryError();
  }
  return api->nvrtcGetPTX_(prog, ptx);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram prog,
                                                           size_t *logSizeRet) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcGetProgramLogSize_ == nullptr) {
    if (logSizeRet != nullptr) {
      *logSizeRet = 0;
    }
    return MissingLibraryError();
  }
  return api->nvrtcGetProgramLogSize_(prog, logSizeRet);
}

TILELANG_NVRTC_STUB_API nvrtcResult nvrtcGetProgramLog(nvrtcProgram prog,
                                                       char *log) {
  auto *api = GetNVRTCAPI();
  if (api->nvrtcGetProgramLog_ == nullptr) {
    return MissingLibraryError();
  }
  return api->nvrtcGetProgramLog_(prog, log);
}

} // extern "C"
