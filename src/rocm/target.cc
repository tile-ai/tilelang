/*!
 * \file rocm/target.cc
 * \brief Target kind registration for TileLang's "hip" target.
 */

#include <dlpack/dlpack.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/target/target.h>
#include <tvm/target/target_kind.h>

#include <cctype>
#include <string>

namespace tvm {
namespace tl {
namespace rocm {
namespace {

std::string ExtractStringWithPrefix(const std::string &str,
                                    const std::string &prefix) {
  if (str.find(prefix) != 0) {
    return "";
  }
  std::size_t pos = prefix.length();
  if (pos >= str.length() ||
      !std::isdigit(static_cast<unsigned char>(str[pos]))) {
    return "";
  }
  while (pos < str.length() &&
         std::isxdigit(static_cast<unsigned char>(str[pos]))) {
    ++pos;
  }
  if (pos < str.length() && str[pos] != ':') {
    return "";
  }
  return str.substr(prefix.length(), pos - prefix.length());
}

void CheckOrSetAttr(ffi::Map<ffi::String, ffi::Any> *attrs,
                    const ffi::String &name, const ffi::String &value) {
  auto iter = attrs->find(name);
  if (iter == attrs->end()) {
    attrs->Set(name, value);
  } else {
    auto str = (*iter).second.try_cast<ffi::String>();
    TVM_FFI_CHECK(str && str.value() == value, ValueError)
        << "Expects \"" << name << "\" to be \"" << value
        << "\", but gets: " << (*iter).second;
  }
}

void SetWarpSizeFromArch(ffi::Map<ffi::String, ffi::Any> *target,
                         const std::string &arch) {
  if (target->count("thread_warp_size")) {
    return;
  }
  std::string ver = arch.rfind("gfx", 0) == 0 ? arch.substr(3) : arch;
  bool rdna = ver.rfind("10", 0) == 0 || ver.rfind("11", 0) == 0 ||
              ver.rfind("12", 0) == 0;
  target->Set("thread_warp_size", static_cast<int64_t>(rdna ? 32 : 64));
}

ffi::Map<ffi::String, ffi::Any>
UpdateHIPAttrs(ffi::Map<ffi::String, ffi::Any> target) {
  CheckOrSetAttr(&target, "mtriple", "amdgcn-amd-amdhsa-hcc");
  if (target.count("mcpu")) {
    ffi::String mcpu = target.at("mcpu").as_or_throw<ffi::String>();
    std::string arch = ExtractStringWithPrefix(mcpu, "gfx");
    TVM_FFI_CHECK(!arch.empty(), ValueError)
        << "HIP target gets an invalid GFX version: -mcpu=" << mcpu;
    SetWarpSizeFromArch(&target, arch);
  } else {
    auto f_get_rocm_arch = ffi::Function::GetGlobal("tl.rocm_get_arch");
    if (!f_get_rocm_arch) {
      f_get_rocm_arch = ffi::Function::GetGlobal("tvm_callback_rocm_get_arch");
    }
    if (f_get_rocm_arch) {
      std::string arch = (*f_get_rocm_arch)().cast<std::string>();
      if (!arch.empty()) {
        target.Set("mcpu", ffi::String(arch));
        SetWarpSizeFromArch(&target, arch);
      }
    }
  }
  return target;
}

} // namespace
} // namespace rocm
} // namespace tl
} // namespace tvm

TVM_FFI_STATIC_INIT_BLOCK() {
  using namespace tvm;
  using namespace tvm::tl::rocm;
  namespace refl = tvm::ffi::reflection;

  TargetKindDef("hip")
      .set_default_device_type(kDLROCM)
      .def_option<ffi::String>("mcpu")
      .def_option<ffi::String>("mtriple")
      .def_option<ffi::Array<ffi::String>>("mattr")
      .def_option<int64_t>("max_num_threads", refl::DefaultValue(256))
      .def_option<int64_t>("max_threads_per_block", refl::DefaultValue(256))
      .def_option<int64_t>("max_shared_memory_per_block",
                           refl::DefaultValue(65536))
      .def_option<int64_t>("thread_warp_size")
      .set_default_keys({"hip", "rocm", "gpu"})
      .set_target_canonicalizer(UpdateHIPAttrs);
}
