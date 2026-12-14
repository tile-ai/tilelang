/*!
 * \file rocm/codegen/rt_mod_hip.cc
 * \brief HIP/ROCm runtime module builder for TileLang on external apache/tvm-tirx.
 */
#include "codegen_hip.h"

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/ir/module.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backend/common/codegen/codegen_utils.h"
#include "config.h"
#include "rocm/runtime_module.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace codegen {

using namespace ffi;

namespace {

constexpr const char *kUseDynamicSharedMemoryTag = "tirx.use_dyn_shared_memory";
constexpr const char *kUseCooperativeLaunchTag = "tirx.use_cooperative_launch";

bool IsCooperativeTag(const ffi::String &tag) {
  return tag == kUseCooperativeLaunchTag || tag == "use_cooperative_launch";
}

std::vector<tl::TLKernelMeta> ExtractFuncInfo(const IRModule &mod) {
  std::vector<tl::TLKernelMeta> kernels;

  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "Can only lower IR Module with tirx::Functions";
    auto f = base_func.as_or_throw<tirx::Function>();

    tl::TLKernelMeta meta;
    meta.name = ffi::String(GetDeviceGlobalSymbol(gvar, f));

    for (const Var &param : f->params) {
      Type pty = param->ty;
      if (const auto *tensor_ty = pty.as<tirx::TensorTypeObj>()) {
        pty = tensor_ty->DataPtrType();
      }
      if (const auto *prim = pty.as<PrimTypeObj>()) {
        meta.arg_types.push_back(prim->dtype);
      } else {
        meta.arg_types.push_back(DLDataType{kDLOpaqueHandle, 64, 1});
      }
      meta.arg_extra_tags.push_back(ffi::String(""));
    }

    bool has_coop = f->HasNonzeroAttr("use_cooperative_groups");
    if (has_coop) {
      meta.launch_param_tags.push_back(ffi::String(kUseCooperativeLaunchTag));
    }
    if (auto opt = f->GetAttr(tirx::attr::kKernelLaunchParams)) {
      for (const ffi::String &tag : opt.value()) {
        if (IsCooperativeTag(tag)) {
          if (!has_coop) {
            meta.launch_param_tags.push_back(
                ffi::String(kUseCooperativeLaunchTag));
            has_coop = true;
          }
          continue;
        }
        meta.launch_param_tags.push_back(tag);
      }
    } else {
      CollectFallbackLaunchTags(f->body, &meta.launch_param_tags,
                                kUseDynamicSharedMemoryTag);
    }

    kernels.push_back(std::move(meta));
  }
  return kernels;
}

std::string GenerateHIPSource(const IRModule &mod, const Target &target) {
  bool output_ssa = false;
  CodeGenTileLangHIP cg;
  cg.Init(output_ssa);
  cg.SetTarget(target);
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());

  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "CodeGenTileLangHIP: Can only take tirx::Function";
    auto f = base_func.as_or_throw<tirx::Function>();
    auto calling_conv = f->GetAttr(tvm::attr::kCallingConv);
    ICHECK(calling_conv.has_value() &&
           calling_conv.value() == CallingConv::kDeviceKernelLaunch)
        << "CodeGenTileLangHIP: Expect CallingConv::kDeviceKernelLaunch on "
        << gvar->name_hint;
    cg.AddFunction(gvar, f);
  }

  std::string code = cg.Finish();
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_hip_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }
  return code;
}

} // namespace

ffi::Module BuildTileLangHIP(IRModule mod, Target target) {
  std::string code = GenerateHIPSource(mod, target);
  std::string fmt = "ptx";
  std::string ptx;

  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_hip_compile")) {
    tvm::transform::PassContext pass_ctx =
        tvm::transform::PassContext::Current();
    ptx = (*f)(code, target, pass_ctx->config).cast<std::string>();
    if (!ptx.empty() && ptx[0] != '/') {
      fmt = "hsaco";
    }
  } else {
    ICHECK(false) << "tilelang_callback_hip_compile is not set";
  }

  ffi::Map<ffi::String, ffi::String> source_map;
  source_map.Set(ffi::String("hip"), ffi::String(code));
  return tl::CreateTLROCmModule(ffi::Bytes(ptx.data(), ptx.size()),
                                ffi::String(fmt), ExtractFuncInfo(mod),
                                std::move(source_map));
}

ffi::Module BuildTileLangHIPWithoutCompile(IRModule mod, Target target) {
  std::string code = GenerateHIPSource(mod, target);
  return tl::codegen::SourceModuleCreate(std::move(code), "hip");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef()
      .def("target.build.tilelang_hip", BuildTileLangHIP)
      .def("target.build.tilelang_hip_without_compile",
           BuildTileLangHIPWithoutCompile);
}

} // namespace codegen
} // namespace tvm
