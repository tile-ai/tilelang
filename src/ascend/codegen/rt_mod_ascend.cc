#include "codegen_ascend.h"
#include "config.h"

#include "ascend/runtime/ascend_module.h"
#include "support/check.h"
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/ir/module.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/type.h>

#include <utility>
#include <vector>

namespace tvm {
namespace codegen {

namespace {

std::string AscendCodeGen(IRModule mod) {
  bool output_ssa = false;
  CodeGenTileLangAscend cg;
  cg.Init(output_ssa);
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());

  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "CodeGenTileLangAscend: Can only take tirx::Function";
    auto f = base_func.as_or_throw<tirx::Function>();
    auto calling_conv = f->GetAttr(tvm::attr::kCallingConv);
    bool is_global_func =
        f->GetAttr(tvm::tirx::attr::kIsGlobalFunc).value_or(false);
    // For Ascend, we accept functions that are either:
    // 1. Device kernel launches (calling_conv == kDeviceKernelLaunch), or
    // 2. Global functions called via call_extern (is_global_func == true)
    ICHECK((calling_conv.has_value() &&
            calling_conv.value() == CallingConv::kDeviceKernelLaunch) ||
           is_global_func)
        << "CodeGenTileLangAscend: Function must have "
           "calling_conv=kDeviceKernelLaunch "
        << "or be marked as a global function (tirx.is_global_func=True)";
    cg.AddFunction(gvar, f);
  }

  return cg.Finish();
}

} // namespace

// Build the per-kernel metadata table the runtime module needs to recover
// the launch grid (via LaunchParamConfig) and pack arguments. Mirrors the CUDA
// ExtractFuncInfo (src/cuda/codegen/rt_mod_cuda.cc) but only carries what the
// Ascend launch ABI uses: arg types + kernel launch params (thread extents).
// Shared with the PTO runtime module (rt_mod_pto.cc); declared in
// codegen_ascend.h.
std::vector<tl::TLKernelMeta> ExtractAscendFuncInfo(const IRModule &mod) {
  std::vector<tl::TLKernelMeta> kernels;
  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "ExtractAscendFuncInfo: Can only take tirx::Function";
    auto f = base_func.as_or_throw<tirx::Function>();
    // Only device kernels are launchable; skip call_extern globals.
    auto calling_conv = f->GetAttr(tvm::attr::kCallingConv);
    if (!(calling_conv.has_value() &&
          calling_conv.value() == CallingConv::kDeviceKernelLaunch)) {
      continue;
    }

    tl::TLKernelMeta meta;
    auto global_symbol = f->GetAttr(tvm::attr::kGlobalSymbol);
    meta.name =
        global_symbol.has_value() ? global_symbol.value() : gvar->name_hint;

    for (const Var &param : f->params) {
      Type pty = param->ty;
      if (pty.as<tirx::TensorTypeObj>() || pty.as<PtrTypeObj>()) {
        meta.arg_types.push_back(DLDataType{kDLOpaqueHandle, 64, 1});
      } else if (const auto *prim = pty.as<PrimTypeObj>()) {
        DLDataType dt = prim->dtype;
        if (dt.code == kDLBool) {
          dt = PrimType::Int(32)->dtype;
        }
        meta.arg_types.push_back(dt);
      } else {
        meta.arg_types.push_back(DLDataType{kDLOpaqueHandle, 64, 1});
      }
      meta.arg_extra_tags.push_back(ffi::String(""));
    }
    if (auto opt = f->GetAttr(tirx::attr::kKernelLaunchParams)) {
      for (const auto &tag : opt.value()) {
        meta.launch_param_tags.push_back(tag);
      }
    }

    kernels.push_back(std::move(meta));
  }
  return kernels;
}

ffi::Module BuildTileLangAscend(IRModule mod, Target target) {
  std::string code = AscendCodeGen(mod);

  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_ascend_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }

  std::string aibin;
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_ascend_compile")) {
    tvm::transform::PassContext pass_ctx =
        tvm::transform::PassContext::Current();
    aibin = (*f)(code, target, pass_ctx->config).cast<std::string>();
  } else {
    ICHECK(false) << "tilelang_callback_ascend_compile is not registered";
  }

  ffi::Map<ffi::String, ffi::String> source_map;
  source_map.Set("asc", ffi::String(code));
  return ascend::AscendModuleCreate(
      ffi::Bytes(aibin.data(), aibin.size()), ffi::String("aibin"),
      ExtractAscendFuncInfo(mod), std::move(source_map));
}

ffi::Module BuildTileLangAscendWithoutCompile(IRModule mod, Target target) {
  std::string code = AscendCodeGen(mod);
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_ascend_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }
  // Source-only module used by the cython adapter / inspect_source. The cython
  // path compiles host+device together with bisheng, so no runnable module is
  // needed here.
  return tl::codegen::CSourceModuleCreate(code, "asc",
                                          ffi::Array<ffi::String>());
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.ascend", BuildTileLangAscend)
      .def("target.build.tilelang_ascend", BuildTileLangAscend)
      .def("target.build.tilelang_ascend_without_compile",
           BuildTileLangAscendWithoutCompile);
}

} // namespace codegen
} // namespace tvm
