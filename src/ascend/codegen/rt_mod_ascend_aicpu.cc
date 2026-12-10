/*!
 * \file ascend/codegen/rt_mod_ascend_aicpu.cc
 * \brief AI CPU source-module and compiled runtime-module construction.
 */
#include "ascend/runtime/ascend_aicpu_arg_pack.h"
#include "codegen_ascend_aicpu.h"
#include "config.h"
#include "runtime/metadata.h"
#include "support/check.h"

#include <string>
#include <utility>

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>

namespace tvm {

// Defined in src/ascend/runtime/ascend_aicpu_module.cc.
namespace ascend {
ffi::Module
AicpuModuleCreate(ffi::Bytes binary, ffi::String fmt,
                  ffi::Map<ffi::String, runtime::FunctionInfo> functions,
                  ffi::String source);
} // namespace ascend

namespace codegen {
namespace {

PrimFunc GetAscendAicpuKernel(const IRModule &mod) {
  ICHECK_EQ(mod->functions.size(), 1U)
      << "ascend_aicpu supports one metadata kernel per module";
  const auto &function = (*mod->functions.begin()).second;
  ICHECK(function->IsInstance<PrimFuncNode>())
      << "CodeGenTileLangAscendAicpu: Can only take PrimFunc";
  auto kernel = Downcast<PrimFunc>(function);
  ICHECK(kernel->GetAttr<Integer>(tvm::attr::kCallingConv) ==
         CallingConv::kDeviceKernelLaunch)
      << "CodeGenTileLangAscendAicpu: Function must have "
         "calling_conv=kDeviceKernelLaunch";
  return kernel;
}

std::string AscendAicpuCodeGen(const IRModule &mod) {
  PrimFunc kernel = GetAscendAicpuKernel(mod);
  CodeGenTileLangAscendAicpu cg;
  cg.Initialize();
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());
  cg.AddFunction((*mod->functions.begin()).first, kernel);
  return cg.Finish();
}

ffi::Map<ffi::String, runtime::FunctionInfo>
ExtractAscendAicpuFuncInfo(const IRModule &mod) {
  PrimFunc kernel = GetAscendAicpuKernel(mod);
  ffi::Array<DLDataType> arg_types;
  for (const Var &param : kernel->params) {
    // Preserve scalar dtypes for the shared ACL Host parameter layout.
    arg_types.push_back(param.dtype());
  }
  auto launch_tags =
      kernel->GetAttr<ffi::Array<ffi::String>>(tirx::attr::kKernelLaunchParams)
          .value_or(ffi::Array<ffi::String>{});
  auto symbol = kernel->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol).value();
  ffi::Map<ffi::String, runtime::FunctionInfo> functions;
  functions.Set(symbol,
                runtime::FunctionInfo(symbol, arg_types, launch_tags, {}));
  return functions;
}

} // namespace

ffi::Module BuildTileLangAscendAicpu(IRModule mod, Target target) {
  std::string code = AscendAicpuCodeGen(mod);
  auto functions = ExtractAscendAicpuFuncInfo(mod);
  auto callback = ffi::Function::GetGlobal("tilelang_callback_aicpu_compile");
  ICHECK(callback.has_value()) << "AI CPU compiler callback is not registered";
  auto pass_ctx = tvm::transform::PassContext::Current();
  std::string blob = (*callback)(code,
                                 static_cast<int64_t>(
                                     ascend::MakeAicpuArgPackPlan(
                                         (*functions.begin()).second->arg_types,
                                         "tl_aicpu_kernel_entry")
                                         .buffer_size),
                                 target, pass_ctx->config)
                         .cast<std::string>();
  return ascend::AicpuModuleCreate(ffi::Bytes(blob.data(), blob.size()),
                                   ffi::String("aibin"), std::move(functions),
                                   ffi::String(code));
}

ffi::Module BuildTileLangAscendAicpuWithoutCompile(IRModule mod,
                                                   Target target) {
  std::string code = AscendAicpuCodeGen(mod);
  return CSourceModuleCreate(code, "aicpu", ffi::Array<ffi::String>{});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.tilelang_ascend_aicpu", BuildTileLangAscendAicpu)
      .def("target.build.tilelang_ascend_aicpu_without_compile",
           BuildTileLangAscendAicpuWithoutCompile);
}

} // namespace codegen
} // namespace tvm
