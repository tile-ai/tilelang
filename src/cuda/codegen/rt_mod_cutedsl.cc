/*!
 * \file cuda/codegen/rt_mod_cutedsl.cc
 * \brief CuTeDSL device module builder (source-only) for TileLang on tvm-tirx.
 */
#include "codegen_cutedsl.h"

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/ir/module.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>

#include <string>
#include <utility>

#include "backend/common/codegen/codegen_source_base.h"
#include "support/check.h"

namespace tvm {
namespace codegen {

ffi::Module BuildTileLangCuTeDSLWithoutCompile(IRModule mod, Target target) {
  CodeGenTileLangCuTeDSL cg;

  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "CodeGenTileLangCuTeDSL: Can only take tirx::Function";
    auto f = base_func.as_or_throw<tirx::Function>();
    auto calling_conv = f->GetAttr(tvm::attr::kCallingConv);
    ICHECK(calling_conv.has_value() &&
           calling_conv.value() == CallingConv::kDeviceKernelLaunch)
        << "CodeGenTileLangCuTeDSL: Expect CallingConv::kDeviceKernelLaunch on "
        << gvar->name_hint;
    cg.AddFunction(gvar, f);
  }

  std::string code = cg.Finish();
  if (const auto f =
          ffi::Function::GetGlobal("tilelang_callback_cutedsl_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }
  return tl::codegen::SourceModuleCreate(std::move(code), "cuda");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef().def("target.build.tilelang_cutedsl_without_compile",
                        BuildTileLangCuTeDSLWithoutCompile);
}

}  // namespace codegen
}  // namespace tvm
