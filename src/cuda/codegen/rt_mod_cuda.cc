/*!
 * \file cuda/codegen/rt_mod_cuda.cc
 * \brief CUDA runtime module builder for TileLang on external apache/tvm-tirx.
 */
#include "codegen_cuda.h"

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
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backend/common/codegen/codegen_utils.h"
#include "config.h"
#include "cuda/runtime_module.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"

namespace tvm {
namespace codegen {

using namespace ffi;

namespace {

constexpr uint8_t kDLGridConstantCode = 128;
constexpr const char* kUseDynamicSharedMemoryTag = "tirx.use_dyn_shared_memory";
constexpr const char* kUseCooperativeLaunchTag = "tirx.use_cooperative_launch";
constexpr const char* kUseProgramaticDependentLaunchTag = "tirx.use_programatic_dependent_launch";
// Accept the misspelled variant emitted by lower_device_kernel_launch.cc as well.
constexpr const char* kUseProgramticDependentLaunchAlias = "tirx.use_programtic_dependent_launch";
constexpr const char* kClusterDimXTag = "clusterCtaIdx.x";
constexpr const char* kClusterDimYTag = "clusterCtaIdx.y";
constexpr const char* kClusterDimZTag = "clusterCtaIdx.z";

void ValidateUniqueDeviceGlobalSymbols(const IRModule& mod) {
  std::unordered_map<std::string, std::string> symbol_to_gvar;

  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "Can only lower IR Module with tirx::Functions";
    auto f = base_func.as_or_throw<tirx::Function>();
    std::string global_symbol = GetDeviceGlobalSymbol(gvar, f);

    auto [it, inserted] =
        symbol_to_gvar.emplace(global_symbol, static_cast<std::string>(gvar->name_hint));
    ICHECK(inserted)
        << "Duplicate CUDA kernel global_symbol `" << global_symbol
        << "` found on Functions `" << it->second << "` and `"
        << gvar->name_hint
        << "`. T.CUDASourceCodeKernel emits raw CUDA source without "
           "renaming, so CUDA entry names must be unique within the compiled "
           "module.";
  }
}

bool IsClusterTag(const ffi::String& tag) {
  return tag == kClusterDimXTag || tag == kClusterDimYTag || tag == kClusterDimZTag ||
         tag == "clusterIdx.x" || tag == "clusterIdx.y" || tag == "clusterIdx.z";
}

bool IsPDLTag(const ffi::String& tag) {
  return tag == kUseProgramaticDependentLaunchTag || tag == kUseProgramticDependentLaunchAlias ||
         tag == "use_programatic_dependent_launch";
}

bool IsCooperativeTag(const ffi::String& tag) {
  return tag == kUseCooperativeLaunchTag || tag == "use_cooperative_launch";
}

std::vector<tl::TLKernelMeta> ExtractFuncInfo(const IRModule& mod) {
  static const auto kGridConstantScope = runtime::MemoryScope::Get("grid_constant");
  std::vector<tl::TLKernelMeta> kernels;

  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "Can only lower IR Module with tirx::Functions";
    auto f = base_func.as_or_throw<tirx::Function>();

    tl::TLKernelMeta meta;
    meta.name = ffi::String(GetDeviceGlobalSymbol(gvar, f));

    for (const Var& param : f->params) {
      Type pty = param->ty;
      if (const auto* tensor_ty = pty.as<tirx::TensorTypeObj>()) {
        pty = tensor_ty->DataPtrType();
      }
      if (const auto* ptr = pty.as<PtrTypeObj>()) {
        if (ptr->scope == kGridConstantScope || ptr->element_type.as<tirx::TensorMapTypeObj>()) {
          meta.arg_types.push_back(DLDataType{kDLGridConstantCode, 64, 1});
          meta.arg_extra_tags.push_back(ffi::String("tensormap"));
          continue;
        }
        meta.arg_types.push_back(DLDataType{kDLOpaqueHandle, 64, 1});
        meta.arg_extra_tags.push_back(ffi::String(""));
      } else if (pty.as<tirx::TensorMapTypeObj>()) {
        meta.arg_types.push_back(DLDataType{kDLGridConstantCode, 64, 1});
        meta.arg_extra_tags.push_back(ffi::String("tensormap"));
      } else if (const auto* prim = pty.as<PrimTypeObj>()) {
        DLDataType dt = prim->dtype;
        if (dt.code == kDLBool) {
          dt = PrimType::Int(32)->dtype;
        }
        meta.arg_types.push_back(dt);
        meta.arg_extra_tags.push_back(ffi::String(""));
      } else {
        meta.arg_types.push_back(DLDataType{kDLOpaqueHandle, 64, 1});
        meta.arg_extra_tags.push_back(ffi::String(""));
      }
    }

    bool has_pdl = f->HasNonzeroAttr(tl::attr::kHasGridSync) ||
                   f->HasNonzeroAttr(tl::attr::kHasTriggerLaunch);
    bool has_coop = f->HasNonzeroAttr("use_cooperative_groups");
    bool has_cluster = f->attrs.defined() && f->attrs->dict.count("cluster_dims") != 0;

    if (has_pdl) {
      meta.launch_param_tags.push_back(ffi::String(kUseProgramaticDependentLaunchTag));
    }
    if (has_coop) {
      meta.launch_param_tags.push_back(ffi::String(kUseCooperativeLaunchTag));
    }
    if (has_cluster) {
      meta.launch_param_tags.push_back(ffi::String(kClusterDimXTag));
      meta.launch_param_tags.push_back(ffi::String(kClusterDimYTag));
      meta.launch_param_tags.push_back(ffi::String(kClusterDimZTag));
    }

    if (auto opt = f->GetAttr(tirx::attr::kKernelLaunchParams)) {
      for (const ffi::String& tag : opt.value()) {
        if (IsClusterTag(tag)) {
          if (!has_cluster) {
            meta.launch_param_tags.push_back(tag);
          }
          continue;
        }
        if (IsPDLTag(tag)) {
          if (!has_pdl) {
            meta.launch_param_tags.push_back(ffi::String(kUseProgramaticDependentLaunchTag));
            has_pdl = true;
          }
          continue;
        }
        if (IsCooperativeTag(tag)) {
          if (!has_coop) {
            meta.launch_param_tags.push_back(ffi::String(kUseCooperativeLaunchTag));
            has_coop = true;
          }
          continue;
        }
        meta.launch_param_tags.push_back(tag);
      }
    } else {
      CollectFallbackLaunchTags(f->body, &meta.launch_param_tags, kUseDynamicSharedMemoryTag);
    }

    kernels.push_back(std::move(meta));
  }
  return kernels;
}

std::string GenerateCUDASource(const IRModule& mod, const Target& target) {
  bool output_ssa = false;
  CodeGenTileLangCUDA cg;
  cg.Init(output_ssa);
  cg.SetTarget(target);
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());

  ValidateUniqueDeviceGlobalSymbols(mod);
  if (const auto f = ffi::Function::GetGlobal("tilelang_callback_cuda_validate")) {
    (*f)(mod);
  }

  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "CodeGenTileLangCUDA: Can only take tirx::Function";
    auto f = base_func.as_or_throw<tirx::Function>();
    auto calling_conv = f->GetAttr(tvm::attr::kCallingConv);
    ICHECK(calling_conv.has_value() &&
           calling_conv.value() == CallingConv::kDeviceKernelLaunch)
        << "CodeGenTileLangCUDA: Expect CallingConv::kDeviceKernelLaunch on "
        << gvar->name_hint;
    cg.AddFunction(gvar, f);
  }

  std::string code = cg.Finish();
  if (const auto f = ffi::Function::GetGlobal("tilelang_callback_cuda_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }
  return code;
}

}  // namespace

ffi::Module BuildTileLangCUDA(IRModule mod, Target target) {
  std::string code = GenerateCUDASource(mod, target);
  std::string fmt = "ptx";
  std::string ptx;
  if (const auto f = ffi::Function::GetGlobal("tilelang_callback_cuda_compile")) {
    tvm::transform::PassContext pass_ctx = tvm::transform::PassContext::Current();
    ptx = (*f)(code, target, pass_ctx->config).cast<std::string>();
    if (!ptx.empty() && ptx[0] != '/') {
      fmt = "cubin";
    }
  } else {
    ICHECK(false) << "tilelang_callback_cuda_compile is not registered";
  }
  ffi::Map<ffi::String, ffi::String> source_map;
  source_map.Set(ffi::String("cuda"), ffi::String(code));
  return tl::CreateTLCUDAModule(ffi::Bytes(ptx.data(), ptx.size()), ffi::String(fmt),
                                ExtractFuncInfo(mod), std::move(source_map));
}

ffi::Module BuildTileLangCUDAWithoutCompile(IRModule mod, Target target) {
  std::string code = GenerateCUDASource(mod, target);
  return tl::codegen::SourceModuleCreate(std::move(code), "cuda");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = ffi::reflection;
  refl::GlobalDef()
      .def("target.build.tilelang_cuda", BuildTileLangCUDA)
      .def("target.build.tilelang_cuda_without_compile", BuildTileLangCUDAWithoutCompile);
}

}  // namespace codegen
}  // namespace tvm
