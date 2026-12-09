/*!
 * \file cpu/codegen/rt_mod_c.cc
 */
#include "codegen_c.h"

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/module.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>

#include <algorithm>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "config.h"
#include "support/check.h"

namespace tvm {
namespace codegen {

using namespace ffi;

Module BuildTileLangC(IRModule mod, Target target) {
  bool output_ssa = false;
  bool emit_asserts = false;
  bool emit_fwd_func_decl = true;

  std::unordered_set<std::string> devices;
  if (auto device_contexts = mod->GetAttr<Map<GlobalVar, String>>("device_contexts")) {
    for (auto const& context : device_contexts.value()) {
      devices.insert(context.second.data());
    }
  }

  CodeGenTileLangC cg;
  cg.Init(output_ssa, emit_asserts, emit_fwd_func_decl, target->str(), devices);
  cg.SetConstantsByteAlignment(target->GetAttr<int64_t>("constants-byte-alignment").value_or(16));
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());

  auto is_aot_executor_fn = [](const tirx::Function& func) -> bool {
    return func->GetAttr<bool>("runner_function", false).value();
  };

  std::vector<std::pair<GlobalVar, tirx::Function>> funcs;
  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "BuildTileLangC: Can only take tirx::Function";
    funcs.push_back({gvar, base_func.as_or_throw<tirx::Function>()});
  }

  auto sort_key = [&is_aot_executor_fn](const auto& kv) {
    return std::tuple{is_aot_executor_fn(kv.second), kv.first->name_hint};
  };
  std::sort(funcs.begin(), funcs.end(),
            [&sort_key](const auto& kv_a, const auto& kv_b) { return sort_key(kv_a) < sort_key(kv_b); });

  for (const auto& [gvar, prim_func] : funcs) {
    cg.DeclareFunction(gvar, prim_func);
  }
  for (const auto& [gvar, prim_func] : funcs) {
    cg.AddFunction(gvar, prim_func);
  }

  if (target->GetAttr<bool>("system-lib").value_or(false)) {
    ICHECK_EQ(target->GetAttr<String>("runtime").value_or(""), "c")
        << "c target only supports generating C runtime SystemLibs";
  }

  std::string code = cg.Finish();
  return CSourceModuleCreate(code, "c", cg.GetFunctionNames());
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("target.build.tilelang_c", BuildTileLangC);
}

}  // namespace codegen
}  // namespace tvm
