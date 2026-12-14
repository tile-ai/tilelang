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

  CodeGenTileLangC cg;
  cg.Init(output_ssa, emit_asserts, emit_fwd_func_decl, target->str());
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());

  std::vector<std::pair<GlobalVar, tirx::Function>> funcs;
  for (auto [gvar, base_func] : mod->functions) {
    ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "BuildTileLangC: Can only take tirx::Function";
    funcs.push_back({gvar, base_func.as_or_throw<tirx::Function>()});
  }

  std::sort(funcs.begin(), funcs.end(), [](const auto& kv_a, const auto& kv_b) {
    return kv_a.first->name_hint < kv_b.first->name_hint;
  });

  for (const auto& [gvar, prim_func] : funcs) {
    cg.DeclareFunction(gvar, prim_func);
  }
  for (const auto& [gvar, prim_func] : funcs) {
    cg.AddFunction(gvar, prim_func);
  }

  std::string code = cg.Finish();
  return tl::codegen::CSourceModuleCreate(code, "c", cg.GetFunctionNames());
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("target.build.tilelang_c", BuildTileLangC);
}

}  // namespace codegen
}  // namespace tvm
