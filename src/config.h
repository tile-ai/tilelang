/*!
 * \file tl/config.h
 * \brief TileLang configuration utilities.
 */

#ifndef TVM_TL_CONFIG_H_
#define TVM_TL_CONFIG_H_

#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/transform.h>

#include <cstdint>
#include <string>

namespace tvm {
namespace tl {
namespace tl_config {

inline bool ReducerPlanVerboseEnabled() {
  auto ctxt = tvm::transform::PassContext::Current();
  return ctxt->GetConfig<bool>("tl.enable_reducer_plan_verbose")
      .value_or(false);
}

inline std::string LayoutCostModelName() {
  auto ctxt = tvm::transform::PassContext::Current();
  return static_cast<std::string>(
      ctxt->GetConfig<ffi::String>("tl.layout_cost_model")
          .value_or(ffi::String("register-count")));
}

inline bool VectorizePlannerVerboseEnabled() {
  auto ctxt = tvm::transform::PassContext::Current();
  return ctxt->GetConfig<bool>("tl.enable_vectorize_planner_verbose")
      .value_or(false);
}

inline bool Vectorize256Disabled() {
  auto ctxt = tvm::transform::PassContext::Current();
  return ctxt->GetConfig<bool>("tl.disable_vectorize_256").value_or(false);
}

inline int EmitLineDirectivesEnabled() {
  auto ctxt = tvm::transform::PassContext::Current();
  return static_cast<int>(
      ctxt->GetConfig<int64_t>("tl.emit_line_directives").value_or(0));
}

} // namespace tl_config
} // namespace tl
} // namespace tvm

#endif // TVM_TL_CONFIG_H_
