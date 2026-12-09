/*!
 * \file cuda/transform/persist_threadblock.cc
 * \brief Persist thread blocks with cooperative groups.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "cuda/op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

namespace attr {
// Function attr indicating cooperative group kernel launch is required.
constexpr const char *kUseCooperativeGroups = "use_cooperative_groups";
} // namespace attr

using namespace tirx;

class PersistThreadblock : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static tirx::Function Substitute(tirx::Function f) {
    auto visitor = ffi::make_object<PersistThreadblock>();
    visitor->Visit(f->body);
    if (visitor->has_sync_grid_) {
      f = WithAttr(std::move(f), attr::kUseCooperativeGroups, true);
    }
    return f;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(sync_grid())) {
        has_sync_grid_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

private:
  bool has_sync_grid_ = false;
};

using namespace tirx::transform;

tvm::transform::Pass PersistThreadblock() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return PersistThreadblock::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.PersistThreadblock");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cuda.transform.PersistThreadblock",
                        PersistThreadblock);
}

} // namespace tl
} // namespace tvm
