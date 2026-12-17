/*!
 * \file lower_pdl.cc
 * \brief Mark Device Function with attributes if CUDA PDL functions are called
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "cuda/op/builtin.h"
#include "support/check.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;

// NVCC has issues with __ldg when using PDL (Programmatic Dependent Launch)
// synchronization. Suppress the annotation when kHasGridSync is set.
class CheckLDGCalls : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::__ldg())) {
      LOG(FATAL) << "Cannot invoke __ldg function with pdl_sync";
    }
    return StmtExprVisitor::Visit_(op);
  }
};

class MarkCudaSyncCalls : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static tirx::Function Substitute(tirx::Function f, bool support_pdl) {
    auto visitor = ffi::make_object<MarkCudaSyncCalls>();
    visitor->Visit(f->body);

    if (!support_pdl) {
      ICHECK(!visitor->has_trigger_launch_ && !visitor->has_grid_sync_)
          << "PDL is not supported";
    }

    tirx::Function new_f = std::move(f);
    if (visitor->has_trigger_launch_) {
      new_f = WithAttr(std::move(new_f), attr::kHasTriggerLaunch, true);
    }
    if (visitor->has_grid_sync_) {
      new_f = WithAttr(std::move(new_f), attr::kHasGridSync, true);
      auto analyzer = ffi::make_object<CheckLDGCalls>();
      analyzer->Visit(new_f->body);
    }
    return new_f;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::pdl_trigger())) {
      has_trigger_launch_ = true;
    } else if (op->op.same_as(tl::pdl_sync())) {
      has_grid_sync_ = true;
    }
    return StmtExprVisitor::Visit_(op);
  }

private:
  bool has_trigger_launch_ = false;
  bool has_grid_sync_ = false;
};

using namespace tirx::transform;

tvm::transform::Pass MarkCudaSyncCallsPass(bool support_pdl) {
  auto pass_func = [support_pdl](tirx::Function f, IRModule m,
                                 PassContext ctx) {
    (void)m;
    (void)ctx;
    return MarkCudaSyncCalls::Substitute(std::move(f), support_pdl);
  };

  return CreateFunctionPass(pass_func, 0, "tl.MarkCudaSyncCalls");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.cuda.transform.MarkCudaSyncCalls",
                        MarkCudaSyncCallsPass);
}

} // namespace tl
} // namespace tvm
