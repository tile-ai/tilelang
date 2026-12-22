/*!
 * \file tl/transform/annotate_cooperative_launch.cc
 * \brief Mark kernels that require a cooperative grid launch.
 */

#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "op/builtin.h"

namespace tvm {
namespace tl {

namespace attr {
constexpr const char *kUseCooperativeGroups = "use_cooperative_groups";
} // namespace attr

using namespace tirx;

class SyncGridFinder : public StmtExprVisitor {
public:
  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(sync_grid())) {
      has_sync_grid_ = true;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  bool has_sync_grid() const { return has_sync_grid_; }

private:
  bool has_sync_grid_{false};
};

tvm::transform::Pass AnnotateCooperativeLaunch() {
  auto pass_func = [](PrimFunc f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    SyncGridFinder finder;
    finder(f->body);
    if (finder.has_sync_grid()) {
      return WithAttr(std::move(f), attr::kUseCooperativeGroups,
                      IntImm(DataType::Int(32), 1));
    }
    return f;
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.AnnotateCooperativeLaunch", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AnnotateCooperativeLaunch",
                        AnnotateCooperativeLaunch);
  // Compatibility alias for callers of the original CUDA-owned pass.
  refl::GlobalDef().def("tl.cuda.transform.PersistThreadblock",
                        AnnotateCooperativeLaunch);
}

} // namespace tl
} // namespace tvm
