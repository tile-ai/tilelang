/*!
 * \file lower_blackwell_2sm.cc
 * \brief Lower 2SM TCGEN5MMA and related on Blackwell target
 *
 * This pass runs before LowerTileOp. At that point the IR still has T.gemm
 * (tl.tileop.gemm Call), not the lowered tl::tcgen5mma_gemm_ss/ts. We detect
 * Gemm ops that will be lowered to TCGEN5MMA with use_2cta and set kernel_root
 * attr.
 */

// todo: consider mixture of 1cta/2cta tcgen5mma in the same kernel

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "cuda/target_utils.h"
#include "op/gemm.h"
#include "op/operator.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace attr {
constexpr const char *kUse2Cta = "use_2cta";
} // namespace attr

namespace {

bool IsClusterDims2Cta(const Any &val) {
  auto arr = val.try_cast<Array<IntImm>>();
  if (!arr.has_value() || arr.value().size() != 3) {
    return false;
  }
  int64_t x = IntImmVal(arr.value()[0]);
  int64_t y = IntImmVal(arr.value()[1]);
  int64_t z = IntImmVal(arr.value()[2]);
  return (x == 2 && y == 1 && z == 1) || (x == 1 && y == 2 && z == 1);
}

/**
 * \brief Check if the function or any kernel_root region has cluster_dims
 * (2,1,1) or (1,2,1). enable_2cta is only allowed when cluster_dims matches
 * one of these.
 */
bool HasValidClusterDimsFor2Cta(const tirx::Function &func) {
  if (auto dims = func->attrs->dict.Get("cluster_dims")) {
    if (IsClusterDims2Cta(dims.value())) {
      return true;
    }
  }
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      func->body,
      [&](const RegionStmtObj *region) -> ffi::Expected<ffi::WalkResult> {
        if (found) {
          return ffi::WalkResult::Interrupt();
        }
        if (region->attrs.defined()) {
          if (auto dims = region->attrs->dict.Get("cluster_dims")) {
            if (IsClusterDims2Cta(dims.value())) {
              found = true;
              return ffi::WalkResult::Interrupt();
            }
          }
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

/**
 * \brief Detect 2SM TCGEN5MMA in the kernel (before LowerTileOp).
 * Looks for T.gemm (tl.tileop.gemm Call); if it will be lowered to TCGEN5MMA
 * with use_2cta, sets the flag for the mutator to add kernel_root attr.
 */
class Tcgen5_2SmDetector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit Tcgen5_2SmDetector(bool cluster_dims_valid)
      : cluster_dims_valid_(cluster_dims_valid) {}

  bool has_2sm_tcgen5mma() const { return has_2sm_tcgen5mma_; }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      TileOperator tile_op = ParseOperator(GetRef<Stmt>(op));
      if (tile_op.defined() && tile_op.as<Gemm>()) {
        // Check if the user explicitly requested 2CTA via the use_2cta
        // annotation on the Call node (set by T.tcgen05_gemm(use_2cta=True)).
        auto annos = GetCallAnnotations(call);
        if (auto use_2cta = TryGetBoolAnnotation(annos, attr::kUse2Cta)) {
          if (*use_2cta) {
            if (!cluster_dims_valid_) {
              LOG(FATAL) << "T.tcgen05_gemm(use_2cta=True) requires "
                            "cluster_dims (2,1,1) or (1,2,1); a one-CTA "
                            "fallback is not valid for rank-sharded "
                            "operands.";
            }
            has_2sm_tcgen5mma_ = true;
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool cluster_dims_valid_;
  bool has_2sm_tcgen5mma_ = false;
};

class Tcgen5_2SmAnnotator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    if (root_block_annotated_ || !IsKernelRootRegion(op)) {
      return mutated;
    }
    Stmt stmt = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
    const auto *region = stmt.as<RegionStmtObj>();
    ICHECK(region != nullptr);
    Map<String, Any> attrs =
        region->attrs.defined() ? region->attrs->dict : Map<String, Any>();
    // Set kernel_root attr: {use_2cta: 1}.
    // lower_shared_tmem.cc depends on this to allocate/deallocate tmem with
    // 2cta.
    attrs.Set(attr::kUse2Cta, IntImm::Int32(1));
    root_block_annotated_ = true;
    return RegionStmt(region->op, region->args, region->body_params,
                      DictAttrs(std::move(attrs)), region->body,
                      region->result_vars, region->loc);
  }

  bool root_block_annotated_ = false;
};

} // namespace

using namespace tirx::transform;

tvm::transform::Pass LowerBlackwell2SM() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    Optional<Target> opt_target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!opt_target.has_value() || !TargetIsSm100(opt_target.value())) {
      return f;
    }
    bool cluster_dims_valid = HasValidClusterDimsFor2Cta(f);
    auto detector = ffi::make_object<Tcgen5_2SmDetector>(cluster_dims_valid);
    detector->Visit(f->body);
    if (detector->has_2sm_tcgen5mma()) {
      auto annotator = ffi::make_object<Tcgen5_2SmAnnotator>();
      auto new_body = annotator->Mutate(
          f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
      if (!new_body.UnchangedOrSameAs(f->body)) {
        f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
      }
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerBlackwell2SM");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.LowerBlackwell2SM",
                        LowerBlackwell2SM);
}

} // namespace tl
} // namespace tvm
