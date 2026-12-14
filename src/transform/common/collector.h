/*!
 * \file collector.h
 * \brief Collect thread-binding information from TIRx IR.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_COLLECTOR_H_
#define TVM_TL_TRANSFORM_COMMON_COLLECTOR_H_

#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

class ThreadTagChecker {
public:
  static bool HasOnlyThreadIdxX(const tirx::Function &f) {
    return HasOnlyThreadIdxX(f->body);
  }

  static bool HasOnlyThreadIdxX(const Stmt &body) {
    auto checker = ffi::make_object<Impl>();
    checker->Visit(body);
    return checker->is_valid_;
  }

  static ffi::Optional<PrimVar> GetThreadVar(const Stmt &body) {
    auto checker = ffi::make_object<Impl>();
    checker->Visit(body);
    return checker->thread_var_;
  }

  static ffi::Optional<Range> GetThreadRange(const Stmt &body) {
    auto checker = ffi::make_object<Impl>();
    checker->Visit(body);
    return checker->thread_range_;
  }

private:
  class Impl : public tirx::StmtExprVisitor {
  public:
    using tirx::StmtExprVisitor::Visit;
    using tirx::StmtExprVisitor::Visit_;

    ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2) {
        if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
          ffi::String thread_tag = tag_imm->value;
          PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
          if (thread_tag == "threadIdx.x" && !op->body_params.empty()) {
            if (auto pv = op->body_params[0].as<PrimVar>()) {
              thread_var_ = pv.value();
              thread_range_ =
                  Range::FromMinExtent(MakeZero(extent.ty()), extent);
            }
          }
          bool is_y_or_z =
              thread_tag == "threadIdx.y" || thread_tag == "threadIdx.z";
          if (!thread_tag.empty() && is_y_or_z && !prim::IsOne(extent)) {
            is_valid_ = false;
          }
        }
      }
      return tirx::StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<PrimVar> thread_var_;
    ffi::Optional<Range> thread_range_;
    bool is_valid_{true};
  };
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_COLLECTOR_H_
