/*!
 * \file cuda/transform/lower_l2_persistent_annotation.cc
 * \brief Lower L2 persistent annotation
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>

#include "cuda/op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"
#include "transform/common/storage_size.h"

namespace tvm {
namespace tl {

namespace attr {
// Region attr containing L2 hit ratios for tensors in the kernel.
constexpr const char *kL2RatioMap = "l2_hit_ratio_map";
constexpr const char *kL2PersistentMap = "l2_persistent_map";
} // namespace attr

using namespace tirx;
using namespace ffi;

class LowerL2Persistent : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    auto substituter = ffi::make_object<LowerL2Persistent>();
    for (const Var &param : f->params) {
      if (auto tv = param.as<TensorVar>()) {
        substituter->var_to_tensor_.Set(param, tv.value());
      }
    }
    auto new_body = substituter->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
    }

    Map<String, Array<PrimExpr>> init_l2_persistent_map;
    for (const auto &[tensor, hit_ratio] : substituter->hit_ratio_map_) {
      Array<PrimExpr> l2_persistent_arguments;
      // Argument 0: hit ratio
      // Argument 1: size in bytes
      l2_persistent_arguments.push_back(hit_ratio);
      PrimExpr size_in_bytes = GetBufferStorageSizeBytes(tensor);
      if (size_in_bytes.ty() != PrimType::Int(64)) {
        size_in_bytes = prim::cast(size_in_bytes, PrimType::Int(64));
      }
      l2_persistent_arguments.push_back(size_in_bytes);
      init_l2_persistent_map.Set(tensor->name, l2_persistent_arguments);
    }
    if (!init_l2_persistent_map.empty()) {
      f = WithAttr(std::move(f), attr::kL2PersistentMap,
                   init_l2_persistent_map);
    }
    return f;
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op,
                            InplaceMode inplace_mode) final {
    if (auto tv = op->var.as<TensorVar>()) {
      var_to_tensor_.Set(op->var, tv.value());
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    bool has_l2_ratio_map =
        op->attrs.defined() && op->attrs->dict.count(attr::kL2RatioMap);
    if (has_l2_ratio_map) {
      auto hit_ratio_map = op->attrs->dict.at(attr::kL2RatioMap)
                               .as_or_throw<Map<Var, FloatImm>>();
      for (const auto &[buffer_var, hit_ratio] : hit_ratio_map) {
        if (auto tv = buffer_var.as<TensorVar>()) {
          hit_ratio_map_.Set(tv.value(), hit_ratio);
        } else {
          auto it = var_to_tensor_.find(buffer_var);
          ICHECK(it != var_to_tensor_.end())
              << "Unknown tensor var in l2_hit_ratio_map: " << buffer_var;
          hit_ratio_map_.Set((*it).second, hit_ratio);
        }
      }
    }

    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    if (!has_l2_ratio_map) {
      return mutated;
    }

    Stmt stmt = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
    const auto *region = stmt.as<RegionStmtObj>();
    ICHECK(region != nullptr);
    Map<String, Any> new_dict = region->attrs->dict;
    new_dict.erase(attr::kL2RatioMap);
    return RegionStmt(region->op, region->args, region->body_params,
                      DictAttrs(std::move(new_dict)), region->body,
                      region->result_vars, region->loc);
  }

private:
  Map<Var, TensorVar> var_to_tensor_;
  Map<TensorVar, FloatImm> hit_ratio_map_;
};

using namespace tirx::transform;

tvm::transform::Pass LowerL2Persistent() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return LowerL2Persistent::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerL2Persistent");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.LowerL2Persistent",
                        LowerL2Persistent);
}

} // namespace tl
} // namespace tvm
