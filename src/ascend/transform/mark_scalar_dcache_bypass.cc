/*!
 * \file mark_scalar_dcache_bypass.cc
 * \brief Rewrite scalar BufferLoad/BufferStore on global buffers that have
 * writes (either scalar BufferStore or MTE copy) into explicit
 * ascend_read/write_gm_bypass_dcache Call nodes.
 *
 * Pure-read global buffers keep their normal BufferLoad (dcache path).
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <unordered_map>
#include <unordered_set>

#include "ascend/op/builtin.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

/*!
 * \brief Check whether a Var points to a global-memory buffer.
 */
bool IsGlobalBufferVar(const Var &var) {
  if (const auto *tt = var->ty.as<TensorTypeObj>()) {
    return tt->scope.name() == "global";
  }
  if (const auto *pt = var->ty.as<PtrTypeObj>()) {
    return pt->scope.name() == "global";
  }
  return false;
}

const VarObj *ResolveRootVar(
    const VarObj *v,
    const std::unordered_map<const VarObj *, const VarObj *> &alias_parent) {
  std::unordered_set<const VarObj *> visited;
  while (v != nullptr && visited.insert(v).second) {
    auto it = alias_parent.find(v);
    if (it == alias_parent.end()) {
      break;
    }
    v = it->second;
  }
  return v;
}

ffi::Optional<Var> ExtractTensorOrDataVar(const Expr &expr) {
  if (auto var = expr.as<Var>()) {
    return var.value();
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    return ExtractTensorOrDataVar(load->source);
  }
  if (const auto *call = expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) ||
        call->op.same_as(tirx::reinterpret_op()) ||
        call->op.same_as(tirx::ptr_byte_offset_op()) ||
        call->op.same_as(tirx::handle_add_byte_offset_op()) ||
        call->op.same_as(tl::access_ptr()) ||
        call->op.same_as(tirx::address_of_op())) {
      if (!call->args.empty()) {
        return ExtractTensorOrDataVar(call->args[0]);
      }
    } else if (call->op.same_as(tl::tvm_access_ptr())) {
      if (call->args.size() >= 2U) {
        return ExtractTensorOrDataVar(call->args[1]);
      }
    }
  }
  return std::nullopt;
}

struct GlobalWriteInfo {
  std::unordered_set<const VarObj *> write_roots;
  std::unordered_map<const VarObj *, const VarObj *> alias_parent;
};

/*!
 * \brief Collect the set of global-buffer root Vars that have writes.
 *
 * Walks the Function body and records:
 *  - TensorStore / masked_store to a global buffer
 *  - MTE copy ops (ascend_copy_ubuf_to_gm / ascend_copy_matrix_cc_to_gm)
 *    whose destination is a global buffer.
 */
class GlobalWriteCollector : public StmtExprVisitor {
public:
  GlobalWriteInfo info;

  static GlobalWriteInfo Collect(const tirx::Function &f) {
    auto collector = ffi::make_object<GlobalWriteCollector>();
    collector->Visit(f->body);
    return std::move(collector->info);
  }

private:
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::decl_tensor_op()) && !call->args.empty()) {
        if (auto root = ExtractTensorOrDataVar(call->args[0])) {
          info.alias_parent[op->var.get()] = root.value().get();
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto var = ExtractTensorOrDataVar(op->dest)) {
      if (IsGlobalBufferVar(var.value())) {
        info.write_roots.insert(
            ResolveRootVar(var.value().get(), info.alias_parent));
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tirx::masked_store_op()) && !op->args.empty()) {
      if (auto var = ExtractTensorOrDataVar(op->args[0])) {
        if (IsGlobalBufferVar(var.value())) {
          info.write_roots.insert(
              ResolveRootVar(var.value().get(), info.alias_parent));
        }
      }
    } else if (op->op.same_as(ascend_copy_ubuf_to_gm()) ||
               op->op.same_as(ascend_copy_matrix_cc_to_gm())) {
      if (!op->args.empty()) {
        if (auto var = ExtractTensorOrDataVar(op->args[0])) {
          if (IsGlobalBufferVar(var.value())) {
            info.write_roots.insert(
                ResolveRootVar(var.value().get(), info.alias_parent));
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }
};

} // namespace

class ScalarDcacheBypassRewriter : public StmtExprMutator {
public:
  explicit ScalarDcacheBypassRewriter(GlobalWriteInfo info)
      : info_(std::move(info)) {}

  static tirx::Function Rewrite(tirx::Function f) {
    auto info = GlobalWriteCollector::Collect(f);
    if (info.write_roots.empty()) {
      // No global buffers have writes -> nothing to do.
      return f;
    }
    auto rewriter = ffi::make_object<ScalarDcacheBypassRewriter>(std::move(info));
    auto res = rewriter->Mutate(f->body, ffi::InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    return f;
  }

private:
  using StmtExprMutator::Mutate_;

  GlobalWriteInfo info_;
  bool inside_vf_{false};

  bool ShouldBypass(const TensorVar &buffer) const {
    if (inside_vf_)
      return false;
    if (!IsGlobalBufferVar(buffer))
      return false;
    return info_.write_roots.count(
               ResolveRootVar(buffer.get(), info_.alias_parent)) > 0;
  }

  Expr MakeAddressOf(const TensorLoad &load) const {
    TensorVar tv = load->source.as_or_throw<TensorVar>();
    return Call(tv.ty()->DataPtrType(), tirx::address_of_op(), {load});
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    if ((op->op.same_as(tirx::address_of_op()) ||
         op->op.same_as(tl::access_ptr())) &&
        !op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        ffi::Array<PrimExpr> new_indices;
        bool indices_changed = false;
        new_indices.reserve(load->indices.size());
        for (const PrimExpr &idx : load->indices) {
          auto res = Mutate(idx, mode);
          if (!res.IsUnchanged()) {
            indices_changed = true;
          }
          new_indices.push_back(std::move(res).ValueOrUnchanged(idx));
        }
        Expr new_arg0 =
            indices_changed
                ? Expr(TensorLoad(load->source, std::move(new_indices),
                                  load->loc))
                : op->args[0];
        ffi::Array<Expr> new_args;
        bool args_changed = indices_changed;
        new_args.reserve(op->args.size());
        new_args.push_back(std::move(new_arg0));
        for (size_t i = 1; i < op->args.size(); ++i) {
          auto res = Mutate(op->args[i], mode);
          if (!res.IsUnchanged()) {
            args_changed = true;
          }
          new_args.push_back(std::move(res).ValueOrUnchanged(op->args[i]));
        }
        if (!args_changed) {
          return ffi::Unchanged();
        }
        return Expr(Call(op->ty, op->op, std::move(new_args), op->attrs,
                         op->ty_args, op->loc));
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    bool is_vf = false;
    if (op->op.same_as(region_op::code_block())) {
      if (auto name_any = op->attrs->dict.Get(kBlockNameAttr)) {
        if (auto name = name_any.value().try_cast<ffi::String>()) {
          is_vf = (name.value() == "SIMT_VF" || name.value() == "SIMD_VF");
        }
      }
    }
    bool prev_inside_vf = inside_vf_;
    if (is_vf)
      inside_vf_ = true;
    auto ret = StmtExprMutator::Mutate_(op, mode);
    inside_vf_ = prev_inside_vf;
    return ret;
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    auto tv = op->source.as<TensorVar>();
    if (tv.has_value() && op->indices.size() == 1U &&
        op->ty.as<PrimTypeObj>() && op->ty.as<PrimTypeObj>()->dtype.lanes == 1 &&
        ShouldBypass(tv.value())) {
      auto mutated = StmtExprMutator::Mutate_(op, mode);
      TensorLoad load = std::move(mutated)
                            .ValueOrUnchanged(GetRef<PrimExpr>(op))
                            .as_or_throw<TensorLoad>();
      return Call(load.ty(), ascend_read_gm_bypass_dcache(),
                  {MakeAddressOf(load)})
          .as_or_throw<PrimExpr>();
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    auto tv = op->dest.as<TensorVar>();
    if (tv.has_value() && op->indices.size() == 1U &&
        tv.value().dtype().IsScalar() && ShouldBypass(tv.value())) {
      ICHECK(op->value.ty().IsScalar())
          << "ScalarDcacheBypass: vector-valued tensor store not implemented";
      ffi::Array<PrimExpr> new_indices;
      new_indices.reserve(op->indices.size());
      for (const PrimExpr &idx : op->indices) {
        new_indices.push_back(Mutate(idx, mode).ValueOrUnchanged(idx));
      }
      PrimExpr new_value = Mutate(op->value, mode).ValueOrUnchanged(op->value);
      auto addr = MakeAddressOf(
          TensorLoad(tv.value(), std::move(new_indices), op->loc));
      auto call = Call(PrimType::Void(), ascend_write_gm_bypass_dcache(),
                       {std::move(addr), std::move(new_value)}, std::nullopt,
                       {}, op->loc);
      return Evaluate(std::move(call), op->loc);
    }
    return StmtExprMutator::Mutate_(op, mode);
  }
};

using namespace tirx::transform;

tvm::transform::Pass MarkScalarDcacheBypass() {
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return ScalarDcacheBypassRewriter::Rewrite(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.MarkScalarDcacheBypass");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MarkScalarDcacheBypass",
                        MarkScalarDcacheBypass);
}

} // namespace tl
} // namespace tvm
