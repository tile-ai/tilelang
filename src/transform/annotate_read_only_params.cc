/*!
 * \file annotate_read_only_params.cc
 * \brief Annotate Function parameters that are read-only (never written).
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <unordered_map>
#include <unordered_set>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

bool IsPointerOrTensorParam(const Var& param) {
  return param->ty.as<TensorTypeObj>() != nullptr || param->ty.as<PtrTypeObj>() != nullptr;
}

/*!
 * \brief Visitor that marks tensor/pointer parameters as written when they
 *        appear on the LHS of a TensorStore, masked_store, atomic_add,
 *        write-flagged access_ptr, address_of(TensorLoad), or call_extern.
 */
class ReadWriteMarker : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit ReadWriteMarker(const std::unordered_set<const VarObj*>& tracked_params) {
    for (const VarObj* v : tracked_params) {
      alias_root_[v] = v;
    }
  }

  const std::unordered_set<const VarObj*>& written() const { return written_; }

  const VarObj* ResolveRootVar(const Expr& expr) const {
    if (const auto* var = expr.as<VarObj>()) {
      auto it = alias_root_.find(var);
      return it != alias_root_.end() ? it->second : nullptr;
    }
    if (const auto* load = expr.as<TensorLoadObj>()) {
      return ResolveRootVar(load->source);
    }
    if (const auto* call = expr.as<CallObj>()) {
      if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::decl_tensor_op()) || call->op.same_as(tirx::address_of_op()) ||
           call->op.same_as(tirx::reinterpret_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op())) &&
          !call->args.empty()) {
        return ResolveRootVar(call->args[0]);
      }
    }
    return nullptr;
  }

  void MarkWritten(const Expr& expr) {
    if (const VarObj* root = ResolveRootVar(expr)) {
      written_.insert(root);
    }
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj* op) final {
    if (const VarObj* root = ResolveRootVar(op->value)) {
      alias_root_[op->var.get()] = root;
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj* op) final {
    MarkWritten(op->dest);
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj* op) final {
    if (op->op.same_as(tirx::masked_store_op()) && !op->args.empty()) {
      MarkWritten(op->args[0]);
    } else if (op->op.same_as(tirx::atomic_add_op()) && !op->args.empty()) {
      MarkWritten(op->args[0]);
    } else if (const auto* op_node = op->op.as<OpObj>()) {
      const ffi::String& name = op_node->name;
      if (name == "tl.access_ptr" && op->args.size() >= 3U) {
        // tl.access_ptr(TensorLoad, extent, rw_mask)
        bool maybe_write = true;
        if (const auto* flag = op->args[2].as<IntImmObj>()) {
          maybe_write = (IntImmVal(flag) & 2) != 0;
        }
        if (maybe_write) {
          MarkWritten(op->args[0]);
        }
      } else if ((name == "tl.tvm_access_ptr" || name == "tir.builtin.tvm_access_ptr" ||
                  name == "tirx.builtin.tvm_access_ptr") &&
                 op->args.size() == 5U) {
        // Legacy 5-arg form: (ptype, data, offset, extent, rw_mask)
        bool maybe_write = true;
        if (const auto* flag = op->args[4].as<IntImmObj>()) {
          maybe_write = (IntImmVal(flag) & 2) != 0;
        }
        if (maybe_write) {
          MarkWritten(op->args[1]);
        }
      } else if (!op->op.same_as(tirx::tensor_data_ptr_op()) &&
                 !op->op.same_as(tirx::decl_tensor_op()) &&
                 !op->op.same_as(tirx::address_of_op()) &&
                 !op->op.same_as(tirx::isnullptr_op()) &&
                 !op->op.same_as(tirx::reinterpret_op()) &&
                 !op->op.same_as(tirx::ptr_byte_offset_op()) &&
                 !op->op.same_as(tirx::handle_add_byte_offset_op()) &&
                 !op->op.same_as(tirx::assume_aligned_op())) {
        // Generic fallback: mark buffers appearing as address_of(TensorLoad(...))
        // in call arguments as written. For call_extern, conservatively mark
        // bare pointers/tensor_data_ptr arguments as written too.
        const bool is_call_extern = op->op.same_as(tirx::call_extern_op());
        for (const Expr& a : op->args) {
          if (const auto* c = a.as<CallObj>()) {
            if (c->op.same_as(tirx::address_of_op()) && c->args.size() == 1U) {
              if (const auto* tl = c->args[0].as<TensorLoadObj>()) {
                MarkWritten(tl->source);
              }
            } else if (is_call_extern && c->op.same_as(tirx::tensor_data_ptr_op())) {
              MarkWritten(a);
            }
          } else if (is_call_extern) {
            if (a.as<VarObj>() != nullptr) {
              MarkWritten(a);
            }
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

 private:
  std::unordered_map<const VarObj*, const VarObj*> alias_root_;
  std::unordered_set<const VarObj*> written_;
};

/*!
 * \brief Annotate Function with indices of read-only tensor/pointer parameters.
 *
 * Adds an Array<IntImm> attribute "tl.readonly_param_indices" listing
 * parameter indices corresponding to tensor/pointer parameters never written
 * in the function body.
 */
tirx::Function MarkReadOnlyParams(tirx::Function f) {
  std::unordered_set<const VarObj*> tracked_params;
  for (const Var& p : f->params) {
    if (IsPointerOrTensorParam(p)) {
      tracked_params.insert(p.get());
    }
  }
  if (tracked_params.empty()) return f;

  auto marker = ffi::make_object<ReadWriteMarker>(tracked_params);
  marker->Visit(f->body);

  Array<IntImm> readonly_indices;
  for (size_t i = 0; i < f->params.size(); ++i) {
    const Var& v = f->params[i];
    if (!IsPointerOrTensorParam(v)) continue;
    if (!marker->written().count(v.get())) {
      readonly_indices.push_back(IntImm::Int32(static_cast<int>(i)));
    }
  }

  if (!readonly_indices.empty()) {
    f = WithAttr(std::move(f), "tl.readonly_param_indices", readonly_indices);
  }
  return f;
}

}  // namespace

namespace transform {
using namespace tirx::transform;

Pass AnnotateReadOnlyParams() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return MarkReadOnlyParams(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.AnnotateReadOnlyParams");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AnnotateReadOnlyParams", AnnotateReadOnlyParams);
}

}  // namespace transform
}  // namespace tl
}  // namespace tvm
