/*!
 * \file cuda/transform/lower_hopper_intrin.cc
 * \brief Lower Hopper intrinsics cuda GPU(sm90+)
 */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/op/builtin.h"
#include "cuda/runtime.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

#if (CUDA_MAJOR_VERSION >= 12)
class LowerHopperIntrin : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit LowerHopperIntrin(bool disable_shuffle_elect)
      : disable_shuffle_elect_(disable_shuffle_elect) {}

  static tirx::Function Substitute(tirx::Function f,
                                   bool disable_shuffle_elect) {
    auto substituter =
        ffi::make_object<LowerHopperIntrin>(disable_shuffle_elect);
    auto new_body_res = substituter->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body_res).ValueUnchecked();
    }

    // Collect prologue/epilogue statements for host-side setup/teardown.
    Array<Stmt> prologue_stmts;
    Array<Stmt> epilogue_stmts;
    for (const auto &desc_init : substituter->desc_inits_) {
      if (!desc_init.emitted) {
        prologue_stmts.push_back(desc_init.stmt);
      }
    }
    f = WithAttr(std::move(f), "tma_descriptor_args",
                 substituter->init_desc_arg_map_);

    // Additionally, if L2 persistent cache annotations were lowered earlier,
    // materialize TVM FFI calls to set the stream access policy window.
    if (f->attrs.defined() && f->attrs->dict.count("l2_persistent_map")) {
      auto l2_map =
          f->GetAttr<Map<String, Array<PrimExpr>>>("l2_persistent_map");
      if (l2_map.has_value()) {
        // Build a lookup from tensor name to TensorVar parameter.
        std::unordered_map<std::string, TensorVar> name2buf;
        for (const Var &param : f->params) {
          if (auto tv = param.as<TensorVar>()) {
            name2buf.emplace(std::string(param->name), tv.value());
          }
        }
        for (const auto &[buf_name_str, args] : l2_map.value()) {
          const std::string buf_name(buf_name_str);
          auto it = name2buf.find(buf_name);
          if (it == name2buf.end()) {
            continue;
          }
          const TensorVar &buf = it->second;
          // Build base pointer expression. Keep it as void*/handle and adjust
          // by elem_offset in bytes when needed.
          Expr base_ptr = buf.data();
          if (auto pattern = MatchShapeStridePattern(buf.ty())) {
            PrimExpr elem_offset = pattern.value().get<2>();
            if (!prim::IsZero(elem_offset)) {
              int64_t elem_bytes =
                  (static_cast<int64_t>(buf.dtype().bits()) + 7) / 8 *
                  buf.dtype().lanes();
              PrimExpr byte_offset =
                  elem_offset * MakeConst(elem_offset.ty(), elem_bytes);
              base_ptr = Call(PtrType::VoidPtrType(),
                              tirx::handle_add_byte_offset_op(),
                              {base_ptr, byte_offset});
            }
          }
          // Args packed: func_name, base_ptr, num_bytes, hit_ratio
          Array<Expr> packed_args;
          packed_args.push_back(
              StringImm(tvm_cuda_stream_set_access_policy_window));
          packed_args.push_back(base_ptr);
          // size_in_bytes (args[1]) then hit_ratio (args[0])
          ICHECK_GE(args.size(), 2U);
          packed_args.push_back(args[1]);
          packed_args.push_back(args[0]);
          prologue_stmts.push_back(Evaluate(
              Call(PrimType::Int(32), tirx::call_packed_op(), packed_args)));
        }
        // Add a single epilogue call to reset the access policy window and
        // restore L2 limit.
        Array<Expr> reset_args;
        reset_args.push_back(
            StringImm(tvm_cuda_stream_reset_access_policy_window));
        epilogue_stmts.push_back(Evaluate(
            Call(PrimType::Int(32), tirx::call_packed_op(), reset_args)));
      }
    }

    // Stitch prologue and epilogue statements around the original body.
    if (!prologue_stmts.empty() || !epilogue_stmts.empty()) {
      Array<Stmt> full_seq;
      for (const Stmt &s : prologue_stmts) {
        full_seq.push_back(s);
      }
      for (const Stmt &s : f->body->seq) {
        full_seq.push_back(s);
      }
      for (const Stmt &s : epilogue_stmts) {
        full_seq.push_back(s);
      }
      f.CopyOnWrite()->body = SeqStmt(std::move(full_seq), f->body->loc);
    }
    return f;
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    Array<Stmt> visited;
    visited.reserve(op->seq.size());
    for (const Stmt &stmt : op->seq) {
      visited.push_back(
          this->Mutate(stmt, inplace_mode).ValueOrUnchanged(stmt));
    }

    Array<Stmt> result;
    result.reserve(visited.size());
    for (const Stmt &stmt : visited) {
      result.push_back(stmt);
      AppendDescInitsAfterAlloc(stmt, &result);
    }
    return SeqStmt(std::move(result), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::decl_tensor_op()) &&
        !call->args.empty()) {
      tensor_alias_source_.insert_or_assign(op->var.get(), call->args[0]);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op())) {
      ++launch_thread_depth_;
      if (op->args.size() >= 2U && !op->body_params.empty()) {
        if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
          if (tag_imm->value == "threadIdx.x") {
            SeqStmt body =
                this->Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
            --launch_thread_depth_;
            if (prefetch_calls_.empty()) {
              if (body.same_as(op->body)) {
                return ffi::Unchanged();
              }
              return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                                std::move(body), op->result_vars, op->loc);
            }
            PrimVar thread_var = op->body_params[0].as_or_throw<PrimVar>();
            PrimExpr condition =
                !disable_shuffle_elect_
                    ? Call(PrimType::Bool(), tl_shuffle_elect(),
                           {IntImm::Int32(0)})
                          .as_or_throw<PrimExpr>()
                    : (thread_var == MakeZero(thread_var.ty()));

            Array<Stmt> stmt_seq;
            stmt_seq.push_back(If(condition, SeqStmt(prefetch_calls_)));
            for (const Stmt &s : body->seq) {
              stmt_seq.push_back(s);
            }
            prefetch_calls_.clear();
            return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                              SeqStmt(std::move(stmt_seq), body->loc),
                              op->result_vars, op->loc);
          }
        }
      }
      auto res = StmtExprMutator::Mutate_(op, inplace_mode);
      --launch_thread_depth_;
      return res;
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *call,
                            InplaceMode inplace_mode) final {
    if (call->op.same_as(create_tma_descriptor()) ||
        call->op.same_as(create_tma_im2col_descriptor())) {
      Call call_ref = GetRef<Call>(call);
      auto iter = desc_map_.find(call_ref);
      if (iter != desc_map_.end()) {
        return iter->second;
      }
      Optional<Var> base_var = ExtractBaseVar(call->args[2]);
      ICHECK(base_var.has_value())
          << "Expected Var or tensor data ptr in TMA descriptor global_addr: "
          << call->args[2];
      String name = base_var.value()->name;
      Var var(String(std::string(name) + "_desc"),
              PtrType(CuTensorMapType(),
                      runtime::MemoryScope::Get("grid_constant")));
      desc_map_.emplace(call_ref, var);
      Array<Expr> init_desc_args =
          MakeInitDescArgs(call_ref, var, base_var.value());
      init_desc_arg_map_.Set(var, init_desc_args);
      desc_inits_.push_back({base_var.value().get(),
                             MakeInitDescStmt(var, init_desc_args), false});
      prefetch_calls_.push_back(
          Evaluate(Call(PrimType::Void(), prefetch_tma_descriptor(), {var})));
      return var;
    }
    return StmtExprMutator::Mutate_(call, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Stmt new_stmt = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
    if (const auto *if_node = new_stmt.as<IfObj>()) {
      if (IsNoOpStmt(if_node->then_case) &&
          (!if_node->else_case.has_value() ||
           IsNoOpStmt(if_node->else_case.value()))) {
        return Evaluate(0);
      }
    }
    return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                        : UnchangedOr<Stmt>(std::move(new_stmt));
  }

private:
  struct DescInit {
    const VarObj *base_var;
    Stmt stmt;
    bool emitted;
  };

  Optional<Var> ExtractBaseVar(const Expr &expr) const {
    if (auto v = expr.as<Var>()) {
      auto it = tensor_alias_source_.find(v.value().get());
      if (it != tensor_alias_source_.end()) {
        if (Optional<Var> root = ExtractBaseVar(it->second)) {
          return root;
        }
      }
      return v.value();
    }
    if (const auto *call = expr.as<CallObj>()) {
      if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::address_of_op()) ||
           call->op.same_as(tirx::reinterpret_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op()) ||
           call->op.same_as(tl::access_ptr())) &&
          !call->args.empty()) {
        return ExtractBaseVar(call->args[0]);
      }
    }
    if (const auto *load = expr.as<TensorLoadObj>()) {
      return ExtractBaseVar(load->source);
    }
    return std::nullopt;
  }

  static Expr ReplaceBaseVarAddr(const Expr &expr, const Var &root_base_var) {
    Expr root_addr = root_base_var.as<TensorVar>().has_value()
                         ? Expr(root_base_var.as<TensorVar>().value().data())
                         : Expr(root_base_var);
    if (expr.as<VarObj>() != nullptr) {
      return root_addr;
    }
    if (const auto *call = expr.as<CallObj>()) {
      if (call->op.same_as(tirx::tensor_data_ptr_op())) {
        return root_addr;
      }
      if ((call->op.same_as(tirx::address_of_op()) ||
           call->op.same_as(tirx::reinterpret_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op()) ||
           call->op.same_as(tl::access_ptr())) &&
          !call->args.empty()) {
        Array<Expr> new_args = call->args;
        new_args.Set(0, ReplaceBaseVarAddr(call->args[0], root_base_var));
        return Call(call->ty, call->op, std::move(new_args), call->attrs,
                    call->ty_args, call->loc);
      }
    }
    return root_addr;
  }

  void AppendDescInitsAfterAlloc(const Stmt &stmt, Array<Stmt> *result) {
    if (launch_thread_depth_ > 0) {
      return;
    }
    const auto *bind = stmt.as<BindObj>();
    if (bind == nullptr) {
      return;
    }
    for (auto &desc_init : desc_inits_) {
      if (!desc_init.emitted && desc_init.base_var == bind->var.get()) {
        result->push_back(desc_init.stmt);
        desc_init.emitted = true;
      }
    }
  }

  static bool IsNoOpStmt(const Stmt &stmt) {
    if (const auto *eval = stmt.as<EvaluateObj>()) {
      if (auto pe = eval->value.as<PrimExpr>()) {
        return IsConstInt(pe.value(), 0);
      }
      return false;
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &s : seq->seq) {
        if (!IsNoOpStmt(s)) {
          return false;
        }
      }
      return true;
    }
    return false;
  }

  static Array<Expr> MakeInitDescArgs(const Call &call, const Var &var,
                                      const Var &root_base_var) {
    Array<Expr> init_desc_args;
    if (call->op.same_as(create_tma_descriptor())) {
      init_desc_args.push_back(StringImm(tvm_tensormap_create_tiled));
    } else if (call->op.same_as(create_tma_im2col_descriptor())) {
      init_desc_args.push_back(StringImm(tvm_tensormap_create_im2col));
    } else {
      ICHECK(0) << call->op;
    }
    init_desc_args.push_back(var);
    for (size_t i = 0; i < call->args.size(); ++i) {
      if (i == 2U) {
        init_desc_args.push_back(
            ReplaceBaseVarAddr(call->args[i], root_base_var));
      } else {
        init_desc_args.push_back(call->args[i]);
      }
    }
    return init_desc_args;
  }

  static Stmt MakeInitDescStmt(const Var &var,
                               const Array<Expr> &init_desc_args) {
    // Allocate 128-byte, 64-byte-aligned TensorMap on stack.
    Call alloc_desc(var->ty, tirx::stack_alloca_op(),
                    {StringImm("tensormap"), IntImm::Int32(1)});
    Call init_desc(PrimType::Int(32), tirx::call_packed_op(), init_desc_args);
    return SeqStmt(
        {Bind(var, std::move(alloc_desc)), Evaluate(std::move(init_desc))});
  }

  Array<Stmt> prefetch_calls_;
  std::unordered_map<Call, Var, ffi::StructuralHash, ffi::StructuralEqual>
      desc_map_;
  std::unordered_map<const VarObj *, Expr> tensor_alias_source_;
  std::vector<DescInit> desc_inits_;
  Map<Var, Array<Expr>> init_desc_arg_map_;
  int launch_thread_depth_{0};
  bool disable_shuffle_elect_{false};
};

using namespace tirx::transform;

tvm::transform::Pass LowerHopperIntrin() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    bool disable_shuffle_elect =
        ctx->GetConfig<bool>(kDisableShuffleElect).value_or(false);
    return LowerHopperIntrin::Substitute(std::move(f), disable_shuffle_elect);
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerHopperIntrin");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.LowerHopperIntrin",
                        LowerHopperIntrin);
}
#endif // (CUDA_MAJOR_VERSION >= 12)

} // namespace tl
} // namespace tvm
