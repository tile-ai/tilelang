/*!
 * \file make_packed_api.cc
 * \brief Lower tirx::Function to use the TVM-FFI packed function API,
 *        aligned with tvm-tirx's LowerFFIABI pass.
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/module.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstddef>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "backend/common/target_utils.h"
#include "common/assume.h"
#include "common/attr.h"
#include "merge_if_stmt.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "tvm_ffi_binder.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char *kTileLangOutIdx = "tilelang_out_idx";
constexpr const char *kTileLangCalleeAllocatedOutputs =
    "tilelang_callee_allocated_outputs";
constexpr const char *kOutputStorageDTypeResolver =
    "tl.tvm_ffi.resolve_output_storage_dtype";

PrimType APIType(const PrimType &t) {
  ICHECK(!t.IsVoid()) << "Cannot pass void type through packed API.";
  ICHECK_EQ(t.lanes(), 1) << "Cannot pass vector type through packed API.";
  if (t.MatchesCode(DLDataTypeCode::kDLBool, DLDataTypeCode::kDLUInt,
                    DLDataTypeCode::kDLInt)) {
    return PrimType::Int(64);
  }
  ICHECK(t.MatchesCode(DLDataTypeCode::kDLFloat, DLDataTypeCode::kDLBfloat));
  return PrimType::Float(64);
}

struct OutputStorageInfo {
  PrimType dtype;
  Array<PrimExpr> shape;
  Optional<PrimExpr> packing_condition;
};

OutputStorageInfo ResolveOutputStorage(const TensorVar &tensor) {
  auto resolver = ffi::Function::GetGlobal(kOutputStorageDTypeResolver);
  ICHECK(resolver.has_value())
      << "Callee-allocated TVM-FFI outputs require global function `"
      << kOutputStorageDTypeResolver << "` to be registered";

  Any storage_dtype_result = (*resolver)(tensor.dtype());
  PrimType storage_dtype = [&]() -> PrimType {
    if (auto pt = storage_dtype_result.try_cast<PrimType>()) {
      return pt.value();
    }
    if (auto dt = storage_dtype_result.try_cast<DLDataType>()) {
      return PrimType(dt.value());
    }
    LOG(FATAL) << "Expected PrimType or DLDataType from `"
               << kOutputStorageDTypeResolver << "`, got "
               << storage_dtype_result.GetTypeKey();
    return PrimType::Int(8);
  }();

  PrimType logical_dtype = tensor.dtype();
  const int logical_bits = logical_dtype.bits() * logical_dtype.lanes();
  const int storage_bits = storage_dtype.bits() * storage_dtype.lanes();
  ICHECK_GT(logical_bits, 0) << "Invalid logical dtype " << logical_dtype
                             << " for output tensor " << tensor->name;
  ICHECK_GE(storage_bits, logical_bits)
      << "Torch storage dtype " << storage_dtype << " for logical dtype "
      << logical_dtype << " cannot use fewer bits per storage element";
  ICHECK_EQ(storage_bits % logical_bits, 0)
      << "Torch storage dtype " << storage_dtype << " for logical dtype "
      << logical_dtype << " must contain an integral number of logical values";

  Array<PrimExpr> storage_shape = tensor.shape();
  Optional<PrimExpr> packing_condition;
  const int packing_factor = storage_bits / logical_bits;
  if (packing_factor > 1) {
    ICHECK(!storage_shape.empty()) << "Packed output dtype " << logical_dtype
                                   << " requires at least one shape dimension";
    PrimExpr logical_extent = storage_shape.back();
    PrimExpr factor = MakeConst(logical_extent.ty(), packing_factor);
    packing_condition =
        prim::FloorMod(logical_extent, factor) == MakeZero(logical_extent.ty());
    storage_shape.Set(storage_shape.size() - 1,
                      prim::FloorDiv(logical_extent, factor));
  }
  return {storage_dtype, storage_shape, packing_condition};
}

Stmt StoreFFIAny(Expr result, int type_index, Expr value) {
  return SeqStmt({
      Evaluate(Call(PrimType::Int(32), tirx::abi_field_set_op(),
                    {result, IntImm::Int32(0),
                     IntImm::Int32(tirx::kTVMFFIAnyTypeIndex),
                     IntImm::Int32(type_index)})),
      Evaluate(
          Call(PrimType::Int(32), tirx::abi_field_set_op(),
               {result, IntImm::Int32(0),
                IntImm::Int32(tirx::kTVMFFIAnyZeroPadding), IntImm::Int32(0)})),
      Evaluate(
          Call(PrimType::Int(32), tirx::abi_field_set_op(),
               {result, IntImm::Int32(0),
                IntImm::Int32(tirx::kTVMFFIAnyUnionValue), std::move(value)})),
  });
}

class ReturnRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ReturnRewriter(Var ret_var) : ret_var_(std::move(ret_var)) {}

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *node,
                            InplaceMode inplace_mode) override {
    bool is_parallel =
        node->kind == ForKind::kParallel &&
        !(prim::IsOne(Range::GetExtentFromBeginEnd(node->begin, node->end)) &&
          node->HasTrivialStep() && node->annotations.empty());
    if (is_parallel)
      in_parallel_ += 1;
    auto ret = StmtExprMutator::Mutate_(node, inplace_mode);
    if (is_parallel)
      in_parallel_ -= 1;
    return ret;
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *node,
                            InplaceMode inplace_mode) override {
    bool is_parallel = node->op.same_as(tirx::parallel_launch_op());
    if (is_parallel)
      in_parallel_ += 1;
    auto ret = StmtExprMutator::Mutate_(node, inplace_mode);
    if (is_parallel)
      in_parallel_ -= 1;
    return ret;
  }

  UnchangedOr<Stmt> Mutate_(const ReturnObj *node,
                            InplaceMode inplace_mode) override {
    (void)inplace_mode;
    ICHECK_EQ(in_parallel_, 0) << "Return cannot be used in parallel scope.";
    return Return(Call(PrimType::Int(32), tirx::store_return_op(),
                       {ret_var_, node->value}),
                  node->loc);
  }

private:
  Var ret_var_;
  int in_parallel_{0};
};

class SubroutineCallRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Optional<Stmt> Apply(const Map<GlobalVar, String> &packed_func_methods,
                              Stmt stmt) {
    auto rewriter =
        ffi::make_object<SubroutineCallRewriter>(packed_func_methods);
    stmt =
        rewriter->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    if (rewriter->made_change_) {
      return stmt;
    }
    return std::nullopt;
  }

  explicit SubroutineCallRewriter(
      const Map<GlobalVar, String> &packed_func_methods)
      : packed_func_methods_(packed_func_methods) {}

private:
  UnchangedOr<Expr> Mutate_(const CallObj *op,
                            InplaceMode inplace_mode) override {
    auto node = StmtExprMutator::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(GetRef<Expr>(op))
                    .as_or_throw<Call>();

    if (auto *gvar_ptr = node->op.as<GlobalVarObj>()) {
      auto gvar = GetRef<GlobalVar>(gvar_ptr);
      if (auto symbol = packed_func_methods_.Get(gvar)) {
        Array<Expr> cpacked_args;
        cpacked_args.push_back(StringImm(symbol.value()));
        for (const Expr &arg : node->args) {
          cpacked_args.push_back(arg);
        }
        // Push an empty handle to match the C packed calling convention.
        cpacked_args.push_back(tirx::ConstHandle(0));
        made_change_ = true;
        return Call(node->ty, tirx::call_cpacked_op(), cpacked_args,
                    std::nullopt, {}, node->loc);
      }
    }
    return node;
  }

  const Map<GlobalVar, String> &packed_func_methods_;
  bool made_change_{false};
};

struct AssumeRuntimeCheck {
  PrimExpr condition;
  Array<StringImm> message_parts;
  Location loc;
};

class AssumeRuntimeCheckExtractor : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static SeqStmt Extract(const SeqStmt &body,
                         std::vector<AssumeRuntimeCheck> *runtime_checks) {
    auto extractor =
        ffi::make_object<AssumeRuntimeCheckExtractor>(runtime_checks);
    return extractor->Mutate(body, InplaceMode::kDisallow)
        .ValueOrUnchanged(body);
  }

  explicit AssumeRuntimeCheckExtractor(
      std::vector<AssumeRuntimeCheck> *runtime_checks)
      : runtime_checks_(runtime_checks) {}

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    const auto *call = op->value.as<CallObj>();
    if (call == nullptr || !call->op.same_as(tirx::assume_always_op()) ||
        !AssumeRequiresRuntimeCheck(call) || call->args.empty()) {
      return ffi::Unchanged();
    }
    auto cond = call->args[0].as<PrimExpr>();
    if (!cond.has_value()) {
      return ffi::Unchanged();
    }
    Optional<String> msg = GetAssumeMessage(call);
    Array<StringImm> message_parts;
    if (msg.has_value()) {
      message_parts.push_back(StringImm(msg.value()));
    } else {
      std::ostringstream os;
      os << "Assume: " << cond.value();
      message_parts.push_back(StringImm(os.str()));
    }
    if (conditional_scope_depth_ == 0) {
      runtime_checks_->push_back(
          {cond.value(), std::move(message_parts), op->loc});
    }
    // Strip the runtime-check marker; keep the pure optimizer assumption.
    return MakeAssumeAlwaysStmt(cond.value(), /*requires_runtime_check=*/false,
                                msg, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode inplace_mode) final {
    ++conditional_scope_depth_;
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    --conditional_scope_depth_;
    return res;
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    ++conditional_scope_depth_;
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    --conditional_scope_depth_;
    return res;
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *op,
                            InplaceMode inplace_mode) final {
    ++conditional_scope_depth_;
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    --conditional_scope_depth_;
    return res;
  }

private:
  std::vector<AssumeRuntimeCheck> *runtime_checks_;
  int conditional_scope_depth_{0};
};

struct UsedTensorDetector : public StmtExprVisitor {
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  UsedTensorDetector(
      const std::unordered_set<const VarObj *> &tensor_params,
      const std::unordered_map<const VarObj *, std::vector<const VarObj *>>
          &shape2params)
      : tensor_params(tensor_params), shape2params(shape2params) {}

  Optional<VisitInterrupt> Visit_(const VarObj *op) override {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      if (tensor_params.count(op)) {
        used_params_by_data.insert(op);
      }
      if (shape2params.count(op)) {
        used_shape_vars.insert(op);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) override {
    if (const auto *v = op->dest.as<VarObj>()) {
      if (tensor_params.count(v)) {
        used_params_by_data.insert(v);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) override {
    if (const auto *v = op->source.as<VarObj>()) {
      if (tensor_params.count(v)) {
        used_params_by_data.insert(v);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  const std::unordered_set<const VarObj *> &tensor_params;
  const std::unordered_map<const VarObj *, std::vector<const VarObj *>>
      &shape2params;
  std::unordered_set<const VarObj *> used_params_by_data;
  std::unordered_set<const VarObj *> used_shape_vars;
};

void FlattenAppend(const Stmt &stmt, Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      FlattenAppend(s, out);
    }
  } else {
    out->push_back(stmt);
  }
}

SeqStmt AppendStmts(const std::vector<std::vector<Stmt>> &blocks,
                    const Stmt &tail) {
  Array<Stmt> out;
  for (const auto &block : blocks) {
    for (const Stmt &s : block) {
      FlattenAppend(s, &out);
    }
  }
  FlattenAppend(tail, &out);
  return SeqStmt(std::move(out));
}

Optional<int64_t> TryExtractInt(const Any &val) {
  if (const auto *imm = val.as<IntImmObj>()) {
    return IntImmVal(imm);
  }
  if (auto i = val.try_cast<int64_t>()) {
    return *i;
  }
  if (auto b = val.try_cast<bool>()) {
    return *b ? 1 : 0;
  }
  return std::nullopt;
}

bool HasNonzeroAttr(const tirx::Function &func, const char *key) {
  if (auto val = func->attrs->dict.Get(key)) {
    if (auto i = TryExtractInt(val.value())) {
      return *i != 0;
    }
  }
  return false;
}

} // namespace

inline Stmt MakeAssertEQ(PrimExpr lhs, PrimExpr rhs, const std::string &msg) {
  return AssertStmt(lhs == rhs, StringImm("RuntimeError"),
                    Array<StringImm>({StringImm(msg)}));
}

inline Stmt MakeAssertNotNull(Expr ptr, const std::string &msg) {
  PrimExpr isnull =
      Call(PrimType::Bool(), tirx::isnullptr_op(), {std::move(ptr)})
          .as_or_throw<PrimExpr>();
  return AssertStmt(prim::Not(isnull), StringImm("RuntimeError"),
                    Array<StringImm>({StringImm(msg)}));
}

Optional<String> RequiresPackedAPI(const tirx::Function &func) {
  if (func->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
    return std::nullopt;
  }
  if (auto opt = func->GetAttr(tvm::attr::kCallingConv)) {
    if (opt.value() != CallingConv::kDefault) {
      return std::nullopt;
    }
  }

  // Source kernels must stay as direct GlobalVar calls until
  // LowerDeviceKernelLaunch can turn them into device launches using the
  // selected external CUDA entry symbol.
  if (func->GetAttr<String>(tl::attr::kCodeBlockSource)) {
    return std::nullopt;
  }

  auto global_symbol = func->GetAttr(tvm::attr::kGlobalSymbol);
  if (!global_symbol.has_value()) {
    return std::nullopt;
  }
  return global_symbol.value();
}

std::vector<int> GetCalleeAllocatedOutputIndices(const tirx::Function &func) {
  if (!HasNonzeroAttr(func, kTileLangCalleeAllocatedOutputs) ||
      !func->GetAttr(tirx::attr::kIsEntryFunc).value_or(false)) {
    return {};
  }

  auto output_attr = func->attrs->dict.Get(kTileLangOutIdx);
  ICHECK(output_attr.has_value())
      << kTileLangCalleeAllocatedOutputs << " requires a non-empty "
      << kTileLangOutIdx << " attribute listing the output parameters";
  auto raw_arr = output_attr.value().try_cast<Array<Any>>();
  ICHECK(raw_arr.has_value() && !raw_arr.value().empty())
      << kTileLangCalleeAllocatedOutputs << " requires a non-empty "
      << kTileLangOutIdx << " attribute listing the output parameters";

  std::vector<int> indices;
  std::unordered_set<int> seen;
  const int num_params = static_cast<int>(func->params.size());
  for (const Any &raw_index : raw_arr.value()) {
    auto val = TryExtractInt(raw_index);
    ICHECK(val.has_value()) << kTileLangOutIdx << " expects integer entries";
    int index = static_cast<int>(*val);
    if (index < 0) {
      index += num_params;
    }
    ICHECK_GE(index, 0) << kTileLangOutIdx << " index " << *val
                        << " is out of range for a function with " << num_params
                        << " parameters";
    ICHECK_LT(index, num_params) << kTileLangOutIdx << " index " << *val
                                 << " is out of range for a function with "
                                 << num_params << " parameters";
    ICHECK(seen.insert(index).second)
        << kTileLangOutIdx << " contains duplicate index " << *val;

    const Var &param = func->params[index];
    ICHECK(param->ty.as<TensorTypeObj>() != nullptr)
        << kTileLangOutIdx << " index " << *val
        << " does not refer to a TensorVar parameter";
    indices.push_back(index);
  }
  return indices;
}

tirx::Function
MakePackedAPI(tirx::Function func,
              const std::vector<int> &callee_allocated_output_indices) {
  auto global_symbol = RequiresPackedAPI(func);
  if (!global_symbol.has_value()) {
    return func;
  }
  const bool use_callee_allocated_output_abi =
      !callee_allocated_output_indices.empty();
  std::unordered_set<int> callee_allocated_output_index_set(
      callee_allocated_output_indices.begin(),
      callee_allocated_output_indices.end());
  std::string name_hint = global_symbol.value();

  Target target = [&]() {
    auto opt = func->GetAttr(tvm::attr::kTarget);
    ICHECK(opt.has_value())
        << "MakePackedAPI required the function to be annotated with "
           "tvm::attr::kTarget ("
        << tvm::attr::kTarget.name << "), but the function only has attributes "
        << func->attrs;
    return opt.value();
  }();
  int target_device_type = target->GetTargetDeviceType();

  // A function without a host target has already been lowered.
  auto opt_target_host = target->GetHost();
  if (!opt_target_host.has_value()) {
    return func;
  }
  Target target_host = opt_target_host.value();

  auto *func_ptr = func.CopyOnWrite();
  std::vector<AssumeRuntimeCheck> assume_runtime_checks;
  func_ptr->body = AssumeRuntimeCheckExtractor::Extract(func_ptr->body,
                                                        &assume_runtime_checks);

  int num_args = static_cast<int>(func_ptr->params.size());
  if (use_callee_allocated_output_abi) {
    num_args -= static_cast<int>(callee_allocated_output_indices.size());
    num_args += 1;
  }

  // Packed ABI parameters: (void* self_handle, TVMFFIAny* args, int num_args,
  // TVMFFIAny* result)
  Var v_self_handle("self_handle", PtrType::VoidPtrType());
  Var v_packed_args("args", PtrType::VoidPtrType());
  PrimVar v_num_packed_args("num_args", PrimType::Int(32));
  Var v_result("result", PtrType::VoidPtrType());

  // Device context
  PrimVar device_id("dev_id", PrimType::Int(32));
  IntImm device_type = IntImm::Int32(target_device_type);

  std::vector<Stmt> seq_init;
  std::unordered_map<const VarObj *, Expr> vmap;
  TVMFFIABIBuilder binder(&vmap);
  TVMFFIABIBuilder output_binder(&vmap);

  std::unordered_set<const VarObj *> host_mapped_tensors;
  if (auto raw_opt = func->attrs->dict.Get("tl.host_mapped_params")) {
    ICHECK(target_device_type == kDLCUDA || TargetIsAscend(target))
        << "Host-mapped buffers require a CUDA or Ascend target";
    auto raw_arr = raw_opt.value().try_cast<Array<Any>>();
    ICHECK(raw_arr.has_value());
    for (const Any &elem : raw_arr.value()) {
      auto idx = TryExtractInt(elem);
      ICHECK(idx.has_value());
      int i = static_cast<int>(*idx);
      ICHECK(i >= 0 && i < static_cast<int>(func->params.size()));
      Var param = func->params[i];
      ICHECK(param->ty.as<TensorTypeObj>() != nullptr);
      host_mapped_tensors.insert(param.get());
    }
  }
  if (!host_mapped_tensors.empty()) {
    binder.Bind(device_id,
                Call(PrimType::Int(32), tirx::call_packed_op(),
                     {StringImm(target_device_type == kDLCUDA
                                    ? "tl.cuda.current_device"
                                    : "tl.ascend.current_device")}),
                name_hint + ".device_id", true);
  }

  // Load i-th packed argument as a primitive type.
  auto f_load_prim_arg = [&](PrimType arg_type, int i) -> PrimExpr {
    Array<Expr> call_args{v_packed_args, IntImm::Int32(i),
                          IntImm::Int32(tirx::kTVMFFIAnyUnionValue)};
    PrimType api_type = APIType(arg_type);
    PrimExpr res = Call(api_type, tirx::abi_field_get_op(), call_args)
                       .as_or_throw<PrimExpr>();
    if (api_type != arg_type) {
      res = prim::cast(res, arg_type);
    }
    return res;
  };

  // Load i-th packed argument as a void* pointer.
  auto f_load_ptr_arg = [&](int i) -> Expr {
    return Call(PtrType::VoidPtrType(), tirx::abi_field_get_op(),
                {v_packed_args, IntImm::Int32(i),
                 IntImm::Int32(tirx::kTVMFFIAnyUnionValue)});
  };

  // Assert argument count and non-null args pointer.
  seq_init.push_back(
      MakeAssertEQ(v_num_packed_args, IntImm::Int32(num_args), [&]() {
        std::ostringstream error_message;
        error_message << name_hint << ": num_args should be " << num_args;
        return error_message.str();
      }()));
  if (num_args > 0) {
    seq_init.push_back(
        MakeAssertNotNull(v_packed_args, name_hint + ": args pointer is NULL"));
  }

  // Collect tensor parameters and their shape/stride/offset symbolic variables.
  std::unordered_set<const VarObj *> tensor_params;
  std::unordered_map<const VarObj *, std::vector<const VarObj *>>
      shape_var2params;
  for (const Var &param : func_ptr->params) {
    if (auto tv = param.as<TensorVar>()) {
      tensor_params.insert(param.get());
      for (const Var &sym : UndefinedVars(tv.value().ty())) {
        shape_var2params[sym.get()].push_back(param.get());
      }
    }
  }

  auto detector =
      ffi::make_object<UsedTensorDetector>(tensor_params, shape_var2params);
  detector->Visit(func_ptr->body);

  // Callee-allocated output shapes are evaluated by the entry stub itself.
  if (use_callee_allocated_output_abi) {
    for (int output_index : callee_allocated_output_indices) {
      TensorVar tensor =
          func_ptr->params[output_index].as_or_throw<TensorVar>();
      for (const Var &sym : UndefinedVars(tensor.ty())) {
        detector->used_shape_vars.insert(sym.get());
      }
    }
  }

  std::unordered_set<const VarObj *> used_param_tensors =
      detector->used_params_by_data;

  std::vector<std::pair<Expr, Var>> var_def;
  std::vector<std::pair<Var, TensorVar>> tensor_def;

  int packed_arg_index = 0;
  for (int i = 0; i < static_cast<int>(func_ptr->params.size()); ++i) {
    if (callee_allocated_output_index_set.count(i)) {
      continue;
    }
    Var param = func_ptr->params[i];
    PrimVar type_index(std::string(param->name) + ".type_index",
                       PrimType::Int(32));
    seq_init.push_back(
        Bind(type_index, Call(PrimType::Int(32), tirx::abi_field_get_op(),
                              {v_packed_args, IntImm::Int32(packed_arg_index),
                               IntImm::Int32(tirx::kTVMFFIAnyTypeIndex)})));

    if (auto tv_opt = param.as<TensorVar>()) {
      TensorVar tensor = tv_opt.value();
      std::ostringstream msg;
      msg << "kernel " << name_hint << " input " << tensor->name
          << " expected pointer or tensor handle";
      seq_init.emplace_back(AssertStmt(
          type_index == IntImm::Int32(TypeIndex::kTVMFFINone) ||
              type_index == IntImm::Int32(TypeIndex::kTVMFFIOpaquePtr) ||
              type_index == IntImm::Int32(TypeIndex::kTVMFFIDLTensorPtr) ||
              type_index >= IntImm::Int32(TypeIndex::kTVMFFIStaticObjectBegin),
          StringImm("RuntimeError"), Array<StringImm>({StringImm(msg.str())})));

      const int64_t object_cell_offset = sizeof(TVMFFIObject);
      static_assert(object_cell_offset == 24);
      Expr raw_ptr = f_load_ptr_arg(packed_arg_index);
      Expr handle_from_tensor =
          Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
               {raw_ptr, IntImm::Int64(object_cell_offset)});
      Expr arg_value =
          Call(PtrType::VoidPtrType(), prim::if_then_else_op(),
               {type_index == IntImm::Int32(TypeIndex::kTVMFFITensor),
                handle_from_tensor, raw_ptr});

      Var handle(std::string(tensor->name) + "_handle", PtrType::VoidPtrType());
      var_def.emplace_back(arg_value, handle);
      tensor_def.emplace_back(handle, tensor);
      if (used_param_tensors.count(tensor.get())) {
        used_param_tensors.insert(handle.get());
      }
      if (host_mapped_tensors.count(tensor.get())) {
        host_mapped_tensors.insert(handle.get());
      }
    } else if (IsHandleType(param->ty)) {
      std::string display_name = param->name;
      const char *suffix = "_handle";
      if (display_name.size() >= 7 &&
          display_name.compare(display_name.size() - 7, 7, suffix) == 0) {
        display_name.erase(display_name.size() - 7);
      }
      std::ostringstream msg;
      msg << "kernel " << name_hint << " input " << display_name
          << " expected pointer or tensor handle";
      seq_init.emplace_back(AssertStmt(
          type_index == IntImm::Int32(TypeIndex::kTVMFFINone) ||
              type_index == IntImm::Int32(TypeIndex::kTVMFFIOpaquePtr) ||
              type_index == IntImm::Int32(TypeIndex::kTVMFFIDLTensorPtr) ||
              type_index >= IntImm::Int32(TypeIndex::kTVMFFIStaticObjectBegin),
          StringImm("RuntimeError"), Array<StringImm>({StringImm(msg.str())})));

      const int64_t object_cell_offset = sizeof(TVMFFIObject);
      Expr raw_ptr = f_load_ptr_arg(packed_arg_index);
      Expr handle_from_tensor =
          Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
               {raw_ptr, IntImm::Int64(object_cell_offset)});
      Expr arg_value =
          Call(PtrType::VoidPtrType(), prim::if_then_else_op(),
               {type_index == IntImm::Int32(TypeIndex::kTVMFFITensor),
                handle_from_tensor, raw_ptr});
      if (!arg_value->ty.same_as(param->ty)) {
        arg_value = tirx::reinterpret(param->ty, arg_value);
      }
      var_def.emplace_back(arg_value, param);
    } else {
      PrimType dtype = param->ty.as_or_throw<PrimType>();
      PrimExpr arg_value = MakeZero(dtype);
      if (IsBoolType(dtype)) {
        std::ostringstream msg;
        msg << "kernel " << name_hint << " scalar " << param->name
            << " expected boolean";
        seq_init.emplace_back(
            AssertStmt(type_index == IntImm::Int32(TypeIndex::kTVMFFIBool) ||
                           type_index == IntImm::Int32(TypeIndex::kTVMFFIInt),
                       StringImm("RuntimeError"),
                       Array<StringImm>({StringImm(msg.str())})));
        arg_value =
            prim::cast(f_load_prim_arg(PrimType::Int(64), packed_arg_index),
                       PrimType::Bool());
      } else if (IsIntType(dtype) || IsUIntType(dtype)) {
        std::ostringstream msg;
        msg << "kernel " << name_hint << " scalar " << param->name
            << " expected integer";
        seq_init.emplace_back(
            AssertStmt(type_index == IntImm::Int32(TypeIndex::kTVMFFIInt) ||
                           type_index == IntImm::Int32(TypeIndex::kTVMFFIBool),
                       StringImm("RuntimeError"),
                       Array<StringImm>({StringImm(msg.str())})));
        arg_value = f_load_prim_arg(dtype, packed_arg_index);
      } else {
        ICHECK(IsFloatType(dtype));
        std::ostringstream msg;
        msg << "kernel " << name_hint << " scalar " << param->name
            << " expected float";
        seq_init.emplace_back(
            AssertStmt(type_index == IntImm::Int32(TypeIndex::kTVMFFIFloat) ||
                           type_index == IntImm::Int32(TypeIndex::kTVMFFIInt) ||
                           type_index == IntImm::Int32(TypeIndex::kTVMFFIBool),
                       StringImm("RuntimeError"),
                       Array<StringImm>({StringImm(msg.str())})));
        arg_value = prim::Select(
            type_index == IntImm::Int32(TypeIndex::kTVMFFIFloat),
            f_load_prim_arg(dtype, packed_arg_index),
            prim::cast(f_load_prim_arg(PrimType::Int(64), packed_arg_index),
                       dtype));
      }
      var_def.emplace_back(arg_value, param);
    }
    ++packed_arg_index;
  }

  if (use_callee_allocated_output_abi) {
    const int anchor_index = packed_arg_index++;
    PrimVar anchor_type_index("allocator_anchor.type_index", PrimType::Int(32));
    seq_init.push_back(Bind(anchor_type_index,
                            Call(PrimType::Int(32), tirx::abi_field_get_op(),
                                 {v_packed_args, IntImm::Int32(anchor_index),
                                  IntImm::Int32(tirx::kTVMFFIAnyTypeIndex)})));
    seq_init.emplace_back(AssertStmt(
        anchor_type_index == IntImm::Int32(TypeIndex::kTVMFFITensor),
        StringImm("RuntimeError"),
        Array<StringImm>(
            {StringImm(name_hint + ": allocator anchor must be a Tensor")})));

    Expr anchor_object = f_load_ptr_arg(anchor_index);
    seq_init.push_back(MakeAssertNotNull(
        anchor_object, name_hint + ": allocator anchor is NULL"));
    Expr anchor_tensor =
        Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
             {anchor_object,
              IntImm::Int64(static_cast<int64_t>(sizeof(TVMFFIObject)))});
    PrimExpr anchor_device_type =
        Call(PrimType::Int(32), tirx::abi_field_get_op(),
             {anchor_tensor, IntImm::Int32(0),
              IntImm::Int32(tirx::kDLTensorDeviceType)})
            .as_or_throw<PrimExpr>();
    seq_init.push_back(MakeAssertEQ(
        anchor_device_type, device_type,
        name_hint + ": allocator anchor has the wrong device type"));
    PrimExpr anchor_device_id =
        Call(PrimType::Int(32), tirx::abi_field_get_op(),
             {anchor_tensor, IntImm::Int32(0),
              IntImm::Int32(tirx::kDLTensorDeviceId)})
            .as_or_throw<PrimExpr>();
    binder.Bind(device_id, anchor_device_id,
                name_hint + ".allocator_anchor.device_id", true);
  }

  ICHECK_EQ(packed_arg_index, num_args);

  Array<Var> args{v_self_handle, v_packed_args, v_num_packed_args, v_result};

  for (const auto &[expr, param] : var_def) {
    binder.Bind(param, expr, name_hint + "." + std::string(param->name), true);
  }

  binder.BindDLTensors(tensor_def, device_type, device_id, name_hint,
                       used_param_tensors, detector->used_shape_vars,
                       host_mapped_tensors);

  std::vector<Stmt> output_allocation;
  std::vector<Stmt> callee_allocated_output_return;
  std::vector<std::pair<Var, TensorVar>> output_tensor_def;
  std::vector<Expr> output_object_handles;
  Var output_storage("callee_allocated_output_storage", PtrType::VoidPtrType());
  Var output_shape_storage("callee_allocated_output_shape_storage",
                           PtrType::VoidPtrType());
  Var output_prototype_storage("callee_allocated_output_prototype_storage",
                               PtrType::VoidPtrType());

  if (use_callee_allocated_output_abi) {
    const int num_outputs =
        static_cast<int>(callee_allocated_output_indices.size());
    std::vector<OutputStorageInfo> output_storage_info;
    output_storage_info.reserve(num_outputs);
    const int num_storage_cells =
        num_outputs == 1 ? num_outputs : 2 * num_outputs;
    int num_output_dims = 0;
    for (int param_index : callee_allocated_output_indices) {
      TensorVar tensor = func_ptr->params[param_index].as_or_throw<TensorVar>();
      output_storage_info.push_back(ResolveOutputStorage(tensor));
      num_output_dims +=
          static_cast<int>(output_storage_info.back().shape.size());
    }

    output_allocation.push_back(Bind(
        output_storage,
        Call(PtrType::VoidPtrType(), tirx::stack_alloca_op(),
             {StringImm("tvm_ffi_any"), IntImm::Int32(num_storage_cells)})));
    output_allocation.push_back(
        Bind(output_shape_storage,
             Call(PtrType::VoidPtrType(), tirx::stack_alloca_op(),
                  {StringImm("shape"),
                   IntImm::Int32(std::max(1, num_output_dims))})));
    output_allocation.push_back(
        Bind(output_prototype_storage,
             Call(PtrType::VoidPtrType(), tirx::stack_alloca_op(),
                  {StringImm("array"), IntImm::Int32(num_outputs)})));

    for (int output_ordinal = 0; output_ordinal < num_outputs;
         ++output_ordinal) {
      const Optional<PrimExpr> &packing_condition =
          output_storage_info[output_ordinal].packing_condition;
      if (packing_condition.has_value()) {
        int param_index = callee_allocated_output_indices[output_ordinal];
        TensorVar tensor =
            func_ptr->params[param_index].as_or_throw<TensorVar>();
        output_allocation.emplace_back(AssertStmt(
            packing_condition.value(), StringImm("RuntimeError"),
            Array<StringImm>({StringImm(
                name_hint + ": packed output " + std::string(tensor->name) +
                " has a final dimension that is not storage-aligned")})));
      }
    }

    std::unordered_set<const VarObj *> used_output_tensors;
    std::unordered_set<const VarObj *> output_shape_vars;
    constexpr int64_t kAnySize = sizeof(TVMFFIAny);
    constexpr int64_t kAnyValueOffset = offsetof(TVMFFIAny, v_ptr);
    static_assert(kAnySize == 16);
    static_assert(kAnyValueOffset == 8);
    int shape_offset = 0;

    for (int output_ordinal = 0; output_ordinal < num_outputs;
         ++output_ordinal) {
      int param_index = callee_allocated_output_indices[output_ordinal];
      TensorVar tensor = func_ptr->params[param_index].as_or_throw<TensorVar>();
      const OutputStorageInfo &storage_info =
          output_storage_info[output_ordinal];

      for (const Var &sym : UndefinedVars(tensor.ty())) {
        output_shape_vars.insert(sym.get());
        ICHECK(vmap.count(sym.get()))
            << "Cannot infer symbolic variable " << sym
            << " required by callee-allocated output tensor " << tensor->name
            << " in " << name_hint
            << "; bind it from an input tensor or scalar parameter";
      }

      for (size_t dim = 0; dim < storage_info.shape.size(); ++dim) {
        output_allocation.push_back(Evaluate(
            Call(PrimType::Int(32), tirx::abi_field_set_op(),
                 {output_shape_storage,
                  IntImm::Int32(shape_offset + static_cast<int>(dim)),
                  IntImm::Int32(tirx::kInt64ArrayElem),
                  prim::cast(storage_info.shape[dim], PrimType::Int(64))})));
      }
      Expr shape_ptr =
          Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
               {output_shape_storage,
                IntImm::Int64(shape_offset *
                              static_cast<int64_t>(sizeof(int64_t)))});
      shape_offset += static_cast<int>(storage_info.shape.size());

      auto set_prototype_field = [&](tirx::TVMStructFieldKind field,
                                     Expr value) {
        output_allocation.push_back(Evaluate(
            Call(PrimType::Int(32), tirx::abi_field_set_op(),
                 {output_prototype_storage, IntImm::Int32(output_ordinal),
                  IntImm::Int32(static_cast<int>(field)), std::move(value)})));
      };
      set_prototype_field(tirx::kDLTensorData, tirx::ConstHandle(0));
      set_prototype_field(tirx::kDLTensorShape, shape_ptr);
      set_prototype_field(tirx::kDLTensorStrides, tirx::ConstHandle(0));
      set_prototype_field(
          tirx::kDLTensorNDim,
          IntImm::Int32(static_cast<int64_t>(storage_info.shape.size())));
      set_prototype_field(tirx::kDLTensorTypeCode,
                          IntImm(PrimType::UInt(8), storage_info.dtype.code()));
      set_prototype_field(tirx::kDLTensorTypeBits,
                          IntImm(PrimType::UInt(8), storage_info.dtype.bits()));
      set_prototype_field(
          tirx::kDLTensorTypeLanes,
          IntImm(PrimType::UInt(16), storage_info.dtype.lanes()));
      set_prototype_field(tirx::kDLTensorByteOffset,
                          IntImm(PrimType::UInt(64), 0));
      set_prototype_field(tirx::kDLTensorDeviceId, device_id);
      set_prototype_field(tirx::kDLTensorDeviceType, device_type);

      Expr prototype =
          Call(PtrType::VoidPtrType(), tirx::abi_field_get_op(),
               {output_prototype_storage, IntImm::Int32(output_ordinal),
                IntImm::Int32(tirx::kDLTensorAddr)});
      Expr output_slot =
          Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
               {output_storage,
                IntImm::Int64(output_ordinal * kAnySize + kAnyValueOffset)});
      PrimVar allocation_status(
          std::string(tensor->name) + ".allocation_status", PrimType::Int(32));
      output_allocation.push_back(Bind(
          allocation_status,
          Call(PrimType::Int(32), tirx::call_extern_op(),
               {StringImm("TVMFFIEnvTensorAlloc"), prototype, output_slot})));

      Array<Stmt> allocation_failure_cleanup;
      for (int previous = 0; previous < output_ordinal; ++previous) {
        Expr previous_handle =
            Call(PtrType::VoidPtrType(), tirx::abi_field_get_op(),
                 {output_storage, IntImm::Int32(previous),
                  IntImm::Int32(tirx::kTVMFFIAnyUnionValue)});
        allocation_failure_cleanup.push_back(
            Evaluate(Call(PrimType::Int(32), tirx::call_extern_op(),
                          {StringImm("TVMFFIObjectDecRef"), previous_handle})));
      }
      allocation_failure_cleanup.push_back(
          Evaluate(Call(PrimType::Void(), tirx::throw_last_error_op(), {})));
      output_allocation.push_back(
          If(allocation_status != IntImm::Int32(0),
             SeqStmt(std::move(allocation_failure_cleanup))));

      Expr output_object =
          Call(PtrType::VoidPtrType(), tirx::abi_field_get_op(),
               {output_storage, IntImm::Int32(output_ordinal),
                IntImm::Int32(tirx::kTVMFFIAnyUnionValue)});
      output_object_handles.push_back(output_object);
      Expr output_tensor =
          Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
               {output_object,
                IntImm::Int64(static_cast<int64_t>(sizeof(TVMFFIObject)))});
      Var out_handle(std::string(tensor->name) + "_handle",
                     PtrType::VoidPtrType());
      output_binder.Bind(out_handle, output_tensor,
                         name_hint + "." + std::string(tensor->name), true);
      output_tensor_def.emplace_back(out_handle, tensor);
      used_output_tensors.insert(out_handle.get());
      used_output_tensors.insert(tensor.get());
    }

    output_binder.BindDLTensors(output_tensor_def, device_type, device_id,
                                name_hint, used_output_tensors,
                                output_shape_vars);

    if (num_outputs == 1) {
      callee_allocated_output_return.push_back(StoreFFIAny(
          v_result, TypeIndex::kTVMFFITensor, output_object_handles[0]));
    } else {
      Expr array_args =
          Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
               {output_storage, IntImm::Int64(num_outputs * kAnySize)});
      for (int i = 0; i < num_outputs; ++i) {
        Expr arg_cell =
            Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
                 {array_args, IntImm::Int64(i * kAnySize)});
        callee_allocated_output_return.push_back(StoreFFIAny(
            arg_cell, TypeIndex::kTVMFFITensor, output_object_handles[i]));
      }

      callee_allocated_output_return.push_back(Evaluate(
          Call(PrimType::Void(), tirx::call_packed_lowered_op(),
               {StringImm("ffi.Array"), array_args, IntImm::Int32(0),
                IntImm::Int32(num_outputs), v_result, IntImm::Int32(0)})));
      for (const Expr &output_object : output_object_handles) {
        callee_allocated_output_return.push_back(
            Evaluate(Call(PrimType::Int(32), tirx::call_extern_op(),
                          {StringImm("TVMFFIObjectDecRef"), output_object})));
      }
    }
    callee_allocated_output_return.push_back(Return(IntImm::Int32(0)));
  }

  // Update calling convention, host target, and FFI global symbol prefix.
  func =
      WithAttrs(std::move(func),
                {{tvm::attr::kCallingConv.name, CallingConv::kCPackedFunc},
                 {tvm::attr::kTarget.name, target_host},
                 {tvm::attr::kGlobalSymbol.name,
                  ffi::symbol::tvm_ffi_symbol_prefix + global_symbol.value()}});
  func_ptr = func.CopyOnWrite();

  bool need_set_device = vmap.count(device_id.get()) > 0;

  Stmt body = ffi::make_object<ReturnRewriter>(v_result)
                  ->Mutate(func_ptr->body, InplaceMode::kDisallow)
                  .ValueOrUnchanged(func_ptr->body);
  if (!assume_runtime_checks.empty()) {
    Array<Stmt> check_and_body;
    check_and_body.reserve(assume_runtime_checks.size() + 1);
    for (const AssumeRuntimeCheck &chk : assume_runtime_checks) {
      check_and_body.push_back(AssertStmt(chk.condition,
                                          StringImm("RuntimeError"),
                                          chk.message_parts, chk.loc));
    }
    FlattenAppend(body, &check_and_body);
    body = SeqStmt(std::move(check_and_body));
  }

  body =
      RegionStmt(tirx::compute_scope_op(), {StringImm(name_hint + "_compute_")},
                 {}, DictAttrs(), SeqStmt(std::move(body)));

  // Set device context inside compute launch.
  if (need_set_device) {
    if (runtime::DeviceAPI::NeedSetDevice(target_device_type)) {
      PrimVar status("set_device_status", PrimType::Int(32));
      Stmt set_device = Bind(
          status,
          Call(PrimType::Int(32), tirx::call_extern_op(),
               {StringImm("TVMBackendSetDevice"), device_type, device_id}));
      Stmt check_status =
          If(status != IntImm::Int32(0),
             SeqStmt({Evaluate(
                 Call(PrimType::Void(), tirx::throw_last_error_op(), {}))}));
      body = SeqStmt({set_device, check_status, body});
    }
  }

  if (use_callee_allocated_output_abi) {
    Array<Stmt> body_and_return;
    FlattenAppend(body, &body_and_return);
    for (const Stmt &s : callee_allocated_output_return) {
      FlattenAppend(s, &body_and_return);
    }
    body = SeqStmt(std::move(body_and_return));
  } else {
    body = SeqStmt({body, Return(IntImm::Int32(0))});
  }

  // Wrap declarations & output allocations & input assertions matching
  // tvm-tirx's MakePackedAPI / LowerFFIABI layout.
  body = AppendStmts({binder.DeclTensors(), output_allocation,
                      output_binder.InitNest(), output_binder.Asserts(),
                      output_binder.DeclTensors()},
                     body);

  if (need_set_device) {
    body = RegionStmt(tirx::device_context_op(), {device_type, device_id}, {},
                      DictAttrs(), SeqStmt(std::move(body)));
  }

  SeqStmt final_body =
      AppendStmts({seq_init, binder.InitNest(), binder.Asserts()}, body);

  func_ptr->body = final_body;
  func_ptr->params = args;

  Array<Var> undefined = UndefinedVars(func_ptr->body, func_ptr->params);
  ICHECK_EQ(undefined.size(), 0)
      << "In Function " << name_hint << " variables " << undefined
      << " are used, but are not passed in as API arguments";

  func_ptr->ret_type = PrimType::Int(32);
  return func;
}

tvm::transform::Pass MakePackedAPI() {
  using tvm::transform::Pass;
  auto pass_func = [](IRModule mod, const tvm::transform::PassContext &ctx) {
    (void)ctx;
    Map<GlobalVar, String> packed_func_methods;
    for (const auto &[gvar, base_func] : mod->functions) {
      if (auto opt = base_func.as<tirx::Function>()) {
        const auto &fn = opt.value();
        if (auto global_symbol = RequiresPackedAPI(fn)) {
          packed_func_methods.Set(gvar, global_symbol.value());
        }
      }
    }

    IRModuleObj *mptr = mod.CopyOnWrite();
    IRModule updates;

    for (const auto &[gvar, base_func] : mptr->functions) {
      if (auto opt = base_func.as<tirx::Function>()) {
        auto func = opt.value();
        if (func->GetAttr(tvm::attr::kDeclaration).value_or(false))
          continue;
        auto orig_func = func;

        if (auto body = SubroutineCallRewriter::Apply(packed_func_methods,
                                                      func->body)) {
          func.CopyOnWrite()->body = SeqStmt(body.value());
        }

        std::vector<int> callee_allocated_output_indices =
            GetCalleeAllocatedOutputIndices(func);
        func = MakePackedAPI(std::move(func), callee_allocated_output_indices);
        func = MergeIfStmtSubstitute(func);

        if (!func.same_as(orig_func)) {
          updates->Add(gvar, func);
        }
      }
    }

    if (!updates->functions.empty()) {
      mod.CopyOnWrite()->Update(updates);
    }
    return mod;
  };

  return tvm::transform::CreateModulePass(pass_func, 0, "tl.MakePackedAPI");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.MakePackedAPI",
                        []() { return MakePackedAPI(); });
}

} // namespace tl
} // namespace tvm
