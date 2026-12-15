/*!
 * \file metal/codegen/codegen_metal.cc
 */
#include "codegen_metal.h"
#include "config.h"

#include <tvm/ffi/extra/json.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/module.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "metal/op/builtin.h"
#include "op/builtin.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace codegen {

namespace {

const VarObj *UnwrapBufferVar(const Expr &expr) {
  if (const auto *var = expr.as<VarObj>()) {
    return var;
  }
  if (const auto *call = expr.as<CallObj>();
      call != nullptr && call->op.same_as(tirx::tensor_data_ptr_op()) &&
      !call->args.empty()) {
    return call->args[0].as<VarObj>();
  }
  return nullptr;
}

class CooperativeTensorUseCollector : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op()) &&
        !call->ty_args.empty()) {
      if (const auto *tensor_ty = call->ty_args[0].as<tirx::TensorTypeObj>()) {
        if (tensor_ty->scope.name() == "metal.cooperative_tensor") {
          uses_cooperative_tensor = true;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::cooperative_tensor_load()) ||
        op->op.same_as(tl::cooperative_tensor_store())) {
      uses_cooperative_tensor = true;
      needs_fragment_lane_vars = true;
    } else if (op->op.same_as(tl::cooperative_tensor_fill()) ||
               op->op.same_as(tl::cooperative_tensor_multiply_accumulate())) {
      uses_cooperative_tensor = true;
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool uses_cooperative_tensor{false};
  bool needs_fragment_lane_vars{false};
};

class ConstFolder : public tirx::StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ConstFolder(sym::Analyzer *analyzer) : analyzer_(analyzer) {}

  ffi::UnchangedOr<ffi::Any> Mutate(ffi::AnyView input,
                                    ffi::InplaceMode inplace_mode) final {
    auto res = StmtExprMutator::Mutate(input, inplace_mode);
    if (input.as<ExprObj>() != nullptr) {
      Expr orig = input.cast<Expr>();
      Expr cur = res.IsUnchanged()
                     ? orig
                     : std::move(res).ValueUnchecked().cast<Expr>();
      if (auto pe = cur.as<PrimExpr>()) {
        if (!pe.value().as<IntImmObj>() && !pe.value().as<VarObj>()) {
          PrimExpr simplified = (*analyzer_)->Simplify(pe.value());
          if (!simplified.same_as(orig)) {
            return ffi::Any(Expr(std::move(simplified)));
          }
          return ffi::Unchanged();
        }
      }
      if (!cur.same_as(orig)) {
        return ffi::Any(std::move(cur));
      }
      return ffi::Unchanged();
    }
    return res;
  }

private:
  sym::Analyzer *analyzer_;
};

class LocalVarCollector : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    local_vars.push_back(op->var.get());
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    local_vars.push_back(op->var.get());
    return StmtExprVisitor::Visit_(op);
  }

  std::vector<const VarObj *> local_vars;
};

class ForBodyCTScanner : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ForBodyCTScanner(
      const std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
          &ct_c_inlined,
      const std::unordered_map<Var, std::string, ffi::ObjectPtrHash,
                               ffi::ObjectPtrEqual> &ct_dtype)
      : ct_c_inlined_(ct_c_inlined), ct_dtype_(ct_dtype) {}

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
      body_has_alloc = true;
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::cooperative_tensor_fill()) ||
        op->op.same_as(tl::cooperative_tensor_load()) ||
        op->op.same_as(tl::cooperative_tensor_store()) ||
        op->op.same_as(tl::cooperative_tensor_multiply_accumulate())) {
      if (op->args.size() >= 2 && !op->args[1].as<IntImmObj>()) {
        if (const VarObj *var = UnwrapBufferVar(op->args[0])) {
          Var var_ref = ffi::GetRef<Var>(var);
          needs_ct_index_const = needs_ct_index_const ||
                                 ct_c_inlined_.count(var_ref) != 0 ||
                                 ct_dtype_.count(var_ref) != 0;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool body_has_alloc{false};
  bool needs_ct_index_const{false};

private:
  const std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      &ct_c_inlined_;
  const std::unordered_map<Var, std::string, ffi::ObjectPtrHash,
                           ffi::ObjectPtrEqual> &ct_dtype_;
};

std::string MetalAddressSpaceForStorageScope(const std::string &scope) {
  if (scope == "global") {
    return "device";
  }
  if (scope == "shared" || scope == "shared.dyn" || scope == "threadgroup") {
    return "threadgroup";
  }
  if (scope == "local" || scope == "local.var" || scope == "metal.simdgroup" ||
      scope == "metal.cooperative_tensor") {
    return "thread";
  }
  LOG(FATAL) << "Unknown Metal storage scope `" << scope << "`";
  return "";
}

int LaunchTagWorkDim(const ffi::String &tag) {
  if (tag == "tirx.use_dyn_shared_memory") {
    return 0;
  }
  std::string_view sv(tag.data(), tag.size());
  if (sv.ends_with(".z")) {
    return 3;
  }
  if (sv.ends_with(".y")) {
    return 2;
  }
  if (sv.ends_with(".x")) {
    return 1;
  }
  if (sv == "threadIdx" || sv == "blockIdx") {
    return 1;
  }
  return 0;
}

} // namespace

void CodeGenTileLangMetal::InitFuncState(const tirx::Function &f) {
  CodeGenTileLangCBase::InitFuncState(f);
  emitted_frag_lane_vars_ = false;
  emitted_metal_simdgroup_id_ = false;
  thread_idx_x_var_ = std::nullopt;
  block_idx_x_var_ = std::nullopt;
  block_idx_y_var_ = std::nullopt;
  active_mlx_swizzle_panel_ = 0;
  active_mlx_swizzle_log_ = 0;
  ct_c_inlined_.clear();
  ct_c_storage_elided_.clear();
  cooperative_tensor_dtype_.clear();
  simdgroup_dtype_.clear();
  auto ct_collector = ffi::make_object<CooperativeTensorUseCollector>();
  ct_collector->Visit(f->body);
  uses_cooperative_tensor_ = ct_collector->uses_cooperative_tensor;
  needs_fragment_lane_vars_ = ct_collector->needs_fragment_lane_vars;
  // analyze the data;
  for (const Var &arg : f->params) {
    if (arg->ty.as<tirx::TensorTypeObj>() != nullptr ||
        arg->ty.as<PtrTypeObj>() != nullptr ||
        (arg->ty.as<PrimTypeObj>() != nullptr &&
         arg->ty.as_or_throw<PrimType>().MatchesCode(
             DLDataTypeCode::kDLOpaqueHandle))) {
      alloc_storage_scope_[arg.get()] = runtime::MemoryScope::Global();
    }
  }
}

CodeGenTileLangMetal::CodeGenTileLangMetal(Target target)
    : target_(std::move(target)) {
  restrict_keyword_ = "__restrict";
  decl_stream << "union __TVMArgUnion {\n"
              << " int v_int[2];\n"
              << "};\n\n";
}

void CodeGenTileLangMetal::EmitPreamble_(std::ostream &os) const {
  os << "#include <metal_stdlib>\n";
  os << "#include <metal_simdgroup>\n";
  if (uses_cooperative_tensor_) {
    os << "#include "
          "<MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  }
  os << "#define TILELANG_PRAGMA_UNROLL _Pragma(\"clang loop "
        "unroll(full)\")\n";
  os << "using namespace metal;\n\n";
}

void CodeGenTileLangMetal::AddFunction(const GlobalVar &gvar,
                                       const tirx::Function &func) {
  (void)gvar;
  // clear previous generated state.
  this->InitFuncState(func);
  // skip the first underscore, so SSA variable starts from _1
  name_supply_->FreshName("v_");

  // add to alloc buffer type.
  auto global_symbol = func->GetAttr(tvm::attr::kGlobalSymbol);
  TVM_FFI_ICHECK(global_symbol.has_value())
      << "CodeGenC: Expect tirx::Function to have the global_symbol attribute";

  // Function header.
  int64_t max_total_threads_per_threadgroup = 0;
  if (auto opt_thread_extent =
          func->GetAttr<ffi::Map<ffi::String, PrimExpr>>("thread_extent")) {
    int64_t total_threads = 1;
    bool has_thread_extent = false;
    bool is_static_thread_extent = true;
    for (ffi::String tag :
         {ffi::String("threadIdx.x"), ffi::String("threadIdx.y"),
          ffi::String("threadIdx.z")}) {
      auto extent = opt_thread_extent.value().Get(tag);
      if (!extent.has_value()) {
        continue;
      }
      auto extent_val = tl::AsConstInt(extent.value());
      if (!extent_val.has_value()) {
        is_static_thread_extent = false;
        break;
      }
      total_threads *= *extent_val;
      has_thread_extent = true;
    }
    if (has_thread_extent && is_static_thread_extent && total_threads > 0) {
      max_total_threads_per_threadgroup = total_threads;
    }
  }
  if (max_total_threads_per_threadgroup > 0) {
    this->stream << "[[kernel, max_total_threads_per_threadgroup("
                 << max_total_threads_per_threadgroup << ")]] void ";
  } else {
    this->stream << "kernel void ";
  }
  this->stream << static_cast<std::string>(global_symbol.value()) << "(";

  // Buffer arguments
  size_t num_buffer = 0;
  size_t limit = static_cast<size_t>(
      target_->GetAttr<int64_t>("max_function_args").value_or(31));
  if (func->params.size() > limit) {
    LOG(WARNING) << "Probably you won't be able to execute your kernel due to "
                    "high number of "
                    "buffers in the kernel";
  }
  bool no_alias = func->HasNonzeroAttr(tirx::attr::kNoAlias.name);
  std::unordered_set<const VarObj *> non_restrict;
  if (auto opt = func->GetAttr<ffi::Array<Var>>(tl::attr::kNonRestrictParams)) {
    for (const Var &v : opt.value()) {
      non_restrict.insert(v.get());
    }
  }
  std::unordered_set<int> readonly_param_indices;
  if (auto opt =
          func->GetAttr<ffi::Array<IntImm>>("tl.readonly_param_indices")) {
    for (const IntImm &idx : opt.value()) {
      readonly_param_indices.insert(static_cast<int>(tl::IntImmVal(idx)));
    }
  }
  for (size_t i = 0; i < func->params.size(); ++i, ++num_buffer) {
    Var v = func->params[i];
    Type vty = v->ty;
    if (const auto *tensor_ty = vty.as<tirx::TensorTypeObj>()) {
      vty = tensor_ty->DataPtrType();
    }
    const auto *ptr = vty.as<PtrTypeObj>();
    bool is_opaque_handle = vty.as<PrimTypeObj>() != nullptr &&
                            vty.as_or_throw<PrimType>().MatchesCode(
                                DLDataTypeCode::kDLOpaqueHandle);
    if (ptr == nullptr && !is_opaque_handle) {
      break;
    }
    this->stream << "  ";
    std::string vid = AllocVarID(v.get());
    if (readonly_param_indices.count(static_cast<int>(i))) {
      this->stream << "const ";
    }
    auto it = alloc_storage_scope_.find(v.get());
    if (it != alloc_storage_scope_.end()) {
      PrintStorageScope(it->second, this->stream);
    }
    PrintType(vty, this->stream);
    if (ptr != nullptr) {
      if (const auto *prim = ptr->element_type.as<PrimTypeObj>()) {
        RegisterHandleType(v.get(), ffi::GetRef<PrimType>(prim));
      }
    }
    if (no_alias && !non_restrict.count(v.get())) {
      PrintRestrict(v, this->stream);
    }
    this->stream << ' ' << vid << " [[ buffer(" << i << ") ]],\n";
  }
  // Setup normal arguments.
  size_t nargs = func->params.size() - num_buffer;
  std::string varg = name_supply_->FreshName("arg");
  if (nargs != 0) {
    std::string arg_buf_type =
        static_cast<std::string>(global_symbol.value()) + "_args_t";
    this->stream << "  constant " << arg_buf_type << "& " << varg
                 << " [[ buffer(" << num_buffer << ") ]],\n";
    // declare the struct
    decl_stream << "struct " << arg_buf_type << " {\n";
    for (size_t i = num_buffer; i < func->params.size(); ++i) {
      Var v = func->params[i];
      PrimType vty = v->ty.as_or_throw<PrimType>();
      TVM_FFI_ICHECK(!vty.MatchesCode(DLDataTypeCode::kDLOpaqueHandle));
      std::string vid = AllocVarID(v.get());
      std::ostringstream vref;
      if (vty.bits() == 32) {
        decl_stream << "  ";
        PrintType(vty, decl_stream);
        decl_stream << " " << vid << "[2];\n";
        vref << varg << "." << vid << "[0]";
      } else if (vty.bits() == 64) {
        decl_stream << "  ";
        PrintType(vty, decl_stream);
        decl_stream << " " << vid << ";\n";
        vref << varg << "." << vid;
      } else {
        // For non 32bit type, ref through arg union.
        decl_stream << "  __TVMArgUnion " << vid << ";\n";
        vref << varg << "." << vid << ".v_";
        PrintType(vty, vref);
      }
      var_idmap_[v.get()] = vref.str();
    }
    decl_stream << "};\n\n";
  }
  // Setup the thread group info.
  TVM_FFI_ICHECK_EQ(name_supply_->FreshName("threadIdx"), "threadIdx");
  TVM_FFI_ICHECK_EQ(name_supply_->FreshName("blockIdx"), "blockIdx");
  int work_dim = 0;
  if (auto opt_launch = func->GetAttr(tirx::attr::kKernelLaunchParams)) {
    for (const auto &tag : opt_launch.value()) {
      work_dim = std::max(work_dim, LaunchTagWorkDim(tag));
    }
  }

  if (work_dim != 0) {
    // use ushort by default for now
    PrimType vec_uint = PrimType::UInt(thread_index_bits_, work_dim);
    stream << "  ";
    PrintType(vec_uint, stream);
    stream << " blockIdx [[threadgroup_position_in_grid]],\n";
    stream << "  ";
    PrintType(vec_uint, stream);
    stream << " __gridDim [[threadgroups_per_grid]],\n";
    stream << "  ";
    PrintType(vec_uint, stream);
    stream << " threadIdx [[thread_position_in_threadgroup]],\n";
    stream << "  uint __simd_group_id [[simdgroup_index_in_threadgroup]]\n";
    emitted_metal_simdgroup_id_ = true;
  }
  thread_work_dim_ = work_dim;

  // the function scope.
  stream << ") {\n";
  int func_scope = this->BeginScope();
  if (needs_fragment_lane_vars_) {
    EnsureFragmentLaneVars();
  }
  this->PreFunctionBody(func);
  this->PrintStmt(func->body);
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";
}

void CodeGenTileLangMetal::BindThreadIndex(const PrimVar &var,
                                           const ffi::String &thread_tag) {
  TVM_FFI_ICHECK(!var_idmap_.count(var.get()));
  // if we only have threadIdx.x
  // metal will directly print as threadIdx
  std::string vname(thread_tag);
  if (thread_work_dim_ <= 1 && vname.size() >= 2) {
    vname = vname.substr(0, vname.size() - 2);
  }
  var_idmap_[var.get()] =
      CastFromTo(vname, PrimType::UInt(thread_index_bits_), var.ty());
  if (thread_tag == "threadIdx.x") {
    thread_idx_x_var_ = var;
  } else if (thread_tag == "blockIdx.x") {
    block_idx_x_var_ = var;
  } else if (thread_tag == "blockIdx.y") {
    block_idx_y_var_ = var;
  }
}

void CodeGenTileLangMetal::PrintType(const PrimType &t,
                                     std::ostream &os) { // NOLINT(*)
  if (t.IsVoid()) {
    os << "void";
    return;
  }

  int lanes = t.lanes();
  if (t.MatchesCode(DLDataTypeCode::kDLOpaqueHandle)) {
    TVM_FFI_ICHECK_EQ(lanes, 1) << "do not yet support vector types";
    os << "void*";
    return;
  }
  if (t == PrimType::Bool()) {
    os << "bool";
    return;
  }
  bool is_fp16 = t.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
  bool is_bf16 = t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
  if ((is_fp16 || is_bf16) && lanes > 4 && lanes <= 8 && lanes % 2 == 0) {
    os << "uint" << lanes / 2;
    return;
  }
  bool fail = false;
  if (t.MatchesCode(DLDataTypeCode::kDLFloat)) {
    if (lanes == 3) {
      os << "packed_";
    }
    switch (t.bits()) {
    case 16:
      os << "half";
      break;
    case 32:
      os << "float";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1)
      return;
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  } else if (t.MatchesCode(DLDataTypeCode::kDLUInt) ||
             t.MatchesCode(DLDataTypeCode::kDLInt) ||
             t.MatchesCode(DLDataTypeCode::kDLBool)) {
    if (t.MatchesCode(DLDataTypeCode::kDLUInt)) {
      os << 'u';
    }
    switch (t.bits()) {
    case 8:
      os << "char";
      break;
    case 16:
      os << "short";
      break;
    case 32:
      os << "int";
      break;
    case 64:
      os << "long";
      break;
    case 1:
      os << "bool";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1)
      return;
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  } else if (is_bf16) {
    if (lanes == 1) {
      os << "bfloat";
      return;
    }
    if (lanes >= 2 && lanes <= 4) {
      if (lanes == 3)
        os << "packed_";
      os << "bfloat" << lanes;
      return;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to Metal type";
}

void CodeGenTileLangMetal::PrintStorageSync(const CallObj *op) {
  const std::string sync = op->args[0].as_or_throw<StringImm>()->value;
  if (sync == "warp") {
    // Metal has no per-simdgroup barrier; simdgroup_barrier synchronizes
    // the entire threadgroup (same as threadgroup_barrier).  We emit the
    // narrower intrinsic so the source documents the intended scope even
    // though the hardware effect is identical.
    this->PrintIndent();
    this->stream << "simdgroup_barrier(mem_flags::mem_threadgroup);\n";
  } else if (sync == "shared" || sync == "shared.dyn") {
    this->PrintIndent();
    this->stream << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  } else if (sync == "global") {
    LOG(FATAL) << "global barrier not supported";
  }
}

void CodeGenTileLangMetal::PrintVecElemLoad(const std::string &vec,
                                            const PrimType &t, int i,
                                            std::ostream &os) { // NOLINT(*)
  if (t.MatchesElementType(DLDataTypeCode::kDLFloat, 16) && t.lanes() > 4) {
    os << "((thread half*)(&" << vec << "))[" << i << "]";
  } else if (t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16) &&
             t.lanes() > 4) {
    os << "((thread bfloat*)(&" << vec << "))[" << i << "]";
  } else {
    os << vec << "[" << i << "]";
  }
}

void CodeGenTileLangMetal::PrintVecElemStore(const std::string &vec,
                                             const PrimType &t, int i,
                                             const std::string &value) {
  this->PrintIndent();
  if (t.MatchesElementType(DLDataTypeCode::kDLFloat, 16) && t.lanes() > 4) {
    stream << "((thread half*)(&" << vec << "))[" << i << "] = " << value
           << ";\n";
  } else if (t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16) &&
             t.lanes() > 4) {
    stream << "((thread bfloat*)(&" << vec << "))[" << i << "] = " << value
           << ";\n";
  } else {
    stream << vec << "[" << i << "]"
           << " = " << value << ";\n";
  }
}

void CodeGenTileLangMetal::PrintStorageScope(const runtime::MemoryScope &scope,
                                             std::ostream &os) { // NOLINT(*)
  os << MetalAddressSpaceForStorageScope(std::string(scope.name())) << " ";
}

void CodeGenTileLangMetal::Dispatch_(const BindObj *op) {
  if (const auto *call = op->value.as<CallObj>()) {
    if (call->op.same_as(tirx::alloc_tensor_op())) {
      DispatchMetalAllocTensor(op, call);
      return;
    }
    if (call->op.same_as(tirx::decl_tensor_op())) {
      CodeGenC::Dispatch_(op);
      return;
    }
  }

  const auto *pointer_type = op->var->ty.as<PtrTypeObj>();
  if (pointer_type == nullptr) {
    CodeGenC::Dispatch_(op);
    return;
  }

  const auto *element_type = pointer_type->element_type.as<PrimTypeObj>();
  TVM_FFI_ICHECK(element_type)
      << "Metal handle binding requires a primitive pointee type: " << op->var
      << " = " << op->value;

  const runtime::MemoryScope &storage_scope = pointer_type->scope;
  TVM_FFI_ICHECK(!storage_scope.name().empty())
      << "Metal handle binding requires an explicit storage scope: " << op->var
      << " = " << op->value;

  alloc_storage_scope_[op->var.get()] = storage_scope;
  PrimType elem_prim = ffi::GetRef<PrimType>(element_type);
  RegisterHandleType(op->var.get(), elem_prim);
  std::string value = PrintExpr(op->value);

  if (print_ssa_form_) {
    TVM_FFI_ICHECK(!var_idmap_.count(op->var.get()));
    var_idmap_[op->var.get()] = value;
    return;
  }

  PrintIndent();
  PrintStorageScope(storage_scope, stream);
  PrintType(elem_prim, stream);
  stream << "* " << AllocVarID(op->var.get()) << " = (";
  PrintStorageScope(storage_scope, stream);
  PrintType(elem_prim, stream);
  stream << "*)" << value << ";\n";
}

void CodeGenTileLangMetal::Dispatch_(const RegionStmtObj *op) {
  if (op->attrs.defined()) {
    if (auto swizzle_opt = op->attrs->dict.Get("threadblock_swizzle_pattern")) {
      std::string func_name;
      int panel_size = 0;
      const ffi::Any &val = swizzle_opt.value();
      if (const auto *tup = val.as<TupleObj>();
          tup && tup->fields.size() >= 2) {
        const auto *name_node = tup->fields[0].as<StringImmObj>();
        const auto *size_node = tup->fields[1].as<IntImmObj>();
        TVM_FFI_ICHECK(name_node && size_node);
        func_name = std::string(name_node->value);
        panel_size = static_cast<int>(tl::IntImmVal(size_node));
      } else if (auto arr = val.try_cast<ffi::Array<ffi::Any>>();
                 arr.has_value() && arr.value().size() >= 2) {
        if (auto s = arr.value()[0].try_cast<ffi::String>()) {
          func_name = std::string(s.value());
        } else if (const auto *name_node = arr.value()[0].as<StringImmObj>()) {
          func_name = std::string(name_node->value);
        }
        if (const auto *size_node = arr.value()[1].as<IntImmObj>()) {
          panel_size = static_cast<int>(tl::IntImmVal(size_node));
        } else if (auto iv = arr.value()[1].try_cast<int64_t>()) {
          panel_size = static_cast<int>(iv.value());
        }
      }
      TVM_FFI_ICHECK(!func_name.empty() && panel_size > 0);

      this->PrintIndent();
      stream << "{ ";
      if (func_name == "rasterization2DRow") {
        stream << "const uint __bi = blockIdx.x + blockIdx.y * __gridDim.x; "
                  "const uint __gs = __gridDim.x * __gridDim.y; "
                  "const uint __ps = "
               << panel_size
               << "u * __gridDim.x; "
                  "const uint __po = __bi % __ps; "
                  "const uint __pi = __bi / __ps; "
                  "const uint __tp = (__gs + __ps - 1u) / __ps; "
                  "const uint __st = __pi + 1u < __tp ? "
               << panel_size
               << "u : (__gs - __pi * __ps) / __gridDim.x; "
                  "const uint3 blockIdx = uint3("
                  "(__pi & 1u) ? __gridDim.x - 1u - __po / __st : __po / __st, "
                  "__po % __st + __pi * "
               << panel_size
               << "u, "
                  "blockIdx.z);\n";
      } else if (func_name == "rasterization2DColumn") {
        stream << "const uint __bi = blockIdx.x + blockIdx.y * __gridDim.x; "
                  "const uint __gs = __gridDim.x * __gridDim.y; "
                  "const uint __ps = "
               << panel_size
               << "u * __gridDim.y; "
                  "const uint __po = __bi % __ps; "
                  "const uint __pi = __bi / __ps; "
                  "const uint __tp = (__gs + __ps - 1u) / __ps; "
                  "const uint __st = __pi + 1u < __tp ? "
               << panel_size
               << "u : (__gs - __pi * __ps) / __gridDim.y; "
                  "const uint3 blockIdx = uint3("
                  "__po % __st + __pi * "
               << panel_size
               << "u, "
                  "(__pi & 1u) ? __gridDim.y - 1u - __po / __st : __po / __st, "
                  "blockIdx.z);\n";
      } else if (func_name == "rasterization2DMLX") {
        TVM_FFI_ICHECK_EQ(panel_size & (panel_size - 1), 0)
            << "Metal MLX swizzle panel size must be a power of two, got "
            << panel_size;
        int swizzle_log = 0;
        while ((1 << swizzle_log) < panel_size) {
          swizzle_log++;
        }
        if (thread_work_dim_ <= 1) {
          stream << "const uint3 __physical_blockIdx = "
                    "uint3(blockIdx, 0u, 0u); ";
        } else if (thread_work_dim_ == 2) {
          stream << "const uint3 __physical_blockIdx = "
                    "uint3(blockIdx.x, blockIdx.y, 0u); ";
        } else {
          stream << "const uint3 __physical_blockIdx = "
                    "uint3(blockIdx.x, blockIdx.y, blockIdx.z); ";
        }
        stream << "const uint3 blockIdx = uint3("
               << "(__physical_blockIdx.x >> " << swizzle_log << "), "
               << "((__physical_blockIdx.y << " << swizzle_log
               << ") + (__physical_blockIdx.x & " << (panel_size - 1) << "u)), "
               << "__physical_blockIdx.z);\n";
        int old_panel = active_mlx_swizzle_panel_;
        int old_log = active_mlx_swizzle_log_;
        active_mlx_swizzle_panel_ = panel_size;
        active_mlx_swizzle_log_ = swizzle_log;
        this->PrintStmt(op->body);
        active_mlx_swizzle_panel_ = old_panel;
        active_mlx_swizzle_log_ = old_log;
        this->PrintIndent();
        stream << "}\n";
        return;
      } else {
        LOG(FATAL) << "Unknown Metal threadblock swizzle pattern `" << func_name
                   << "`";
      }
      this->PrintStmt(op->body);
      this->PrintIndent();
      stream << "}\n";
      return;
    }
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangMetal::Dispatch_(const ForObj *op) {
  auto min_val = tl::AsConstInt(op->begin);
  PrimExpr extent_expr = Range::GetExtentFromBeginEnd(op->begin, op->end);
  auto ext_val = tl::AsConstInt(extent_expr);
  // Unroll small constant-bound loops at codegen time so loop variables become
  // IntImm constants. Persistent cooperative_tensor C uses named Metal CT
  // objects (__pct_c0, __pct_c1, ...), so its tile index must be constant.
  auto scanner = ffi::make_object<ForBodyCTScanner>(ct_c_inlined_,
                                                    cooperative_tensor_dtype_);
  scanner->Visit(op->body);
  if (ext_val.has_value() && min_val.has_value() && *ext_val >= 2 &&
      *ext_val <= 4 && !scanner->body_has_alloc &&
      scanner->needs_ct_index_const && tl::IsConstInt(op->step, 1)) {
    int64_t start = *min_val;
    int64_t extent = *ext_val;
    for (int64_t i = 0; i < extent; i++) {
      ffi::Map<Var, PrimExpr> vmap;
      vmap.Set(op->var, IntImm(op->var.ty(), start + i));
      Stmt body = tl::SubstituteMap(op->body, vmap);
      // Substitute leaves expressions such as (0 * 2 + 1); fold them so
      // cooperative_tensor indices can become IntImm.
      sym::Analyzer analyzer;
      auto folder = ffi::make_object<ConstFolder>(&analyzer);
      body = folder->Mutate(body).ValueOrUnchanged(body);
      auto collector = ffi::make_object<LocalVarCollector>();
      collector->Visit(body);
      this->PrintStmt(body);
      for (const VarObj *var : collector->local_vars) {
        var_idmap_.erase(var);
      }
    }
    return;
  }
  if (ext_val.has_value() && *ext_val > 4) {
    PrintIndent();
    stream << "#pragma clang loop unroll(disable)\n";
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangMetal::DispatchMetalAllocTensor(const BindObj *op,
                                                    const CallObj *alloc_call) {
  auto tensor_ty = alloc_call->ty_args[0].as_or_throw<tirx::TensorType>();
  std::string vid = AllocVarID(op->var.get());

  this->PrintIndent();
  size_t constant_size = 1;
  for (const PrimExpr &dim : tensor_ty->shape) {
    auto dim_val = tl::AsConstInt(dim);
    TVM_FFI_ICHECK(dim_val.has_value())
        << "Can only handle constant size stack allocation for now";
    constant_size *= static_cast<size_t>(*dim_val);
  }
  TVM_FFI_ICHECK_GT(constant_size, 0)
      << "Can only handle constant size stack allocation for now";

  PrimType dtype = tensor_ty->dtype;
  runtime::MemoryScope scope = tensor_ty->scope;
  ffi::String scope_name = scope.name();
  alloc_storage_scope_[op->var.get()] = scope;
  if (scope_name == "metal.cooperative_tensor") {
    uses_cooperative_tensor_ = true;
    TVM_FFI_ICHECK(dtype == PrimType::Float(16) ||
                   dtype == PrimType::Float(32) ||
                   dtype == PrimType::BFloat(16))
        << "Only float16, float32, and bfloat16 are supported for "
           "cooperative_tensor, but got "
        << dtype;
    TVM_FFI_ICHECK(constant_size % 64 == 0)
        << "cooperative_tensor buffer size must be multiple of 64, got "
        << constant_size;

    std::ostringstream dtype_os;
    PrintType(dtype, dtype_os);
    std::string dtype_str = dtype_os.str();
    cooperative_tensor_dtype_[op->var] = dtype_str;
    int elems_per_thread = static_cast<int>(constant_size / 32);
    bool can_inline_c = dtype_str == "float" && elems_per_thread >= 16 &&
                        elems_per_thread % 16 == 0;
    int num_c_tiles = can_inline_c ? elems_per_thread / 16 : 0;
    bool elide_c_storage = can_inline_c && num_c_tiles <= 4;
    if (!elide_c_storage) {
      stream << "thread " << dtype_str << " " << vid << '[' << elems_per_thread
             << "];\n";
    }
    if (can_inline_c) {
      ct_c_inlined_.insert(op->var);
      if (elide_c_storage) {
        ct_c_storage_elided_.insert(op->var);
      }
      this->PrintIndent();
      stream
          << "constexpr auto __pct_desc = mpp::tensor_ops::matmul2d_descriptor("
          << "16, 32, 16, false, false, true, "
          << "mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);"
             "\n";
      this->PrintIndent();
      stream << "mpp::tensor_ops::matmul2d<__pct_desc, "
                "metal::execution_simdgroup> __pct_op;\n";
      for (int t = 0; t < num_c_tiles; t++) {
        this->PrintIndent();
        stream << "auto __pct_c" << t
               << " = __pct_op.get_destination_cooperative_tensor<"
               << "decltype(__pct_op.get_left_input_cooperative_tensor<half, "
                  "half, float>()), "
               << "decltype(__pct_op.get_right_input_cooperative_tensor<half, "
                  "half, float>()), float>();\n";
      }
    }
  } else if (scope_name == "metal.simdgroup") {
    TVM_FFI_ICHECK(dtype == PrimType::Float(16) ||
                   dtype == PrimType::Float(32) ||
                   dtype == PrimType::BFloat(16))
        << "Only float16, float32, and bfloat16 are supported, but got "
        << dtype;
    TVM_FFI_ICHECK(constant_size % 64 == 0)
        << "Only 8x8 matrix is supported, but got " << constant_size
        << " bytes\n";

    std::ostringstream dtype_os;
    PrintType(dtype, dtype_os);
    std::string dtype_str = dtype_os.str();
    simdgroup_dtype_[op->var] = dtype_str;
    stream << "simdgroup_" << dtype_str << "8x8 " << vid << '['
           << constant_size / 64 << "];\n";
  } else {
    // Apply 16-byte alignment padding to shared/threadgroup memory
    // to avoid bank conflicts on Apple GPUs (following MLX practice).
    // Apple GPU shared memory has banks of 16 bytes; padding prevents
    // the same bank being accessed by multiple threads simultaneously.
    if (scope_name == "shared" || scope_name == "threadgroup") {
      int dtype_bytes = (dtype.bits() + 7) / 8;
      int padding_elems = (dtype_bytes > 0) ? (16 / dtype_bytes) : 0;
      constant_size += static_cast<size_t>(padding_elems);
    }
    PrintStorageScope(scope, stream);
    PrintType(dtype, stream);
    if (scope_name == "local.var") {
      PrimExpr init = tl::MakeZero(dtype);
      if (alloc_call->attrs.has_value()) {
        if (const auto *dict = alloc_call->attrs.value().as<DictAttrsObj>()) {
          if (auto init_opt = dict->dict.Get(tl::attr::kLocalVarInit)) {
            PrimExpr user_init = init_opt.value().cast<PrimExpr>();
            if (!user_init.ty().IsVoid() && user_init.ty() != dtype) {
              user_init = prim::cast(user_init, dtype);
            }
            init = user_init;
          }
        }
      }
      stream << ' ' << vid << " = " << PrintExpr(init) << ";\n";
    } else {
      stream << ' ' << vid << '[' << constant_size << "];\n";
    }
  }

  RegisterHandleType(op->var.get(), dtype);
  if (alloc_call->attrs.has_value()) {
    if (const auto *dict = alloc_call->attrs.value().as<DictAttrsObj>()) {
      if (dict->dict.count(tvm::tirx::attr::kVolatile.name)) {
        MarkVolatile(op->var.get());
      }
    }
  }
}

void CodeGenTileLangMetal::Dispatch_(const TensorLoadObj *op,
                                     std::ostream &os) {
  if (auto tv = op->source.as<tirx::TensorVar>();
      tv.has_value() && tv.value().scope().name() == "local.var") {
    TVM_FFI_ICHECK_EQ(op->indices.size(), 1)
        << "Load from non-flat local.var not supported.";
    os << GetVarID(tv.value().get());
    return;
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangMetal::Dispatch_(const TensorStoreObj *op) {
  if (auto tv = op->dest.as<tirx::TensorVar>();
      tv.has_value() && tv.value().scope().name() == "local.var") {
    TVM_FFI_ICHECK_EQ(op->indices.size(), 1)
        << "Store to non-flat local.var not supported.";
    PrintIndent();
    stream << GetVarID(tv.value().get()) << " = " << PrintExpr(op->value)
           << ";\n";
    return;
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangMetal::EnsureCooperativeTensorBuffer(const Var &var) {
  if (cooperative_tensor_dtype_.count(var) != 0) {
    return;
  }
  auto type_it = handle_data_type_.find(var.get());
  TVM_FFI_ICHECK(type_it != handle_data_type_.end())
      << "Cannot find variable allocation for cooperative_tensor: " << var;
  std::ostringstream dtype_os;
  PrintType(type_it->second, dtype_os);
  cooperative_tensor_dtype_[var] = dtype_os.str();
}

void CodeGenTileLangMetal::EnsureFragmentLaneVars() {
  if (emitted_frag_lane_vars_) {
    return;
  }
  this->PrintIndent();
  stream << "const ushort __lane = "
            "__metal_get_thread_index_in_simdgroup(ushort());\n";
  this->PrintIndent();
  stream << "const ushort __qid = __lane >> 2;\n";
  this->PrintIndent();
  stream << "const ushort __base_row = (__qid & 4) | ((__lane >> 1) & 3);\n";
  this->PrintIndent();
  stream << "const ushort __base_col = ((__qid & 2) | (__lane & 1)) * 4;\n";
  emitted_frag_lane_vars_ = true;
}

void CodeGenTileLangMetal::Dispatch_(const prim::SelectObj *op,
                                     std::ostream &os) { // NOLINT(*)
  os << "select(" << PrintExpr(op->false_value) << ", "
     << PrintExpr(op->true_value) << ", " << PrintExpr(op->condition) << ")";
}

void CodeGenTileLangMetal::Dispatch_(const prim::BroadcastObj *op,
                                     std::ostream &os) { // NOLINT(*)
  std::string v = PrintExpr(op->value);
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  int lanes = op_ty.lanes();
  bool is_fp16 = op_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
  bool is_bf16 = op_ty.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
  if ((is_fp16 || is_bf16) && lanes > 4 && lanes % 2 == 0) {
    os << "uint" << lanes / 2 << "(";
    for (int i = 0; i < lanes / 2; ++i) {
      if (i != 0)
        os << ", ";
      if (is_fp16) {
        os << "as_type<uint>(half2(" << v << ", " << v << "))";
      } else {
        os << "as_type<uint>(bfloat2(" << v << ", " << v << "))";
      }
    }
    os << ')';
  } else {
    PrintType(op_ty, os);
    os << "(";
    for (int i = 0; i < lanes; ++i) {
      if (i != 0)
        os << ", ";
      os << v;
    }
    os << ')';
  }
}

void CodeGenTileLangMetal::Dispatch_(const prim::AddObj *op,
                                     std::ostream &os) { // NOLINT(*)
  if (TryPrintMlxSwizzleExpr(ffi::GetRef<PrimExpr>(op), os)) {
    return;
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangMetal::Dispatch_(const prim::CastObj *op,
                                     std::ostream &os) { // NOLINT(*)
  std::ostringstream value;
  if (TryPrintMlxSwizzleExpr(op->value, value)) {
    os << CastFromTo(value.str(), op->value.ty(),
                     op->ty.as_or_throw<PrimType>());
    return;
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangMetal::Dispatch_(const prim::LShiftObj *op,
                                     std::ostream &os) { // NOLINT(*)
  if (TryPrintMlxSwizzleExpr(ffi::GetRef<PrimExpr>(op), os)) {
    return;
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangMetal::Dispatch_(const prim::RShiftObj *op,
                                     std::ostream &os) { // NOLINT(*)
  if (TryPrintSimdgroupIndexExpr(op, os)) {
    return;
  }
  if (TryPrintMlxSwizzleExpr(ffi::GetRef<PrimExpr>(op), os)) {
    return;
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangMetal::Dispatch_(const prim::BitwiseAndObj *op,
                                     std::ostream &os) { // NOLINT(*)
  if (TryPrintMlxSwizzleExpr(ffi::GetRef<PrimExpr>(op), os)) {
    return;
  }
  CodeGenC::Dispatch_(op, os);
}

std::string
CodeGenTileLangMetal::GetStorageScopeOf(const Expr &ptr_expr) const {
  if (const auto *cast = ptr_expr.as<prim::CastObj>()) {
    return GetStorageScopeOf(cast->value);
  }
  if (const auto *var = ptr_expr.as<VarObj>()) {
    auto it = alloc_storage_scope_.find(var);
    if (it != alloc_storage_scope_.end()) {
      return std::string(it->second.name());
    }
    if (const auto *tensor_ty = var->ty.as<tirx::TensorTypeObj>()) {
      if (!tensor_ty->scope.name().empty()) {
        return std::string(tensor_ty->scope.name());
      }
    }
    if (const auto *pointer_type = var->ty.as<PtrTypeObj>()) {
      if (!pointer_type->scope.name().empty()) {
        return std::string(pointer_type->scope.name());
      }
    }
  }
  if (const auto *call = ptr_expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 1U);
      return GetStorageScopeOf(call->args[0]);
    } else if (call->op.same_as(tirx::address_of_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 1U);
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        return GetStorageScopeOf(load->source);
      }
      return GetStorageScopeOf(call->args[0]);
    } else if (call->op.same_as(tirx::ptr_byte_offset_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 2U);
      if (const auto *ptr_ty = call->ty.as<PtrTypeObj>();
          ptr_ty != nullptr && !ptr_ty->scope.name().empty()) {
        return std::string(ptr_ty->scope.name());
      }
      return GetStorageScopeOf(call->args[0]);
    } else if (call->op.same_as(tirx::handle_add_byte_offset_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 2U);
      return GetStorageScopeOf(call->args[0]);
    } else if (call->op.same_as(tirx::reinterpret_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 1U);
      if (const auto *ptr_ty = call->ty.as<PtrTypeObj>();
          ptr_ty != nullptr && !ptr_ty->scope.name().empty()) {
        return std::string(ptr_ty->scope.name());
      }
      return GetStorageScopeOf(call->args[0]);
    }
  }
  if (const auto *ptr_ty = ptr_expr->ty.as<PtrTypeObj>();
      ptr_ty != nullptr && !ptr_ty->scope.name().empty()) {
    return std::string(ptr_ty->scope.name());
  }
  return "";
}

std::string CodeGenTileLangMetal::GetAddrSpaceOf(const Expr &ptr_expr) const {
  std::string storage_scope = GetStorageScopeOf(ptr_expr);
  TVM_FFI_ICHECK(!storage_scope.empty())
      << "Cannot determine Metal storage scope for pointer expression "
      << ptr_expr;
  return MetalAddressSpaceForStorageScope(storage_scope);
}

std::string
CodeGenTileLangMetal::GetPointeeTypeOf(const Expr &ptr_expr,
                                       const std::string &fallback) {
  if (const auto *var = ptr_expr.as<VarObj>()) {
    auto it = handle_data_type_.find(var);
    if (it != handle_data_type_.end()) {
      std::ostringstream os;
      PrintType(it->second, os);
      return os.str();
    }
    if (const auto *tensor_ty = var->ty.as<tirx::TensorTypeObj>()) {
      std::ostringstream os;
      PrintType(tensor_ty->dtype, os);
      return os.str();
    }
    if (const auto *pointer_type = var->ty.as<PtrTypeObj>()) {
      if (const auto *element_type =
              pointer_type->element_type.as<PrimTypeObj>()) {
        std::ostringstream os;
        PrintType(ffi::GetRef<PrimType>(element_type), os);
        return os.str();
      }
    }
  }
  if (const auto *call = ptr_expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 1U);
      return GetPointeeTypeOf(call->args[0], fallback);
    } else if (call->op.same_as(tirx::address_of_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 1U);
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        std::ostringstream os;
        PrintType(load->source.as_or_throw<tirx::TensorVar>().dtype(), os);
        return os.str();
      }
      return GetPointeeTypeOf(call->args[0], fallback);
    } else if (call->op.same_as(tirx::ptr_byte_offset_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 2U);
      if (const auto *ptr_ty = call->ty.as<PtrTypeObj>()) {
        if (const auto *elem = ptr_ty->element_type.as<PrimTypeObj>()) {
          std::ostringstream os;
          PrintType(ffi::GetRef<PrimType>(elem), os);
          return os.str();
        }
      }
      return GetPointeeTypeOf(call->args[0], fallback);
    } else if (call->op.same_as(tirx::handle_add_byte_offset_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 2U);
      return GetPointeeTypeOf(call->args[0], fallback);
    } else if (call->op.same_as(tirx::reinterpret_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 1U);
      if (const auto *ptr_ty = call->ty.as<PtrTypeObj>()) {
        if (const auto *elem = ptr_ty->element_type.as<PrimTypeObj>()) {
          std::ostringstream os;
          PrintType(ffi::GetRef<PrimType>(elem), os);
          return os.str();
        }
      }
      return fallback;
    }
  }
  return fallback;
}

bool CodeGenTileLangMetal::IsThreadIdxXExpr(const PrimExpr &expr) const {
  if (!thread_idx_x_var_.has_value()) {
    return false;
  }
  if (const auto *cast = expr.as<prim::CastObj>()) {
    return IsThreadIdxXExpr(cast->value);
  }
  if (const auto *var = expr.as<VarObj>()) {
    return var == thread_idx_x_var_.value().get();
  }
  return false;
}

bool CodeGenTileLangMetal::IsBlockIdxExpr(const PrimExpr &expr, int dim) const {
  const PrimExpr *current = &expr;
  while (const auto *cast = current->as<prim::CastObj>()) {
    current = &cast->value;
  }
  const auto *var = current->as<VarObj>();
  if (!var) {
    return false;
  }
  if (dim == 0) {
    return block_idx_x_var_.has_value() &&
           var == block_idx_x_var_.value().get();
  }
  if (dim == 1) {
    return block_idx_y_var_.has_value() &&
           var == block_idx_y_var_.value().get();
  }
  return false;
}

bool CodeGenTileLangMetal::IsConstIntExpr(const PrimExpr &expr,
                                          int64_t value) const {
  return tl::IsConstInt(expr, value);
}

bool CodeGenTileLangMetal::IsMlxPanelRemainderExpr(const PrimExpr &expr) const {
  if (active_mlx_swizzle_panel_ <= 0) {
    return false;
  }
  int64_t mask = active_mlx_swizzle_panel_ - 1;
  if (const auto *bit_and = expr.as<prim::BitwiseAndObj>()) {
    return (IsBlockIdxExpr(bit_and->a, 0) &&
            IsConstIntExpr(bit_and->b, mask)) ||
           (IsBlockIdxExpr(bit_and->b, 0) && IsConstIntExpr(bit_and->a, mask));
  }
  if (const auto *mod = expr.as<prim::ModObj>()) {
    return IsBlockIdxExpr(mod->a, 0) &&
           IsConstIntExpr(mod->b, active_mlx_swizzle_panel_);
  }
  if (const auto *mod = expr.as<prim::FloorModObj>()) {
    return IsBlockIdxExpr(mod->a, 0) &&
           IsConstIntExpr(mod->b, active_mlx_swizzle_panel_);
  }
  return false;
}

bool CodeGenTileLangMetal::IsMlxPanelRowExpr(const PrimExpr &expr) const {
  if (active_mlx_swizzle_panel_ <= 0) {
    return false;
  }
  if (active_mlx_swizzle_log_ > 0) {
    if (const auto *lshift = expr.as<prim::LShiftObj>()) {
      return IsBlockIdxExpr(lshift->a, 1) &&
             IsConstIntExpr(lshift->b, active_mlx_swizzle_log_);
    }
  }
  if (const auto *mul = expr.as<prim::MulObj>()) {
    return (IsBlockIdxExpr(mul->a, 1) &&
            IsConstIntExpr(mul->b, active_mlx_swizzle_panel_)) ||
           (IsBlockIdxExpr(mul->b, 1) &&
            IsConstIntExpr(mul->a, active_mlx_swizzle_panel_));
  }
  return active_mlx_swizzle_panel_ == 1 && IsBlockIdxExpr(expr, 1);
}

bool CodeGenTileLangMetal::IsMlxLogicalBlockXExpr(const PrimExpr &expr) const {
  if (active_mlx_swizzle_panel_ <= 0) {
    return false;
  }
  if (const auto *rshift = expr.as<prim::RShiftObj>()) {
    return IsBlockIdxExpr(rshift->a, 0) &&
           IsConstIntExpr(rshift->b, active_mlx_swizzle_log_);
  }
  if (const auto *div = expr.as<prim::DivObj>()) {
    return IsBlockIdxExpr(div->a, 0) &&
           IsConstIntExpr(div->b, active_mlx_swizzle_panel_);
  }
  if (const auto *div = expr.as<prim::FloorDivObj>()) {
    return IsBlockIdxExpr(div->a, 0) &&
           IsConstIntExpr(div->b, active_mlx_swizzle_panel_);
  }
  return active_mlx_swizzle_panel_ == 1 && IsBlockIdxExpr(expr, 0);
}

bool CodeGenTileLangMetal::IsMlxLogicalBlockYExpr(const PrimExpr &expr) const {
  if (active_mlx_swizzle_panel_ <= 0) {
    return false;
  }
  if (IsMlxPanelRemainderExpr(expr)) {
    return true;
  }
  if (const auto *add = expr.as<prim::AddObj>()) {
    return (IsMlxPanelRowExpr(add->a) && IsMlxPanelRemainderExpr(add->b)) ||
           (IsMlxPanelRowExpr(add->b) && IsMlxPanelRemainderExpr(add->a));
  }
  return false;
}

bool CodeGenTileLangMetal::TryPrintMlxLogicalYAffineExpr(const PrimExpr &expr,
                                                         std::ostream &os) {
  if (active_mlx_swizzle_panel_ <= 0) {
    return false;
  }

  std::vector<PrimExpr> terms;
  std::function<void(const PrimExpr &)> flatten_add =
      [&](const PrimExpr &current) {
        if (const auto *add = current.as<prim::AddObj>()) {
          flatten_add(add->a);
          flatten_add(add->b);
        } else {
          terms.push_back(current);
        }
      };
  flatten_add(expr);
  if (terms.size() < 2) {
    return false;
  }

  enum class TermKind { kOther, kPanelRow, kRemainder };
  struct Term {
    TermKind kind{TermKind::kOther};
    int64_t coeff{1};
    PrimExpr expr{ffi::UnsafeInit{}};
    bool used{false};
  };

  auto strip_cast = [](PrimExpr current) {
    while (const auto *cast = current.as<prim::CastObj>()) {
      current = cast->value;
    }
    return current;
  };

  auto parse_const = [](const PrimExpr &current, int64_t *value) {
    if (auto v = tl::AsConstInt(current)) {
      *value = *v;
      return true;
    }
    return false;
  };

  std::vector<Term> classified;
  classified.reserve(terms.size());
  bool saw_panel_row = false;
  for (const PrimExpr &term_expr : terms) {
    Term term;
    term.expr = term_expr;
    PrimExpr base = strip_cast(term_expr);
    int64_t coeff = 1;
    if (const auto *mul = base.as<prim::MulObj>()) {
      int64_t lhs_const = 0;
      int64_t rhs_const = 0;
      if (parse_const(mul->a, &lhs_const)) {
        coeff = lhs_const;
        base = strip_cast(mul->b);
      } else if (parse_const(mul->b, &rhs_const)) {
        coeff = rhs_const;
        base = strip_cast(mul->a);
      }
    }

    if (IsMlxPanelRowExpr(base)) {
      term.kind = TermKind::kPanelRow;
      term.coeff = coeff;
      saw_panel_row = true;
    } else if (IsBlockIdxExpr(base, 1) &&
               coeff % active_mlx_swizzle_panel_ == 0) {
      term.kind = TermKind::kPanelRow;
      term.coeff = coeff / active_mlx_swizzle_panel_;
      saw_panel_row = true;
    } else if (IsMlxPanelRemainderExpr(base)) {
      term.kind = TermKind::kRemainder;
      term.coeff = coeff;
    }
    classified.push_back(std::move(term));
  }

  std::vector<std::string> output_terms;
  for (size_t i = 0; i < classified.size(); ++i) {
    Term &row = classified[i];
    if (row.used || row.kind != TermKind::kPanelRow) {
      continue;
    }
    for (size_t j = 0; j < classified.size(); ++j) {
      Term &rem = classified[j];
      if (rem.used || rem.kind != TermKind::kRemainder ||
          rem.coeff != row.coeff) {
        continue;
      }
      std::ostringstream term_os;
      if (row.coeff == 1) {
        term_os << "blockIdx.y";
      } else {
        term_os << "(blockIdx.y * " << row.coeff << ")";
      }
      output_terms.push_back(term_os.str());
      row.used = true;
      rem.used = true;
      break;
    }
  }

  if (!saw_panel_row) {
    for (Term &term : classified) {
      if (term.used || term.kind != TermKind::kRemainder) {
        continue;
      }
      std::ostringstream term_os;
      if (term.coeff == 1) {
        term_os << "blockIdx.y";
      } else {
        term_os << "(blockIdx.y * " << term.coeff << ")";
      }
      output_terms.push_back(term_os.str());
      term.used = true;
    }
  }

  bool combined_mlx_y = !output_terms.empty();
  if (!combined_mlx_y) {
    return false;
  }
  for (const Term &term : classified) {
    if (term.used) {
      continue;
    }
    output_terms.push_back(PrintExpr(term.expr));
  }
  os << "(";
  for (size_t i = 0; i < output_terms.size(); ++i) {
    if (i != 0) {
      os << " + ";
    }
    os << output_terms[i];
  }
  os << ")";
  return true;
}

bool CodeGenTileLangMetal::TryPrintMlxSwizzleExpr(const PrimExpr &expr,
                                                  std::ostream &os) {
  if (TryPrintMlxLogicalYAffineExpr(expr, os)) {
    return true;
  }
  if (IsMlxLogicalBlockXExpr(expr)) {
    os << "blockIdx.x";
    return true;
  }
  if (IsMlxLogicalBlockYExpr(expr)) {
    os << "blockIdx.y";
    return true;
  }
  return false;
}

void CodeGenTileLangMetal::PrintSimdgroupIndexExpr(int64_t group_mask,
                                                   int64_t group_shift,
                                                   std::ostream &os) const {
  std::string base = "((int)__simd_group_id)";
  if (group_mask >= 0) {
    base = "(" + base + " & " + std::to_string(group_mask) + ")";
  }
  if (group_shift > 0) {
    os << "(" << base << " >> " << group_shift << ")";
  } else {
    os << base;
  }
}

bool CodeGenTileLangMetal::TryPrintSimdgroupIndexExpr(const prim::RShiftObj *op,
                                                      std::ostream &os) {
  if (!emitted_metal_simdgroup_id_) {
    return false;
  }
  auto shift = tl::AsConstInt(op->b);
  if (!shift.has_value() || *shift < 5) {
    return false;
  }
  int64_t group_shift = *shift - 5;
  if (IsThreadIdxXExpr(op->a)) {
    PrintSimdgroupIndexExpr(-1, group_shift, os);
    return true;
  }
  const auto *bit_and = op->a.as<prim::BitwiseAndObj>();
  if (!bit_and) {
    return false;
  }
  int64_t mask = -1;
  if (IsThreadIdxXExpr(bit_and->a)) {
    auto mask_val = tl::AsConstInt(bit_and->b);
    if (!mask_val.has_value()) {
      return false;
    }
    mask = *mask_val;
  } else if (IsThreadIdxXExpr(bit_and->b)) {
    auto mask_val = tl::AsConstInt(bit_and->a);
    if (!mask_val.has_value()) {
      return false;
    }
    mask = *mask_val;
  } else {
    return false;
  }
  if (mask < 0 || (mask & 31) != 31) {
    return false;
  }
  PrintSimdgroupIndexExpr(mask >> 5, group_shift, os);
  return true;
}

void CodeGenTileLangMetal::Dispatch_(const CallObj *op,
                                     std::ostream &os) { // NOLINT(*)
  TVM_FFI_ICHECK(!op->op.as<GlobalVarObj>())
      << "CodegenMetal does not support inter-function calls, "
      << "but expression " << ffi::GetRef<Call>(op) << " calls Function "
      << op->op;
  auto f_check_simdgroup_shape = [](const Expr &col, const Expr &row) {
    const auto *col_imm = col.as<IntImmObj>();
    const auto *row_imm = row.as<IntImmObj>();
    TVM_FFI_ICHECK(col_imm && row_imm)
        << "Only constant shape is supported for simdgroup matrix, but got "
        << col << "x" << row;
    int col_val = static_cast<int>(tl::IntImmVal(col_imm));
    int row_val = static_cast<int>(tl::IntImmVal(row_imm));
    TVM_FFI_ICHECK(col_val == 8 && row_val == 8)
        << "Only 8x8 matrix is supported, but got " << col_val << "x"
        << row_val;
  };
  if (op->op.same_as(tl::make_filled_simdgroup_matrix())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 5U);
    const VarObj *var_ptr = UnwrapBufferVar(op->args[0]);
    TVM_FFI_ICHECK(var_ptr != nullptr)
        << "make_filled_simdgroup_matrix expects a buffer variable, got "
        << op->args[0];
    Var var = ffi::GetRef<Var>(var_ptr);
    // Get the data type of the simdgroup matrix
    auto it = simdgroup_dtype_.find(var);
    TVM_FFI_ICHECK(it != simdgroup_dtype_.end())
        << "Cannot find variable allocation for simdgroup: " << var;
    const std::string &dtype_str = it->second;
    f_check_simdgroup_shape(op->args[3], op->args[4]);
    os << PrintExpr(op->args[0]) << "[" << PrintExpr(op->args[1])
       << "] = make_filled_simdgroup_matrix<" << dtype_str << ", "
       << PrintExpr(op->args[3]) << ", " << PrintExpr(op->args[4]) << ">("
       << PrintExpr(op->args[2]) << ")";
  } else if (op->op.same_as(tl::simdgroup_load())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 7U);
    f_check_simdgroup_shape(op->args[4], op->args[5]);
    os << "simdgroup_load(" << PrintExpr(op->args[0]) << "["
       << PrintExpr(op->args[1]) << "], " << PrintExpr(op->args[2]) << ", "
       << PrintExpr(op->args[3]) << ", 0, " << PrintExpr(op->args[6]) << ")";
  } else if (op->op.same_as(tl::simdgroup_store())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 7U);
    f_check_simdgroup_shape(op->args[4], op->args[5]);
    os << "simdgroup_store(" << PrintExpr(op->args[0]) << "["
       << PrintExpr(op->args[1]) << "], " << PrintExpr(op->args[2]) << ", "
       << PrintExpr(op->args[3]) << ", 0, " << PrintExpr(op->args[6]) << ")";
  } else if (op->op.same_as(tl::simdgroup_multiply_accumulate())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 8U);
    os << "simdgroup_multiply_accumulate("                                 //
       << PrintExpr(op->args[0]) << "[" << PrintExpr(op->args[1]) << "], " //
       << PrintExpr(op->args[2]) << "[" << PrintExpr(op->args[3]) << "], " //
       << PrintExpr(op->args[4]) << "[" << PrintExpr(op->args[5]) << "], " //
       << PrintExpr(op->args[6]) << "[" << PrintExpr(op->args[7]) << "])";
  } else if (op->op.same_as(tl::cooperative_tensor_fill())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 5U);
    std::string var = PrintExpr(op->args[0]);
    std::string idx = PrintExpr(op->args[1]);
    std::string val = PrintExpr(op->args[2]);
    int rows =
        static_cast<int>(tl::IntImmVal(op->args[3].as_or_throw<IntImm>()));
    int cols =
        static_cast<int>(tl::IntImmVal(op->args[4].as_or_throw<IntImm>()));
    int elems_per_tile = rows * cols / 32;
    const VarObj *fill_v_ptr = UnwrapBufferVar(op->args[0]);
    TVM_FFI_ICHECK(fill_v_ptr != nullptr);
    Var fill_v = ffi::GetRef<Var>(fill_v_ptr);
    EnsureCooperativeTensorBuffer(fill_v);
    bool is_inlined = ct_c_inlined_.count(fill_v) > 0;
    bool storage_elided = ct_c_storage_elided_.count(fill_v) > 0;
    const auto *fill_idx_imm = op->args[1].as<IntImmObj>();
    if (is_inlined && fill_idx_imm) {
      os << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < "
         << elems_per_tile << "; __i++) "
         << "__pct_c" << tl::IntImmVal(fill_idx_imm) << "[__i] = " << val;
    } else {
      TVM_FFI_ICHECK(!storage_elided)
          << "Elided cooperative tensor C storage requires constant fill index";
      os << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < "
         << elems_per_tile << "; __i++) " << var << "[" << idx << " * "
         << elems_per_tile << " + __i] = " << val;
    }
  } else if (op->op.same_as(tl::cooperative_tensor_load())) {
    uses_cooperative_tensor_ = true;
    TVM_FFI_ICHECK_GE(op->args.size(), 11U);
    std::string var = PrintExpr(op->args[0]);
    std::string idx = PrintExpr(op->args[1]);
    std::string src_ptr = PrintExpr(op->args[2]);
    std::string stride = PrintExpr(op->args[3]);
    int rows =
        static_cast<int>(tl::IntImmVal(op->args[4].as_or_throw<IntImm>()));
    int cols =
        static_cast<int>(tl::IntImmVal(op->args[5].as_or_throw<IntImm>()));
    const VarObj *v_ptr = UnwrapBufferVar(op->args[0]);
    TVM_FFI_ICHECK(v_ptr != nullptr);
    Var v = ffi::GetRef<Var>(v_ptr);
    EnsureCooperativeTensorBuffer(v);
    auto it = cooperative_tensor_dtype_.find(v);
    TVM_FFI_ICHECK(it != cooperative_tensor_dtype_.end());
    std::string dtype = it->second;
    std::string addr_space = GetAddrSpaceOf(op->args[2]);
    std::string src_dtype = GetPointeeTypeOf(op->args[2], dtype);
    int frag_rows = 16, frag_cols = 16;
    int nfrag_r = rows / frag_rows;
    int nfrag_c = cols / frag_cols;
    int total_elems = nfrag_r * nfrag_c * 8;
    bool is_inlined = ct_c_inlined_.count(v) > 0;
    bool storage_elided = ct_c_storage_elided_.count(v) > 0;
    const auto *load_idx_imm = op->args[1].as<IntImmObj>();
    std::string direct_c_load_name;
    if (storage_elided) {
      TVM_FFI_ICHECK(is_inlined && load_idx_imm)
          << "Elided cooperative tensor C storage requires constant load index";
      direct_c_load_name =
          std::string("__pct_c") + std::to_string(tl::IntImmVal(load_idx_imm));
    }
    std::string src_addr_space = "const " + addr_space;
    os << "{ " << src_addr_space << " " << src_dtype << "* __src = ("
       << src_addr_space << " " << src_dtype << "*)" << src_ptr << "; ";
    int elem_offset = 0;
    for (int fr = 0; fr < nfrag_r; fr++) {
      for (int fc = 0; fc < nfrag_c; fc++) {
        int row_off = fr * frag_rows;
        int col_off = fc * frag_cols;
        os << "{ "
           << "ushort __r0 = __base_row + " << row_off << "; "
           << "ushort __r1 = __r0 + 8; "
           << "ushort __c0 = __base_col + " << col_off << "; "
           << "*(thread " << dtype << "4*)(&";
        if (!direct_c_load_name.empty()) {
          os << direct_c_load_name << "[" << elem_offset << "]";
        } else {
          os << var << "[" << idx << " * " << (nfrag_r * nfrag_c * 8) << " + "
             << elem_offset << "]";
        }
        os << ") = ";
        std::string load0 = std::string("*(") + src_addr_space + " " +
                            src_dtype + "4*)(&__src[__r0 * " + stride +
                            " + __c0])";
        if (src_dtype == dtype) {
          os << load0;
        } else {
          os << dtype << "4(" << load0 << ")";
        }
        os << "; "
           << "*(thread " << dtype << "4*)(&";
        if (!direct_c_load_name.empty()) {
          os << direct_c_load_name << "[" << (elem_offset + 4) << "]";
        } else {
          os << var << "[" << idx << " * " << (nfrag_r * nfrag_c * 8) << " + "
             << (elem_offset + 4) << "]";
        }
        os << ") = ";
        std::string load1 = std::string("*(") + src_addr_space + " " +
                            src_dtype + "4*)(&__src[__r1 * " + stride +
                            " + __c0])";
        if (src_dtype == dtype) {
          os << load1;
        } else {
          os << dtype << "4(" << load1 << ")";
        }
        os << "; } ";
        elem_offset += 8;
      }
    }
    os << "}";
    if (is_inlined && load_idx_imm && direct_c_load_name.empty()) {
      int mma_tiles_per_load = total_elems / 16;
      int64_t base_pct = tl::IntImmVal(load_idx_imm) * mma_tiles_per_load;
      for (int t = 0; t < mma_tiles_per_load; t++) {
        os << "; TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < 16; __i++) "
              "__pct_c"
           << (base_pct + t) << "[__i] = " << var << "[" << idx << " * "
           << total_elems << " + " << (t * 16) << " + __i];";
      }
    }
  } else if (op->op.same_as(tl::cooperative_tensor_store())) {
    uses_cooperative_tensor_ = true;
    TVM_FFI_ICHECK_GE(op->args.size(), 11U);
    std::string var = PrintExpr(op->args[0]);
    std::string idx = PrintExpr(op->args[1]);
    std::string dst_ptr = PrintExpr(op->args[2]);
    std::string stride = PrintExpr(op->args[3]);
    int rows =
        static_cast<int>(tl::IntImmVal(op->args[4].as_or_throw<IntImm>()));
    int cols =
        static_cast<int>(tl::IntImmVal(op->args[5].as_or_throw<IntImm>()));
    const VarObj *v_ptr = UnwrapBufferVar(op->args[0]);
    TVM_FFI_ICHECK(v_ptr != nullptr);
    Var v = ffi::GetRef<Var>(v_ptr);
    EnsureCooperativeTensorBuffer(v);
    auto it = cooperative_tensor_dtype_.find(v);
    TVM_FFI_ICHECK(it != cooperative_tensor_dtype_.end());
    std::string dtype = it->second;
    std::string addr_space = GetAddrSpaceOf(op->args[2]);
    std::string dst_dtype = GetPointeeTypeOf(op->args[2], dtype);
    int frag_rows = 16, frag_cols = 16;
    int nfrag_r = rows / frag_rows;
    int nfrag_c = cols / frag_cols;
    int total_elems = nfrag_r * nfrag_c * 8;
    bool is_inlined = ct_c_inlined_.count(v) > 0;
    bool storage_elided = ct_c_storage_elided_.count(v) > 0;
    const auto *store_idx_imm = op->args[1].as<IntImmObj>();
    TVM_FFI_ICHECK(!(storage_elided && !(is_inlined && store_idx_imm)))
        << "Elided cooperative tensor C storage requires constant store index";
    os << "{ " << addr_space << " " << dst_dtype << "* __dst = (" << addr_space
       << " " << dst_dtype << "*)" << dst_ptr << "; ";
    int elem_offset = 0;
    for (int fr = 0; fr < nfrag_r; fr++) {
      for (int fc = 0; fc < nfrag_c; fc++) {
        int row_off = fr * frag_rows;
        int col_off = fc * frag_cols;
        auto emit_store_value = [&](const std::string &value) {
          if (dst_dtype == dtype) {
            os << value;
          } else {
            os << dst_dtype << "4(" << value << ")";
          }
        };
        os << "{ "
           << "ushort __r0 = __base_row + " << row_off << "; "
           << "ushort __r1 = __r0 + 8; "
           << "ushort __c0 = __base_col + " << col_off << "; "
           << "*(" << addr_space << " " << dst_dtype << "4*)(&__dst[__r0 * "
           << stride << " + __c0]) = ";
        if (is_inlined && store_idx_imm) {
          int64_t pct_idx = tl::IntImmVal(store_idx_imm) * (total_elems / 16) +
                            elem_offset / 16;
          int pct_elem = elem_offset % 16;
          std::string value0 = std::string("*(thread ") + dtype +
                               "4*)(&__pct_c" + std::to_string(pct_idx) + "[" +
                               std::to_string(pct_elem) + "])";
          std::string value1 = std::string("*(thread ") + dtype +
                               "4*)(&__pct_c" + std::to_string(pct_idx) + "[" +
                               std::to_string(pct_elem + 4) + "])";
          emit_store_value(value0);
          os << "; "
             << "*(" << addr_space << " " << dst_dtype << "4*)(&__dst[__r1 * "
             << stride << " + __c0]) = ";
          emit_store_value(value1);
          os << "; } ";
        } else {
          std::string value0 = std::string("*(thread ") + dtype + "4*)(&" +
                               var + "[" + idx + " * " +
                               std::to_string(total_elems) + " + " +
                               std::to_string(elem_offset) + "])";
          std::string value1 = std::string("*(thread ") + dtype + "4*)(&" +
                               var + "[" + idx + " * " +
                               std::to_string(total_elems) + " + " +
                               std::to_string(elem_offset + 4) + "])";
          emit_store_value(value0);
          os << "; "
             << "*(" << addr_space << " " << dst_dtype << "4*)(&__dst[__r1 * "
             << stride << " + __c0]) = ";
          emit_store_value(value1);
          os << "; } ";
        }
        elem_offset += 8;
      }
    }
    os << "}";
  } else if (op->op.same_as(tl::cooperative_tensor_multiply_accumulate())) {
    uses_cooperative_tensor_ = true;
    TVM_FFI_ICHECK_GE(op->args.size(), 13U);
    int M = static_cast<int>(tl::IntImmVal(op->args[8].as_or_throw<IntImm>()));
    int N = static_cast<int>(tl::IntImmVal(op->args[9].as_or_throw<IntImm>()));
    int K = static_cast<int>(tl::IntImmVal(op->args[10].as_or_throw<IntImm>()));
    bool trans_a = tl::IntImmVal(op->args[11].as_or_throw<IntImm>()) != 0;
    bool trans_b = tl::IntImmVal(op->args[12].as_or_throw<IntImm>()) != 0;

    std::string a_var = PrintExpr(op->args[2]);
    std::string a_idx = PrintExpr(op->args[3]);
    std::string b_var = PrintExpr(op->args[4]);
    std::string b_idx = PrintExpr(op->args[5]);
    std::string c_var = PrintExpr(op->args[0]);
    std::string c_idx = PrintExpr(op->args[1]);

    const VarObj *a_v_ptr = UnwrapBufferVar(op->args[2]);
    const VarObj *b_v_ptr = UnwrapBufferVar(op->args[4]);
    const VarObj *c_v_ptr = UnwrapBufferVar(op->args[0]);
    TVM_FFI_ICHECK(a_v_ptr && b_v_ptr && c_v_ptr);
    Var a_v = ffi::GetRef<Var>(a_v_ptr);
    Var b_v = ffi::GetRef<Var>(b_v_ptr);
    Var c_v = ffi::GetRef<Var>(c_v_ptr);
    EnsureCooperativeTensorBuffer(a_v);
    EnsureCooperativeTensorBuffer(b_v);
    EnsureCooperativeTensorBuffer(c_v);
    auto a_it = cooperative_tensor_dtype_.find(a_v);
    auto b_it = cooperative_tensor_dtype_.find(b_v);
    auto c_it = cooperative_tensor_dtype_.find(c_v);
    TVM_FFI_ICHECK(a_it != cooperative_tensor_dtype_.end());
    TVM_FFI_ICHECK(b_it != cooperative_tensor_dtype_.end());
    TVM_FFI_ICHECK(c_it != cooperative_tensor_dtype_.end());
    std::string a_dtype = a_it->second;
    std::string b_dtype = b_it->second;
    std::string c_dtype = c_it->second;

    int a_elems = M * K / 32;
    int b_elems = K * N / 32;
    int c_elems = M * N / 32;

    TVM_FFI_ICHECK(M == 32 || N == 32 || K == 32)
        << "MPP matmul2d requires at least one of M, N, K to be 32, got " << M
        << "x" << N << "x" << K;

    bool c_inlined = ct_c_inlined_.count(c_v) > 0;
    bool c_storage_elided = ct_c_storage_elided_.count(c_v) > 0;
    const auto *c_idx_imm = op->args[1].as<IntImmObj>();
    bool c_idx_const = c_inlined && c_idx_imm != nullptr;
    TVM_FFI_ICHECK(!(c_storage_elided && !c_idx_const))
        << "Elided cooperative tensor C storage requires constant MMA index";
    bool can_reuse_pct_op =
        c_idx_const && M == 16 && N == 32 && K == 16 && !trans_a && !trans_b;
    if (c_idx_const) {
      os << "{ ";
      if (can_reuse_pct_op) {
        os << "auto __ct_a = __pct_op.get_left_input_cooperative_tensor<"
           << a_dtype << ", " << b_dtype << ", " << c_dtype << ">(); "
           << "auto __ct_b = __pct_op.get_right_input_cooperative_tensor<"
           << a_dtype << ", " << b_dtype << ", " << c_dtype << ">(); ";
      } else {
        os << "constexpr auto __desc = mpp::tensor_ops::matmul2d_descriptor("
           << M << ", " << N << ", " << K << ", "
           << (trans_a ? "true" : "false") << ", "
           << (trans_b ? "true" : "false") << ", true, "
           << "mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate)"
              "; "
           << "mpp::tensor_ops::matmul2d<__desc, metal::execution_simdgroup> "
              "__op; "
           << "auto __ct_a = __op.get_left_input_cooperative_tensor<" << a_dtype
           << ", " << b_dtype << ", " << c_dtype << ">(); "
           << "auto __ct_b = __op.get_right_input_cooperative_tensor<"
           << a_dtype << ", " << b_dtype << ", " << c_dtype << ">(); ";
      }
      os << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < " << a_elems
         << "; __i++) "
         << "__ct_a[__i] = " << a_var << "[" << a_idx << " * " << a_elems
         << " + __i]; "
         << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < " << b_elems
         << "; __i++) "
         << "__ct_b[__i] = " << b_var << "[" << b_idx << " * " << b_elems
         << " + __i]; " << (can_reuse_pct_op ? "__pct_op" : "__op")
         << ".run(__ct_a, __ct_b, __pct_c" << tl::IntImmVal(c_idx_imm)
         << "); }";
    } else {
      os << "{ "
         << "constexpr auto __desc = mpp::tensor_ops::matmul2d_descriptor(" << M
         << ", " << N << ", " << K << ", " << (trans_a ? "true" : "false")
         << ", " << (trans_b ? "true" : "false") << ", true, "
         << "mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate)"
            "; "
         << "mpp::tensor_ops::matmul2d<__desc, metal::execution_simdgroup> "
            "__op; "
         << "auto __ct_a = __op.get_left_input_cooperative_tensor<" << a_dtype
         << ", " << b_dtype << ", " << c_dtype << ">(); "
         << "auto __ct_b = __op.get_right_input_cooperative_tensor<" << a_dtype
         << ", " << b_dtype << ", " << c_dtype << ">(); "
         << "auto __ct_c = __op.get_destination_cooperative_tensor<"
         << "decltype(__ct_a), decltype(__ct_b), " << c_dtype << ">(); "
         << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < " << a_elems
         << "; __i++) "
         << "__ct_a[__i] = " << a_var << "[" << a_idx << " * " << a_elems
         << " + __i]; "
         << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < " << b_elems
         << "; __i++) "
         << "__ct_b[__i] = " << b_var << "[" << b_idx << " * " << b_elems
         << " + __i]; "
         << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < " << c_elems
         << "; __i++) "
         << "__ct_c[__i] = " << c_var << "[" << c_idx << " * " << c_elems
         << " + __i]; "
         << "__op.run(__ct_a, __ct_b, __ct_c); "
         << "TILELANG_PRAGMA_UNROLL for (ushort __i = 0; __i < " << c_elems
         << "; __i++) " << c_var << "[" << c_idx << " * " << c_elems
         << " + __i] = __ct_c[__i]; }";
    }
  } else if (op->op.same_as(tl::atomic_add_elem_op()) ||
             op->op.same_as(tl::atomic_add_ret_elem_op())) {
    TVM_FFI_ICHECK_GE(op->args.size(), 2U);
    PrimType value_dtype = op->args[1].as_or_throw<PrimExpr>().ty();
    TVM_FFI_ICHECK(value_dtype.IsScalar() && value_dtype.bits() == 32 &&
                   (tl::IsIntType(value_dtype) || tl::IsUIntType(value_dtype)))
        << "Metal scalar atomic add supports int32 and uint32, got "
        << value_dtype;
    const char *atomic_type =
        tl::IsIntType(value_dtype) ? "atomic_int" : "atomic_uint";
    const std::string address_space = GetAddrSpaceOf(op->args[0]);
    TVM_FFI_ICHECK(address_space == "device" || address_space == "threadgroup")
        << "Metal scalar atomic add requires device or threadgroup storage, "
           "got "
        << address_space;
    os << "atomic_fetch_add_explicit(reinterpret_cast<" << address_space << " "
       << atomic_type << " *>(";
    this->PrintExpr(op->args[0], os);
    os << "), ";
    this->PrintExpr(op->args[1], os);
    os << ", memory_order_relaxed)";
  } else if (op->op.same_as(tirx::reinterpret_op())) {
    if (op->ty.as<PtrTypeObj>() != nullptr) {
      CodeGenC::Dispatch_(op, os);
      return;
    }
    // generate as_type<TYPE>(ARG)
    os << "(as_type<";
    this->PrintType(op->ty.as_or_throw<PrimType>(), os);
    os << ">(";
    this->PrintExpr(op->args[0], os);
    os << "))";
  } else if (op->op.same_as(tirx::handle_add_byte_offset_op())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 2U);
    std::string addr_space = GetAddrSpaceOf(op->args[0]);
    os << "((" << addr_space << " void*)((" << addr_space << " char*)";
    this->PrintExpr(op->args[0], os);
    os << " + ";
    this->PrintExpr(op->args[1], os);
    os << "))";
  } else {
    CodeGenC::Dispatch_(op, os);
  }
}

void CodeGenTileLangMetal::Dispatch_(const FloatImmObj *op,
                                     std::ostream &os) { // NOLINT(*)
  std::ostringstream temp;
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  if (std::isinf(op->value)) {
    if (op->value < 0) {
      temp << "-";
    }
    temp << "INFINITY";
  } else if (std::isnan(op->value)) {
    temp << "NAN";
  } else {
    temp << std::scientific << op->value;
    if (dtype.bits() == 32)
      temp << 'f';
    else if (dtype.bits() == 16)
      temp << 'h';
  }
  MarkConst(temp.str());
  os << temp.str();
}

namespace {

bool ForceMetalFallback() {
  for (const char *env_name :
       {"TVM_TIRX_COMPILE_FORCE_FALLBACK", "TVM_COMPILE_FORCE_FALLBACK"}) {
    if (const char *val = std::getenv(env_name); val != nullptr) {
      std::string s(val);
      if (!s.empty() && s != "0" && s != "false" && s != "False") {
        return true;
      }
    }
  }
  return false;
}

ffi::String BuildMetalMetadataJSON(const IRModule &mod) {
  namespace json = tvm::ffi::json;
  json::Object func_info_obj;
  for (auto [gvar, base_func] : mod->functions) {
    (void)gvar;
    auto f = base_func.as_or_throw<tirx::Function>();
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      continue;
    }
    auto global_symbol = f->GetAttr(tvm::attr::kGlobalSymbol);
    if (!global_symbol.has_value()) {
      continue;
    }
    json::Object info;
    info.Set("name", global_symbol.value());

    json::Array arg_types;
    json::Array arg_extra_tags;
    for (const Var &param : f->params) {
      DLDataType dt;
      if (auto prim_type = param->ty.as<PrimType>()) {
        dt = prim_type.value()->dtype;
      } else if (param->ty.as<PtrTypeObj>()) {
        dt = DLDataType{kDLOpaqueHandle, 64, 1};
      } else {
        TVM_FFI_THROW(InternalError)
            << "Unsupported Metal Function parameter type " << param->ty;
      }
      arg_types.push_back(ffi::String(ffi::DLDataTypeToString(dt)));
      arg_extra_tags.push_back(static_cast<int64_t>(0));
    }
    info.Set("arg_types", std::move(arg_types));

    json::Array launch_param_tags;
    if (auto opt = f->GetAttr(tvm::tirx::attr::kKernelLaunchParams)) {
      for (const auto &tag : opt.value()) {
        launch_param_tags.push_back(tag);
      }
    }
    info.Set("launch_param_tags", std::move(launch_param_tags));
    info.Set("arg_extra_tags", std::move(arg_extra_tags));
    func_info_obj.Set(global_symbol.value(), std::move(info));
  }

  json::Object root;
  root.Set("func_info", std::move(func_info_obj));
  return json::Stringify(root);
}

ffi::Module BuildMetalModule(IRModule mod, const Target &target,
                             bool run_postproc) {
  bool output_ssa = false;
  mod = tirx::transform::PointerValueTypeRewrite()(std::move(mod));

  std::ostringstream source_maker;
  ffi::Map<ffi::String, ffi::Bytes> smap;
  const auto fmetal_postproc =
      run_postproc
          ? tvm::ffi::Function::GetGlobal("tilelang_callback_metal_postproc")
          : std::nullopt;

  for (auto [gvar, base_func] : mod->functions) {
    TVM_FFI_ICHECK(base_func->IsInstance<tirx::FunctionObj>())
        << "CodeGenTileLangMetal: Can only take tirx::Function";
    auto f = base_func.as_or_throw<tirx::Function>();
    auto global_symbol = f->GetAttr(tvm::attr::kGlobalSymbol);
    TVM_FFI_ICHECK(global_symbol.has_value());
    std::string func_name = static_cast<std::string>(global_symbol.value());

    source_maker << "// Function: " << func_name << "\n";
    CodeGenTileLangMetal cg(target);
    cg.Init(output_ssa);
    cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());
    auto calling_conv = f->GetAttr(tvm::attr::kCallingConv);
    TVM_FFI_ICHECK(calling_conv.has_value() &&
                   calling_conv.value() == CallingConv::kDeviceKernelLaunch)
        << "CodeGenTileLangMetal: expect calling_conv equals "
           "CallingConv::kDeviceKernelLaunch";

    cg.AddFunction(gvar, f);

    std::string fsource = cg.Finish();
    source_maker << fsource << "\n";
    if (fmetal_postproc.has_value()) {
      fsource = (*fmetal_postproc)(fsource, target).cast<std::string>();
    }
    smap.Set(func_name, ffi::Bytes(std::move(fsource)));
  }

  std::string combined_source = source_maker.str();
  if (!ForceMetalFallback()) {
    auto fcreate = ffi::Function::GetGlobal("ffi.Module.create.metal");
    auto fload_meta = ffi::Function::GetGlobal("runtime.LoadMetaDataFromJSON");
    if (fcreate.has_value() && fload_meta.has_value()) {
      ffi::Any fmap = (*fload_meta)(BuildMetalMetadataJSON(mod));
      ffi::Map<ffi::String, ffi::String> source_map;
      source_map.Set("metal", combined_source);
      return (*fcreate)(std::move(smap), ffi::String("metal"), std::move(fmap),
                        std::move(source_map))
          .cast<ffi::Module>();
    }
  }
  return tl::codegen::SourceModuleCreate(std::move(combined_source), "metal");
}

} // namespace

ffi::Module BuildTileLangMetal(IRModule mod, Target target) {
  return BuildMetalModule(std::move(mod), target, /*run_postproc=*/true);
}

ffi::Module BuildTileLangMetalWithoutCompile(IRModule mod, Target target) {
  return BuildMetalModule(std::move(mod), target, /*run_postproc=*/false);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.tilelang_metal", BuildTileLangMetal)
      .def("target.build.tilelang_metal_without_compile",
           BuildTileLangMetalWithoutCompile);
}

} // namespace codegen
} // namespace tvm
