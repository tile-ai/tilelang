/*!
 * \file support/tirx_compat.cc
 * \brief Implementation of shared TileLang <-> tvm-tirx compatibility helpers,
 *        MemoryScope registrations, RegionStmt ops, and internalized analyses.
 */
#include "support/tirx_compat.h"

#include <tvm/ffi/reflection/enum_def.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/analysis.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace tl {

// ---------------------------------------------------------------------------
// Arithmetic & string helpers
// ---------------------------------------------------------------------------

int64_t ZeroAwareGCD(int64_t a, int64_t b) {
  a = std::llabs(a);
  b = std::llabs(b);
  if (a == 0) return b;
  if (b == 0) return a;
  while (b != 0) {
    int64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

std::string StrEscape(const std::string& val) {
  std::ostringstream os;
  for (unsigned char c : val) {
    switch (c) {
      case '\\':
        os << "\\\\";
        break;
      case '\"':
        os << "\\\"";
        break;
      case '\n':
        os << "\\n";
        break;
      case '\r':
        os << "\\r";
        break;
      case '\t':
        os << "\\t";
        break;
      default:
        if (c >= 0x20 && c < 0x7f) {
          os << static_cast<char>(c);
        } else {
          static const char kHex[] = "0123456789abcdef";
          os << "\\x" << kHex[(c >> 4) & 0xf] << kHex[c & 0xf];
        }
        break;
    }
  }
  return os.str();
}

// ---------------------------------------------------------------------------
// MemoryScope registration
// ---------------------------------------------------------------------------

namespace {

void RegisterScopeIfMissing(const char* name, runtime::MemoryAllocProperty prop) {
  if (!runtime::MemoryScope::IsDefined(name)) {
    runtime::MemoryScope::Register(name);
    // Attach allocation property attribute if not already attached.
    ffi::reflection::EnumDef<runtime::MemoryScopeObj>(name).set_attr(
        runtime::attr::kMemoryAllocProperty, static_cast<int>(prop));
  }
}

ffi::Array<Var> EmptyRegionBodyParams(const CallObj*) { return {}; }

void ValidateNoResultRegion(const RegionStmtObj* region) {
  TVM_FFI_CHECK(region->result_vars.empty(), ValueError)
      << region->op->name << " expects no result variables";
}

ffi::Array<Var> GridLaunchBodyParams(const CallObj* call) {
  // args are grid extents (or (tag, extent) pairs); body_params are created
  // explicitly by KernelLaunchFrame when constructing RegionStmt, so fallback
  // synthesizes int32 Vars matching arg count.
  ffi::Array<Var> params;
  for (size_t i = 0; i < call->args.size(); ++i) {
    PrimType ty = PrimType::Int(32);
    if (auto pe = call->args[i].as<PrimExpr>()) {
      ty = pe.value().ty();
    }
    params.push_back(Var("b" + std::to_string(i), ty));
  }
  return params;
}

}  // namespace

void RegisterTileLangMemoryScopes() {
  static const bool registered = []() {
    using Prop = runtime::MemoryAllocProperty;
    // Register TileLang-specific scopes; built-ins (global, shared, shared.dyn,
    // warp, local) are already registered by tvm_runtime.
    const std::pair<const char*, Prop> kScopes[] = {
        // Local / register scopes
        {"local.fragment", Prop::kSeparateAllocations},
        {"local.var", Prop::kSeparateAllocations},
        {"local.reducer", Prop::kSeparateAllocations},
        {"local.descriptor", Prop::kSeparateAllocations},
        {"local.descriptor.wgmma", Prop::kSeparateAllocations},
        {"local.descriptor.tcgen05_smem", Prop::kSeparateAllocations},
        {"local.descriptor.tcgen05_instr", Prop::kSeparateAllocations},
        // Shared / barrier / TMEM scopes
        {"shared.tmem", Prop::kNormal},
        {"shared.barrier", Prop::kNormal},
        {"shared.cluster_barrier", Prop::kNormal},
        // WMMA legacy scopes
        {"wmma.matrix_a", Prop::kSeparateAllocations},
        {"wmma.matrix_b", Prop::kSeparateAllocations},
        {"wmma.accumulator", Prop::kSeparateAllocations},
        // CUDA grid constant (TMA TensorMap) & texture scopes
        {"grid_constant", Prop::kNormal},
        {"global.texture", Prop::kNormal},
        // Ascend NPU memory hierarchy scopes
        {"shared.l1", Prop::kNormal},
        {"shared.l1.dyn", Prop::kSingleAllocation},
        {"shared.l0a", Prop::kNormal},
        {"shared.l0a.dyn", Prop::kSingleAllocation},
        {"shared.l0a.sf", Prop::kNormal},
        {"shared.l0b", Prop::kNormal},
        {"shared.l0b.dyn", Prop::kSingleAllocation},
        {"shared.l0b.sf", Prop::kNormal},
        {"shared.l0c", Prop::kNormal},
        {"shared.l0c.dyn", Prop::kSingleAllocation},
        {"shared.ub", Prop::kNormal},
        {"shared.ub.dyn", Prop::kSingleAllocation},
        {"shared.ss", Prop::kNormal},
        {"shared.ss.dyn", Prop::kSingleAllocation},
        {"shared.bt", Prop::kNormal},
        {"shared.fp", Prop::kNormal},
        {"shared.aiv0", Prop::kNormal},
        {"shared.aiv1", Prop::kNormal},
        {"local.l0c", Prop::kSeparateAllocations},
    };
    for (const auto& [name, prop] : kScopes) {
      RegisterScopeIfMissing(name, prop);
    }
    return true;
  }();
  (void)registered;
}

// ---------------------------------------------------------------------------
// TileLang RegionStmt ops & custom intrinsic ops
// ---------------------------------------------------------------------------

namespace region_op {

#define DEFINE_TL_REGION_OP(fn_name, op_name) \
  const Op& fn_name() {                       \
    static const Op op = Op::Get(op_name);    \
    return op;                                \
  }

DEFINE_TL_REGION_OP(kernel_root, "tl.kernel_root")
DEFINE_TL_REGION_OP(grid_launch, "tl.grid_launch")
DEFINE_TL_REGION_OP(warp_specialize, "tl.warp_specialize")
DEFINE_TL_REGION_OP(volatile_scope, "tl.volatile_scope")
DEFINE_TL_REGION_OP(coproc_scope, "tl.coproc_scope")
DEFINE_TL_REGION_OP(pipeline_exec_scope, "tl.pipeline_exec_scope")
DEFINE_TL_REGION_OP(kernel_name, "tl.kernel_name")
DEFINE_TL_REGION_OP(code_block, "tl.code_block")
DEFINE_TL_REGION_OP(lexical_alloc_scope, "tl.lexical_alloc_scope")

#undef DEFINE_TL_REGION_OP

}  // namespace region_op

const Op& tl_cast_op() {
  static const Op op = Op::Get("tl.cast");
  return op;
}

const Op& tl_isfinite_op() {
  static const Op op = Op::Get("tl.isfinite");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  RegisterTileLangMemoryScopes();

  auto register_seq_region = [](const char* name, const char* doc) {
    OpDef(name, doc)
        .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
        .set_attr(tvm::op_attr::kRegionIsSequentialScope, true)
        .set_native_fn_attr<&EmptyRegionBodyParams>(tvm::op_attr::kRegionGetBodyParams)
        .set_native_fn_attr<&ValidateNoResultRegion>(tvm::op_attr::kRegionValidate)
        .expose();
  };

  register_seq_region("tl.kernel_root",
                      "TileLang root kernel/host block carrying layout and schedule metadata.");
  register_seq_region("tl.warp_specialize", "TileLang warp-specialization region.");
  register_seq_region("tl.volatile_scope", "Mark tensor accesses inside body as volatile.");
  register_seq_region("tl.coproc_scope", "TileLang coprocessor synchronization scope.");
  register_seq_region("tl.pipeline_exec_scope", "TileLang pipeline execution stage scope.");
  register_seq_region("tl.kernel_name", "Attach a device kernel symbol name to a launch region.");
  register_seq_region("tl.code_block", "Raw target source code block region.");
  register_seq_region("tl.lexical_alloc_scope", "Lexical scope bounding local allocations.");

  OpDef("tl.grid_launch", "Target-neutral TileLang grid launch region.")
      .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
      .set_native_fn_attr<&GridLaunchBodyParams>(tvm::op_attr::kRegionGetBodyParams)
      .set_native_fn_attr<&ValidateNoResultRegion>(tvm::op_attr::kRegionValidate)
      .expose();

  OpDef("tl.cast", "TileLang annotated cast (rounding/saturation/rbits/tfloat32).")
      .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
      .set_attr(tvm::op_attr::kCallEffectKind, tvm::CallEffectKind::kPure)
      .expose();

  OpDef("tl.isfinite", "Return whether a floating-point value is finite.")
      .signature(sig::arg<PrimExpr>("x"))
      .set_attr(tvm::op_attr::kCallEffectKind, tvm::CallEffectKind::kPure)
      .set_attr(tvm::tirx::op_attr::kVectorizable, true)
      .expose();
}

// ---------------------------------------------------------------------------
// DetectTensorVarAccessLCA
// ---------------------------------------------------------------------------

namespace {

class TensorVarLCACollector : public tirx::StmtExprVisitorWithConstraintContext {
 public:
  using tirx::StmtExprVisitorWithConstraintContext::Visit_;

  std::unordered_map<const VarObj*, const StmtObj*> Run(const tirx::Function& func) {
    scope_stack_.push_back(nullptr);
    Visit(func->body);
    scope_stack_.pop_back();
    return lca_;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj* op) override {
    Visit(op->begin);
    Visit(op->end);
    Visit(op->step);
    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj* op) override {
    Visit(op->condition);
    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj* op) override {
    Visit(op->condition);
    scope_stack_.push_back(op);
    Visit(op->then_case);
    if (op->else_case.has_value()) Visit(op->else_case.value());
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj* op) override {
    for (const Expr& arg : op->args) Visit(arg);
    scope_stack_.push_back(op);
    Visit(op->body);
    scope_stack_.pop_back();
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj* op) override {
    RecordAccess(op->source);
    return tirx::StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj* op) override {
    RecordAccess(op->dest);
    return tirx::StmtExprVisitorWithConstraintContext::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj* op) override {
    if (op->op.same_as(tirx::tensor_data_ptr_op()) && !op->args.empty()) {
      RecordAccess(op->args[0]);
    }
    return tirx::StmtExprVisitorWithConstraintContext::Visit_(op);
  }

 private:
  void RecordAccess(const Expr& expr) {
    const VarObj* var = expr.as<VarObj>();
    if (var == nullptr) return;
    auto it = scope_paths_.find(var);
    if (it == scope_paths_.end()) {
      scope_paths_[var] = scope_stack_;
      lca_[var] = scope_stack_.back();
      return;
    }
    std::vector<const StmtObj*>& common = it->second;
    size_t k = 0;
    size_t limit = std::min(common.size(), scope_stack_.size());
    while (k < limit && common[k] == scope_stack_[k]) {
      ++k;
    }
    common.resize(k);
    lca_[var] = common.empty() ? nullptr : common.back();
  }

  std::vector<const StmtObj*> scope_stack_;
  std::unordered_map<const VarObj*, std::vector<const StmtObj*>> scope_paths_;
  std::unordered_map<const VarObj*, const StmtObj*> lca_;
};

}  // namespace

std::unordered_map<const VarObj*, const StmtObj*> DetectTensorVarAccessLCA(
    const tirx::Function& func) {
  auto collector = ffi::make_object<TensorVarLCACollector>();
  return collector->Run(func);
}

// ---------------------------------------------------------------------------
// TryBindLinearIntExpr (replacement for SolveLinearEquations)
// ---------------------------------------------------------------------------

std::optional<std::pair<Var, PrimExpr>> TryBindLinearIntExpr(
    const PrimExpr& lhs, const PrimExpr& rhs, const ffi::Array<Var>& target_vars,
    sym::AnalyzerObj* analyzer) {
  if (target_vars.empty()) return std::nullopt;
  ffi::Array<PrimVar> prim_vars;
  prim_vars.reserve(target_vars.size());
  for (const Var& v : target_vars) {
    if (auto pv = v.as<PrimVar>()) {
      prim_vars.push_back(pv.value());
    }
  }
  if (prim_vars.empty()) return std::nullopt;

  PrimExpr diff = lhs - rhs;
  if (analyzer != nullptr) {
    diff = analyzer->Simplify(diff);
  }
  ffi::Array<PrimExpr> coeffs = tirx::DetectLinearEquation(diff, prim_vars);
  if (coeffs.size() != prim_vars.size() + 1) {
    return std::nullopt;
  }

  // Look for an equation involving exactly one target variable with constant non-zero coeff.
  int active_idx = -1;
  int64_t active_coeff = 0;
  for (size_t i = 0; i < prim_vars.size(); ++i) {
    PrimExpr c = analyzer != nullptr ? analyzer->Simplify(coeffs[i]) : coeffs[i];
    auto c_int = AsConstInt(c);
    if (c_int.has_value() && *c_int == 0) {
      continue;
    }
    if (active_idx != -1 || !c_int.has_value()) {
      return std::nullopt;
    }
    active_idx = static_cast<int>(i);
    active_coeff = *c_int;
  }
  if (active_idx < 0 || active_coeff == 0) {
    return std::nullopt;
  }

  PrimExpr constant = coeffs[prim_vars.size()];
  PrimExpr numer = -constant;
  if (active_coeff < 0) {
    numer = constant;
    active_coeff = -active_coeff;
  }
  PrimExpr solved =
      active_coeff == 1 ? numer : prim::FloorDiv(numer, MakeConst(numer.ty(), active_coeff));
  if (analyzer != nullptr) {
    solved = analyzer->Simplify(solved);
  }
  Var target = prim_vars[active_idx];
  if (solved.ty() != target.as_or_throw<PrimExpr>().ty()) {
    solved = prim::Cast(target.as_or_throw<PrimExpr>().ty(), solved);
  }
  return std::make_pair(target, solved);
}

// ---------------------------------------------------------------------------
// IndexDataTypeRewriter
// ---------------------------------------------------------------------------

PrimExpr IndexDataTypeRewriter::RewriteIndexExpr(const PrimExpr& expr) {
  bool prev = is_enabled_;
  is_enabled_ = true;
  PrimExpr res = Mutate(expr).ValueOrUnchanged(expr);
  is_enabled_ = prev;
  if (IsIntType(res.ty()) && res.ty().IsScalar() && res.ty() != target_dtype_) {
    res = prim::Cast(target_dtype_, res);
  }
  return res;
}

ffi::UnchangedOr<PrimExpr> IndexDataTypeRewriter::Mutate_(const IntImmObj* op,
                                                          ffi::InplaceMode mode) {
  if (is_enabled_ && IsIntType(op->ty.as_or_throw<PrimType>()) &&
      op->ty.as_or_throw<PrimType>() != target_dtype_) {
    return IntImm(target_dtype_, op->value, op->loc);
  }
  return tirx::StmtExprMutatorWithConstraintContext::Mutate_(op, mode);
}

ffi::UnchangedOr<Stmt> IndexDataTypeRewriter::Mutate_(const ForObj* op, ffi::InplaceMode mode) {
  return tirx::StmtExprMutatorWithConstraintContext::Mutate_(op, mode);
}

ffi::UnchangedOr<PrimExpr> IndexDataTypeRewriter::Mutate_(const TensorLoadObj* op,
                                                          ffi::InplaceMode mode) {
  ffi::Array<PrimExpr> new_indices;
  bool changed = false;
  for (const PrimExpr& idx : op->indices) {
    PrimExpr rewritten = RewriteIndexExpr(idx);
    if (!rewritten.same_as(idx)) changed = true;
    new_indices.push_back(std::move(rewritten));
  }
  if (!changed) {
    return tirx::StmtExprMutatorWithConstraintContext::Mutate_(op, mode);
  }
  return TensorLoad(op->source, new_indices, op->loc);
}

ffi::UnchangedOr<Stmt> IndexDataTypeRewriter::Mutate_(const TensorStoreObj* op,
                                                      ffi::InplaceMode mode) {
  ffi::Array<PrimExpr> new_indices;
  bool changed = false;
  for (const PrimExpr& idx : op->indices) {
    PrimExpr rewritten = RewriteIndexExpr(idx);
    if (!rewritten.same_as(idx)) changed = true;
    new_indices.push_back(std::move(rewritten));
  }
  PrimExpr new_val = Mutate(op->value, mode).ValueOrUnchanged(op->value);
  if (!changed && new_val.same_as(op->value)) {
    return ffi::Unchanged();
  }
  return TensorStore(op->dest, new_indices, new_val, op->loc);
}

}  // namespace tl
}  // namespace tvm
