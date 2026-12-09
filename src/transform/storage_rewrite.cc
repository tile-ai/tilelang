/*!
 * \file storage_rewrite.cc
 * \brief Memory access pattern analysis and optimization.
 *  Re-write data access to enable memory sharing when possible.
 */
#include <tvm/ffi/cast.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/attr.h"
#include "metal/op/utils.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
using runtime::MemoryAllocProperty;
using runtime::MemoryScope;

namespace {

// Backend-managed allocation scopes whose alloc_tensor nodes must remain in
// place. StorageRewrite should still visit their subexpressions, but must not
// plan, hoist, merge, or remap the allocation itself.
bool IsStorageRewriteOpaqueAllocBuffer(const TensorVar &buffer) {
  return metal::IsCooperativeTensorBuffer(buffer);
}

MemoryAllocProperty GetMemoryAllocProperty(const MemoryScope &scope) {
  // Dynamic shared memory ("shared.dyn") is merged later by
  // MergeSharedMemoryAllocations (after SplitHostDevice, with
  // tl.smem_alignment_map and liveness-based reuse). Keep StorageRewrite from
  // merging it prematurely.
  if (scope.name() == "shared.dyn") {
    return MemoryAllocProperty::kNormal;
  }
  static ffi::reflection::TypeAttrColumn state_column(
      ffi::type_attr::kEnumState);
  auto state = state_column[runtime::MemoryScopeObj::RuntimeTypeIndex()]
                   .cast<ffi::EnumState>();
  if (auto column =
          state->attrs.Get(runtime::attr::kMemoryAllocProperty.name)) {
    if (auto value = column->Get(scope)) {
      int property = value->cast<int>();
      TVM_FFI_CHECK(
          property >= static_cast<int>(MemoryAllocProperty::kNormal) &&
              property <=
                  static_cast<int>(MemoryAllocProperty::kSeparateAllocations),
          ValueError)
          << "Invalid memory allocation property for " << scope.name();
      return static_cast<MemoryAllocProperty>(property);
    }
  }
  return MemoryAllocProperty::kNormal;
}

bool IsGlobalOrSharedScope(const MemoryScope &scope) {
  std::string_view name(scope.name().data(), scope.name().size());
  return name == "global" || name.rfind("global.", 0) == 0 ||
         name == "shared" || name.rfind("shared.", 0) == 0 ||
         name == "grid_constant";
}

bool IsWarpOrLocalScope(const MemoryScope &scope) {
  std::string_view name(scope.name().data(), scope.name().size());
  return name == "warp" || name == "local" || name.rfind("local.", 0) == 0 ||
         name.rfind("wmma.", 0) == 0 || name.rfind("metal.", 0) == 0;
}

bool IsVirtualThreadLaunch(const RegionStmtObj *op) {
  if (!op->op.same_as(tirx::launch_thread_op()) || op->args.empty()) {
    return false;
  }
  if (const auto *tag = op->args[0].as<StringImmObj>()) {
    std::string_view sv(tag->value.data(), tag->value.size());
    return sv.rfind("vthread", 0) == 0;
  }
  return false;
}

ffi::Optional<Var> GetBufferDataVar(const ffi::Any &data) {
  if (auto var = data.as<Var>()) {
    return var;
  }
  if (const auto *call = data.as<CallObj>();
      call && call->op.same_as(tirx::tensor_data_ptr_op()) &&
      call->args.size() == 1U) {
    return call->args[0].as<Var>();
  }
  return std::nullopt;
}

struct PrimTypeHash {
  size_t operator()(const PrimType &ty) const {
    DLDataType dtype = ty->dtype;
    return (static_cast<size_t>(dtype.code) << 24) ^
           (static_cast<size_t>(dtype.bits) << 16) ^
           static_cast<size_t>(dtype.lanes);
  }
};

struct PrimTypeEqual {
  bool operator()(const PrimType &lhs, const PrimType &rhs) const {
    return lhs == rhs;
  }
};

// Find a linear pattern of storage access used for liveness analysis.
// Composite scopes (For/launch_thread/If/lexical_alloc_scope) are represented
// by two points: before_scope -> scope_body -> after_scope.
class LinearAccessPatternFinder final : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit_;

  explicit LinearAccessPatternFinder(const ffi::Array<Var> &params) {
    for (const Var &param : params) {
      if (auto tensor = param.as<TensorVar>()) {
        tensor_aliases_.Set(tensor.value(), tensor.value());
      }
    }
  }

  struct StmtEntry {
    const ffi::Object *stmt{nullptr};
    int64_t scope_pair_offset{0};
    std::vector<const VarObj *> touched;
  };

  struct AllocEntry {
    size_t num_physical_dimensions{0};
    size_t level{0};
    const BindObj *alloc{nullptr};
  };

  ffi::Optional<VisitInterrupt> DispatchAllocTensor(const BindObj *op,
                                                    const CallObj *call) {
    TensorVar tv = op->var.as_or_throw<TensorVar>();
    if (IsStorageRewriteOpaqueAllocBuffer(tv)) {
      return VisitBindingValue(op);
    }
    TensorType tensor_ty = call->ty_args[0].as_or_throw<TensorType>();
    size_t level = scope_.size();
    const VarObj *buf = op->var.get();
    tensor_aliases_.Set(op->var, op->var);

    AllocEntry entry;
    entry.alloc = op;
    entry.level = level;
    entry.num_physical_dimensions = tensor_ty->shape.size();
    alloc_info_[buf] = entry;

    return VisitBindingValue(op);
  }

  ffi::Optional<VisitInterrupt> DispatchDeclTensor(const BindObj *op,
                                                   const CallObj *tensor_call) {
    if (auto tv = op->var.as<TensorVar>();
        tv.has_value() && !tensor_call->args.empty()) {
      RegisterTensorAlias(tv.value(), tensor_call->args[0]);
    }
    return VisitBindingValue(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    scope_.push_back(StmtEntry());
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(op->value));
    for (const PrimExpr &index : op->indices) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(index));
    }
    RecordAccess(op->dest.as_or_throw<TensorVar>());
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    if (!e.touched.empty()) {
      e.stmt = op;
      linear_seq_.push_back(std::move(e));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    for (const PrimExpr &index : op->indices) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(index));
    }
    RecordAccess(op->source.as_or_throw<TensorVar>());
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const EvaluateObj *op) final {
    return VisitLeafStmt(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const ReturnObj *op) final {
    return VisitLeafStmt(op);
  }

  template <typename T>
  ffi::Optional<VisitInterrupt> VisitLeafStmt(const T *op) {
    scope_.push_back(StmtEntry());
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(StmtExprVisitor::Visit_(op));
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    if (!e.touched.empty()) {
      e.stmt = op;
      linear_seq_.push_back(std::move(e));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const VarObj *buf) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return StmtExprVisitor::Visit_(buf);
    }
    if (buf->ty.as<TensorTypeObj>()) {
      Var var = ffi::GetRef<Var>(buf);
      buf = tensor_aliases_.Get(var).value_or(var).get();
    }
    auto it = alloc_info_.find(buf);
    if (it != alloc_info_.end() && it->second.alloc && !scope_.empty()) {
      ICHECK_LT(it->second.level, scope_.size()) << " buf=" << buf->name;
      scope_[it->second.level].touched.push_back(buf);
    }
    return std::nullopt;
  }

  template <typename T>
  ffi::Optional<VisitInterrupt> VisitNewScope(const T *op) {
    scope_.push_back(StmtEntry());
    StmtEntry e;
    e.stmt = op;
    int64_t begin_index = static_cast<int64_t>(linear_seq_.size());
    linear_seq_.push_back(e);
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(StmtExprVisitor::Visit_(op));
    e.touched = std::move(scope_.back().touched);
    scope_.pop_back();
    int64_t end_index = static_cast<int64_t>(linear_seq_.size());
    ICHECK_GT(end_index, begin_index);
    e.scope_pair_offset = begin_index - end_index;
    linear_seq_.push_back(std::move(e));
    ICHECK_NE(end_index, 0);
    linear_seq_[begin_index].scope_pair_offset = end_index - begin_index;
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op())) {
      if (IsVirtualThreadLaunch(op)) {
        return VisitNewScope(op);
      }
      if (in_thread_env_) {
        return StmtExprVisitor::Visit_(op);
      }
      in_thread_env_ = true;
      auto result = VisitNewScope(op);
      in_thread_env_ = false;
      return result;
    }
    if (op->op.same_as(tl::region_op::lexical_alloc_scope()) ||
        op->op.same_as(tl::region_op::code_block()) ||
        op->op.same_as(tl::region_op::coproc_scope())) {
      return VisitNewScope(op);
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    return VisitNewScope(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    return VisitNewScope(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const WhileObj *op) final {
    return VisitNewScope(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const AssertStmtObj *op) final {
    return VisitNewScope(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return DispatchAllocTensor(op, call);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        return DispatchDeclTensor(op, call);
      }
    }
    return VisitBindingValue(op);
  }

  ffi::Optional<VisitInterrupt> VisitBindingValue(const BindObj *op) {
    scope_.push_back(StmtEntry());
    if (const auto *call = op->value.as<CallObj>();
        call && (call->op.same_as(tirx::alloc_tensor_op()) ||
                 call->op.same_as(tirx::decl_tensor_op()))) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(call->attrs));
    }
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(StmtExprVisitor::Visit_(op));
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    if (!e.touched.empty()) {
      e.stmt = op;
      linear_seq_.push_back(std::move(e));
    }
    return std::nullopt;
  }

  void RecordAccess(const TensorVar &tensor) {
    const VarObj *tensor_var = tensor_aliases_.Get(tensor).value_or(tensor).get();
    auto it = alloc_info_.find(tensor_var);
    if (it == alloc_info_.end() || !it->second.alloc || scope_.empty()) {
      return;
    }
    ICHECK_LT(it->second.level, scope_.size())
        << "Tensor access occurs outside a statement scope.";
    scope_[it->second.level].touched.push_back(tensor_var);
  }

  std::vector<StmtEntry> linear_seq_;
  std::unordered_map<const VarObj *, AllocEntry> alloc_info_;
  ffi::Map<Var, Var> tensor_aliases_;

 private:
  void RegisterTensorAlias(const TensorVar &tensor, const Expr &data) {
    Var root = tensor;
    if (auto source = GetBufferDataVar(data);
        source.has_value() && source.value()->ty.as<TensorTypeObj>()) {
      if (auto source_root = tensor_aliases_.Get(source.value())) {
        root = source_root.value();
      } else {
        root = source.value();
      }
    }
    tensor_aliases_.Set(tensor, root);
  }

  bool in_thread_env_{false};
  std::vector<StmtEntry> scope_;
};

// Verify if the statement can be run safely via inplace fashion:
// Detect pattern: dst[index] = f(src[index])
class InplaceOpVerifier : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit_;

  bool Check(const ffi::Object *stmt, const VarObj *dst, const VarObj *src) {
    dst_ = dst;
    src_ = src;
    result_ = true;
    if (stmt->IsInstance<RegionStmtObj>()) {
      Visit_(static_cast<const RegionStmtObj *>(stmt));
    } else if (stmt->IsInstance<ForObj>()) {
      Visit_(static_cast<const ForObj *>(stmt));
    } else if (stmt->IsInstance<IfObj>()) {
      Visit_(static_cast<const IfObj *>(stmt));
    } else if (stmt->IsInstance<WhileObj>()) {
      Visit_(static_cast<const WhileObj *>(stmt));
    } else if (stmt->IsInstance<TensorStoreObj>()) {
      Visit_(static_cast<const TensorStoreObj *>(stmt));
    } else {
      return false;
    }
    return result_;
  }

  ffi::Optional<VisitInterrupt> Visit(ffi::AnyView n) final {
    if (!result_) {
      return std::nullopt;
    }
    return StmtExprVisitor::Visit(n);
  }

  ffi::Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return StmtExprVisitor::Visit_(op);
    }
    if (op == dst_ || op == src_) {
      result_ = false;
      return std::nullopt;
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    ++mem_nest_;
    for (const PrimExpr &index : op->indices) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(index));
    }
    --mem_nest_;
    if (op->dest.as_or_throw<TensorVar>().get() == dst_) {
      store_ = op;
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->value));
      store_ = nullptr;
    } else {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(op->value));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tl::region_op::code_block()) ||
        op->op.same_as(tl::region_op::volatile_scope())) {
      result_ = false;
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call && call->op.same_as(tirx::alloc_tensor_op())) {
      if (call->attrs.has_value()) {
        if (const auto *dict = call->attrs.value().as<DictAttrsObj>();
            dict && dict->dict.count(tvm::tirx::attr::kVolatile.name)) {
          result_ = false;
          return std::nullopt;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    const VarObj *buf = op->source.as_or_throw<TensorVar>().get();
    if (buf == dst_) {
      result_ = false;
      return std::nullopt;
    }
    if (mem_nest_ != 0) {
      result_ = false;
      return std::nullopt;
    }
    if (src_ == buf) {
      if (store_ == nullptr ||
          store_->value.ty() != op->ty.as_or_throw<PrimType>()) {
        result_ = false;
        return std::nullopt;
      }
      ICHECK_EQ(store_->indices.size(), op->indices.size())
          << "Store/Load occur to the same buffer " << buf->name
          << " with differing number of indices";
      for (size_t i = 0; i < store_->indices.size(); i++) {
        if (!prim::ExprDeepEqual()(store_->indices[i], op->indices[i])) {
          result_ = false;
          return std::nullopt;
        }
      }
    }
    ++mem_nest_;
    for (const PrimExpr &index : op->indices) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(index));
    }
    --mem_nest_;
    return std::nullopt;
  }

 private:
  bool result_{true};
  const VarObj *dst_{nullptr};
  const VarObj *src_{nullptr};
  int mem_nest_{0};
  const TensorStoreObj *store_{nullptr};
};

class StoragePlanRewriter : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;
  using StmtEntry = LinearAccessPatternFinder::StmtEntry;
  using AllocEntry = LinearAccessPatternFinder::AllocEntry;

  Stmt Rewrite(Stmt stmt, const ffi::Array<Var> &params, bool detect_inplace,
               bool enable_reuse, bool reuse_require_exact_matched_dtype,
               ffi::Map<Var, PrimExpr> local_var_init_map = {}) {
    detect_inplace_ = detect_inplace;
    local_var_init_map_ = std::move(local_var_init_map);

    auto finder = ffi::make_object<LinearAccessPatternFinder>(params);
    finder->Visit(stmt);
    this->LivenessAnalysis(finder->linear_seq_);
    this->PlanMemory(finder->linear_seq_, finder->alloc_info_, enable_reuse,
                     reuse_require_exact_matched_dtype);
    tensor_aliases_ = std::move(finder->tensor_aliases_);
    this->PrepareNewAlloc();
    for (const auto &[var, entry] : alloc_map_) {
      RemapTensor(ffi::GetRef<Var>(var).as_or_throw<TensorVar>(),
                  entry->alloc_var);
    }
    for (const auto &[var, root] : tensor_aliases_) {
      if (auto it = alloc_map_.find(root.get()); it != alloc_map_.end()) {
        RemapTensor(var.as_or_throw<TensorVar>(), it->second->alloc_var);
      }
    }

    stmt = Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    if (attach_map_.count(nullptr)) {
      return MakeAttach(attach_map_.at(nullptr), std::move(stmt));
    }
    return stmt;
  }

  TensorStore VisitTensorAccess(TensorStore node) {
    TensorVar tensor = node->dest.as_or_throw<TensorVar>();
    const VarObj *root = tensor_aliases_.Get(tensor).value_or(tensor).get();
    auto it = alloc_map_.find(root);
    if (it != alloc_map_.end()) {
      TensorVar buf = RemapTensor(tensor, it->second->alloc_var);
      ffi::Array<PrimExpr> indices = node->indices;
      if (!indices.empty()) {
        indices.Set(indices.size() - 1,
                    RemapIndex(tensor.dtype(), indices.back(), it->second));
      }
      auto writer = node.CopyOnWrite();
      writer->dest = buf;
      writer->indices = indices;
    }
    return node;
  }

  TensorLoad VisitTensorAccess(TensorLoad node) {
    TensorVar tensor = node->source.as_or_throw<TensorVar>();
    const VarObj *root = tensor_aliases_.Get(tensor).value_or(tensor).get();
    auto it = alloc_map_.find(root);
    if (it == alloc_map_.end()) {
      return node;
    }
    TensorVar remapped = RemapTensor(tensor, it->second->alloc_var);
    ffi::Array<PrimExpr> indices = node->indices;
    if (!indices.empty()) {
      indices.Set(indices.size() - 1,
                  RemapIndex(tensor.dtype(), indices.back(), it->second));
    }
    return TensorLoad(remapped, indices, node->loc);
  }

  TensorVar RemapTensor(TensorVar buf, const Var &new_backing_array) {
    auto mapped = VarRemapGet(buf);
    if (mapped != nullptr) {
      TensorVar remapped = mapped.as_or_throw<TensorVar>();
      ICHECK_EQ(remapped_backing_.at(remapped.get()).get(),
                new_backing_array.get())
          << "Cannot remap tensor " << buf->name << " to use backing array "
          << new_backing_array->name << ", previously used backing array "
          << remapped_backing_.at(remapped.get())->name;
      return remapped;
    }

    TensorVar backing = new_backing_array.as_or_throw<TensorVar>();
    TensorVar remapped =
        buf.same_as(backing)
            ? buf
            : TensorVar(
                  new_backing_array->name,
                  TensorType(ffi::make_object<TensorTypeObj>(*buf.ty().get())),
                  buf->loc);
    VarRemapSet(buf, remapped);
    remapped_backing_.insert_or_assign(remapped.get(), backing);
    return remapped;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 InplaceMode inplace_mode) final {
    auto value = Mutate(op->value, inplace_mode);
    auto indices =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    TensorStore node =
        value.UnchangedOrSameAs(op->value) &&
                indices.UnchangedOrSameAs(op->indices)
            ? ffi::GetRef<TensorStore>(op)
            : TensorStore(op->dest.as_or_throw<TensorVar>(),
                          std::move(indices).ValueOrUnchanged(op->indices),
                          std::move(value).ValueOrUnchanged(op->value),
                          op->loc);
    return VisitTensorAccess(std::move(node));
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     InplaceMode inplace_mode) final {
    auto indices =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    TensorLoad node =
        indices.UnchangedOrSameAs(op->indices)
            ? ffi::GetRef<TensorLoad>(op)
            : TensorLoad(op->source.as_or_throw<TensorVar>(),
                         std::move(indices).ValueUnchecked(), op->loc);
    return VisitTensorAccess(std::move(node));
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 InplaceMode inplace_mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      const VarObj *root = op;
      if (op->ty.as<TensorTypeObj>()) {
        Var var = ffi::GetRef<Var>(op);
        root = tensor_aliases_.Get(var).value_or(var).get();
      }
      auto it = alloc_map_.find(root);
      if (it != alloc_map_.end() && it->second->bits_offset != 0) {
        LOG(WARNING)
            << "Use a merged buffer variable address, could cause error";
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::alloc_tensor_op()) ||
        op->op.same_as(tirx::decl_tensor_op())) {
      auto attrs = Mutate(op->attrs, InplaceMode::kDisallow)
                       .as_or_throw<ffi::UnchangedOr<ffi::Optional<Attrs>>>();
      auto call = StmtExprMutator::Mutate_(op, inplace_mode)
                      .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                      .as_or_throw<Call>();
      if (!attrs.UnchangedOrSameAs(op->attrs)) {
        call.CopyOnWrite()->attrs = std::move(attrs).ValueUnchecked();
      }
      return call;
    }

    if (op->op.same_as(tirx::tensor_data_ptr_op()) && op->args.size() == 1U) {
      if (auto var = op->args[0].as<Var>()) {
        Var root = tensor_aliases_.Get(var.value()).value_or(var.value());
        if (auto it = alloc_map_.find(root.get()); it != alloc_map_.end()) {
          const StorageEntry *entry = it->second;
          ICHECK_EQ(entry->bits_offset % 8, 0U);
          Expr data = entry->alloc_var.as_or_throw<TensorVar>().data();
          if (entry->bits_offset != 0 ||
              !ffi::StructuralEqual()(data->ty, op->ty)) {
            return Call(
                op->ty, tirx::ptr_byte_offset_op(),
                {data, IntImm(PrimType::Int(64),
                              static_cast<int64_t>(entry->bits_offset / 8))},
                std::nullopt, {}, op->loc);
          }
          return data;
        }
      }
    }

    if (op->op.same_as(tl::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      PrimType dtype = op->args[0].as_or_throw<PrimExpr>().ty();
      auto data_var = GetBufferDataVar(op->args[1]);
      if (!data_var.has_value()) {
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      Var root = tensor_aliases_.Get(data_var.value()).value_or(data_var.value());
      auto it = alloc_map_.find(root.get());
      if (it == alloc_map_.end()) {
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      const StorageEntry *se = it->second;
      PrimExpr offset = Mutate(op->args[2], inplace_mode)
                            .ValueOrUnchanged(op->args[2])
                            .as_or_throw<PrimExpr>();
      PrimExpr extent = Mutate(op->args[3], inplace_mode)
                            .ValueOrUnchanged(op->args[3])
                            .as_or_throw<PrimExpr>();
      Expr rw_mask =
          Mutate(op->args[4], inplace_mode).ValueOrUnchanged(op->args[4]);
      uint64_t elem_bits =
          static_cast<uint64_t>(dtype.bits()) * dtype.lanes();
      ICHECK_EQ(se->bits_offset % elem_bits, 0U);
      if (se->bits_offset != 0) {
        offset = MakeConst(offset.ty(),
                           static_cast<int64_t>(se->bits_offset / elem_bits)) +
                 offset;
      }
      Expr new_data = se->alloc_var.as_or_throw<TensorVar>().data();
      return Call(op->ty, op->op,
                  {op->args[0], std::move(new_data), std::move(offset),
                   std::move(extent), std::move(rw_mask)},
                  op->attrs, op->ty_args, op->loc);
    }

    if (op->op.same_as(tirx::masked_load_op()) ||
        op->op.same_as(tirx::masked_store_op())) {
      bool is_load = op->op.same_as(tirx::masked_load_op());
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      ffi::Optional<PrimExpr> value;
      if (!is_load) {
        value = this->Mutate(op->args[1], inplace_mode)
                    .ValueOrUnchanged(op->args[1])
                    .as_or_throw<PrimExpr>();
      }
      ffi::Array<PrimExpr> indices;
      for (size_t i = is_load ? 1 : 2; i + 1 < op->args.size(); ++i) {
        indices.push_back(this->Mutate(op->args[i], inplace_mode)
                              .ValueOrUnchanged(op->args[i])
                              .as_or_throw<PrimExpr>());
      }
      Expr mask = this->Mutate(op->args.back(), inplace_mode)
                      .ValueOrUnchanged(op->args.back());
      if (is_load) {
        TensorLoad access =
            VisitTensorAccess(TensorLoad(tensor, indices, op->loc));
        ffi::Array<Expr> args{access->source.as_or_throw<TensorVar>()};
        for (const PrimExpr &index : access->indices) {
          args.push_back(index);
        }
        args.push_back(std::move(mask));
        return Call(access->ty, op->op, std::move(args), op->attrs,
                    op->ty_args, op->loc);
      } else {
        TensorStore access = VisitTensorAccess(
            TensorStore(tensor, indices, value.value(), op->loc));
        ffi::Array<Expr> args{access->dest.as_or_throw<TensorVar>(),
                              access->value};
        for (const PrimExpr &index : access->indices) {
          args.push_back(index);
        }
        args.push_back(std::move(mask));
        return Call(PrimType::Void(), op->op, std::move(args), op->attrs,
                    op->ty_args, op->loc);
      }
    }

    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 InplaceMode inplace_mode) final {
    auto it = attach_map_.find(op);
    RegionStmt region = StmtExprMutator::Mutate_(op, inplace_mode)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (op->op.same_as(tl::region_op::volatile_scope()) &&
        !region->args.empty()) {
      ffi::Array<Expr> new_args;
      bool changed = false;
      for (const Expr &arg : region->args) {
        if (auto var = arg.as<Var>()) {
          Var root = tensor_aliases_.Get(var.value()).value_or(var.value());
          if (auto ait = alloc_map_.find(root.get());
              ait != alloc_map_.end() &&
              !ait->second->alloc_var.same_as(var.value())) {
            new_args.push_back(ait->second->alloc_var);
            changed = true;
            continue;
          }
        }
        new_args.push_back(arg);
      }
      if (changed) {
        region.CopyOnWrite()->args = std::move(new_args);
      }
    }
    if (it != attach_map_.end()) {
      region.CopyOnWrite()->body = MakeAttach(it->second, region->body);
    }
    return region;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 InplaceMode inplace_mode) final {
    ICHECK(op->kind != ForKind::kVectorized)
        << "VectorizeLoop before LiftStorageAlloc";
    auto it = attach_map_.find(op);
    if (it != attach_map_.end()) {
      For loop = StmtExprMutator::Mutate_(op, inplace_mode)
                     .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                     .as_or_throw<For>();
      loop.CopyOnWrite()->body = MakeAttach(it->second, loop->body);
      return loop;
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return MutateAllocTensor(op, call, inplace_mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        return MutateDeclTensor(op, call, inplace_mode);
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> MutateAllocTensor(const BindObj *op,
                                           const CallObj *tensor_call,
                                           InplaceMode inplace_mode) {
    TensorVar tv = op->var.as_or_throw<TensorVar>();
    if (IsStorageRewriteOpaqueAllocBuffer(tv) ||
        RequiresExactAllocation(tensor_call)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    if (auto it = alloc_map_.find(op->var.get()); it != alloc_map_.end()) {
      if (it->second->alloc_var.get() == op->var.get()) {
        return Evaluate(MakeConst(PrimType::Int(32), 0), op->loc);
      }
      TensorVar buf = RemapTensor(tv, it->second->alloc_var);
      return Bind(buf,
                  Call(buf.ty(), tirx::decl_tensor_op(),
                       {it->second->alloc_var.as_or_throw<TensorVar>().data()},
                       std::nullopt, {buf.ty()}, tensor_call->loc),
                  op->loc);
    }
    return Evaluate(MakeConst(PrimType::Int(32), 0), op->loc);
  }

  ffi::UnchangedOr<Stmt> MutateDeclTensor(const BindObj *op,
                                          const CallObj *tensor_call,
                                          InplaceMode inplace_mode) {
    const VarObj *root = tensor_aliases_.Get(op->var).value_or(op->var).get();
    auto it = alloc_map_.find(root);
    if (it != alloc_map_.end()) {
      TensorVar tensor =
          RemapTensor(op->var.as_or_throw<TensorVar>(), it->second->alloc_var);
      return Bind(tensor,
                  Call(tensor.ty(), tirx::decl_tensor_op(),
                       {it->second->alloc_var.as_or_throw<TensorVar>().data()},
                       std::nullopt, {tensor.ty()}, tensor_call->loc),
                  op->loc);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

 private:
  struct StorageEntry {
    const ffi::Object *attach_scope_{nullptr};
    uint64_t const_nbits{0};
    MemoryScope scope;
    size_t ndim{0};
    std::vector<const BindObj *> allocs;
    std::vector<StorageEntry *> merged_children;
    std::vector<Stmt> alloc_nest;
    Var alloc_var{ffi::UnsafeInit{}};
    PrimType elem_type{PrimType::Void()};
    bool is_volatile{false};
    bool requires_exact_allocation{false};
    uint64_t bits_offset{0};
    uint64_t packing_alignment_bits{32};
  };

  static bool RequiresExactAllocation(const CallObj *call) {
    TensorType type = call->ty_args[0].as_or_throw<TensorType>();
    if (type->shape.size() != 1U || type->layout.has_value()) {
      return true;
    }
    if (!call->args.empty()) {
      return true;
    }
    if (call->attrs.has_value()) {
      if (const auto *dict = call->attrs.value().as<DictAttrsObj>()) {
        for (const auto &[key, value] : dict->dict) {
          (void)value;
          if (key != tvm::tirx::attr::kVolatile.name &&
              key != tl::attr::kLocalVarInit) {
            return true;
          }
        }
      }
    }
    return false;
  }

  static bool HasCompatibleAlignment(const StorageEntry *entry,
                                     const CallObj *call) {
    TensorType first =
        entry->allocs[0]->value.as<CallObj>()->ty_args[0].as_or_throw<TensorType>();
    TensorType type = call->ty_args[0].as_or_throw<TensorType>();
    return first->data_alignment == type->data_alignment;
  }

  static bool CanPackAllocation(const StorageEntry *entry) {
    if (entry->requires_exact_allocation || entry->const_nbits == 0 ||
        entry->const_nbits >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return false;
    }
    for (const BindObj *allocation : entry->allocs) {
      const auto *call = allocation->value.as<CallObj>();
      TensorType type = call->ty_args[0].as_or_throw<TensorType>();
      if (type->shape.size() != 1U || type->dtype.IsScalableVector() ||
          type->layout.has_value()) {
        return false;
      }
    }
    return true;
  }

  static ffi::Optional<uint64_t> PackingAlignment(
      const std::vector<StorageEntry *> &entries, const MemoryScope &scope) {
    uint64_t alignment = 32;
    auto include_alignment = [&](uint64_t value) {
      uint64_t factor = value / std::gcd(alignment, value);
      constexpr uint64_t limit =
          static_cast<uint64_t>(std::numeric_limits<int>::max()) * 8;
      if (factor > limit / alignment) {
        return false;
      }
      alignment *= factor;
      return true;
    };
    for (const StorageEntry *entry : entries) {
      if (entry->scope != scope) {
        continue;
      }
      if (!CanPackAllocation(entry)) {
        return std::nullopt;
      }
      for (const BindObj *allocation : entry->allocs) {
        TensorType type = allocation->value.as<CallObj>()
                              ->ty_args[0]
                              .as_or_throw<TensorType>();
        uint64_t element_bits =
            static_cast<uint64_t>(type->dtype.bits()) * type->dtype.lanes();
        if (!include_alignment(element_bits) ||
            !include_alignment(
                static_cast<uint64_t>(std::max(type->data_alignment, 1)) * 8)) {
          return std::nullopt;
        }
      }
    }
    uint64_t total_bits = 0;
    constexpr uint64_t limit = std::numeric_limits<int64_t>::max();
    for (const StorageEntry *entry : entries) {
      if (entry->scope != scope) {
        continue;
      }
      uint64_t padding =
          (alignment - entry->const_nbits % alignment) % alignment;
      if (entry->const_nbits > limit - padding ||
          total_bits > limit - entry->const_nbits - padding) {
        return std::nullopt;
      }
      total_bits += entry->const_nbits + padding;
    }
    return alignment;
  }

  struct EventEntry {
    std::vector<const VarObj *> gen;
    std::vector<const VarObj *> kill;
  };

  Stmt MakeAttach(const std::vector<StorageEntry *> &svec, Stmt body) {
    ffi::Array<Stmt> prefix;
    for (const StorageEntry *e : svec) {
      for (const Stmt &s : e->alloc_nest) {
        prefix.push_back(s);
      }
    }
    if (prefix.empty()) {
      return body;
    }
    if (const auto *body_seq = body.as<SeqStmtObj>()) {
      for (const Stmt &s : body_seq->seq) {
        prefix.push_back(s);
      }
    } else {
      prefix.push_back(body);
    }
    return SeqStmt(prefix, body->loc);
  }

  ffi::Map<ffi::String, ffi::Any> MakeAllocateAnnotations(
      const StorageEntry *entry, const Var &buffer_var) const {
    ffi::Map<ffi::String, ffi::Any> annotations;
    // Preserve kLocalVarInit / kVolatile from constituent allocs.
    for (const BindObj *alloc : entry->allocs) {
      if (const auto *call = alloc->value.as<CallObj>();
          call && call->attrs.has_value()) {
        if (const auto *dict = call->attrs.value().as<DictAttrsObj>()) {
          if (auto init_val = dict->dict.Get(tl::attr::kLocalVarInit)) {
            annotations.Set(tl::attr::kLocalVarInit, *init_val);
          }
          if (dict->dict.count(tvm::tirx::attr::kVolatile.name)) {
            annotations.Set(tvm::tirx::attr::kVolatile.name, true);
          }
        }
      }
    }
    if (entry->is_volatile) {
      annotations.Set(tvm::tirx::attr::kVolatile.name, true);
    }
    if (auto it = local_var_init_map_.find(buffer_var);
        it != local_var_init_map_.end()) {
      annotations.Set(tl::attr::kLocalVarInit, (*it).second);
    }
    return annotations;
  }

  PrimExpr RemapIndex(const PrimType &dtype, PrimExpr index, StorageEntry *e) {
    if (e->bits_offset == 0) {
      return index;
    }
    uint64_t elem_bits = static_cast<uint64_t>(dtype.bits());
    ICHECK_EQ(e->bits_offset % elem_bits, 0U);
    return MakeConst(index.ty(),
                     static_cast<int64_t>(e->bits_offset / elem_bits)) +
           index;
  }

  void PrepareNewAlloc() {
    for (size_t i = 0; i < alloc_vec_.size(); ++i) {
      StorageEntry *e = alloc_vec_[i].get();
      attach_map_[e->attach_scope_].push_back(e);
    }
    for (auto &kv : attach_map_) {
      std::vector<StorageEntry *> &vec = kv.second;
      for (size_t i = 0; i < vec.size(); ++i) {
        StorageEntry *e = vec[i];
        if (GetMemoryAllocProperty(e->scope) !=
            MemoryAllocProperty::kSingleAllocation) {
          continue;
        }
        auto alignment = PackingAlignment(vec, e->scope);
        if (!alignment) {
          continue;
        }
        e->packing_alignment_bits = *alignment;
        for (size_t j = 0; j < i; ++j) {
          if (e->scope == vec[j]->scope) {
            vec[j]->merged_children.push_back(e);
            break;
          }
        }
      }
      for (size_t i = 0; i < vec.size(); ++i) {
        StorageEntry *e = vec[i];
        if (e->requires_exact_allocation) {
          ICHECK_EQ(e->allocs.size(), 1U);
          ICHECK(e->merged_children.empty());
          e->alloc_var = e->allocs[0]->var;
          continue;
        }
        if (e->bits_offset != 0) {
          continue;
        }
        if (!e->merged_children.empty()) {
          NewAllocMerged(e);
          continue;
        }

        const auto *first_call = e->allocs[0]->value.as<CallObj>();
        TensorType first_tensor_ty =
            first_call->ty_args[0].as_or_throw<TensorType>();
        PrimType first_type = first_tensor_ty->dtype;
        if (e->allocs.size() == 1U && first_type.IsScalableVector()) {
          e->alloc_var = e->allocs[0]->var;
          TensorVar buf = RemapTensor(
              e->allocs[0]->var.as_or_throw<TensorVar>(), e->alloc_var);
          auto annotations = MakeAllocateAnnotations(e, e->alloc_var);
          e->alloc_nest.push_back(
              Bind(buf, Call(buf.ty(), tirx::alloc_tensor_op(), {},
                             DictAttrs(annotations), {buf.ty()})));
          continue;
        }

        e->alloc_var = e->allocs[0]->var;
        PrimType alloc_type = first_type;
        for (const BindObj *op : e->allocs) {
          const auto *call = op->value.as<CallObj>();
          PrimType element_type =
              call->ty_args[0].as_or_throw<TensorType>()->dtype;
          if (element_type.lanes() > alloc_type.lanes()) {
            alloc_type = element_type;
          }
        }

        bool all_allocs_identical = std::all_of(
            e->allocs.begin() + 1, e->allocs.end(),
            [&](const BindObj *op) -> bool {
              const auto *call = op->value.as<CallObj>();
              TensorType tt = call->ty_args[0].as_or_throw<TensorType>();
              if (tt->dtype != first_type) {
                return false;
              }
              if (tt->shape.size() != first_tensor_ty->shape.size()) {
                return false;
              }
              prim::ExprDeepEqual expr_equal;
              for (size_t idx = 0; idx < tt->shape.size(); ++idx) {
                if (!expr_equal(tt->shape[idx], first_tensor_ty->shape[idx])) {
                  return false;
                }
              }
              return true;
            });

        if (all_allocs_identical) {
          TensorVar buf = RemapTensor(
              e->allocs[0]->var.as_or_throw<TensorVar>(), e->alloc_var);
          auto annotations = MakeAllocateAnnotations(e, e->alloc_var);
          e->alloc_nest.push_back(
              Bind(buf, Call(buf.ty(), tirx::alloc_tensor_op(), {},
                             DictAttrs(annotations), {buf.ty()})));
        } else {
          ffi::Optional<PrimExpr> max_size;
          for (const BindObj *op : e->allocs) {
            const auto *call = op->value.as<CallObj>();
            TensorType tt = call->ty_args[0].as_or_throw<TensorType>();
            ICHECK_EQ(tt->shape.size(), 1U)
                << "TensorVar " << op->var->name
                << " was identified as a reusable allocation, but has "
                << tt->shape.size() << " physical dimensions.";
            PrimExpr sz = tt->shape[0];
            int64_t nbits =
                static_cast<int64_t>(tt->dtype.bits()) * tt->dtype.lanes();
            if (auto imm = AsConstInt(sz); imm.has_value()) {
              if (*imm > std::numeric_limits<int>::max() / nbits) {
                LOG(WARNING) << "The allocation requires: " << *imm << " * "
                             << nbits << " bits, casting size to int64.";
                sz = IntImm::Int64(*imm);
              }
            }
            PrimExpr sz_nbits = sz * MakeConst(sz.ty(), nbits);
            if (max_size.has_value()) {
              max_size = tvm::max(max_size.value(), sz_nbits);
            } else {
              max_size = sz_nbits;
            }
          }
          PrimExpr combo_size = max_size.value();
          int64_t type_bits =
              static_cast<int64_t>(alloc_type.bits()) * alloc_type.lanes();
          bool divided = analyzer_->CanProve(
              tvm::indexmod(combo_size, MakeConst(combo_size.ty(), type_bits)) ==
              MakeConst(combo_size.ty(), 0));
          combo_size =
              tvm::indexdiv(combo_size, MakeConst(combo_size.ty(), type_bits));
          if (!divided) {
            combo_size = combo_size + MakeConst(combo_size.ty(), 1);
          }
          combo_size = analyzer_->Simplify(combo_size);
          TensorVar buf(e->alloc_var->name,
                        TensorType({combo_size}, alloc_type, e->scope,
                                   first_tensor_ty->data_alignment));
          e->alloc_var = buf;
          auto annotations = MakeAllocateAnnotations(e, e->allocs[0]->var);
          e->alloc_nest.push_back(
              Bind(buf, Call(buf.ty(), tirx::alloc_tensor_op(), {},
                             DictAttrs(annotations), {buf.ty()})));
        }
      }
    }
  }

  void NewAllocMerged(StorageEntry *e) {
    ICHECK(GetMemoryAllocProperty(e->scope) ==
           MemoryAllocProperty::kSingleAllocation);
    ICHECK_NE(e->const_nbits, 0U);
    uint64_t total_bits = e->const_nbits;
    uint64_t align = e->packing_alignment_bits;
    if (total_bits % align != 0) {
      total_bits += align - (total_bits % align);
    }
    e->alloc_var = e->allocs[0]->var;
    for (StorageEntry *child : e->merged_children) {
      ICHECK_NE(child->const_nbits, 0U);
      ICHECK_NE(total_bits, 0U);
      child->bits_offset = total_bits;
      child->alloc_var = e->alloc_var;
      total_bits += child->const_nbits;
      if (total_bits % align != 0) {
        total_bits += align - (total_bits % align);
      }
    }
    uint64_t type_bits =
        static_cast<uint64_t>(e->elem_type.bits()) * e->elem_type.lanes();
    const auto *call = e->allocs[0]->value.as<CallObj>();
    TensorType tt = call->ty_args[0].as_or_throw<TensorType>();
    uint64_t alloc_elements = total_bits / type_bits;
    PrimType shape_type = tt->shape[0].ty();
    if (shape_type.bits() < 64 &&
        alloc_elements >
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      shape_type = PrimType::Int(64);
    }
    PrimExpr alloc_size =
        MakeConst(shape_type, static_cast<int64_t>(alloc_elements));
    TensorVar buf(e->alloc_var->name,
                  TensorType({alloc_size}, e->elem_type, e->scope,
                             static_cast<int>(align / 8)));
    e->alloc_var = buf;
    for (StorageEntry *child : e->merged_children) {
      child->alloc_var = e->alloc_var;
    }
    bool any_volatile = e->is_volatile;
    for (StorageEntry *child : e->merged_children) {
      if (child->is_volatile) {
        any_volatile = true;
      }
    }
    auto annotations = MakeAllocateAnnotations(e, e->allocs[0]->var);
    if (any_volatile) {
      annotations.Set(tvm::tirx::attr::kVolatile.name, true);
    }
    e->alloc_nest.push_back(Bind(buf, Call(buf.ty(), tirx::alloc_tensor_op(),
                                           {}, DictAttrs(annotations),
                                           {buf.ty()})));
  }

  void LivenessAnalysis(const std::vector<StmtEntry> &seq) {
    std::unordered_set<const VarObj *> touched;
    for (size_t i = seq.size(); i != 0; --i) {
      const StmtEntry &s = seq[i - 1];
      for (const VarObj *buffer : s.touched) {
        if (!touched.count(buffer)) {
          touched.insert(buffer);
          event_map_[s.stmt].kill.push_back(buffer);
        }
      }
    }
    touched.clear();
    for (size_t i = 0; i < seq.size(); ++i) {
      int64_t offset = seq[i].scope_pair_offset;
      if (offset < 0) {
        continue;
      }
      const StmtEntry &s = seq[i + offset];
      for (const VarObj *buffer : s.touched) {
        if (!touched.count(buffer)) {
          touched.insert(buffer);
          event_map_[s.stmt].gen.push_back(buffer);
        }
      }
    }
  }

  void ClearFreeListsForScope(const ffi::Object *op) {
    for (auto it = const_free_map_.begin(); it != const_free_map_.end();) {
      if (it->second->attach_scope_ == op) {
        it = const_free_map_.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = sym_free_list_.begin(); it != sym_free_list_.end();) {
      if ((*it)->attach_scope_ == op) {
        it = sym_free_list_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void PlanNewScope(const ffi::Object *op) {
    if (thread_scope_ == op) {
      ClearFreeListsForScope(op);
      ICHECK(!thread_scope_stack_.empty());
      thread_scope_ = thread_scope_stack_.back();
      thread_scope_stack_.pop_back();
    } else {
      thread_scope_stack_.push_back(thread_scope_);
      thread_scope_ = op;
    }
  }

  // lexical_alloc_scope bounds register/local-like allocations.
  // Shared/global allocations continue to follow thread_scope_.
  const ffi::Object *effective_scope(const MemoryScope &storage_scope) const {
    if (lexical_scope_ != nullptr && !IsGlobalOrSharedScope(storage_scope)) {
      return lexical_scope_;
    }
    return thread_scope_;
  }

  void PlanMemory(
      const std::vector<StmtEntry> &seq,
      const std::unordered_map<const VarObj *, AllocEntry> &alloc_info,
      bool enable_reuse, bool reuse_require_exact_matched_dtype) {
    std::unordered_set<const VarObj *> inplace_flag;

    for (size_t i = 0; i < seq.size(); ++i) {
      const StmtEntry &s = seq[i];
      auto it = event_map_.find(seq[i].stmt);

      if (it != event_map_.end() && seq[i].scope_pair_offset >= 0) {
        bool detect_inplace = detect_inplace_ && (it->second.gen.size() <= 2U);

        for (const VarObj *var : it->second.gen) {
          ICHECK(alloc_info.count(var));
          const AllocEntry &entry = alloc_info.at(var);
          const BindObj *alloc = entry.alloc;
          const auto *call = alloc->value.as<CallObj>();
          TensorType tensor_ty = call->ty_args[0].as_or_throw<TensorType>();
          MemoryScope storage_scope = tensor_ty->scope;
          StorageEntry *dst_entry = nullptr;

          if (detect_inplace && !RequiresExactAllocation(call) &&
              GetMemoryAllocProperty(storage_scope) !=
                  MemoryAllocProperty::kSeparateAllocations &&
              (GetMemoryAllocProperty(storage_scope) !=
                   MemoryAllocProperty::kSingleAllocation ||
               tensor_ty->ConstantAllocationSize().value_or(0) > 0)) {
            PrimType element_type = tensor_ty->dtype;
            bool inplace_found = false;
            for (const VarObj *src : it->second.kill) {
              if (!inplace_flag.count(src) && alloc_map_.count(src)) {
                auto visitor = ffi::make_object<InplaceOpVerifier>();
                StorageEntry *src_entry = alloc_map_.at(src);
                if (!src_entry->requires_exact_allocation &&
                    HasCompatibleAlignment(src_entry, call) &&
                    src_entry->scope == storage_scope &&
                    src_entry->attach_scope_ ==
                        effective_scope(storage_scope) &&
                    !element_type.IsScalableVector() &&
                    src_entry->elem_type == element_type.WithLanes(1) &&
                    visitor->Check(s.stmt, var, src)) {
                  int64_t const_size =
                      tensor_ty->ConstantAllocationSize().value_or(0);
                  uint64_t const_nbits =
                      static_cast<uint64_t>(const_size) * element_type.bits() *
                      element_type.lanes();
                  if (src_entry->const_nbits == const_nbits && !inplace_found) {
                    dst_entry = src_entry;
                    inplace_flag.insert(src);
                    inplace_found = true;
                  }
                }
              }
            }
          }

          if (dst_entry == nullptr) {
            dst_entry = FindAlloc(alloc, effective_scope(storage_scope),
                                  storage_scope, entry.num_physical_dimensions,
                                  enable_reuse,
                                  reuse_require_exact_matched_dtype);
          }
          dst_entry->allocs.emplace_back(alloc);
          if (call->attrs.has_value()) {
            if (const auto *dict = call->attrs.value().as<DictAttrsObj>();
                dict && dict->dict.count(tvm::tirx::attr::kVolatile.name)) {
              dst_entry->is_volatile = true;
            }
          }
          alloc_map_[var] = dst_entry;
        }
      }

      // Enter/exit scopes.
      if (s.stmt->IsInstance<RegionStmtObj>()) {
        const auto *region = static_cast<const RegionStmtObj *>(s.stmt);
        if (region->op.same_as(tirx::launch_thread_op())) {
          PlanNewScope(region);
        } else if (region->op.same_as(tl::region_op::lexical_alloc_scope())) {
          if (s.scope_pair_offset > 0) {
            lexical_scope_stack_.push_back(lexical_scope_);
            lexical_scope_ = region;
          } else {
            ClearFreeListsForScope(region);
            ICHECK(!lexical_scope_stack_.empty());
            lexical_scope_ = lexical_scope_stack_.back();
            lexical_scope_stack_.pop_back();
          }
        }
      } else if (s.stmt->IsInstance<ForObj>()) {
        const auto *loop = static_cast<const ForObj *>(s.stmt);
        if (loop->kind == ForKind::kParallel) {
          if (thread_scope_ == nullptr || thread_scope_ == loop) {
            PlanNewScope(loop);
          }
        }
      }

      if (it != event_map_.end() && seq[i].scope_pair_offset <= 0) {
        for (const VarObj *var : it->second.kill) {
          if (!inplace_flag.count(var)) {
            this->Free(var);
          }
        }
      }
    }
  }

  StorageEntry *NewAlloc(const BindObj *op, const ffi::Object *attach_scope,
                         const MemoryScope &scope, uint64_t const_nbits) {
    ICHECK(op != nullptr);
    const auto *call = op->value.as<CallObj>();
    TensorType tensor_ty = call->ty_args[0].as_or_throw<TensorType>();
    PrimType element_type = tensor_ty->dtype;
    auto entry = std::make_unique<StorageEntry>();
    entry->attach_scope_ = attach_scope;
    entry->scope = scope;
    entry->ndim = tensor_ty->shape.size();
    entry->elem_type = element_type.WithLanes(1);
    entry->const_nbits = const_nbits;
    entry->requires_exact_allocation = RequiresExactAllocation(call);
    StorageEntry *e = entry.get();
    alloc_vec_.emplace_back(std::move(entry));
    return e;
  }

  StorageEntry *FindAlloc(const BindObj *op, const ffi::Object *attach_scope,
                          const MemoryScope &scope,
                          size_t num_physical_dimensions, bool enable_reuse,
                          bool reuse_require_exact_matched_dtype) {
    ICHECK(op != nullptr);
    const auto *call = op->value.as<CallObj>();
    TensorType tensor_ty = call->ty_args[0].as_or_throw<TensorType>();
    PrimType element_type = tensor_ty->dtype;
    const uint64_t match_range = 16;
    bool is_scalable_vector = element_type.IsScalableVector();
    uint64_t op_elem_bits =
        is_scalable_vector
            ? 0
            : static_cast<uint64_t>(element_type.bits()) * element_type.lanes();
    int64_t const_size = tensor_ty->ConstantAllocationSize().value_or(0);
    uint64_t const_nbits =
        is_scalable_vector ? 0 : static_cast<uint64_t>(const_size) * op_elem_bits;

    bool is_known_size = (const_nbits != 0);
    bool is_flat_memory_space = (num_physical_dimensions == 1U);

    MemoryAllocProperty prop = GetMemoryAllocProperty(scope);
    bool is_small_array =
        prop == MemoryAllocProperty::kNormal &&
        (IsWarpOrLocalScope(scope) || (is_known_size && const_nbits <= 32));

    if (RequiresExactAllocation(call) ||
        prop == MemoryAllocProperty::kSeparateAllocations ||
        is_scalable_vector || !enable_reuse || is_small_array ||
        !is_flat_memory_space ||
        (prop == MemoryAllocProperty::kSingleAllocation && !is_known_size)) {
      return NewAlloc(op, attach_scope, scope, const_nbits);
    }

    if (is_known_size) {
      auto begin = const_free_map_.lower_bound(const_nbits / match_range);
      auto mid = const_free_map_.lower_bound(const_nbits);
      auto end = const_free_map_.upper_bound(const_nbits * match_range);
      for (auto it = mid; it != end; ++it) {
        StorageEntry *e = it->second;
        if (e->attach_scope_ != attach_scope) continue;
        if (e->scope != scope || !HasCompatibleAlignment(e, call)) continue;
        if (e->bits_offset % op_elem_bits != 0) continue;
        if (e->elem_type != element_type.WithLanes(1)) continue;
        if (reuse_require_exact_matched_dtype && e->elem_type != element_type) {
          continue;
        }
        e->const_nbits = std::max(const_nbits, e->const_nbits);
        const_free_map_.erase(it);
        return e;
      }
      for (auto it = mid; it != begin;) {
        --it;
        StorageEntry *e = it->second;
        if (e->attach_scope_ != attach_scope) continue;
        if (e->scope != scope || !HasCompatibleAlignment(e, call)) continue;
        if (e->elem_type != element_type.WithLanes(1)) continue;
        if (reuse_require_exact_matched_dtype && e->elem_type != element_type) {
          continue;
        }
        e->const_nbits = std::max(const_nbits, e->const_nbits);
        const_free_map_.erase(it);
        return e;
      }
    } else {
      for (auto it = sym_free_list_.begin(); it != sym_free_list_.end(); ++it) {
        StorageEntry *e = *it;
        if (e->attach_scope_ != attach_scope) continue;
        if (e->scope != scope || !HasCompatibleAlignment(e, call)) continue;
        if (e->elem_type != element_type.WithLanes(1)) continue;
        sym_free_list_.erase(it);
        return e;
      }
    }
    return NewAlloc(op, attach_scope, scope, const_nbits);
  }

  void Free(const VarObj *var) {
    auto it = alloc_map_.find(var);
    ICHECK(it != alloc_map_.end());
    StorageEntry *e = it->second;
    ICHECK_NE(e->allocs.size(), 0U);
    if (e->requires_exact_allocation) {
      return;
    }
    MemoryAllocProperty prop = GetMemoryAllocProperty(e->scope);
    if (prop == MemoryAllocProperty::kSeparateAllocations) {
      return;
    }
    const auto *call = e->allocs[0]->value.as<CallObj>();
    PrimType element_type =
        call->ty_args[0].as_or_throw<TensorType>()->dtype;
    if (element_type.IsScalableVector()) {
      return;
    }
    if (prop == MemoryAllocProperty::kNormal &&
        (IsWarpOrLocalScope(e->scope) ||
         (e->const_nbits > 0 && e->const_nbits <= 32))) {
      return;
    }
    if (prop == MemoryAllocProperty::kSingleAllocation && e->const_nbits == 0) {
      return;
    }
    if (e->const_nbits != 0) {
      const_free_map_.insert({e->const_nbits, e});
    } else {
      sym_free_list_.push_back(e);
    }
  }

  const ffi::Object *thread_scope_{nullptr};
  std::vector<const ffi::Object *> thread_scope_stack_;
  const ffi::Object *lexical_scope_{nullptr};
  std::vector<const ffi::Object *> lexical_scope_stack_;
  bool detect_inplace_{false};
  std::unordered_map<const ffi::Object *, EventEntry> event_map_;
  std::multimap<uint64_t, StorageEntry *> const_free_map_;
  std::list<StorageEntry *> sym_free_list_;
  std::unordered_map<const ffi::Object *, std::vector<StorageEntry *>>
      attach_map_;
  std::unordered_map<const VarObj *, StorageEntry *> alloc_map_;
  std::vector<std::unique_ptr<StorageEntry>> alloc_vec_;
  std::unordered_map<const VarObj *, TensorVar> remapped_backing_;
  ffi::Map<Var, Var> tensor_aliases_;
  ffi::Map<Var, PrimExpr> local_var_init_map_;
  sym::Analyzer analyzer_;
};

struct BufferVarInfo {
  enum DeclarationLocation : uint8_t {
    kFunctionTensorParam = (1 << 0),
    kFunctionPointerParam = (1 << 1),
    kAllocTensorCall = (1 << 2),
    kLetNode = (1 << 3),
    kDeclTensorCall = (1 << 4),
  };

  Var var;
  PrimType element_dtype;
  PrimExpr extent;
  DeclarationLocation declaration_location;
  std::unordered_set<PrimType, PrimTypeHash, PrimTypeEqual> access_dtype;
  std::unordered_set<PrimType, PrimTypeHash, PrimTypeEqual> scalar_read_dtype;
  std::unordered_set<int64_t> scalar_read_coeff;

  PrimType get_preferred_dtype() const {
    std::unordered_set<PrimType, PrimTypeHash, PrimTypeEqual> base_access_dtype;
    for (const PrimType &dtype : access_dtype) {
      base_access_dtype.insert(dtype.WithLanes(1));
    }
    for (const PrimType &dtype : scalar_read_dtype) {
      base_access_dtype.insert(dtype.WithLanes(1));
    }
    if (base_access_dtype.size() != 1U) {
      return element_dtype;
    }

    PrimType preferred_base_type = *base_access_dtype.begin();
    int preferred_lanes = element_dtype.lanes();
    if (element_dtype.lanes() == 1 && access_dtype.size() == 1U) {
      int lanes = access_dtype.begin()->lanes();
      for (int64_t coeff : scalar_read_coeff) {
        if (coeff % lanes != 0) {
          return element_dtype;
        }
      }
      sym::Analyzer analyzer;
      sym::ModularSet me = analyzer->modular_set(extent);
      if ((me->coeff % lanes == 0) && (me->base % lanes == 0)) {
        preferred_lanes = lanes;
      }
    }
    return preferred_base_type.WithLanes(preferred_lanes);
  }
};

class VectorTypeAccessChecker : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit_;

  VectorTypeAccessChecker(const ffi::Array<Var> &params,
                          bool allow_untyped_pointers = false,
                          bool detect_scalar_read_patterns = true)
      : allow_untyped_pointers_(allow_untyped_pointers),
        detect_scalar_read_patterns_(detect_scalar_read_patterns) {
    for (const Var &buffer_var : params) {
      if (auto tensor = buffer_var.as<TensorVar>()) {
        tensor_aliases_.Set(buffer_var, buffer_var);
        PrimExpr extent = !tensor.value().shape().empty()
                              ? tensor.value().shape().back()
                              : MakeConst(PrimType::Int(32), 0);
        OnArrayDeclaration(buffer_var, tensor.value().dtype(), extent,
                           BufferVarInfo::kFunctionTensorParam);
        continue;
      }
      const auto *pointer_type = buffer_var->ty.as<PtrTypeObj>();
      if (!pointer_type) {
        continue;
      }
      const auto *element_type = pointer_type->element_type.as<PrimTypeObj>();
      if (!element_type) {
        continue;
      }
      PrimType dtype = ffi::GetRef<PrimType>(element_type);
      if (!dtype.IsVoid()) {
        OnArrayDeclaration(buffer_var, dtype, MakeConst(PrimType::Int(32), 0),
                           BufferVarInfo::kFunctionPointerParam);
      } else if (allow_untyped_pointers_) {
        OnArrayDeclaration(buffer_var, PrimType::Void(),
                           MakeConst(PrimType::Int(32), 0),
                           BufferVarInfo::kFunctionPointerParam);
      }
    }
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    OnArrayAccess(op->ty.as_or_throw<PrimType>(),
                  op->source.as_or_throw<TensorVar>().get(), op->indices,
                  /*is_tensor_load=*/true);
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    OnArrayAccess(op->value.ty(), op->dest.as_or_throw<TensorVar>().get(),
                  op->indices, /*is_tensor_load=*/false);
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tirx::masked_load_op()) ||
        op->op.same_as(tirx::masked_store_op())) {
      bool is_load = op->op.same_as(tirx::masked_load_op());
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      PrimType dtype = is_load ? op->ty.as_or_throw<PrimType>()
                               : op->args[1].as_or_throw<PrimExpr>().ty();
      ffi::Array<PrimExpr> indices;
      for (size_t i = is_load ? 1 : 2; i + 1 < op->args.size(); ++i) {
        indices.push_back(op->args[i].as_or_throw<PrimExpr>());
      }
      OnArrayAccess(dtype, tensor.get(), indices, is_load);
    } else if (op->op.same_as(tl::tvm_access_ptr())) {
      ICHECK_GE(op->args.size(), 3U);
      PrimType dtype = op->args[0].as_or_throw<PrimExpr>().ty();
      if (auto data_var = GetBufferDataVar(op->args[1])) {
        PrimExpr index = op->args[2].as_or_throw<PrimExpr>();
        OnArrayAccess(dtype, data_var.value().get(), {index},
                      /*is_tensor_load=*/false);
      }
    } else if (op->op.same_as(tirx::address_of_op())) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        OnArrayAccess(load->ty.as_or_throw<PrimType>(),
                      load->source.as_or_throw<TensorVar>().get(),
                      load->indices, /*is_tensor_load=*/false);
        return StmtExprVisitor::Visit_(load);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> DispatchAllocTensor(const BindObj *op,
                                                    const CallObj *call) {
    TensorVar tv = op->var.as_or_throw<TensorVar>();
    if (IsStorageRewriteOpaqueAllocBuffer(tv)) {
      return StmtExprVisitor::Visit_(op);
    }
    TensorType tt = call->ty_args[0].as_or_throw<TensorType>();
    tensor_aliases_.Set(op->var, op->var);
    PrimExpr extent = !tt->shape.empty() ? tt->shape.back()
                                         : MakeConst(PrimType::Int(32), 0);
    OnArrayDeclaration(op->var, tt->dtype, extent,
                       BufferVarInfo::kAllocTensorCall);
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> DispatchDeclTensor(const BindObj *op,
                                                   const CallObj *tensor_call) {
    TensorVar tv = op->var.as_or_throw<TensorVar>();
    if (!tensor_call->args.empty()) {
      RegisterTensorAlias(tv, tensor_call->args[0]);
    }
    TensorType tt = tensor_call->ty_args[0].as_or_throw<TensorType>();
    PrimExpr extent = !tt->shape.empty() ? tt->shape.back()
                                         : MakeConst(PrimType::Int(32), 0);
    OnArrayDeclaration(op->var, tt->dtype, extent,
                       BufferVarInfo::kDeclTensorCall);
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const prim::LetObj *op) final {
    HandleLetNode(op->var);
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return DispatchAllocTensor(op, call);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        return DispatchDeclTensor(op, call);
      }
    }
    HandleLetNode(op->var);
    return StmtExprVisitor::Visit_(op);
  }

  void HandleLetNode(const Var &let_var) {
    const auto *pointer_type = let_var->ty.as<PtrTypeObj>();
    if (!pointer_type) {
      return;
    }
    const auto *element_type = pointer_type->element_type.as<PrimTypeObj>();
    if (!element_type) {
      return;
    }
    PrimType dtype = ffi::GetRef<PrimType>(element_type);
    if (!dtype.IsVoid()) {
      OnArrayDeclaration(let_var, dtype, MakeConst(PrimType::Int(32), 0),
                         BufferVarInfo::kLetNode);
    } else if (allow_untyped_pointers_) {
      OnArrayDeclaration(let_var, PrimType::Void(),
                         MakeConst(PrimType::Int(32), 0),
                         BufferVarInfo::kLetNode);
    }
  }

  void OnArrayDeclaration(
      const Var &buffer, PrimType element_dtype, PrimExpr extent,
      BufferVarInfo::DeclarationLocation declaration_location) {
    if (element_dtype.MatchesCode(DLDataTypeCode::kDLBool)) {
      element_dtype = PrimType::Int(8, element_dtype.lanes());
    }
    auto it = info_map_.find(buffer.get());
    if (it != info_map_.end()) {
      BufferVarInfo &existing = it->second;
      if (existing.element_dtype.IsVoid() && !element_dtype.IsVoid()) {
        existing.element_dtype = element_dtype;
      }
      if (IsConstInt(existing.extent, 0) && !IsConstInt(extent, 0)) {
        existing.extent = std::move(extent);
      }
      existing.declaration_location =
          static_cast<BufferVarInfo::DeclarationLocation>(
              existing.declaration_location | declaration_location);
      return;
    }
    info_map_.insert_or_assign(
        buffer.get(), BufferVarInfo{buffer, element_dtype, std::move(extent),
                                    declaration_location, {}, {}, {}});
  }

  void OnArrayAccess(PrimType value_dtype, const VarObj *buffer,
                     const ffi::Array<PrimExpr> &indices, bool is_tensor_load) {
    if (buffer == nullptr) {
      return;
    }
    Var buffer_var = ffi::GetRef<Var>(buffer);
    const VarObj *root = tensor_aliases_.Get(buffer_var).value_or(buffer_var).get();
    if (info_map_.count(root)) {
      buffer = root;
    }
    auto it = info_map_.find(buffer);
    if (it == info_map_.end()) {
      return;
    }
    if (value_dtype.IsScalableVector()) {
      return;
    }

    BufferVarInfo &var_info = it->second;
    if (value_dtype.WithLanes(1).MatchesCode(DLDataTypeCode::kDLBool)) {
      value_dtype = PrimType::Int(8, value_dtype.lanes());
    }
    if (var_info.element_dtype.IsVoid()) {
      ICHECK(allow_untyped_pointers_)
          << "Variable " << buffer->name
          << " was missing a type annotation in its declaration";
      var_info.element_dtype = value_dtype.WithLanes(1);
    }

    int index_lanes = !indices.empty() ? indices.back().ty().lanes() : 1;
    PrimType access_dtype = value_dtype;
    int lanes_used = var_info.element_dtype.lanes();

    if (index_lanes * var_info.element_dtype.lanes() != value_dtype.lanes()) {
      // Reinterpret-cast view with finer-grained element type: preserve the
      // declared element dtype without downgrading.
      int declared_bytes =
          var_info.element_dtype.bits() * var_info.element_dtype.lanes() / 8;
      int access_bytes = value_dtype.bits() * value_dtype.lanes() / 8;
      if (access_bytes != declared_bytes) {
        return;
      }
      ICHECK_EQ(index_lanes, value_dtype.lanes());
      lanes_used = 1;
      var_info.element_dtype = var_info.element_dtype.WithLanes(1);
    }

    if (!indices.empty()) {
      const prim::RampObj *ramp_index = indices.back().as<prim::RampObj>();
      if (ramp_index && IsConstInt(ramp_index->stride, 1)) {
        if (auto lanes_opt = AsConstInt(ramp_index->lanes)) {
          int lanes = static_cast<int>(*lanes_opt);
          sym::ModularSet me = analyzer_->modular_set(ramp_index->base);
          if ((me->coeff % lanes == 0) && (me->base % lanes == 0)) {
            lanes_used = lanes;
          }
        }
      }
    }

    if (detect_scalar_read_patterns_ && is_tensor_load && !indices.empty()) {
      const PrimExpr &last_dim_index = indices.back();
      if (last_dim_index.ty().lanes() == 1) {
        sym::ModularSet me = analyzer_->modular_set(last_dim_index);
        var_info.scalar_read_dtype.emplace(access_dtype);
        var_info.scalar_read_coeff.insert(me->coeff);
        return;
      }
    }
    var_info.access_dtype.insert(access_dtype.WithLanes(lanes_used));
  }

  std::unordered_map<const VarObj *, BufferVarInfo> info_map_;
  ffi::Map<Var, Var> tensor_aliases_;
  bool allow_untyped_pointers_{false};
  bool detect_scalar_read_patterns_{true};
  sym::Analyzer analyzer_;

 private:
  void RegisterTensorAlias(const TensorVar &tensor, const Expr &data) {
    Var root = tensor;
    if (auto source = GetBufferDataVar(data);
        source.has_value() && source.value()->ty.as<TensorTypeObj>()) {
      if (auto source_root = tensor_aliases_.Get(source.value())) {
        root = source_root.value();
      } else {
        root = source.value();
      }
    }
    tensor_aliases_.Set(tensor, root);
  }
};

class VectorTypeRewriter : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  VectorTypeRewriter(
      const std::unordered_map<const VarObj *, BufferVarInfo> &info_map,
      const ffi::Map<Var, Var> &tensor_aliases,
      bool rewrite_tensor_params = true, bool rewrite_pointer_params = true,
      bool rewrite_alloc_tensor_node = true, bool rewrite_indices = true,
      bool rewrite_let_node = true,
      bool rewrite_scalar_read_to_vector_shuffle = true)
      : rewrite_indices_(rewrite_indices), tensor_aliases_(tensor_aliases) {
    (void)rewrite_scalar_read_to_vector_shuffle;
    int rewrite_mask = 0;
    if (rewrite_tensor_params) {
      rewrite_mask |= BufferVarInfo::kFunctionTensorParam;
    }
    if (rewrite_pointer_params) {
      rewrite_mask |= BufferVarInfo::kFunctionPointerParam;
    }
    if (rewrite_alloc_tensor_node) {
      rewrite_mask |= BufferVarInfo::kAllocTensorCall;
    }
    if (rewrite_let_node) {
      rewrite_mask |= BufferVarInfo::kLetNode;
    }
    for (const auto &pair : info_map) {
      const BufferVarInfo &var_info = pair.second;
      PrimType preferred = var_info.get_preferred_dtype();
      if (preferred != var_info.element_dtype &&
          (rewrite_mask & var_info.declaration_location)) {
        Var old_tensor_var = var_info.var;
        Var new_tensor_var = [&]() -> Var {
          if (old_tensor_var->ty.as<TensorTypeObj>()) {
            TensorVar old_tensor = old_tensor_var.as_or_throw<TensorVar>();
            auto type = ffi::make_object<TensorTypeObj>(*old_tensor.ty().get());
            type->dtype = preferred;
            if (!type->shape.empty()) {
              PrimExpr last_dim = type->shape.back();
              int factor = preferred.lanes() / var_info.element_dtype.lanes();
              type->shape.Set(
                  type->shape.size() - 1,
                  tvm::floordiv(last_dim, MakeConst(last_dim.ty(), factor)));
            }
            type->layout = std::nullopt;
            return TensorVar(old_tensor->name, TensorType(std::move(type)),
                             old_tensor->loc);
          }
          return Var(old_tensor_var->name,
                     PtrType(preferred,
                             old_tensor_var->ty.as_or_throw<PtrType>()->scope),
                     old_tensor_var->loc);
        }();
        rewrite_map_.insert_or_assign(
            var_info.var.get(),
            RewriteInfo{var_info.var, new_tensor_var, var_info.element_dtype,
                        preferred});
      }
    }
  }

  std::pair<TensorStore, int> VisitTensorAccess(TensorStore node) {
    int shuffle_index = -1;
    if (!rewrite_indices_ || node->indices.empty()) {
      return {node, shuffle_index};
    }
    TensorVar tensor = node->dest.as_or_throw<TensorVar>();
    Var root = tensor_aliases_.Get(tensor).value_or(tensor);
    auto it = rewrite_map_.find(root.get());
    if (it == rewrite_map_.end()) {
      return {node, shuffle_index};
    }
    const RewriteInfo &info = it->second;
    ffi::Array<PrimExpr> indices = node->indices;
    const PrimExpr &last_dim_index = indices.back();
    if (tensor.dtype().IsScalableVector() ||
        last_dim_index.ty().IsScalableVector()) {
      return {node, shuffle_index};
    }
    RewriteLastIndex(&indices, info, &shuffle_index);
    auto writer = node.CopyOnWrite();
    writer->dest = RemapTensor(tensor);
    writer->indices = indices;
    return {node, shuffle_index};
  }

  std::pair<TensorLoad, int> VisitTensorAccess(TensorLoad node) {
    int shuffle_index = -1;
    if (!rewrite_indices_ || node->indices.empty()) {
      return {node, shuffle_index};
    }
    TensorVar tensor = node->source.as_or_throw<TensorVar>();
    Var root = tensor_aliases_.Get(tensor).value_or(tensor);
    auto it = rewrite_map_.find(root.get());
    if (it == rewrite_map_.end()) {
      return {node, shuffle_index};
    }
    const RewriteInfo &info = it->second;
    ffi::Array<PrimExpr> indices = node->indices;
    const PrimExpr &last_dim_index = indices.back();
    if (tensor.dtype().IsScalableVector() ||
        last_dim_index.ty().IsScalableVector()) {
      return {node, shuffle_index};
    }
    RewriteLastIndex(&indices, info, &shuffle_index);
    return {TensorLoad(RemapTensor(tensor), indices, node->loc), shuffle_index};
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     InplaceMode inplace_mode) final {
    auto indices =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    TensorLoad node =
        indices.UnchangedOrSameAs(op->indices)
            ? ffi::GetRef<TensorLoad>(op)
            : TensorLoad(op->source.as_or_throw<TensorVar>(),
                         std::move(indices).ValueUnchecked(), op->loc);
    auto [modified, shuffle_index] = VisitTensorAccess(node);
    if (node.same_as(modified)) {
      return node;
    }
    if (shuffle_index >= 0) {
      return prim::Shuffle::ExtractElement(std::move(modified), shuffle_index);
    }
    return modified;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 InplaceMode inplace_mode) final {
    auto value = Mutate(op->value, inplace_mode);
    auto indices =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    TensorStore node =
        value.UnchangedOrSameAs(op->value) &&
                indices.UnchangedOrSameAs(op->indices)
            ? ffi::GetRef<TensorStore>(op)
            : TensorStore(op->dest.as_or_throw<TensorVar>(),
                          std::move(indices).ValueOrUnchanged(op->indices),
                          std::move(value).ValueOrUnchanged(op->value),
                          op->loc);
    auto [modified, shuffle_index] = VisitTensorAccess(std::move(node));
    ICHECK(shuffle_index < 0);
    return modified;
  }

  ffi::Optional<Expr> RewriteMaskedCall(const CallObj *op,
                                        InplaceMode inplace_mode) {
    if (op->op.same_as(tirx::masked_load_op())) {
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      ffi::Array<PrimExpr> indices;
      for (size_t i = 1; i + 1 < op->args.size(); ++i) {
        indices.push_back(this->Mutate(op->args[i], inplace_mode)
                              .ValueOrUnchanged(op->args[i])
                              .as_or_throw<PrimExpr>());
      }
      auto [modified, shuffle_index] =
          VisitTensorAccess(TensorLoad(tensor, indices, op->loc));
      ICHECK_LT(shuffle_index, 0)
          << "A masked vector load cannot be rewritten into a scalar shuffle.";
      ffi::Array<Expr> args{modified->source.as_or_throw<TensorVar>()};
      for (const PrimExpr &index : modified->indices) {
        args.push_back(index);
      }
      args.push_back(this->Mutate(op->args.back(), inplace_mode)
                         .ValueOrUnchanged(op->args.back()));
      return Call(modified->ty, op->op, std::move(args), op->attrs,
                  op->ty_args, op->loc);
    }
    if (op->op.same_as(tirx::masked_store_op())) {
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      PrimExpr value = this->Mutate(op->args[1], inplace_mode)
                           .ValueOrUnchanged(op->args[1])
                           .as_or_throw<PrimExpr>();
      ffi::Array<PrimExpr> indices;
      for (size_t i = 2; i + 1 < op->args.size(); ++i) {
        indices.push_back(this->Mutate(op->args[i], inplace_mode)
                              .ValueOrUnchanged(op->args[i])
                              .as_or_throw<PrimExpr>());
      }
      auto [modified, shuffle_index] =
          VisitTensorAccess(TensorStore(tensor, indices, value, op->loc));
      ICHECK_LT(shuffle_index, 0)
          << "A masked vector store cannot be rewritten into a scalar shuffle.";
      ffi::Array<Expr> args{modified->dest.as_or_throw<TensorVar>(),
                            modified->value};
      for (const PrimExpr &index : modified->indices) {
        args.push_back(index);
      }
      args.push_back(this->Mutate(op->args.back(), inplace_mode)
                         .ValueOrUnchanged(op->args.back()));
      return Call(PrimType::Void(), op->op, std::move(args), op->attrs,
                  op->ty_args, op->loc);
    }
    return std::nullopt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return MutateAllocTensor(op, call, inplace_mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        return MutateDeclTensor(op, call, inplace_mode);
      }
    }
    auto it = rewrite_map_.find(op->var.get());
    auto value_result = this->Mutate(op->value, inplace_mode);
    bool value_unchanged = value_result.UnchangedOrSameAs(op->value);
    Expr value = std::move(value_result).ValueOrUnchanged(op->value);
    Var var = (it == rewrite_map_.end()) ? op->var : it->second.new_tensor_var;
    if (!ffi::StructuralEqual()(value->ty, var->ty)) {
      if (auto call = value.as<Call>()) {
        value = Call(var->ty, call.value()->op, call.value()->args,
                     call.value()->attrs, call.value()->ty_args,
                     call.value()->loc);
        value_unchanged = false;
      }
    }
    if (var.same_as(op->var) && value_unchanged) {
      return ffi::Unchanged();
    }
    return Bind(var, value, op->loc);
  }

  ffi::UnchangedOr<Stmt> MutateAllocTensor(const BindObj *op,
                                           const CallObj *tensor_call,
                                           InplaceMode inplace_mode) {
    TensorVar tv = op->var.as_or_throw<TensorVar>();
    if (IsStorageRewriteOpaqueAllocBuffer(tv)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    TensorVar new_buf = RemapTensor(tv);
    ffi::Array<Expr> args = tensor_call->args;
    if (!args.empty()) {
      args.Set(0, Mutate(args[0], inplace_mode).ValueOrUnchanged(args[0]));
    }
    auto attrs = Mutate(tensor_call->attrs, InplaceMode::kDisallow)
                     .as_or_throw<ffi::UnchangedOr<ffi::Optional<Attrs>>>()
                     .ValueOrUnchanged(tensor_call->attrs);
    if (new_buf.same_as(tv) && args.same_as(tensor_call->args) &&
        attrs.same_as(tensor_call->attrs)) {
      return ffi::Unchanged();
    }
    return Bind(new_buf,
                Call(new_buf.ty(), tirx::alloc_tensor_op(), args, attrs,
                     {new_buf.ty()}, tensor_call->loc),
                op->loc);
  }

  ffi::UnchangedOr<Stmt> MutateDeclTensor(const BindObj *op,
                                          const CallObj *tensor_call,
                                          InplaceMode inplace_mode) {
    Expr data = Mutate(tensor_call->args[0], inplace_mode)
                    .ValueOrUnchanged(tensor_call->args[0]);
    TensorVar tensor = RemapTensor(op->var.as_or_throw<TensorVar>());
    if (tensor.same_as(op->var.as_or_throw<TensorVar>()) &&
        data.same_as(tensor_call->args[0])) {
      return ffi::Unchanged();
    }
    return Bind(tensor,
                Call(tensor.ty(), tirx::decl_tensor_op(), {data}, std::nullopt,
                     {tensor.ty()}, tensor_call->loc),
                op->loc);
  }

  TensorVar RemapTensor(TensorVar buf) {
    TensorVar original = buf;
    auto mapped = VarRemapGet(buf);
    if (mapped != nullptr) {
      return mapped.as_or_throw<TensorVar>();
    }
    Var root = tensor_aliases_.Get(buf).value_or(buf);
    auto info_it = rewrite_map_.find(root.get());
    if (info_it != rewrite_map_.end()) {
      const RewriteInfo &info = info_it->second;
      if (root.same_as(buf)) {
        buf = info.new_tensor_var.as_or_throw<TensorVar>();
      } else {
        auto type = ffi::make_object<TensorTypeObj>(*buf.ty().get());
        type->dtype = info.new_element_dtype;
        if (!type->shape.empty()) {
          PrimExpr last_dim = type->shape.back();
          type->shape.Set(
              type->shape.size() - 1,
              tvm::floordiv(last_dim, MakeConst(last_dim.ty(), info.factor())));
        }
        type->layout = std::nullopt;
        buf = TensorVar(buf->name, TensorType(std::move(type)), buf->loc);
      }
    }
    VarRemapSet(original, buf);
    return buf;
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 InplaceMode inplace_mode) final {
    if (auto rewritten = RewriteMaskedCall(op, inplace_mode)) {
      return rewritten.value();
    }
    if (op->op.same_as(tl::tvm_access_ptr())) {
      Call mutated = StmtExprMutator::Mutate_(op, inplace_mode)
                         .ValueOrUnchanged(ffi::GetRef<Expr>(op))
                         .as_or_throw<Call>();
      if (!rewrite_indices_ || mutated->args.size() < 5U) {
        return mutated;
      }
      auto data_var = GetBufferDataVar(mutated->args[1]);
      if (!data_var.has_value()) {
        return mutated;
      }
      Var root = tensor_aliases_.Get(data_var.value()).value_or(data_var.value());
      auto it = rewrite_map_.find(root.get());
      if (it == rewrite_map_.end()) {
        return mutated;
      }
      const RewriteInfo &info = it->second;
      PrimExpr index = mutated->args[2].as_or_throw<PrimExpr>();
      PrimExpr extent = mutated->args[3].as_or_throw<PrimExpr>();
      Expr flag = mutated->args[4];

      PrimExpr e_dtype = tl::TypeAnnotation(info.new_element_dtype, op->loc);
      int factor = info.factor();
      extent = tvm::floordiv(extent, MakeConst(extent.ty(), factor));
      index = tvm::floordiv(index, MakeConst(index.ty(), factor));
      Expr new_data =
          info.new_tensor_var->ty.as<TensorTypeObj>()
              ? Expr(info.new_tensor_var.as_or_throw<TensorVar>().data())
              : Expr(info.new_tensor_var);
      Type new_ret_ty =
          info.new_tensor_var->ty.as<TensorTypeObj>()
              ? Type(info.new_tensor_var.as_or_throw<TensorVar>()
                         .ty()
                         ->DataPtrType())
              : mutated->ty;
      return Call(new_ret_ty, op->op,
                  {e_dtype, new_data, index, extent, flag}, mutated->attrs,
                  mutated->ty_args, mutated->loc);
    }
    if (op->op.same_as(tirx::tensor_data_ptr_op()) && op->args.size() == 1U) {
      if (auto var = op->args[0].as<Var>();
          var.has_value() && var.value()->ty.as<TensorTypeObj>()) {
        return RemapTensor(var.value().as_or_throw<TensorVar>()).data();
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  void Finalize(tirx::Function *func_ptr) {
    ICHECK(func_ptr) << "Finalize expects a non-null pointer";
    if (rewrite_map_.empty()) {
      return;
    }
    tirx::Function &func = *func_ptr;
    auto *n = func.CopyOnWrite();

    class PointerVarSubstituter : public StmtExprMutator {
     public:
      using StmtExprMutator::Mutate;
      using StmtExprMutator::Mutate_;

      ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                     InplaceMode inplace_mode) final {
        auto result = StmtExprMutator::Mutate_(op, inplace_mode);
        if (!result.IsUnchanged()) {
          op = ffi::AnyView(result).as<CallObj>();
          if (!op->unique()) {
            inplace_mode = InplaceMode::kDisallow;
          }
        }
        if (!op->op.same_as(tirx::tensor_data_ptr_op()) ||
            op->args.size() != 1U) {
          return result;
        }
        PtrType type = op->args[0].as_or_throw<TensorVar>().ty()->DataPtrType();
        if (ffi::StructuralEqual()(op->ty, type)) {
          return result;
        }
        if (inplace_mode == InplaceMode::kAllow) {
          const_cast<CallObj *>(op)->ty = std::move(type);
          return result;
        }
        auto copy = ffi::make_object<CallObj>(*op);
        copy->ty = std::move(type);
        return Expr(std::move(copy));
      }
    };

    auto substituter = ffi::make_object<PointerVarSubstituter>();
    for (const auto &[_, info] : rewrite_map_) {
      substituter->VarRemapSet(info.old_tensor_var, info.new_tensor_var);
    }
    n->body = substituter->Mutate(n->body, InplaceMode::kDisallow)
                  .ValueOrUnchanged(n->body);

    ffi::Array<Var> new_params;
    new_params.reserve(n->params.size());
    for (const Var &old_param : n->params) {
      auto it = rewrite_map_.find(old_param.get());
      if (it == rewrite_map_.end()) {
        new_params.push_back(old_param);
      } else {
        new_params.push_back(it->second.new_tensor_var);
      }
    }
    n->params = std::move(new_params);
  }

 private:
  struct RewriteInfo {
    Var old_tensor_var;
    Var new_tensor_var;
    PrimType old_element_dtype;
    PrimType new_element_dtype;

    int factor() const {
      int old_lanes = old_element_dtype.lanes();
      int new_lanes = new_element_dtype.lanes();
      ICHECK_EQ(new_lanes % old_lanes, 0);
      return new_lanes / old_lanes;
    }
  };

  void RewriteLastIndex(ffi::Array<PrimExpr> *indices, const RewriteInfo &info,
                        int *shuffle_index) {
    const PrimExpr &last_dim_index = indices->back();
    const prim::RampObj *ramp_index = last_dim_index.as<prim::RampObj>();
    if (ramp_index && IsConstInt(ramp_index->stride, 1)) {
      if (auto lanes_opt = AsConstInt(ramp_index->lanes)) {
        int lanes = static_cast<int>(*lanes_opt);
        PrimExpr new_index = tvm::floordiv(
            ramp_index->base, MakeConst(ramp_index->base.ty(), lanes));
        if (lanes != info.factor()) {
          ICHECK(info.factor() && lanes % info.factor() == 0);
          int new_lanes = lanes / info.factor();
          new_index = prim::Ramp(
              new_index * MakeConst(new_index.ty(), new_lanes),
              ramp_index->stride, MakeConst(PrimType::Int(32), new_lanes),
              ramp_index->loc);
        }
        indices->Set(indices->size() - 1, new_index);
        return;
      }
    }
    if (last_dim_index.ty().lanes() == 1 && info.factor() > 1) {
      sym::ModularSet me = analyzer_->modular_set(last_dim_index);
      ICHECK(me->coeff == 0 || info.factor() % me->coeff == 0);
      PrimExpr new_index = tvm::floordiv(
          last_dim_index, MakeConst(last_dim_index.ty(), info.factor()));
      *shuffle_index = static_cast<int>(me->base % info.factor());
      indices->Set(indices->size() - 1, new_index);
    }
  }

  bool rewrite_indices_{true};
  std::unordered_map<const VarObj *, RewriteInfo> rewrite_map_;
  const ffi::Map<Var, Var> &tensor_aliases_;
  sym::Analyzer analyzer_;
};

}  // namespace

tirx::Function PointerValueTypeRewrite(
    tirx::Function f, bool allow_untyped_pointers = false,
    bool rewrite_tensor_params = true, bool rewrite_pointer_params = true,
    bool rewrite_alloc_tensor_node = true, bool rewrite_indices = true,
    bool rewrite_let_node = true,
    bool rewrite_scalar_read_to_vector_shuffle = true) {
  auto checker = ffi::make_object<VectorTypeAccessChecker>(
      f->params, allow_untyped_pointers, rewrite_scalar_read_to_vector_shuffle);
  checker->Visit(f->body);

  auto rewriter = ffi::make_object<VectorTypeRewriter>(
      checker->info_map_, checker->tensor_aliases_, rewrite_tensor_params,
      rewrite_pointer_params, rewrite_alloc_tensor_node, rewrite_indices,
      rewrite_let_node, rewrite_scalar_read_to_vector_shuffle);
  auto *n = f.CopyOnWrite();
  n->body =
      rewriter->Mutate(n->body, InplaceMode::kDisallow).ValueOrUnchanged(n->body);
  rewriter->Finalize(&f);

  return f;
}

namespace transform {

tvm::transform::Pass StorageRewrite() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return f;
    }
    bool detect_inplace =
        ctx->GetConfig<bool>(kStorageRewriteDetectInplace).value_or(false);
    // Always disable reuse currently: shared memory reuse is handled by
    // MergeSharedMemoryAllocations, and register reuse by the backend compiler.
    bool enable_reuse = false;

    ffi::Map<Var, PrimExpr> local_var_init_map;
    if (auto init_map =
            f->GetAttr<ffi::Map<Var, PrimExpr>>(tl::attr::kLocalVarInit)) {
      local_var_init_map = init_map.value();
    }
    auto *n = f.CopyOnWrite();
    auto plan_rewriter = ffi::make_object<StoragePlanRewriter>();
    n->body = plan_rewriter->Rewrite(std::move(n->body), n->params,
                                     detect_inplace, enable_reuse,
                                     /*reuse_require_exact_matched_dtype=*/false,
                                     std::move(local_var_init_map));
    // Parameters and internal allocations are kept scalar in TileLang's
    // StorageRewrite (matching legacy parameters).
    return tl::PointerValueTypeRewrite(
        std::move(f), /*allow_untyped_pointers=*/true,
        /*rewrite_tensor_params=*/false, /*rewrite_pointer_params=*/false,
        /*rewrite_alloc_tensor_node=*/false, /*rewrite_indices=*/true,
        /*rewrite_let_node=*/false,
        /*rewrite_scalar_read_to_vector_shuffle=*/true);
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0, "tl.StorageRewrite");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.StorageRewrite", StorageRewrite);
}

tvm::transform::Pass PointerValueTypeRewrite() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    (void)ctx;
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return f;
    }
    return tl::PointerValueTypeRewrite(std::move(f));
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.PointerValueTypeRewrite");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.PointerValueTypeRewrite",
                        PointerValueTypeRewrite);
}

}  // namespace transform
}  // namespace tl
}  // namespace tvm
