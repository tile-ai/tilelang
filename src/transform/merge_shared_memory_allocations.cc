/*!
 * \file merge_shared_memory_allocations.cc
 * \brief Each GPU kernel is allowed to have only one dynamic or static shared
 * memory allocation. This pass merges multiple TIRx-level dynamic or static
 * shared memory allocations into one allocation.
 */
#include <tvm/ffi/cast.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/target/target.h>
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
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/storage_size.h"
#include "cuda/op/builtin.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

std::string_view GetVarScopeName(const VarObj *var) {
  if (var == nullptr) {
    return "";
  }
  if (const auto *tensor_ty = var->ty.as<TensorTypeObj>()) {
    const ffi::String &name = tensor_ty->scope.name();
    return std::string_view(name.data(), name.size());
  }
  if (const auto *ptr_ty = var->ty.as<PtrTypeObj>()) {
    const ffi::String &name = ptr_ty->scope.name();
    return std::string_view(name.data(), name.size());
  }
  return "";
}

bool IsDynamicSharedMemory(const VarObj *var) {
  return GetVarScopeName(var) == "shared.dyn";
}

bool IsStaticSharedMemory(const VarObj *var) {
  return GetVarScopeName(var) == "shared";
}

bool IsAnySharedMemory(const VarObj *var) {
  std::string_view scope = GetVarScopeName(var);
  return scope == "shared" || scope == "shared.dyn";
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

bool IsWarpSpecializationRegion(const RegionStmtObj *op) {
  if (op->op.same_as(tl::region_op::warp_specialize())) {
    return true;
  }
  if (op->attrs->dict.count(tl::attr::kWarpSpecializationScope)) {
    return true;
  }
  return false;
}

ffi::Optional<Var> GetBufferDataVar(const Expr &data) {
  if (auto var = data.as<Var>()) {
    return var;
  }
  if (const auto *call = data.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) && call->args.size() == 1U) {
      return call->args[0].as<Var>();
    }
    if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op()) ||
         call->op.same_as(tirx::reinterpret_op())) &&
        !call->args.empty()) {
      return GetBufferDataVar(call->args[0]);
    }
  }
  return std::nullopt;
}

// Scalar packed NVFP4 stores two logical elements per byte, and its buffer
// shapes are expressed in logical elements. Storage sizing is handled by the
// shared GetBufferStorageSizeBytes helper; the byte-offset -> logical-index
// conversion below is the remaining NVFP4-specific piece of this pass.
bool IsPackedScalarFp4(const PrimType &dtype) {
  return dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) &&
         dtype.IsScalar();
}

PrimExpr SharedByteOffsetToLogicalIndexOffset(PrimExpr byte_offset,
                                              const PrimType &dtype) {
  // buffer_byte_offsets_ stores byte offsets into the merged uint8 arena, but
  // the non-alias rewrite still indexes the original typed buffer. Convert the
  // byte offset back to that buffer's logical element index. Packed scalar
  // NVFP4 has two logical elements per byte.
  if (IsPackedScalarFp4(dtype)) {
    return byte_offset * MakeConst(byte_offset.ty(), 2);
  }
  int64_t elem_bytes = (static_cast<int64_t>(dtype.bits()) + 7) / 8;
  return tvm::indexdiv(byte_offset,
                       MakeConst(byte_offset.ty(), elem_bytes * dtype.lanes()));
}

/*!
 * \brief Collect the mapping from the tensor var to its alloc_tensor BindObj.
 */
class AllocateCollector : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit_;

  ffi::Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call && call->op.same_as(tirx::alloc_tensor_op())) {
      if (IsDynamicSharedMemory(op->var.get())) {
        dyn_shmem_allocs_[op->var.get()] = op;
      } else if (IsStaticSharedMemory(op->var.get())) {
        static_shmem_allocs_[op->var.get()] = op;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  std::unordered_map<const VarObj *, const BindObj *> dyn_shmem_allocs_;
  std::unordered_map<const VarObj *, const BindObj *> static_shmem_allocs_;
};

// Find a linear pattern of storage access used for liveness analysis.
// "linear" means fitting a complex access pattern into an array of StmtEntry.
//
// Composite scopes (loop / thread_launch / If) are represented by two entries:
// before_scope -> scope_body -> after_scope.
class SharedMemLinearAccessPatternFinder final : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit_;

  explicit SharedMemLinearAccessPatternFinder(
      bool is_dynamic = true, bool enable_aggressive_merge = false,
      bool verbose = false)
      : is_dynamic_(is_dynamic),
        enable_aggressive_merge_(enable_aggressive_merge),
        verbose_(verbose) {}

  /*! \brief Record the touch list of a statement. */
  struct StmtEntry {
    const ffi::Object *stmt{nullptr};
    int64_t scope_pair_offset{0};
    std::vector<const VarObj *> touched;
  };

  struct AllocEntry {
    size_t level{0};
    const BindObj *alloc{nullptr};
  };

  struct StmtAttr {
    size_t level{0};
  };

  void UpdateStmtAttr(const ffi::Object *stmt, size_t level) {
    auto it = stmt_attrs_.find(stmt);
    if (it == stmt_attrs_.end()) {
      stmt_attrs_[stmt] = StmtAttr{level};
    } else {
      it->second.level = level;
    }
  }

  ffi::Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        size_t level = scope_.size();
        const VarObj *buf = op->var.get();
        tensor_aliases_.Set(op->var, op->var);
        alloc_info_[buf].alloc = op;
        alloc_info_[buf].level = level;
        return VisitBindingValue(op);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        if (auto tv = op->var.as<TensorVar>();
            tv.has_value() && !call->args.empty()) {
          RegisterTensorAlias(tv.value(), call->args[0]);
        }
        return VisitBindingValue(op);
      }
    }
    return VisitBindingValue(op);
  }

  ffi::Optional<VisitInterrupt> VisitBindingValue(const BindObj *op) {
    scope_.push_back(StmtEntry());
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(StmtExprVisitor::Visit_(op));
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    if (!e.touched.empty()) {
      e.stmt = op;
      UpdateStmtAttr(op, scope_level_);
      linear_seq_.push_back(std::move(e));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    scope_.push_back(StmtEntry());
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(op->value));
    for (const PrimExpr &index : op->indices) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(index));
    }
    if (auto dest = op->dest.as<TensorVar>()) {
      RecordTouch(dest.value().get(), /*strict_lt=*/true);
    }
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    if (!e.touched.empty()) {
      e.stmt = op;
      UpdateStmtAttr(op, scope_level_);
      linear_seq_.push_back(std::move(e));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const EvaluateObj *op) final {
    scope_.push_back(StmtEntry());
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(StmtExprVisitor::Visit_(op));
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    if (!e.touched.empty()) {
      e.stmt = op;
      UpdateStmtAttr(op, scope_level_);
      linear_seq_.push_back(std::move(e));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const ReturnObj *op) final {
    scope_.push_back(StmtEntry());
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(StmtExprVisitor::Visit_(op));
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    if (!e.touched.empty()) {
      e.stmt = op;
      UpdateStmtAttr(op, scope_level_);
      linear_seq_.push_back(std::move(e));
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    for (const PrimExpr &index : op->indices) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(Visit(index));
    }
    if (auto src = op->source.as<TensorVar>()) {
      RecordTouch(src.value().get(), /*strict_lt=*/false);
    }
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const VarObj *buf) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return StmtExprVisitor::Visit_(buf);
    }
    RecordTouch(buf, /*strict_lt=*/false);
    return std::nullopt;
  }

  template <typename T>
  ffi::Optional<VisitInterrupt> VisitNewScope(const T *op) {
    scope_.push_back(StmtEntry());
    StmtEntry e;
    e.stmt = op;
    UpdateStmtAttr(op, scope_level_);
    int64_t begin_index = static_cast<int64_t>(linear_seq_.size());
    // before scope.
    linear_seq_.push_back(e);
    TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(StmtExprVisitor::Visit_(op));
    // after scope.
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
      if (!in_thread_env_) {
        in_thread_env_ = true;
        auto res = VisitNewScope(op);
        in_thread_env_ = false;
        return res;
      }
      return StmtExprVisitor::Visit_(op);
    }
    if (IsWarpSpecializationRegion(op)) {
      return VisitWarpSpecializationBody(op->body);
    }
    if (op->op.same_as(tl::region_op::code_block()) ||
        op->op.same_as(tl::region_op::coproc_scope()) ||
        op->op.same_as(tl::region_op::lexical_alloc_scope())) {
      return VisitNewScope(op);
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    return VisitNewScope(op);
  }

  static bool ContainsSeqStmt(const Stmt &stmt) {
    if (stmt->IsInstance<SeqStmtObj>()) {
      return true;
    }
    if (const auto *if_node = stmt.as<IfObj>()) {
      return ContainsSeqStmt(if_node->then_case) ||
             (if_node->else_case.has_value() &&
              ContainsSeqStmt(if_node->else_case.value()));
    }
    return false;
  }

  ffi::Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    if (ContainsSeqStmt(op->body)) {
      scope_level_++;
      auto res = VisitNewScope(op);
      scope_level_--;
      return res;
    }
    return VisitNewScope(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const WhileObj *op) final {
    return VisitNewScope(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const AssertStmtObj *op) final {
    return VisitNewScope(op);
  }

  std::vector<StmtEntry> linear_seq_;
  std::unordered_map<const VarObj *, AllocEntry> alloc_info_;
  std::unordered_map<const ffi::Object *, StmtAttr> stmt_attrs_;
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

  void RecordTouch(const VarObj *buf, bool strict_lt) {
    if (buf == nullptr || scope_.empty()) {
      return;
    }
    if (buf->ty.as<TensorTypeObj>()) {
      Var var = ffi::GetRef<Var>(buf);
      buf = tensor_aliases_.Get(var).value_or(var).get();
    }
    auto it = alloc_info_.find(buf);
    if (it == alloc_info_.end() || !it->second.alloc) {
      return;
    }
    if (strict_lt) {
      ICHECK_LT(it->second.level, scope_.size());
    } else {
      ICHECK_LE(it->second.level, scope_.size())
          << "Load memory in places other than store.";
    }
    if (IsAppropriateSharedMemory(buf)) {
      if (enable_aggressive_merge_) {
        scope_[scope_.size() - 1].touched.push_back(buf);
      } else {
        size_t access_level = std::min(it->second.level, scope_.size() - 1);
        scope_[access_level].touched.push_back(buf);
      }
    }
  }

  ffi::Optional<VisitInterrupt> VisitWarpSpecializationBody(const Stmt &stmt) {
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &sub_stmt : seq->seq) {
        TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(
            VisitWarpSpecializationBody(sub_stmt));
      }
      return std::nullopt;
    }
    if (const auto *if_node = stmt.as<IfObj>()) {
      TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(this->Visit(if_node->then_case));
      if (if_node->else_case.has_value()) {
        TVM_FFI_S_VISIT_MAYBE_EARLY_RETURN(
            this->Visit(if_node->else_case.value()));
      }
      return std::nullopt;
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      return VisitWarpSpecializationBody(region->body);
    }
    return StmtExprVisitor::Visit(stmt);
  }

  bool IsAppropriateSharedMemory(const VarObj *var) const {
    return is_dynamic_ ? IsDynamicSharedMemory(var) : IsStaticSharedMemory(var);
  }

  bool is_dynamic_{true};
  bool enable_aggressive_merge_{false};
  bool verbose_{false};
  bool in_thread_env_{false};
  std::vector<StmtEntry> scope_;
  size_t scope_level_{0};
};

class SharedMemoryAlignmentPlanner : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit_;

  static std::unordered_map<const VarObj *, int> Plan(
      const Stmt &stmt,
      const std::unordered_map<const VarObj *, int> &explicit_alignments,
      const ffi::Map<Var, Var> &tensor_aliases) {
    auto planner = ffi::make_object<SharedMemoryAlignmentPlanner>();
    planner->shmem_alignment_map_ = explicit_alignments;
    planner->explicit_alignment_map_ = &explicit_alignments;
    planner->tensor_aliases_ = &tensor_aliases;
    planner->Visit(stmt);
    return planner->shmem_alignment_map_;
  }

 private:
  void MarkSharedVarIfNeeded(const VarObj *op) {
    if (!op || !under_alignment_scope_) {
      return;
    }
    if (op->ty.as<TensorTypeObj>() && tensor_aliases_ != nullptr) {
      Var var = ffi::GetRef<Var>(op);
      op = tensor_aliases_->Get(var).value_or(var).get();
    }
    if (!IsAnySharedMemory(op)) {
      return;
    }
    // An explicit requirement recorded at lowering time is exact; keep it.
    if (explicit_alignment_map_->count(op)) {
      return;
    }
    // TMA bulk-copy and MMA-descriptor operands have stricter shared-memory
    // alignment than ordinary shared accesses, and the exact requirement
    // depends on the operand's swizzle mode (up to 1024B for 128B swizzle).
    int &slot = shmem_alignment_map_[op];
    slot = std::max(slot, 1024);
  }

  ffi::Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::tma_load()) || op->op.same_as(tl::tma_store()) ||
        op->op.same_as(tl::initialize_wgmma_descriptor()) ||
        op->op.same_as(tl::initialize_tcgen05_descriptor())) {
      bool prev = under_alignment_scope_;
      under_alignment_scope_ = true;
      auto res = StmtExprVisitor::Visit_(op);
      under_alignment_scope_ = prev;
      return res;
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      MarkSharedVarIfNeeded(op);
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (op && under_alignment_scope_) {
      if (auto src = op->source.as<TensorVar>()) {
        MarkSharedVarIfNeeded(src.value().get());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool under_alignment_scope_{false};
  const std::unordered_map<const VarObj *, int> *explicit_alignment_map_{
      nullptr};
  const ffi::Map<Var, Var> *tensor_aliases_{nullptr};
  std::unordered_map<const VarObj *, int> shmem_alignment_map_;
};

/*!
 * \brief Merge shared-memory buffers whose live ranges do not intersect and
 *        rewrite the body.
 */
class SharedMemoryRewriter : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit SharedMemoryRewriter(
      const std::unordered_map<const VarObj *, const BindObj *> &shmem_allocs,
      bool is_dynamic = true, bool verbose = false, int align_bytes = 16,
      bool preserve_aliases = true)
      : is_dynamic_{is_dynamic},
        verbose_{verbose},
        align_bytes_{align_bytes},
        shmem_allocs_{shmem_allocs},
        preserve_aliases_{preserve_aliases} {}

  void PlanReuse(
      const Stmt &stmt, bool is_dynamic = true,
      bool enable_aggressive_merge = false, bool verbose = false,
      bool disable_reuse = false,
      const std::unordered_map<const VarObj *, int> &explicit_alignments = {}) {
    auto finder = ffi::make_object<SharedMemLinearAccessPatternFinder>(
        is_dynamic, enable_aggressive_merge, verbose);
    finder->Visit(stmt);
    tensor_aliases_ = std::move(finder->tensor_aliases_);
    shmem_alignment_map_ = SharedMemoryAlignmentPlanner::Plan(
        stmt, explicit_alignments, tensor_aliases_);
    if (disable_reuse) {
      this->PlanSequentialLayout();
    } else {
      this->LivenessAnalysis(finder->linear_seq_, finder->stmt_attrs_);
      this->PlanMemory(finder->linear_seq_, finder->stmt_attrs_);
    }

    // Post-condition: every buffer with an alignment requirement must have
    // been placed on a conforming offset.
    for (const auto &[var, required] : shmem_alignment_map_) {
      auto offset_it = buffer_byte_offsets_.find(var);
      if (offset_it == buffer_byte_offsets_.end()) {
        continue;
      }
      if (auto imm = AsConstInt(offset_it->second);
          imm.has_value() && required > 0) {
        ICHECK_EQ(*imm % required, 0)
            << "Shared memory buffer " << var->name << " placed at byte "
            << "offset " << *imm << ", which violates its required " << required
            << "-byte alignment (TMA/MMA swizzle constraint)";
      }
    }

    // Construct the merged uint8 arena TensorVar.
    runtime::MemoryScope merged_scope(is_dynamic_ ? "shared.dyn" : "shared");
    TensorType merged_ty({merged_alloc_size_}, PrimType::UInt(8), merged_scope);
    merged_buf_var_ =
        TensorVar(is_dynamic_ ? "buf_dyn_shmem" : "buf_shmem", merged_ty);

    // Determine whether any merged buffer carried kVolatile.
    any_volatile_ = false;
    for (const auto &[var, alloc] : shmem_allocs_) {
      (void)var;
      if (const auto *call = alloc->value.as<CallObj>();
          call && call->attrs.has_value()) {
        if (const auto *dict = call->attrs.value().as<DictAttrsObj>()) {
          if (dict->dict.count(tvm::tirx::attr::kVolatile.name)) {
            any_volatile_ = true;
            break;
          }
        }
      }
    }

    // When preserve_aliases_ is false (e.g., WebGPU), pre-create typed views
    // over the merged buffer with zero offset so rewritten loads/stores keep
    // valid TensorVar types without handle_add_byte_offset/ptr_byte_offset.
    if (!preserve_aliases_) {
      PrepareTypedViews(merged_scope);
    }
  }

  Stmt Rewrite(Stmt stmt) {
    stmt = Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    if (!allocated_ && !shmem_allocs_.empty()) {
      stmt = PrependMergedAllocation(std::move(stmt));
    }
    return stmt;
  }

 private:
  void PrepareTypedViews(const runtime::MemoryScope &merged_scope) {
    std::vector<const VarObj *> sorted_vars;
    sorted_vars.reserve(shmem_allocs_.size());
    for (const auto &kv : shmem_allocs_) {
      if (buffer_byte_offsets_.count(kv.first)) {
        sorted_vars.push_back(kv.first);
      }
    }
    std::sort(sorted_vars.begin(), sorted_vars.end(),
              [](const VarObj *a, const VarObj *b) {
                return std::string_view(a->name.data(), a->name.size()) <
                       std::string_view(b->name.data(), b->name.size());
              });
    for (const VarObj *var : sorted_vars) {
      TensorVar orig = ffi::GetRef<Var>(var).as_or_throw<TensorVar>();
      if (orig.dtype() == PrimType::UInt(8)) {
        typed_view_map_.insert_or_assign(var, merged_buf_var_.value());
        continue;
      }
      PrimExpr view_len =
          SharedByteOffsetToLogicalIndexOffset(merged_alloc_size_, orig.dtype());
      TensorType view_ty({view_len}, orig.dtype(), merged_scope);
      TensorVar view_var(orig->name, view_ty, orig->loc);
      typed_view_map_.insert_or_assign(var, view_var);
      typed_view_bindings_.push_back(
          Bind(view_var,
               Call(view_var.ty(), tirx::decl_tensor_op(),
                    {merged_buf_var_.value().data()}, std::nullopt,
                    {view_var.ty()}, orig->loc),
               orig->loc));
    }
  }

  std::vector<Stmt> MakeAliasBindings() const {
    struct AliasInfo {
      const VarObj *var{nullptr};
      PrimExpr byte_offset{IntImm::Int32(0)};
    };

    std::vector<AliasInfo> aliases;
    aliases.reserve(buffer_byte_offsets_.size());
    for (const auto &pair : buffer_byte_offsets_) {
      if (shmem_allocs_.count(pair.first) == 0) {
        continue;
      }
      aliases.push_back(AliasInfo{pair.first, pair.second});
    }

    std::sort(aliases.begin(), aliases.end(),
              [](const AliasInfo &lhs, const AliasInfo &rhs) {
                auto lhs_off = AsConstInt(lhs.byte_offset);
                auto rhs_off = AsConstInt(rhs.byte_offset);
                if (lhs_off.has_value() && rhs_off.has_value() &&
                    *lhs_off != *rhs_off) {
                  return *lhs_off < *rhs_off;
                }
                return std::string_view(lhs.var->name.data(),
                                        lhs.var->name.size()) <
                       std::string_view(rhs.var->name.data(),
                                        rhs.var->name.size());
              });

    std::vector<Stmt> bindings;
    bindings.reserve(aliases.size());
    const TensorVar &merged_buf = merged_buf_var_.value();
    for (const AliasInfo &alias : aliases) {
      TensorVar buffer_var =
          ffi::GetRef<Var>(alias.var).as_or_throw<TensorVar>();
      PtrType alias_ptr_ty = buffer_var.ty()->DataPtrType();
      Expr alias_ptr =
          Call(alias_ptr_ty, tirx::ptr_byte_offset_op(),
               {merged_buf.data(), alias.byte_offset}, std::nullopt, {},
               buffer_var->loc);
      bindings.push_back(
          Bind(buffer_var,
               Call(buffer_var.ty(), tirx::decl_tensor_op(), {alias_ptr},
                    std::nullopt, {buffer_var.ty()}, buffer_var->loc),
               buffer_var->loc));
    }
    return bindings;
  }

  Stmt PrependMergedAllocation(Stmt body) {
    if (verbose_) {
      LOG(DEBUG) << "Memory Allocation Plan for "
                 << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
      LOG(DEBUG) << "  Merged Buffer Name: " << merged_buf_var_.value()->name;
      LOG(DEBUG) << "  Total Merged Size: " << merged_alloc_size_ << " bytes";
      LOG(DEBUG) << "  Individual Buffer Allocations:";
      for (const auto &pair : buffer_byte_offsets_) {
        const VarObj *buffer_var_node = pair.first;
        const PrimExpr &byte_offset = pair.second;
        auto alloc_it = shmem_allocs_.find(buffer_var_node);
        if (alloc_it != shmem_allocs_.end()) {
          TensorVar tv =
              alloc_it->second->var.as_or_throw<TensorVar>();
          PrimExpr buffer_size_bytes = GetBufferStorageSizeBytes(tv);
          LOG(DEBUG) << "    Buffer: " << buffer_var_node->name
                     << " (Type: " << tv.dtype() << ")"
                     << ", Start Offset: " << byte_offset
                     << ", Size: " << buffer_size_bytes << " bytes"
                     << ", End Offset: "
                     << (byte_offset + buffer_size_bytes -
                         MakeConst(byte_offset.ty(), 1));
        } else {
          LOG(DEBUG) << "    Buffer: " << buffer_var_node->name
                     << ", Start Offset: " << byte_offset
                     << " (Original allocation info not found)";
        }
      }
      LOG(DEBUG) << "End of Memory Allocation Plan.";
    }

    allocated_ = true;
    const TensorVar &merged_buf = merged_buf_var_.value();
    ffi::Map<ffi::String, ffi::Any> alloc_annos;
    if (any_volatile_) {
      alloc_annos.Set(tvm::tirx::attr::kVolatile.name, true);
    }
    Stmt merged_alloc =
        Bind(merged_buf, Call(merged_buf.ty(), tirx::alloc_tensor_op(), {},
                              DictAttrs(alloc_annos), {merged_buf.ty()}));

    ffi::Array<Stmt> seq;
    seq.push_back(merged_alloc);
    if (preserve_aliases_) {
      for (const Stmt &alias_binding : MakeAliasBindings()) {
        seq.push_back(alias_binding);
      }
    } else {
      for (const Stmt &view_binding : typed_view_bindings_) {
        seq.push_back(view_binding);
      }
    }
    if (const auto *body_seq = body.as<SeqStmtObj>()) {
      for (const Stmt &s : body_seq->seq) {
        seq.push_back(s);
      }
    } else {
      seq.push_back(body);
    }
    return SeqStmt(seq, body->loc);
  }

  /*!
   * \brief Lay out all shared memory buffers sequentially without any reuse.
   */
  void PlanSequentialLayout() {
    buffer_byte_offsets_.clear();

    if (shmem_allocs_.empty()) {
      merged_alloc_size_ = MakeConst(PrimType::Int(64), 0);
      return;
    }

    std::vector<const VarObj *> sorted_vars;
    sorted_vars.reserve(shmem_allocs_.size());
    for (const auto &kv : shmem_allocs_) {
      sorted_vars.push_back(kv.first);
    }
    std::sort(sorted_vars.begin(), sorted_vars.end(),
              [](const VarObj *a, const VarObj *b) {
                return std::string_view(a->name.data(), a->name.size()) <
                       std::string_view(b->name.data(), b->name.size());
              });

    PrimType offset_dtype = PrimType::Int(32);
    PrimExpr cursor = MakeConst(offset_dtype, 0);
    PrimExpr total_size = MakeConst(offset_dtype, 0);

    for (const VarObj *var : sorted_vars) {
      const BindObj *alloc = shmem_allocs_.at(var);
      TensorVar tv = alloc->var.as_or_throw<TensorVar>();
      PrimExpr size_expr = GetBufferStorageSizeBytes(tv);

      int alignment = align_bytes_;
      auto align_it = shmem_alignment_map_.find(var);
      if (align_it != shmem_alignment_map_.end()) {
        alignment = std::max(alignment, align_it->second);
      }

      cursor = AlignPrimExpr(cursor, alignment);
      if (size_expr.ty() != offset_dtype) {
        size_expr = prim::cast(size_expr, offset_dtype);
      }
      buffer_byte_offsets_.insert_or_assign(var, cursor);
      PrimExpr buf_end = cursor + size_expr;
      total_size = tvm::max(total_size, buf_end);
      cursor = buf_end;
    }

    merged_alloc_size_ = AlignPrimExpr(total_size, align_bytes_);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) &&
        !IsVirtualThreadLaunch(op) && !allocated_) {
      // Allocate one merged shared memory allocation at the outermost thread
      // scope. Set allocated_ before mutating the body so nested launch_thread
      // scopes do not duplicate the arena.
      allocated_ = true;
      Stmt mutated_body =
          Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
      Stmt new_body = PrependMergedAllocation(std::move(mutated_body));
      RegionStmt region = ffi::GetRef<RegionStmt>(op);
      region.CopyOnWrite()->body = std::move(new_body);
      return region;
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (IsAppropriateSharedMemory(op->var.get())) {
          return Evaluate(MakeConst(PrimType::Int(32), 0), op->loc);
        }
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op()) && !preserve_aliases_ &&
          !call->args.empty()) {
        if (auto src = GetBufferDataVar(call->args[0])) {
          Var root = ResolveRoot(src.value());
          if (IsAppropriateSharedMemory(root.get()) &&
              IsManagedAllocation(root.get())) {
            TensorVar view_tv = op->var.as_or_throw<TensorVar>();
            return Bind(view_tv,
                        Call(view_tv.ty(), tirx::decl_tensor_op(),
                             {merged_buf_var_.value().data()}, std::nullopt,
                             {view_tv.ty()}, call->loc),
                        op->loc);
          }
        }
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     InplaceMode inplace_mode) final {
    if (preserve_aliases_) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    auto indices_res =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    TensorVar tensor = op->source.as_or_throw<TensorVar>();
    Var root = ResolveRoot(tensor);
    if (IsAppropriateSharedMemory(root.get()) &&
        IsManagedAllocation(root.get())) {
      ffi::Array<PrimExpr> indices =
          std::move(indices_res).ValueOrUnchanged(op->indices);
      ICHECK_EQ(indices.size(), 1U)
          << "MergeSharedMemoryAllocations expects flat memory buffers";
      indices.Set(0, indices[0] + GetBufferOffset(root, tensor.dtype()));
      return TensorLoad(GetUpdatedTensor(tensor), std::move(indices), op->loc);
    }
    if (indices_res.UnchangedOrSameAs(op->indices)) {
      return ffi::Unchanged();
    }
    return TensorLoad(tensor, std::move(indices_res).ValueUnchecked(), op->loc);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 InplaceMode inplace_mode) final {
    if (preserve_aliases_) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    auto value_res = Mutate(op->value, inplace_mode);
    auto indices_res =
        Mutate(op->indices, inplace_mode)
            .as_or_throw<ffi::UnchangedOr<ffi::Array<PrimExpr>>>();
    TensorVar tensor = op->dest.as_or_throw<TensorVar>();
    Var root = ResolveRoot(tensor);
    if (IsAppropriateSharedMemory(root.get()) &&
        IsManagedAllocation(root.get())) {
      ffi::Array<PrimExpr> indices =
          std::move(indices_res).ValueOrUnchanged(op->indices);
      ICHECK_EQ(indices.size(), 1U)
          << "MergeSharedMemoryAllocations expects flat memory buffers";
      indices.Set(0, indices[0] + GetBufferOffset(root, tensor.dtype()));
      PrimExpr value = std::move(value_res).ValueOrUnchanged(op->value);
      return TensorStore(GetUpdatedTensor(tensor), std::move(indices),
                         std::move(value), op->loc);
    }
    if (value_res.UnchangedOrSameAs(op->value) &&
        indices_res.UnchangedOrSameAs(op->indices)) {
      return ffi::Unchanged();
    }
    return TensorStore(tensor,
                       std::move(indices_res).ValueOrUnchanged(op->indices),
                       std::move(value_res).ValueOrUnchanged(op->value),
                       op->loc);
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 InplaceMode inplace_mode) final {
    if (preserve_aliases_) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3U) {
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      Var root = ResolveRoot(tensor);
      if (IsAppropriateSharedMemory(root.get()) &&
          IsManagedAllocation(root.get())) {
        ICHECK_EQ(op->args.size(), 3U)
            << "MergeSharedMemoryAllocations expects flat memory buffers";
        PrimExpr idx = Mutate(op->args[1], inplace_mode)
                           .ValueOrUnchanged(op->args[1])
                           .as_or_throw<PrimExpr>();
        Expr mask =
            Mutate(op->args[2], inplace_mode).ValueOrUnchanged(op->args[2]);
        idx = idx + GetBufferOffset(root, tensor.dtype());
        return Call(op->ty, op->op,
                    {GetUpdatedTensor(tensor), std::move(idx), std::move(mask)},
                    op->attrs, op->ty_args, op->loc);
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (op->op.same_as(tirx::masked_store_op()) && op->args.size() >= 4U) {
      TensorVar tensor = op->args[0].as_or_throw<TensorVar>();
      Var root = ResolveRoot(tensor);
      if (IsAppropriateSharedMemory(root.get()) &&
          IsManagedAllocation(root.get())) {
        ICHECK_EQ(op->args.size(), 4U)
            << "MergeSharedMemoryAllocations expects flat memory buffers";
        Expr val =
            Mutate(op->args[1], inplace_mode).ValueOrUnchanged(op->args[1]);
        PrimExpr idx = Mutate(op->args[2], inplace_mode)
                           .ValueOrUnchanged(op->args[2])
                           .as_or_throw<PrimExpr>();
        Expr mask =
            Mutate(op->args[3], inplace_mode).ValueOrUnchanged(op->args[3]);
        idx = idx + GetBufferOffset(root, tensor.dtype());
        return Call(op->ty, op->op,
                    {GetUpdatedTensor(tensor), std::move(val), std::move(idx),
                     std::move(mask)},
                    op->attrs, op->ty_args, op->loc);
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (op->op.same_as(tl::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      PrimType dtype = op->args[0].as_or_throw<PrimExpr>().ty();
      auto data_var = GetBufferDataVar(op->args[1]);
      if (!data_var.has_value()) {
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      Var root = ResolveRoot(data_var.value());
      if (!IsAppropriateSharedMemory(root.get()) ||
          !IsManagedAllocation(root.get())) {
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      ICHECK(HasBufferOffset(root.get()))
          << "Shared memory allocation " << root->name
          << " was collected for merging but was not assigned an offset.";
      PrimExpr extra_offset = GetBufferOffset(root, dtype);
      PrimExpr offset = Mutate(op->args[2], inplace_mode)
                            .ValueOrUnchanged(op->args[2])
                            .as_or_throw<PrimExpr>();
      PrimExpr extent = Mutate(op->args[3], inplace_mode)
                            .ValueOrUnchanged(op->args[3])
                            .as_or_throw<PrimExpr>();
      Expr rw_mask =
          Mutate(op->args[4], inplace_mode).ValueOrUnchanged(op->args[4]);
      return Call(op->ty, op->op,
                  {op->args[0], merged_buf_var_.value().data(),
                   extra_offset + offset, extent, rw_mask},
                  op->attrs, op->ty_args, op->loc);
    }

    if (op->op.same_as(tl::ptx_cp_async())) {
      ICHECK(op->args.size() == 3U || op->args.size() == 4U)
          << "ptx_cp_async expects 3 or 4 arguments (dst_access_ptr, "
             "src_access_ptr, count[, predicate])";
      if (auto dst_access_ptr = op->args[0].as<Call>();
          dst_access_ptr.has_value() &&
          dst_access_ptr.value()->op.same_as(tl::tvm_access_ptr())) {
        const Call &dst_call = dst_access_ptr.value();
        auto data_var = GetBufferDataVar(dst_call->args[1]);
        if (data_var.has_value()) {
          Var root = ResolveRoot(data_var.value());
          if (IsAppropriateSharedMemory(root.get()) &&
              IsManagedAllocation(root.get())) {
            ICHECK(HasBufferOffset(root.get()))
                << "Shared memory allocation " << root->name
                << " was collected for merging but was not assigned an offset.";
            PrimType ptr_dtype = dst_call->args[0].as_or_throw<PrimExpr>().ty();
            PrimExpr extra_offset = GetBufferOffset(root, ptr_dtype);
            PrimExpr offset = Mutate(dst_call->args[2], inplace_mode)
                                  .ValueOrUnchanged(dst_call->args[2])
                                  .as_or_throw<PrimExpr>();
            Expr new_dst_access_ptr =
                Call(dst_call->ty, dst_call->op,
                     {dst_call->args[0], merged_buf_var_.value().data(),
                      extra_offset + offset, dst_call->args[3],
                      dst_call->args[4]},
                     dst_call->attrs, dst_call->ty_args, dst_call->loc);
            ffi::Array<Expr> cp_async_args = {
                std::move(new_dst_access_ptr),
                Mutate(op->args[1], inplace_mode).ValueOrUnchanged(op->args[1]),
                Mutate(op->args[2], inplace_mode).ValueOrUnchanged(op->args[2])};
            if (op->args.size() == 4U) {
              cp_async_args.push_back(Mutate(op->args[3], inplace_mode)
                                          .ValueOrUnchanged(op->args[3]));
            }
            return Call(op->ty, op->op, std::move(cp_async_args), op->attrs,
                        op->ty_args, op->loc);
          }
        }
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (op->op.same_as(tirx::tensor_data_ptr_op()) && op->args.size() == 1U) {
      if (auto var = op->args[0].as<Var>()) {
        Var root = ResolveRoot(var.value());
        if (IsAppropriateSharedMemory(root.get()) &&
            IsManagedAllocation(root.get()) && HasBufferOffset(root.get())) {
          const PrimExpr &byte_offset = buffer_byte_offsets_.at(root.get());
          if (IsConstInt(byte_offset, 0)) {
            if (auto it = typed_view_map_.find(root.get());
                it != typed_view_map_.end()) {
              return it->second.data();
            }
            return merged_buf_var_.value().data();
          }
          return Call(op->ty, tirx::ptr_byte_offset_op(),
                      {merged_buf_var_.value().data(), byte_offset},
                      std::nullopt, {}, op->loc);
        }
      }
    }

    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  Var ResolveRoot(const Var &var) const {
    return tensor_aliases_.Get(var).value_or(var);
  }

  TensorVar GetUpdatedTensor(const TensorVar &tensor) const {
    Var root = ResolveRoot(tensor);
    if (root.same_as(tensor)) {
      auto it = typed_view_map_.find(root.get());
      if (it != typed_view_map_.end()) {
        return it->second;
      }
    }
    return tensor;
  }

  PrimExpr GetBufferOffset(const Var &buffer_var, const PrimType &dtype) const {
    auto it = buffer_byte_offsets_.find(buffer_var.get());
    ICHECK(it != buffer_byte_offsets_.end())
        << "buffer_var = " << buffer_var->name << ", dtype = " << dtype;
    return SharedByteOffsetToLogicalIndexOffset(it->second, dtype);
  }

  bool HasBufferOffset(const VarObj *buffer_var) const {
    return buffer_byte_offsets_.find(buffer_var) != buffer_byte_offsets_.end();
  }

  bool IsManagedAllocation(const VarObj *buffer_var) const {
    return shmem_allocs_.find(buffer_var) != shmem_allocs_.end();
  }

  bool IsAppropriateSharedMemory(const VarObj *var) const {
    return is_dynamic_ ? IsDynamicSharedMemory(var) : IsStaticSharedMemory(var);
  }

  using StmtEntry = SharedMemLinearAccessPatternFinder::StmtEntry;
  using StmtAttr = SharedMemLinearAccessPatternFinder::StmtAttr;

  struct BufInfo {
    const VarObj *var{nullptr};
    std::string name;
    PrimExpr size_expr{IntImm::Int32(0)};
    std::optional<int64_t> const_size_bytes;
    int alignment{0};
    int start{0};
    int end{0};
    PrimType size_dtype{PrimType::Int(32)};
  };

  struct Interval {
    int start{0};
    int end{0};
    size_t size_bytes{0};
    int alignment{0};
    const VarObj *var{nullptr};
  };

  struct ArenaPlan {
    size_t arena_size{0};
    std::unordered_map<const VarObj *, size_t> offsets;
  };

  static size_t AlignUpSize(size_t value, size_t alignment) {
    if (alignment == 0) {
      return value;
    }
    size_t remainder = value % alignment;
    if (remainder == 0) {
      return value;
    }
    return value + (alignment - remainder);
  }

  struct FreeBlock {
    size_t offset{0};
    size_t size{0};
  };

  class FreeList {
   public:
    std::optional<size_t> Allocate(size_t need, size_t alignment) {
      int best = -1;
      size_t best_waste = std::numeric_limits<size_t>::max();
      for (int i = 0, n = static_cast<int>(blocks_.size()); i < n; ++i) {
        size_t aligned = AlignUpSize(blocks_[i].offset, alignment);
        size_t head = aligned - blocks_[i].offset;
        if (head > blocks_[i].size) {
          continue;
        }
        size_t usable = blocks_[i].size - head;
        if (usable < need) {
          continue;
        }
        size_t waste = blocks_[i].size - need;
        if (waste < best_waste) {
          best_waste = waste;
          best = i;
        }
      }
      if (best < 0) {
        return std::nullopt;
      }
      return CarveBlock(best, need, alignment);
    }

    std::optional<size_t> AllocateFromTail(size_t need, size_t alignment,
                                           size_t arena_top) {
      (void)need;
      if (blocks_.empty()) {
        return std::nullopt;
      }
      int tail_idx = static_cast<int>(blocks_.size()) - 1;
      if (blocks_[tail_idx].offset + blocks_[tail_idx].size != arena_top) {
        return std::nullopt;
      }

      size_t aligned = AlignUpSize(blocks_[tail_idx].offset, alignment);
      if (aligned >= arena_top) {
        return std::nullopt;
      }

      FreeBlock blk = blocks_[tail_idx];
      size_t head = aligned - blk.offset;

      blocks_.erase(blocks_.begin() + tail_idx);
      if (head) {
        InsertBlock(blk.offset, head);
      }
      return aligned;
    }

    void Free(size_t offset, size_t size) {
      if (size == 0) {
        return;
      }
      InsertBlock(offset, size);
    }

   private:
    void InsertBlock(size_t offset, size_t size) {
      FreeBlock entry{offset, size};
      auto it = std::lower_bound(
          blocks_.begin(), blocks_.end(), offset,
          [](const FreeBlock &b, size_t off) { return b.offset < off; });
      it = blocks_.insert(it, entry);

      auto next = std::next(it);
      if (next != blocks_.end() && it->offset + it->size >= next->offset) {
        size_t merged_end =
            std::max(it->offset + it->size, next->offset + next->size);
        it->size = merged_end - it->offset;
        blocks_.erase(next);
      }
      if (it != blocks_.begin()) {
        auto prev = std::prev(it);
        if (prev->offset + prev->size >= it->offset) {
          size_t merged_end =
              std::max(prev->offset + prev->size, it->offset + it->size);
          prev->size = merged_end - prev->offset;
          blocks_.erase(it);
        }
      }
    }

    size_t CarveBlock(int idx, size_t need, size_t alignment) {
      FreeBlock blk = blocks_[idx];
      blocks_.erase(blocks_.begin() + idx);

      size_t aligned = AlignUpSize(blk.offset, alignment);
      size_t head = aligned - blk.offset;
      size_t tail = blk.size - head - need;

      if (tail) {
        InsertBlock(aligned + need, tail);
      }
      if (head) {
        InsertBlock(blk.offset, head);
      }
      return aligned;
    }

    std::vector<FreeBlock> blocks_;
  };

  struct ActiveInterval {
    int end{0};
    size_t offset{0};
    size_t size{0};
    const VarObj *var{nullptr};
    bool operator>(const ActiveInterval &other) const {
      return end > other.end;
    }
  };

  static ArenaPlan LinearScanPack(std::vector<Interval> intervals) {
    std::sort(intervals.begin(), intervals.end(),
              [](const Interval &lhs, const Interval &rhs) {
                if (lhs.start != rhs.start) {
                  return lhs.start < rhs.start;
                }
                if (lhs.size_bytes != rhs.size_bytes) {
                  return lhs.size_bytes > rhs.size_bytes;
                }
                return std::string_view(lhs.var->name.data(),
                                        lhs.var->name.size()) <
                       std::string_view(rhs.var->name.data(),
                                        rhs.var->name.size());
              });

    std::priority_queue<ActiveInterval, std::vector<ActiveInterval>,
                        std::greater<ActiveInterval>>
        active;
    FreeList freelist;
    size_t arena_top = 0;
    std::unordered_map<const VarObj *, size_t> offsets;

    auto retire = [&](int pc) {
      while (!active.empty() && active.top().end <= pc) {
        const ActiveInterval top = active.top();
        active.pop();
        freelist.Free(top.offset, top.size);
      }
    };

    for (const Interval &interval : intervals) {
      retire(interval.start);
      size_t offset = 0;
      if (auto slot =
              freelist.Allocate(interval.size_bytes, interval.alignment)) {
        offset = slot.value();
      } else if (auto tail_slot = freelist.AllocateFromTail(
                     interval.size_bytes, interval.alignment, arena_top)) {
        offset = tail_slot.value();
        arena_top = offset + interval.size_bytes;
      } else {
        offset = AlignUpSize(arena_top, interval.alignment);
        if (offset > arena_top) {
          freelist.Free(arena_top, offset - arena_top);
        }
        arena_top = offset + interval.size_bytes;
      }
      active.push(ActiveInterval{interval.end, offset, interval.size_bytes,
                                 interval.var});
      offsets[interval.var] = offset;
    }

    return ArenaPlan{arena_top, std::move(offsets)};
  }

  PrimExpr AlignPrimExpr(const PrimExpr &value, int alignment) const {
    if (alignment <= 1) {
      return value;
    }
    PrimType dtype = value.ty();
    ICHECK(IsIntType(dtype) || IsUIntType(dtype))
        << "Expected integer dtype for alignment, but got " << dtype;
    PrimExpr align_expr = MakeConst(dtype, alignment);
    PrimExpr adjust = MakeConst(dtype, alignment - 1);
    return tvm::indexdiv(value + adjust, align_expr) * align_expr;
  }

  struct EventEntry {
    std::vector<const VarObj *> gen;
    std::vector<const VarObj *> kill;
  };

  void LivenessAnalysis(
      const std::vector<StmtEntry> &seq,
      const std::unordered_map<const ffi::Object *, StmtAttr> &stmt_attrs) {
    // Find kill point via reverse linear scan.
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
    // Find gen point via forward scan.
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

    if (verbose_) {
      std::vector<const ffi::Object *> stmt_keys;
      for (const auto &stmt_entry : seq) {
        auto stmt = stmt_entry.stmt;
        if (std::find(stmt_keys.begin(), stmt_keys.end(), stmt) ==
            stmt_keys.end()) {
          stmt_keys.push_back(stmt);
        }
      }
      LOG(DEBUG) << "Before reorder kill points, Liveness Analysis Results for "
                 << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
      for (const auto &stmt_key : stmt_keys) {
        auto it = event_map_.find(stmt_key);
        if (it == event_map_.end()) {
          continue;
        }
        const EventEntry &entry = it->second;
        if (entry.gen.empty() && entry.kill.empty()) {
          continue;
        }
        ICHECK(stmt_attrs.count(stmt_key))
            << "stmt_key = " << stmt_key->GetTypeKey();
        auto level = stmt_attrs.at(stmt_key).level;
        LOG(DEBUG) << "  Statement: " << stmt_key->GetTypeKey()
                   << " (scope_level: " << level << ")";

        std::stringstream gen_vars_ss;
        for (const VarObj *var : entry.gen) {
          gen_vars_ss << var->name << " ";
        }
        if (!entry.gen.empty()) {
          LOG(DEBUG) << "    GEN: " << gen_vars_ss.str();
        }
        std::stringstream kill_vars_ss;
        for (const VarObj *var : entry.kill) {
          kill_vars_ss << var->name << " ";
        }
        if (!entry.kill.empty()) {
          LOG(DEBUG) << "    KILL: " << kill_vars_ss.str();
        }
      }
      LOG(DEBUG) << "End of Liveness Analysis Results.";
    }

    // Reorder kill points: if kill is at a deeper scope level than gen, defer
    // kill to the end of the gen statement's scope level.
    std::vector<StmtEntry> gen_kill_seq;
    for (const auto &stmt_entry : seq) {
      if (!event_map_[stmt_entry.stmt].gen.empty() ||
          !event_map_[stmt_entry.stmt].kill.empty()) {
        gen_kill_seq.push_back(stmt_entry);
      }
    }

    std::vector<std::pair<const ffi::Object *, const VarObj *>>
        pending_kill_inserts;

    for (auto &event_pair : event_map_) {
      const ffi::Object *stmt = event_pair.first;
      EventEntry &event = event_pair.second;
      if (event.kill.empty()) {
        continue;
      }
      ICHECK(stmt_attrs.count(stmt));
      size_t kill_level = stmt_attrs.at(stmt).level;

      std::unordered_set<const VarObj *> visited_buffers;
      for (auto it = event.kill.begin(); it != event.kill.end();) {
        const VarObj *buffer = *it;
        bool found_gen = false;
        size_t gen_level = 0;

        for (const auto &gen_pair : event_map_) {
          const auto &gen_event = gen_pair.second;
          if (std::find(gen_event.gen.begin(), gen_event.gen.end(), buffer) !=
              gen_event.gen.end()) {
            found_gen = true;
            gen_level = stmt_attrs.at(gen_pair.first).level;
            break;
          }
        }

        if (found_gen && kill_level > gen_level) {
          if (visited_buffers.count(buffer)) {
            ++it;
            continue;
          }
          it = event.kill.erase(it);

          const ffi::Object *last_stmt_at_level = nullptr;
          auto stmt_it = gen_kill_seq.begin();
          for (; stmt_it != gen_kill_seq.end(); ++stmt_it) {
            if (stmt_it->stmt == stmt) {
              break;
            }
          }
          for (; stmt_it != gen_kill_seq.end(); ++stmt_it) {
            auto next_it = stmt_it + 1;
            if (next_it == gen_kill_seq.end() ||
                stmt_attrs.at(next_it->stmt).level == gen_level) {
              last_stmt_at_level = stmt_it->stmt;
              break;
            }
          }
          if (last_stmt_at_level) {
            pending_kill_inserts.emplace_back(last_stmt_at_level, buffer);
            visited_buffers.insert(buffer);
          }
        } else {
          ++it;
        }
      }
    }

    for (const auto &insert : pending_kill_inserts) {
      event_map_[insert.first].kill.push_back(insert.second);
    }

    if (verbose_) {
      std::vector<const ffi::Object *> stmt_keys;
      for (const auto &stmt_entry : seq) {
        auto stmt = stmt_entry.stmt;
        if (std::find(stmt_keys.begin(), stmt_keys.end(), stmt) ==
            stmt_keys.end()) {
          stmt_keys.push_back(stmt);
        }
      }
      LOG(DEBUG) << "Liveness Analysis Results for "
                 << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
      for (const auto &stmt_key : stmt_keys) {
        auto it = event_map_.find(stmt_key);
        if (it == event_map_.end()) {
          continue;
        }
        const EventEntry &entry = it->second;
        if (entry.gen.empty() && entry.kill.empty()) {
          continue;
        }
        ICHECK(stmt_attrs.count(stmt_key))
            << "stmt_key = " << stmt_key->GetTypeKey();
        auto level = stmt_attrs.at(stmt_key).level;
        LOG(DEBUG) << "  Statement: " << stmt_key->GetTypeKey()
                   << " (scope_level: " << level << ")";
        std::stringstream gen_vars_ss;
        for (const VarObj *var : entry.gen) {
          gen_vars_ss << var->name << " ";
        }
        if (!entry.gen.empty()) {
          LOG(DEBUG) << "    GEN: " << gen_vars_ss.str();
        }
        std::stringstream kill_vars_ss;
        for (const VarObj *var : entry.kill) {
          kill_vars_ss << var->name << " ";
        }
        if (!entry.kill.empty()) {
          LOG(DEBUG) << "    KILL: " << kill_vars_ss.str();
        }
      }
      LOG(DEBUG) << "End of Liveness Analysis Results.";
    }
  }

  void PlanMemory(
      const std::vector<StmtEntry> &seq,
      const std::unordered_map<const ffi::Object *, StmtAttr> &stmt_attrs) {
    buffer_byte_offsets_.clear();
    (void)stmt_attrs;

    if (shmem_allocs_.empty()) {
      merged_alloc_size_ = MakeConst(PrimType::Int(64), 0);
      return;
    }

    std::unordered_map<const VarObj *, int> start_index;
    std::unordered_map<const VarObj *, int> end_index;

    for (size_t i = 0; i < seq.size(); ++i) {
      auto it = event_map_.find(seq[i].stmt);
      if (it == event_map_.end()) {
        continue;
      }
      for (const VarObj *var : it->second.gen) {
        start_index.emplace(var, static_cast<int>(i));
      }
      for (const VarObj *var : it->second.kill) {
        end_index[var] = std::max(end_index[var], static_cast<int>(i) + 1);
      }
    }

    const int seq_len = static_cast<int>(seq.size());
    for (const auto &kv : start_index) {
      if (!end_index.count(kv.first)) {
        end_index[kv.first] = seq_len;
      }
    }

    std::vector<const VarObj *> sorted_vars;
    sorted_vars.reserve(shmem_allocs_.size());
    for (const auto &kv : shmem_allocs_) {
      sorted_vars.push_back(kv.first);
    }
    std::sort(sorted_vars.begin(), sorted_vars.end(),
              [](const VarObj *a, const VarObj *b) {
                return std::string_view(a->name.data(), a->name.size()) <
                       std::string_view(b->name.data(), b->name.size());
              });

    std::vector<BufInfo> buf_infos;
    buf_infos.reserve(shmem_allocs_.size());
    for (const VarObj *var : sorted_vars) {
      auto start_it = start_index.find(var);
      if (start_it == start_index.end()) {
        continue;
      }

      BufInfo info;
      info.var = var;
      info.name = std::string(var->name);
      info.start = start_it->second;
      info.end = std::max(end_index[var], info.start + 1);
      info.alignment = align_bytes_;
      auto align_it = shmem_alignment_map_.find(var);
      if (align_it != shmem_alignment_map_.end()) {
        info.alignment = std::max(info.alignment, align_it->second);
      }

      const BindObj *alloc = shmem_allocs_.at(var);
      TensorVar tv = alloc->var.as_or_throw<TensorVar>();
      PrimExpr size_expr = GetBufferStorageSizeBytes(tv);
      info.size_dtype = size_expr.ty();
      info.size_expr = size_expr;

      if (auto const_size = tv.ty()->ConstantAllocationSize();
          const_size.has_value()) {
        info.const_size_bytes =
            GetBufferStorageSizeBytes(*const_size, tv.dtype());
      }

      buf_infos.push_back(std::move(info));
    }

    std::sort(buf_infos.begin(), buf_infos.end(),
              [](const BufInfo &a, const BufInfo &b) {
                if (a.start != b.start) {
                  return a.start < b.start;
                }
                if (a.end != b.end) {
                  return a.end < b.end;
                }
                return a.name < b.name;
              });

    std::vector<Interval> intervals;
    intervals.reserve(buf_infos.size());
    for (const BufInfo &info : buf_infos) {
      if (!info.const_size_bytes.has_value()) {
        continue;
      }
      Interval interval;
      interval.start = info.start;
      interval.end = info.end;
      interval.size_bytes = static_cast<size_t>(
          std::max<int64_t>(0, info.const_size_bytes.value()));
      interval.alignment = info.alignment;
      interval.var = info.var;
      intervals.push_back(interval);
    }

    ArenaPlan plan = LinearScanPack(std::move(intervals));
    size_t arena_size_const = plan.arena_size;

    if (verbose_) {
      LOG(DEBUG) << "ArenaPlan (constant buffers): arena_size="
                 << arena_size_const;
      for (const auto &kv : plan.offsets) {
        LOG(DEBUG) << "  " << kv.first->name << " -> offset=" << kv.second;
      }
    }

    PrimType offset_dtype =
        buf_infos.empty() ? PrimType::Int(32) : buf_infos.front().size_dtype;
    PrimExpr total_size = MakeConst(offset_dtype, 0);
    PrimExpr cursor = AlignPrimExpr(
        MakeConst(offset_dtype, static_cast<int64_t>(arena_size_const)),
        align_bytes_);

    auto CastToOffset = [&](PrimExpr expr) -> PrimExpr {
      if (expr.ty() == offset_dtype) {
        return expr;
      }
      return prim::cast(expr, offset_dtype);
    };

    for (const BufInfo &info : buf_infos) {
      PrimExpr offset_expr = MakeConst(offset_dtype, 0);
      auto it = plan.offsets.find(info.var);
      if (it != plan.offsets.end()) {
        offset_expr =
            MakeConst(offset_dtype, static_cast<int64_t>(it->second));
      } else {
        cursor = AlignPrimExpr(cursor, info.alignment);
        PrimExpr size_expr = CastToOffset(info.size_expr);
        offset_expr = cursor;
        cursor = offset_expr + size_expr;
      }

      buffer_byte_offsets_.insert_or_assign(info.var, offset_expr);
      PrimExpr buf_end = offset_expr + CastToOffset(info.size_expr);
      total_size = tvm::max(total_size, buf_end);
    }

    merged_alloc_size_ = buf_infos.empty()
                             ? MakeConst(offset_dtype, 0)
                             : AlignPrimExpr(total_size, align_bytes_);

    bool overlap_detected = false;
    if (verbose_) {
      LOG(DEBUG) << "Memory Allocation Plan for "
                 << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
      LOG(DEBUG) << "  Total Merged Size (aligned): " << merged_alloc_size_;
      for (const BufInfo &info : buf_infos) {
        const PrimExpr &offset = buffer_byte_offsets_.at(info.var);
        LOG(DEBUG) << "    Buffer: " << info.name << " start=" << info.start
                   << " end=" << info.end << " alignment=" << info.alignment
                   << " offset=" << offset << " size=" << info.size_expr;
      }
      for (size_t i = 0; i < buf_infos.size(); ++i) {
        const BufInfo &a = buf_infos[i];
        auto a_off = AsConstInt(buffer_byte_offsets_.at(a.var));
        if (!a.const_size_bytes.has_value() || !a_off.has_value()) {
          continue;
        }
        int64_t a_end = *a_off + a.const_size_bytes.value();
        for (size_t j = i + 1; j < buf_infos.size(); ++j) {
          const BufInfo &b = buf_infos[j];
          auto b_off = AsConstInt(buffer_byte_offsets_.at(b.var));
          if (!b.const_size_bytes.has_value() || !b_off.has_value()) {
            continue;
          }
          bool live_overlap = !(a.end <= b.start || b.end <= a.start);
          if (!live_overlap) {
            continue;
          }
          int64_t b_end = *b_off + b.const_size_bytes.value();
          bool mem_overlap = !(a_end <= *b_off || b_end <= *a_off);
          if (mem_overlap) {
            overlap_detected = true;
            LOG(WARNING) << "Buffer overlap detected between " << a.name
                         << " and " << b.name << " (lifetime overlap with "
                         << "offset ranges [" << *a_off << ", " << a_end
                         << ") and [" << *b_off << ", " << b_end << ")).";
          }
        }
      }
    }

    if (overlap_detected) {
      LOG(WARNING) << "Detected overlapping constant buffers; falling back to "
                   << "sequential allocation without reuse.";
      buffer_byte_offsets_.clear();
      PrimExpr new_cursor = MakeConst(offset_dtype, 0);
      PrimExpr new_total = MakeConst(offset_dtype, 0);
      for (const BufInfo &info : buf_infos) {
        new_cursor = AlignPrimExpr(new_cursor, info.alignment);
        PrimExpr size_expr = CastToOffset(info.size_expr);
        buffer_byte_offsets_.insert_or_assign(info.var, new_cursor);
        PrimExpr buf_end = new_cursor + size_expr;
        new_total = tvm::max(new_total, buf_end);
        new_cursor = buf_end;
      }
      merged_alloc_size_ = buf_infos.empty()
                               ? MakeConst(offset_dtype, 0)
                               : AlignPrimExpr(new_total, align_bytes_);
    }
  }

  bool is_dynamic_{true};
  bool verbose_{false};
  int align_bytes_{16};
  ffi::Optional<TensorVar> merged_buf_var_;
  std::unordered_map<const VarObj *, const BindObj *> shmem_allocs_;
  PrimExpr merged_alloc_size_{IntImm::Int32(0)};
  std::unordered_map<const VarObj *, PrimExpr> buffer_byte_offsets_;
  std::unordered_map<const VarObj *, TensorVar> typed_view_map_;
  std::vector<Stmt> typed_view_bindings_;
  ffi::Map<Var, Var> tensor_aliases_;
  bool allocated_{false};
  bool any_volatile_{false};
  std::unordered_map<const ffi::Object *, EventEntry> event_map_;
  std::unordered_map<const VarObj *, int> shmem_alignment_map_;
  bool preserve_aliases_{true};
};

}  // namespace

Stmt MergeSharedMemoryAllocations(
    Stmt stmt, bool merge_static_smem, bool enable_aggressive_merge,
    int align_bytes = 16, bool verbose = false, bool preserve_aliases = true,
    bool disable_reuse = false,
    const std::unordered_map<std::string, int> &explicit_alignments_by_name =
        {}) {
  auto collector = ffi::make_object<AllocateCollector>();
  collector->Visit(stmt);

  auto resolve =
      [&](const std::unordered_map<const VarObj *, const BindObj *> &allocs) {
        std::unordered_map<const VarObj *, int> resolved;
        for (const auto &[var, alloc] : allocs) {
          (void)alloc;
          auto it = explicit_alignments_by_name.find(std::string(var->name));
          if (it != explicit_alignments_by_name.end()) {
            resolved[var] = it->second;
          }
        }
        return resolved;
      };

  if (collector->dyn_shmem_allocs_.size() > 1) {
    auto rewriter = ffi::make_object<SharedMemoryRewriter>(
        collector->dyn_shmem_allocs_, true, verbose, align_bytes,
        preserve_aliases);
    rewriter->PlanReuse(stmt, true,
                        disable_reuse ? false : enable_aggressive_merge,
                        verbose, disable_reuse,
                        resolve(collector->dyn_shmem_allocs_));
    stmt = rewriter->Rewrite(std::move(stmt));
  }
  if (merge_static_smem && collector->static_shmem_allocs_.size() > 1) {
    auto rewriter = ffi::make_object<SharedMemoryRewriter>(
        collector->static_shmem_allocs_, false, verbose, align_bytes,
        preserve_aliases);
    rewriter->PlanReuse(stmt, false,
                        disable_reuse ? false : enable_aggressive_merge,
                        verbose, disable_reuse,
                        resolve(collector->static_shmem_allocs_));
    stmt = rewriter->Rewrite(std::move(stmt));
  }
  return stmt;
}

namespace transform {

tvm::transform::Pass MergeSharedMemoryAllocations(
    bool enable_aggressive_merge = false, int align_bytes = 16,
    bool disable_reuse = false) {
  auto pass_func = [enable_aggressive_merge, align_bytes, disable_reuse](
                       tirx::Function f, IRModule m,
                       tvm::transform::PassContext ctx) {
    (void)m;
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return f;
    }
    bool merge_static_smem =
        ctx->GetConfig<bool>("tirx.merge_static_smem").value_or(false);
    bool debug_merge_shared_memory_allocations =
        ctx->GetConfig<bool>(kDebugMergeSharedMemoryAllocations)
            .value_or(false);
    bool preserve_aliases = true;
    if (auto target = f->GetAttr(tvm::attr::kTarget); target.has_value()) {
      preserve_aliases = target.value()->kind->name != "webgpu";
    }
    std::unordered_map<std::string, int> explicit_alignments;
    if (auto opt = f->GetAttr<ffi::Map<ffi::String, ffi::Any>>(
            kSmemAlignmentMap)) {
      for (const auto &[name, val] : opt.value()) {
        if (auto imm = val.try_cast<int64_t>()) {
          explicit_alignments[std::string(name)] = static_cast<int>(*imm);
        } else if (const auto *int_imm = val.as<IntImmObj>()) {
          explicit_alignments[std::string(name)] =
              static_cast<int>(IntImmVal(int_imm));
        }
      }
    }
    auto *n = f.CopyOnWrite();
    n->body = tl::MergeSharedMemoryAllocations(
        std::move(n->body), merge_static_smem, enable_aggressive_merge,
        align_bytes, debug_merge_shared_memory_allocations, preserve_aliases,
        disable_reuse, explicit_alignments);
    return f;
  };
  return tirx::transform::CreateFunctionPass(
      pass_func, 0, "tl.MergeSharedMemoryAllocations");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.MergeSharedMemoryAllocations",
                        MergeSharedMemoryAllocations);
}

}  // namespace transform
}  // namespace tl
}  // namespace tvm
