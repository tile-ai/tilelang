/*!
 * \file multi_version_buffer_rewriter.cc
 * \brief Multi-version buffer expansion for CUDA warp-specialized pipelines.
 */

#include "multi_version_buffer_rewriter.h"

#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "layout/layout.h"
#include "op/builtin.h"
#include "op/operator.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/pipeline_utils.h"
#include "transform/common/tensor_access_lca.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

bool ShapesEqual(const Array<PrimExpr> &lhs, const Array<PrimExpr> &rhs,
                 AnalyzerContext *analyzer) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (!analyzer->CanProveEqual(lhs[i], rhs[i])) {
      return false;
    }
  }
  return true;
}

Layout
ExpandAnnotatedLayoutForMultiVersionedBuffer(const Layout &layout,
                                             const TensorVar &old_buffer,
                                             const TensorVar &new_buffer) {
  if (!layout.defined() ||
      new_buffer.shape().size() <= old_buffer.shape().size()) {
    return Layout();
  }

  AnalyzerContext analyzer;
  if (!ShapesEqual(layout->InputShape(), old_buffer.shape(), &analyzer)) {
    return Layout();
  }

  size_t leading_ndim = new_buffer.shape().size() - old_buffer.shape().size();
  Array<PrimExpr> trailing_shape;
  Array<PrimExpr> leading_shape;
  for (size_t i = 0; i < leading_ndim; ++i) {
    leading_shape.push_back(new_buffer.shape()[i]);
  }
  for (size_t i = 0; i < old_buffer.shape().size(); ++i) {
    trailing_shape.push_back(new_buffer.shape()[leading_ndim + i]);
  }
  if (!ShapesEqual(trailing_shape, old_buffer.shape(), &analyzer)) {
    return Layout();
  }

  return layout->Expand(leading_shape);
}

bool UpdateExpandedLayoutMapForRemappedAllocs(
    const std::vector<std::pair<TensorVar, TensorVar>> &remapped_allocs,
    Map<String, Any> *annotations) {
  if (remapped_allocs.empty() || !annotations->count(attr::kLayoutMap)) {
    return false;
  }

  auto layout_map_ref = annotations->Get(attr::kLayoutMap);
  if (!layout_map_ref.has_value()) {
    return false;
  }

  // Handle Map<TensorVar, Layout> and Map<Var, Layout> uniformly.
  if (auto lm_tv = layout_map_ref.value().try_cast<Map<TensorVar, Layout>>()) {
    Map<TensorVar, Layout> updated = lm_tv.value();
    std::unordered_set<const VarObj *> visited;
    bool changed = false;
    for (const auto &[old_buffer, new_buffer] : remapped_allocs) {
      if (!visited.insert(old_buffer.get()).second ||
          !updated.count(old_buffer)) {
        continue;
      }
      Layout layout = updated[old_buffer];
      Layout expanded = ExpandAnnotatedLayoutForMultiVersionedBuffer(
          layout, old_buffer, new_buffer);
      updated.erase(old_buffer);
      updated.Set(new_buffer, expanded.defined() ? expanded : layout);
      changed = true;
    }
    if (changed) {
      annotations->Set(attr::kLayoutMap, updated);
    }
    return changed;
  }

  if (auto lm_var = layout_map_ref.value().try_cast<Map<Var, Layout>>()) {
    Map<Var, Layout> updated = lm_var.value();
    std::unordered_set<const VarObj *> visited;
    bool changed = false;
    for (const auto &[old_buffer, new_buffer] : remapped_allocs) {
      if (!visited.insert(old_buffer.get()).second ||
          !updated.count(old_buffer)) {
        continue;
      }
      Layout layout = updated[old_buffer];
      Layout expanded = ExpandAnnotatedLayoutForMultiVersionedBuffer(
          layout, old_buffer, new_buffer);
      updated.erase(old_buffer);
      updated.Set(new_buffer, expanded.defined() ? expanded : layout);
      changed = true;
    }
    if (changed) {
      annotations->Set(attr::kLayoutMap, updated);
    }
    return changed;
  }

  return false;
}

bool UpdateDtypeTagsForRemappedAllocs(
    const std::vector<std::pair<TensorVar, TensorVar>> &remapped_allocs,
    Map<String, Any> *annotations) {
  if (remapped_allocs.empty() || !annotations->count(kDtypeTagsAttr)) {
    return false;
  }
  auto tags_opt = annotations->at(kDtypeTagsAttr).try_cast<Map<Var, String>>();
  if (!tags_opt.has_value()) {
    return false;
  }
  Map<Var, String> updated = tags_opt.value();
  bool changed = false;
  for (const auto &[old_buffer, new_buffer] : remapped_allocs) {
    if (auto it = updated.find(old_buffer); it != updated.end()) {
      String tag = (*it).second;
      updated.erase(old_buffer);
      updated.Set(new_buffer, tag);
      changed = true;
    }
  }
  if (changed) {
    annotations->Set(kDtypeTagsAttr, updated);
  }
  return changed;
}

enum class Role : uint8_t { kNeutral, kConsumer, kProducer, kBoth };

using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;
using VarRoleMap = std::unordered_map<Var, Role, ObjectPtrHash, ObjectPtrEqual>;

Role CombineRoles(Role lhs, Role rhs) {
  if (lhs == Role::kNeutral) {
    return rhs;
  }
  if (rhs == Role::kNeutral || lhs == rhs) {
    return lhs;
  }
  return Role::kBoth;
}

struct ScalarAccess {
  VarSet defs;
  VarSet uses;
};

class ScalarAccessCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static ScalarAccess Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<ScalarAccessCollector>();
    collector->Visit(stmt);
    return std::move(collector->access_);
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto intr = this->Visit(op->value)) {
      return intr;
    }
    access_.defs.insert(op->var);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
    access_.uses.insert(GetRef<Var>(op));
    return std::nullopt;
  }

  ScalarAccess access_;
};

void PropagateScalarDependencyRoles(const Array<Stmt> &stmts,
                                    std::vector<Role> *roles) {
  ICHECK_EQ(stmts.size(), roles->size());
  std::vector<ScalarAccess> accesses;
  accesses.reserve(stmts.size());
  for (const Stmt &stmt : stmts) {
    accesses.push_back(ScalarAccessCollector::Collect(stmt));
  }

  VarRoleMap live_roles;
  for (int i = static_cast<int>(stmts.size()) - 1; i >= 0; --i) {
    Role role = (*roles)[i];
    for (const Var &def : accesses[i].defs) {
      auto it = live_roles.find(def);
      if (it != live_roles.end()) {
        role = CombineRoles(role, it->second);
      }
    }
    (*roles)[i] = role;

    for (const Var &def : accesses[i].defs) {
      live_roles.erase(def);
    }
    if (role == Role::kNeutral) {
      continue;
    }
    for (const Var &use : accesses[i].uses) {
      auto it = live_roles.find(use);
      if (it == live_roles.end()) {
        live_roles.emplace(use, role);
      } else {
        it->second = CombineRoles(it->second, role);
      }
    }
  }
}

class StmtAccessRegionCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static AccessRegions Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<StmtAccessRegionCollector>();
    collector->Visit(stmt);
    return std::move(collector->result_);
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (op->source.as<TensorVar>().has_value()) {
      result_.reads.push_back(NormalizeToBufferRegion(GetRef<Expr>(op)));
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      result_.writes.push_back(
          NormalizeToBufferRegion(TensorLoad(tv.value(), op->indices)));
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    Call call = GetRef<Call>(op);
    TileOperator tile_op = ParseOperator(call);
    if (tile_op.defined()) {
      AccessRegions access = tile_op->GetAccessRegions();
      if (!access.reads.empty() || !access.writes.empty()) {
        for (const TensorRegion &r : access.reads) {
          result_.reads.push_back(r);
        }
        for (const TensorRegion &w : access.writes) {
          result_.writes.push_back(w);
        }
      } else {
        for (const Expr &arg : op->args) {
          if (const auto *region_call = arg.as<CallObj>()) {
            if (region_call->op.same_as(region())) {
              AppendAccessRegionByMask(
                  NormalizeToAccessRegion(arg, kAccessReadWrite),
                  &result_.reads, &result_.writes);
            }
          }
        }
      }
      return std::nullopt;
    }

    if (op->op.same_as(region())) {
      AppendAccessRegionByMask(NormalizeToAccessRegion(call, kAccessReadWrite),
                               &result_.reads, &result_.writes);
      return std::nullopt;
    }

    if (op->op.same_as(tl::access_ptr()) && op->args.size() >= 3U) {
      int mask = GetConservativeAccessMask(op->args[2].as_or_throw<PrimExpr>());
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (load->source.as<TensorVar>().has_value()) {
          AppendAccessRegionByMask(
              AccessRegion(NormalizeToBufferRegion(op->args[0]), mask),
              &result_.reads, &result_.writes);
        }
      } else if (Optional<TensorVar> tv =
                     ExtractTensorVarFromData(op->args[0])) {
        AppendAccessRegionByMask(
            AccessRegion(FullTensorRegion(tv.value()), mask), &result_.reads,
            &result_.writes);
      }
      return std::nullopt;
    }

    return StmtExprVisitor::Visit_(op);
  }

  static Optional<TensorVar> ExtractTensorVarFromData(const Expr &expr) {
    if (auto tv = expr.as<TensorVar>()) {
      return tv.value();
    }
    if (const auto *call = expr.as<CallObj>()) {
      if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op()) ||
           call->op.same_as(tirx::reinterpret_op())) &&
          !call->args.empty()) {
        return ExtractTensorVarFromData(call->args[0]);
      }
    }
    return std::nullopt;
  }

  AccessRegions result_;
};

class TensorVarCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::unordered_map<const VarObj *, TensorVar>
  Collect(const tirx::Function &f) {
    auto collector = ffi::make_object<TensorVarCollector>();
    for (const Var &param : f->params) {
      if (auto tv = param.as<TensorVar>()) {
        collector->vars_.emplace(param.get(), tv.value());
      }
    }
    collector->Visit(f->body);
    return std::move(collector->vars_);
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto tv = op->var.as<TensorVar>()) {
      vars_.emplace(op->var.get(), tv.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  std::unordered_map<const VarObj *, TensorVar> vars_;
};

class WarpSpecializedRoleMarker_ : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  Role GetRole(const StmtObj *stmt) const {
    auto it = map_.find(stmt);
    ICHECK(it != map_.end())
        << " Cannot find role for stmt: " << stmt->GetTypeKey();
    return it->second;
  }

  Role GetRole(const Stmt &stmt) const { return GetRole(stmt.get()); }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    Role role = Role::kConsumer;
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tma_load()) || call->op.same_as(tma_load_im2col()) ||
          call->op.same_as(tma_load_multicast())) {
        role = Role::kProducer;
        has_bulk_copy_ = true;
      }
    }
    SetRole(op, role);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    auto tv = op->dest.as<TensorVar>();
    if (!tv.has_value() || !IsSharedBuffer(tv.value())) {
      SetRole(op, Role::kConsumer);
      return std::nullopt;
    }

    AccessRegions access = StmtAccessRegionCollector::Collect(GetRef<Stmt>(op));
    Role role = Role::kProducer;
    for (const TensorRegion &read : access.reads) {
      auto read_tv = read->source.as<TensorVar>();
      if (!read_tv.has_value() || !IsGlobalBuffer(read_tv.value())) {
        role = Role::kConsumer;
        break;
      }
    }
    if (role == Role::kProducer) {
      has_simt_copy_ = true;
    }
    SetRole(op, role);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const SeqStmtObj *op) final {
    if (auto intr = StmtExprVisitor::Visit_(op)) {
      return intr;
    }
    std::vector<Role> roles;
    roles.reserve(op->seq.size());
    for (const Stmt &stmt : op->seq) {
      roles.push_back(GetRole(stmt));
    }
    PropagateScalarDependencyRoles(op->seq, &roles);

    Role role = Role::kNeutral;
    for (size_t i = 0; i < op->seq.size(); ++i) {
      SetRole(op->seq[i].get(), roles[i]);
      role = CombineRoles(role, roles[i]);
    }
    SetRole(op, role);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
    if (auto intr = StmtExprVisitor::Visit_(op)) {
      return intr;
    }
    Role role = GetRole(op->then_case);
    if (op->else_case.has_value()) {
      role = CombineRoles(role, GetRole(op->else_case.value()));
    }
    SetRole(op, role);
    return std::nullopt;
  }

  template <class NodeType>
  ffi::Optional<ffi::VisitInterrupt> HandleBodyStmt(const NodeType *op) {
    if (auto intr = StmtExprVisitor::Visit_(op)) {
      return intr;
    }
    SetRole(op, GetRole(op->body));
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    return HandleBodyStmt(op);
  }
  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *op) final {
    return HandleBodyStmt(op);
  }
  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    return HandleBodyStmt(op);
  }
  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    SetRole(op, Role::kNeutral);
    return std::nullopt;
  }
  ffi::Optional<ffi::VisitInterrupt> Visit_(const AssertStmtObj *op) final {
    SetRole(op, Role::kConsumer);
    return std::nullopt;
  }
  ffi::Optional<ffi::VisitInterrupt> Visit_(const ReturnObj *op) final {
    SetRole(op, Role::kConsumer);
    return std::nullopt;
  }
  ffi::Optional<ffi::VisitInterrupt> Visit_(const BreakObj *op) final {
    SetRole(op, Role::kConsumer);
    return std::nullopt;
  }
  ffi::Optional<ffi::VisitInterrupt> Visit_(const ContinueObj *op) final {
    SetRole(op, Role::kConsumer);
    return std::nullopt;
  }

  bool HasProducer() const { return has_simt_copy_ || has_bulk_copy_; }
  bool HasSimtCopy() const { return has_simt_copy_; }

private:
  void SetRole(const StmtObj *stmt, Role role) { map_[stmt] = role; }
  std::unordered_map<const StmtObj *, Role> map_;
  bool has_simt_copy_ = false;
  bool has_bulk_copy_ = false;
};

Optional<TensorVar> MatchAllocTensorBind(const Stmt &stmt) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr) {
    return std::nullopt;
  }
  const auto *call = bind->value.as<CallObj>();
  if (call == nullptr || !call->op.same_as(tirx::alloc_tensor_op())) {
    return std::nullopt;
  }
  return bind->var.as<TensorVar>();
}

class MultiVersionBufferRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    auto rewriter = ffi::make_object<MultiVersionBufferRewriter>();
    rewriter->var_to_tensor_ = TensorVarCollector::Collect(f);
    rewriter->tensor_lca_ = DetectTensorVarAccessLCA(f);

    auto new_body = rewriter->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
    }

    // Update function-level tl.dtype_tags if any allocated tensors were
    // remapped.
    if (!rewriter->buffer_remap_.empty() && f->attrs.defined() &&
        f->attrs->dict.count(kDtypeTagsAttr)) {
      std::vector<std::pair<TensorVar, TensorVar>> all_remapped;
      for (const auto &[old_tv, new_tv] : rewriter->buffer_remap_) {
        all_remapped.emplace_back(old_tv, new_tv);
      }
      Map<String, Any> new_attrs = f->attrs->dict;
      if (UpdateDtypeTagsForRemappedAllocs(all_remapped, &new_attrs)) {
        f.CopyOnWrite()->attrs = DictAttrs(std::move(new_attrs));
      }
    }
    return f;
  }

private:
  Array<TensorVar> GetVersionedBuffers(const Array<Stmt> &seq_stmt,
                                       const Array<TensorVar> &scoped_buffers) {
    Array<Stmt> pipeline_stmts;
    std::function<void(const Stmt &)> collect_stmts = [&](const Stmt &stmt) {
      if (const auto *seq = stmt.as<SeqStmtObj>()) {
        for (const Stmt &s : seq->seq) {
          collect_stmts(s);
        }
        return;
      }
      if (const auto *region = stmt.as<RegionStmtObj>()) {
        collect_stmts(region->body);
        return;
      }
      if (const auto *if_then_else = stmt.as<IfObj>()) {
        collect_stmts(if_then_else->then_case);
        if (if_then_else->else_case.has_value()) {
          collect_stmts(if_then_else->else_case.value());
        }
        return;
      }
      pipeline_stmts.push_back(stmt);
    };
    for (const Stmt &stmt : seq_stmt) {
      collect_stmts(stmt);
    }

    std::vector<Role> roles;
    Array<Array<TensorRegion>> reads, writes;
    auto marker = ffi::make_object<WarpSpecializedRoleMarker_>();
    for (const Stmt &stmt : pipeline_stmts) {
      marker->Visit(stmt);
      AccessRegions access = StmtAccessRegionCollector::Collect(stmt);
      reads.push_back(std::move(access.reads));
      writes.push_back(std::move(access.writes));
      roles.push_back(marker->GetRole(stmt));
    }
    PropagateScalarDependencyRoles(pipeline_stmts, &roles);

    std::unordered_set<const VarObj *> consumer_used, producer_used;
    std::unordered_map<const VarObj *, size_t> first_write_index;
    std::unordered_map<const VarObj *, size_t> last_read_index;
    auto is_copy_stage = [&](size_t idx) {
      bool has_shared_write = false;
      for (const TensorRegion &wr : writes[idx]) {
        if (auto tv = wr->source.as<TensorVar>()) {
          if (IsSharedBuffer(tv.value())) {
            has_shared_write = true;
            break;
          }
        }
      }
      if (!has_shared_write) {
        return false;
      }
      for (const TensorRegion &rd : reads[idx]) {
        if (auto tv = rd->source.as<TensorVar>()) {
          if (IsGlobalBuffer(tv.value())) {
            return true;
          }
        }
      }
      return false;
    };

    for (size_t i = 0; i < pipeline_stmts.size(); ++i) {
      bool copy_stage = is_copy_stage(i);
      bool is_producer = roles[i] == Role::kProducer ||
                         (roles[i] == Role::kBoth && copy_stage);
      bool is_consumer = roles[i] == Role::kConsumer ||
                         (roles[i] == Role::kBoth && !copy_stage);
      if (is_producer) {
        for (const TensorRegion &br : writes[i]) {
          if (const auto *v = br->source.as<VarObj>()) {
            producer_used.insert(v);
          }
        }
      }
      if (is_consumer) {
        for (const TensorRegion &br : reads[i]) {
          if (const auto *v = br->source.as<VarObj>()) {
            consumer_used.insert(v);
          }
        }
      }
      for (const TensorRegion &br : writes[i]) {
        if (const auto *v = br->source.as<VarObj>()) {
          if (!first_write_index.count(v)) {
            first_write_index[v] = i;
          }
        }
      }
      for (const TensorRegion &br : reads[i]) {
        if (const auto *v = br->source.as<VarObj>()) {
          last_read_index[v] = i;
        }
      }
    }

    Array<TensorVar> versioned_buffers;
    for (const TensorVar &buffer : scoped_buffers) {
      if (consumer_used.count(buffer.get()) &&
          producer_used.count(buffer.get())) {
        versioned_buffers.push_back(buffer);
        continue;
      }
      auto it_w = first_write_index.find(buffer.get());
      auto it_r = last_read_index.find(buffer.get());
      if (it_w != first_write_index.end() && it_r != last_read_index.end() &&
          it_w->second < it_r->second) {
        if (!is_copy_stage(it_w->second)) {
          continue;
        }
        versioned_buffers.push_back(buffer);
      }
    }
    return versioned_buffers;
  }

  static TensorVar RewriteAllocTensor(const TensorVar &buffer,
                                      int num_versions) {
    TensorType old_ty = buffer.ty();
    Array<PrimExpr> new_shape;
    if (buffer.scope().name() == "shared.barrier") {
      // Expand first dimension to keep 1D shape so lower_shared_barrier works.
      ICHECK(!old_ty->shape.empty());
      PrimType shape_dtype = old_ty->shape[0].ty();
      new_shape = old_ty->shape;
      new_shape.Set(0, MakeConst(shape_dtype, num_versions) * old_ty->shape[0]);
    } else {
      PrimType lead_dtype =
          old_ty->shape.empty() ? PrimType::Int(32) : old_ty->shape[0].ty();
      new_shape.reserve(old_ty->shape.size() + 1);
      new_shape.push_back(MakeConst(lead_dtype, num_versions));
      for (const PrimExpr &dim : old_ty->shape) {
        new_shape.push_back(dim);
      }
    }
    TensorType new_ty(std::move(new_shape), old_ty->dtype, old_ty->scope,
                      old_ty->data_alignment, std::nullopt, old_ty->loc);
    return TensorVar(buffer->name, std::move(new_ty), buffer->loc);
  }

  Array<Stmt> GetPipelineTopLevelStmts(const Stmt &pipeline_body) const {
    Stmt current = pipeline_body;
    while (true) {
      if (const auto *region = current.as<RegionStmtObj>()) {
        current = region->body;
        continue;
      }
      if (const auto *seq = current.as<SeqStmtObj>()) {
        if (seq->size() == 1U && seq->seq[0].as<RegionStmtObj>() != nullptr) {
          current = seq->seq[0];
          continue;
        }
      }
      break;
    }
    if (const auto *seq = current.as<SeqStmtObj>()) {
      return seq->seq;
    }
    return {current};
  }

  Array<TensorVar> CollectScopedBuffers() const {
    Array<TensorVar> scoped_buffers;
    std::unordered_set<const VarObj *> seen;
    for (const auto &[var_ptr, lca_ptr] : tensor_lca_) {
      if (lca_ptr == nullptr) {
        continue;
      }
      bool in_scope = false;
      for (const StmtObj *ancestor : stmt_stack_) {
        if (ancestor == lca_ptr) {
          in_scope = true;
          break;
        }
      }
      if (!in_scope) {
        continue;
      }
      auto tv_it = var_to_tensor_.find(var_ptr);
      if (tv_it == var_to_tensor_.end()) {
        continue;
      }
      const TensorVar &buffer = tv_it->second;
      if (!IsSharedBuffer(buffer) &&
          buffer.scope().name() != "shared.barrier") {
        continue;
      }
      if (seen.insert(buffer.get()).second) {
        scoped_buffers.push_back(buffer);
      }
    }
    for (auto it = stmt_stack_.rbegin(); it != stmt_stack_.rend(); ++it) {
      auto map_it = region_alloc_tensors_.find(*it);
      if (map_it == region_alloc_tensors_.end()) {
        continue;
      }
      for (const TensorVar &buffer : map_it->second) {
        if (!IsSharedBuffer(buffer) &&
            buffer.scope().name() != "shared.barrier") {
          continue;
        }
        if (seen.insert(buffer.get()).second) {
          scoped_buffers.push_back(buffer);
        }
      }
    }
    return scoped_buffers;
  }

  Array<TensorVar> SelectVersionedBuffers(const Stmt &pipeline_body,
                                          int num_stages) {
    Array<TensorVar> scoped_buffers = CollectScopedBuffers();
    Array<TensorVar> versioned_buffers = GetVersionedBuffers(
        GetPipelineTopLevelStmts(pipeline_body), scoped_buffers);

    std::unordered_set<const VarObj *> already;
    for (const TensorVar &buffer : versioned_buffers) {
      already.insert(buffer.get());
    }
    for (const TensorVar &buffer : scoped_buffers) {
      if (buffer.scope().name() == "shared.barrier" &&
          !already.count(buffer.get())) {
        versioned_buffers.push_back(buffer);
      }
    }

    if (num_stages <= 1) {
      Array<TensorVar> filtered;
      for (const TensorVar &buffer : versioned_buffers) {
        if (buffer.scope().name() == "shared.barrier") {
          filtered.push_back(buffer);
        }
      }
      versioned_buffers = std::move(filtered);
    }
    return versioned_buffers;
  }

  void EnsureVersionedBuffers(const Array<TensorVar> &versioned_buffers,
                              int num_stages) {
    for (const TensorVar &buffer : versioned_buffers) {
      if (buffer_remap_.count(buffer)) {
        continue;
      }
      TensorVar new_buffer = RewriteAllocTensor(buffer, num_stages);
      buffer_remap_.Set(buffer, new_buffer);
    }
  }

  Optional<PrimExpr> CurrentVersionIndex() const { return version_index_; }
  Optional<PrimExpr> CurrentParityCycle() const { return parity_cycle_; }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    // Record alloc_tensor definitions in this region before descending so
    // nested pipelined loops can discover them via CollectScopedBuffers().
    Array<TensorVar> local_allocs;
    for (const Stmt &s : op->body->seq) {
      if (auto tv = MatchAllocTensorBind(s)) {
        local_allocs.push_back(tv.value());
      }
    }
    region_alloc_tensors_[op] = local_allocs;

    stmt_stack_.push_back(op);
    SeqStmt mutated_body =
        this->Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
    stmt_stack_.pop_back();

    // Rewrite Bind(old_tv, alloc_tensor(old_ty)) -> Bind(new_tv,
    // alloc_tensor(new_ty)) for any tensor versioned by nested pipelined loops.
    Array<Stmt> final_seq;
    final_seq.reserve(mutated_body->seq.size() + hoisted_alloc_binds_.size());
    std::vector<std::pair<TensorVar, TensorVar>> remapped_allocs;
    Array<TensorVar> updated_local_allocs;
    bool seq_changed = false;

    if (loop_stack_.empty() && !hoisted_alloc_binds_.empty()) {
      for (const Bind &hoisted : hoisted_alloc_binds_) {
        final_seq.push_back(hoisted);
        if (auto tv = hoisted->var.as<TensorVar>()) {
          updated_local_allocs.push_back(tv.value());
        }
      }
      hoisted_alloc_binds_.clear();
      seq_changed = true;
    }

    for (const Stmt &s : mutated_body->seq) {
      if (auto tv_opt = MatchAllocTensorBind(s)) {
        TensorVar old_tv = tv_opt.value();
        auto remap_it = buffer_remap_.find(old_tv);
        if (remap_it != buffer_remap_.end()) {
          TensorVar new_tv = (*remap_it).second;
          const auto *bind = s.as<BindObj>();
          const auto *alloc_call = bind->value.as<CallObj>();
          Call new_alloc(new_tv.ty(), tirx::alloc_tensor_op(), alloc_call->args,
                         alloc_call->attrs, {new_tv.ty()}, alloc_call->loc);
          final_seq.push_back(Bind(new_tv, std::move(new_alloc), bind->loc));
          remapped_allocs.emplace_back(old_tv, new_tv);
          updated_local_allocs.push_back(new_tv);
          seq_changed = true;
          continue;
        }
        updated_local_allocs.push_back(old_tv);
      }
      final_seq.push_back(s);
    }

    region_alloc_tensors_[op] = std::move(updated_local_allocs);

    Map<String, Any> new_attrs =
        op->attrs.defined() ? op->attrs->dict : Map<String, Any>();
    bool attrs_changed = false;

    if (!buffer_remap_.empty()) {
      std::vector<std::pair<TensorVar, TensorVar>> all_remapped;
      all_remapped.reserve(buffer_remap_.size());
      for (const auto &[old_tv, new_tv] : buffer_remap_) {
        all_remapped.emplace_back(old_tv, new_tv);
      }
      if (UpdateExpandedLayoutMapForRemappedAllocs(all_remapped, &new_attrs)) {
        attrs_changed = true;
      }
      if (UpdateDtypeTagsForRemappedAllocs(all_remapped, &new_attrs)) {
        attrs_changed = true;
      }
    }

    // Update barrier_init annotation: rekey old_tv -> new_tv and replicate
    // arrive counts for versioned barrier tensors.
    if (new_attrs.count("barrier_init")) {
      if (auto barrier_init_opt = new_attrs.at("barrier_init")
                                      .try_cast<Map<Var, Array<PrimExpr>>>()) {
        Map<Var, Array<PrimExpr>> new_init;
        bool binit_changed = false;
        for (const auto &[data_var, counts] : barrier_init_opt.value()) {
          if (auto old_tv = data_var.as<TensorVar>()) {
            auto remap_it = buffer_remap_.find(old_tv.value());
            if (remap_it != buffer_remap_.end()) {
              TensorVar new_tv = (*remap_it).second;
              auto new_size_opt = AsConstInt(new_tv.shape()[0]);
              ICHECK(new_size_opt.has_value());
              int new_size = static_cast<int>(*new_size_opt);
              Array<PrimExpr> new_counts;
              new_counts.reserve(new_size);
              for (int v = 0; v < new_size;
                   v += static_cast<int>(counts.size())) {
                for (const PrimExpr &c : counts) {
                  new_counts.push_back(c);
                }
              }
              new_init.Set(new_tv, std::move(new_counts));
              binit_changed = true;
              continue;
            }
          }
          new_init.Set(data_var, counts);
        }
        if (binit_changed) {
          new_attrs.Set("barrier_init", std::move(new_init));
          attrs_changed = true;
        }
      }
    }

    if (!seq_changed && !attrs_changed && mutated_body.same_as(op->body)) {
      return ffi::Unchanged();
    }

    SeqStmt out_body = seq_changed
                           ? SeqStmt(std::move(final_seq), mutated_body->loc)
                           : mutated_body;
    DictAttrs out_attrs =
        attrs_changed ? DictAttrs(std::move(new_attrs)) : op->attrs;
    return RegionStmt(op->op, op->args, op->body_params, std::move(out_attrs),
                      std::move(out_body), op->result_vars, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    if (loop_stack_.empty() || buffer_remap_.empty()) {
      return mutated;
    }
    const bool is_unchanged = mutated.IsUnchanged();
    SeqStmt seq = std::move(mutated)
                      .ValueOrUnchanged(GetRef<Stmt>(op))
                      .as_or_throw<SeqStmt>();
    Array<Stmt> kept;
    kept.reserve(seq->seq.size());
    bool stripped = false;
    for (const Stmt &s : seq->seq) {
      if (auto tv_opt = MatchAllocTensorBind(s)) {
        TensorVar old_tv = tv_opt.value();
        auto remap_it = buffer_remap_.find(old_tv);
        if (remap_it != buffer_remap_.end()) {
          TensorVar new_tv = (*remap_it).second;
          const auto *bind = s.as<BindObj>();
          const auto *alloc_call = bind->value.as<CallObj>();
          Call new_alloc(new_tv.ty(), tirx::alloc_tensor_op(), alloc_call->args,
                         alloc_call->attrs, {new_tv.ty()}, alloc_call->loc);
          hoisted_alloc_binds_.push_back(
              Bind(new_tv, std::move(new_alloc), bind->loc));
          stripped = true;
          continue;
        }
      }
      kept.push_back(s);
    }
    if (!stripped) {
      return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                          : UnchangedOr<Stmt>(std::move(seq));
    }
    return SeqStmt(std::move(kept), seq->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    stmt_stack_.push_back(op);
    PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
    loop_stack_.emplace_back(op->var, extent);

    std::optional<int64_t> num_stages_anno = GetPipelineNumStages(op);
    if (!num_stages_anno.has_value()) {
      auto for_node = StmtExprMutator::Mutate_(op, inplace_mode);
      loop_stack_.pop_back();
      stmt_stack_.pop_back();
      return for_node;
    }

    int num_stages = static_cast<int>(*num_stages_anno);
    EnsureVersionedBuffers(SelectVersionedBuffers(op->body, num_stages),
                           num_stages);

    PrimType pipeline_iter_dtype = op->var.ty();
    PrimExpr linear_index =
        loop_stack_[0].first.ty() == pipeline_iter_dtype
            ? PrimExpr(loop_stack_[0].first)
            : prim::cast(loop_stack_[0].first, pipeline_iter_dtype);
    for (size_t i = 1; i < loop_stack_.size(); ++i) {
      PrimExpr ext =
          loop_stack_[i].second.ty() == pipeline_iter_dtype
              ? loop_stack_[i].second
              : prim::cast(loop_stack_[i].second, pipeline_iter_dtype);
      PrimExpr lvar =
          loop_stack_[i].first.ty() == pipeline_iter_dtype
              ? PrimExpr(loop_stack_[i].first)
              : prim::cast(loop_stack_[i].first, pipeline_iter_dtype);
      linear_index = linear_index * ext + lvar;
    }

    Optional<PrimExpr> old_version_index = version_index_;
    Optional<PrimExpr> old_parity_cycle = parity_cycle_;
    Optional<PrimVar> old_pipeline_loop_var = pipeline_loop_var_;
    Optional<PrimExpr> old_pipeline_loop_min = pipeline_loop_min_;

    PrimExpr stages = MakeConst(linear_index.ty(), num_stages);
    PrimExpr mod_stage = prim::FloorMod(linear_index, stages);
    PrimExpr stage_index = mod_stage.ty() == PrimType::Int(32)
                               ? mod_stage
                               : prim::cast(mod_stage, PrimType::Int(32));
    version_index_ = Call(PrimType::Int(32), mvb_stage_index(), {stage_index})
                         .as_or_throw<PrimExpr>();

    PrimExpr two = MakeConst(linear_index.ty(), 2);
    PrimExpr cycle = prim::FloorMod(prim::FloorDiv(linear_index, stages), two);
    parity_cycle_ = cycle.ty() == PrimType::Int(32)
                        ? cycle
                        : prim::cast(cycle, PrimType::Int(32));

    pipeline_loop_var_ = op->var;
    pipeline_loop_min_ = op->begin;

    auto for_node = StmtExprMutator::Mutate_(op, inplace_mode);

    version_index_ = std::move(old_version_index);
    parity_cycle_ = std::move(old_parity_cycle);
    pipeline_loop_var_ = std::move(old_pipeline_loop_var);
    pipeline_loop_min_ = std::move(old_pipeline_loop_min);
    loop_stack_.pop_back();
    stmt_stack_.pop_back();
    return for_node;
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    PrimExpr pe = std::move(mutated).ValueOrUnchanged(GetRef<PrimExpr>(op));
    TensorLoad load = pe.as_or_throw<TensorLoad>();

    auto old_tv_opt = load->source.as<TensorVar>();
    if (!old_tv_opt.has_value()) {
      return is_unchanged ? UnchangedOr<PrimExpr>(ffi::Unchanged())
                          : UnchangedOr<PrimExpr>(std::move(load));
    }
    TensorVar old_tv = old_tv_opt.value();
    auto it = buffer_remap_.find(old_tv);
    if (it == buffer_remap_.end()) {
      return is_unchanged ? UnchangedOr<PrimExpr>(ffi::Unchanged())
                          : UnchangedOr<PrimExpr>(std::move(load));
    }
    const TensorVar &new_tv = (*it).second;
    Optional<PrimExpr> version_index = CurrentVersionIndex();
    ICHECK(version_index.has_value())
        << "Versioned tensor load escaped pipeline stage context";

    Array<PrimExpr> new_indices = load->indices;
    if (old_tv.scope().name() == "shared.barrier") {
      PrimType index_dtype = new_indices[0].ty();
      PrimExpr version = version_index.value().ty() == index_dtype
                             ? version_index.value()
                             : prim::cast(version_index.value(), index_dtype);
      PrimExpr shape = old_tv.shape()[0].ty() == index_dtype
                           ? old_tv.shape()[0]
                           : prim::cast(old_tv.shape()[0], index_dtype);
      new_indices.Set(0, version * shape + new_indices[0]);
    } else {
      PrimType lead_ty = new_tv.shape()[0].ty();
      PrimExpr version = version_index.value().ty() == lead_ty
                             ? version_index.value()
                             : prim::cast(version_index.value(), lead_ty);
      new_indices.insert(new_indices.begin(), std::move(version));
    }
    return TensorLoad(new_tv, std::move(new_indices), load->loc);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Stmt s = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
    TensorStore store = s.as_or_throw<TensorStore>();

    auto old_tv_opt = store->dest.as<TensorVar>();
    if (!old_tv_opt.has_value()) {
      return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                          : UnchangedOr<Stmt>(std::move(store));
    }
    TensorVar old_tv = old_tv_opt.value();
    auto it = buffer_remap_.find(old_tv);
    if (it == buffer_remap_.end()) {
      return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                          : UnchangedOr<Stmt>(std::move(store));
    }
    const TensorVar &new_tv = (*it).second;
    Optional<PrimExpr> version_index = CurrentVersionIndex();
    ICHECK(version_index.has_value())
        << "Versioned tensor store escaped pipeline stage context";

    Array<PrimExpr> new_indices = store->indices;
    if (old_tv.scope().name() == "shared.barrier") {
      PrimType index_dtype = new_indices[0].ty();
      PrimExpr version = version_index.value().ty() == index_dtype
                             ? version_index.value()
                             : prim::cast(version_index.value(), index_dtype);
      PrimExpr shape = old_tv.shape()[0].ty() == index_dtype
                           ? old_tv.shape()[0]
                           : prim::cast(old_tv.shape()[0], index_dtype);
      new_indices.Set(0, version * shape + new_indices[0]);
    } else {
      PrimType lead_ty = new_tv.shape()[0].ty();
      PrimExpr version = version_index.value().ty() == lead_ty
                             ? version_index.value()
                             : prim::cast(version_index.value(), lead_ty);
      new_indices.insert(new_indices.begin(), std::move(version));
    }
    return TensorStore(new_tv, std::move(new_indices), store->value,
                       store->loc);
  }

  UnchangedOr<Expr> Mutate_(const TensorRegionObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Expr e = std::move(mutated).ValueOrUnchanged(GetRef<Expr>(op));
    TensorRegion reg = e.as_or_throw<TensorRegion>();

    auto old_tv_opt = reg->source.as<TensorVar>();
    if (!old_tv_opt.has_value()) {
      return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                          : UnchangedOr<Expr>(std::move(reg));
    }
    TensorVar old_tv = old_tv_opt.value();
    auto it = buffer_remap_.find(old_tv);
    if (it == buffer_remap_.end()) {
      return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                          : UnchangedOr<Expr>(std::move(reg));
    }
    const TensorVar &new_tv = (*it).second;
    Optional<PrimExpr> version_index = CurrentVersionIndex();
    ICHECK(version_index.has_value())
        << "Versioned tensor region escaped pipeline stage context";

    Array<Range> new_ranges = reg->region;
    if (old_tv.scope().name() == "shared.barrier") {
      Range r0 = new_ranges[0];
      PrimType index_dtype = r0->begin.ty();
      PrimExpr version = version_index.value().ty() == index_dtype
                             ? version_index.value()
                             : prim::cast(version_index.value(), index_dtype);
      PrimExpr shape = old_tv.shape()[0].ty() == index_dtype
                           ? old_tv.shape()[0]
                           : prim::cast(old_tv.shape()[0], index_dtype);
      new_ranges.Set(
          0, Range::FromMinExtent(version * shape + r0->begin, r0->extent));
    } else {
      PrimType lead_ty = new_tv.shape()[0].ty();
      PrimExpr version = version_index.value().ty() == lead_ty
                             ? version_index.value()
                             : prim::cast(version_index.value(), lead_ty);
      new_ranges.insert(new_ranges.begin(),
                        Range::FromMinExtent(version, MakeOne(lead_ty)));
    }
    return TensorRegion(new_tv, std::move(new_ranges), reg->ty, reg->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Expr e = std::move(mutated).ValueOrUnchanged(GetRef<Expr>(op));
    Call call = e.as_or_throw<Call>();

    // Rewrite Form 2 tl.access_ptr Calls for versioned tensors by shifting the
    // byte offset. Form 1 (TensorLoad) is already handled by
    // Mutate_(TensorLoadObj).
    if (call->op.same_as(tl::access_ptr()) && call->args.size() >= 3U &&
        call->args[0].as<TensorLoadObj>() == nullptr) {
      UnpackedPointerExpr unpacked = UnpackPointerExpr(call->args[0]);
      if (unpacked.var.has_value()) {
        if (auto old_tv_opt = unpacked.var.value().as<TensorVar>()) {
          const TensorVar &old_tv = old_tv_opt.value();
          if (auto it = buffer_remap_.find(old_tv); it != buffer_remap_.end()) {
            Optional<PrimExpr> version_index = CurrentVersionIndex();
            ICHECK(version_index.has_value())
                << "Versioned access_ptr escaped pipeline stage context";
            const TensorVar &new_tv = (*it).second;
            PrimType off_ty = unpacked.has_byte_offset
                                  ? unpacked.byte_offset.ty()
                                  : version_index.value().ty();
            PrimExpr elem_count = MakeConst(off_ty, 1);
            for (const PrimExpr &dim : old_tv.shape()) {
              PrimExpr typed =
                  dim.ty() == off_ty ? dim : prim::cast(dim, off_ty);
              elem_count = elem_count * typed;
            }
            PrimExpr typed_version =
                version_index.value().ty() == off_ty
                    ? version_index.value()
                    : prim::cast(version_index.value(), off_ty);
            PrimExpr version_byte_off = ElemOffsetToByteOffset(
                typed_version * elem_count, old_tv.dtype());
            PrimExpr new_byte_off =
                unpacked.has_byte_offset
                    ? AddByteOffsets(unpacked.byte_offset, version_byte_off)
                    : version_byte_off;
            Type ptr_ty = call->ty.as<PtrTypeObj>() != nullptr
                              ? call->ty
                              : Type(new_tv.ty()->DataPtrType());
            Expr new_base = MakePtrByteOffset(
                ptr_ty, new_tv.data(), std::move(new_byte_off), call->loc);
            Array<Expr> new_args = call->args;
            new_args.Set(0, std::move(new_base));
            return Call(ptr_ty, call->op, std::move(new_args), call->attrs,
                        call->ty_args, call->loc);
          }
        }
      }
    }

    // Rewrite tl.region Calls for versioned tensors.
    if (call->op.same_as(region()) && call->args.size() >= 2U) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        size_t num_extents = call->args.size() - 2U;
        if (load->indices.size() == num_extents + 1U) {
          Array<Expr> new_args;
          new_args.reserve(call->args.size() + 1);
          new_args.push_back(call->args[0]);
          new_args.push_back(call->args[1]);
          new_args.push_back(IntImm::Int32(1));
          for (size_t i = 2; i < call->args.size(); ++i) {
            new_args.push_back(call->args[i]);
          }
          return Call(call->ty, call->op, std::move(new_args), call->attrs,
                      call->ty_args, call->loc);
        }
      }
    }

    // Rewrite parity for mbarrier_wait_parity on versioned barrier tensors.
    Optional<PrimExpr> parity_cycle_opt = CurrentParityCycle();
    if (call->op.same_as(mbarrier_wait_parity()) &&
        parity_cycle_opt.has_value()) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          if (tv.value().scope().name() == "shared.barrier") {
            PrimExpr parity_cycle = parity_cycle_opt.value();
            PrimExpr new_parity = parity_cycle;
            AnalyzerContext analyzer;
            PrimExpr init_orig = call->args[1].as_or_throw<PrimExpr>();
            PrimExpr init_cycle = parity_cycle;
            if (pipeline_loop_var_.has_value() &&
                pipeline_loop_min_.has_value()) {
              Map<Var, PrimExpr> sub{
                  {pipeline_loop_var_.value(), pipeline_loop_min_.value()}};
              init_orig = analyzer.Simplify(SubstituteMap(init_orig, sub));
              init_cycle = analyzer.Simplify(SubstituteMap(init_cycle, sub));
            }
            PrimType offset_dtype = init_orig.ty();
            PrimExpr typed_cycle = init_cycle.ty() == offset_dtype
                                       ? init_cycle
                                       : prim::cast(init_cycle, offset_dtype);
            PrimExpr init_delta = init_orig - typed_cycle;
            PrimExpr offset = analyzer.Simplify(
                prim::FloorMod(init_delta, MakeConst(init_delta.ty(), 2)));
            if (auto imm = AsConstInt(offset)) {
              if (*imm % 2 != 0) {
                PrimExpr one = MakeConst(parity_cycle.ty(), 1);
                PrimExpr two = MakeConst(parity_cycle.ty(), 2);
                new_parity = prim::FloorMod(parity_cycle + one, two);
              }
            }
            Array<Expr> new_args = call->args;
            new_args.Set(1, new_parity);
            return Call(call->ty, call->op, std::move(new_args), call->attrs,
                        call->ty_args, call->loc);
          }
        }
      }
    }

    return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                        : UnchangedOr<Expr>(std::move(call));
  }

  Optional<PrimExpr> version_index_;
  Optional<PrimExpr> parity_cycle_;
  Optional<PrimVar> pipeline_loop_var_;
  Optional<PrimExpr> pipeline_loop_min_;
  std::vector<std::pair<PrimVar, PrimExpr>> loop_stack_;
  std::vector<const StmtObj *> stmt_stack_;
  std::unordered_map<const VarObj *, TensorVar> var_to_tensor_;
  std::unordered_map<const VarObj *, const StmtObj *> tensor_lca_;
  Map<TensorVar, TensorVar> buffer_remap_;
  std::unordered_map<const StmtObj *, Array<TensorVar>> region_alloc_tensors_;
  std::vector<Bind> hoisted_alloc_binds_;
};

} // namespace

tirx::Function ApplyMultiVersionBufferRewriter(tirx::Function f) {
  return MultiVersionBufferRewriter::Substitute(std::move(f));
}

} // namespace tl
} // namespace tvm
