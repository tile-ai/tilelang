/*!
 * \file ws_analysis.cc
 * \brief Statement analysis shared by the warp-specialization passes.
 */

#include "./ws_analysis.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>

#include "cuda/op/builtin.h"
#include "cuda/op/copy.h"
#include "cuda/target_utils.h"
#include "layout/cute_layout.h"
#include "op/gemm.h"
#include "op/gemm_sp.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/tirx_compat.h"
#include "transform/common/stmt_attr_utils.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {

using namespace ffi;

namespace {

class SimtProducerDetector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static bool Detect(const Stmt &stmt) {
    auto d = ffi::make_object<SimtProducerDetector>();
    d->Visit(stmt);
    return d->writes_shared_ && d->reads_global_ && !d->reads_shared_local_;
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      if (IsSharedBuffer(tv.value())) {
        writes_shared_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      if (IsGlobalBuffer(tv.value())) {
        reads_global_ = true;
      }
      if (IsSharedBuffer(tv.value()) || IsLocalBuffer(tv.value(), true)) {
        reads_shared_local_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool writes_shared_{false};
  bool reads_global_{false};
  bool reads_shared_local_{false};
};

Optional<Call> ExtractEvaluateCallInSimpleWrapper(const Stmt &stmt) {
  if (const auto *eval = stmt.as<EvaluateObj>()) {
    return eval->value.as<Call>();
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    if (seq->size() == 1U) {
      return ExtractEvaluateCallInSimpleWrapper(seq->seq[0]);
    }
    return std::nullopt;
  }
  if (const auto *if_node = stmt.as<IfObj>()) {
    if (if_node->else_case.has_value()) {
      return std::nullopt;
    }
    return ExtractEvaluateCallInSimpleWrapper(if_node->then_case);
  }
  if (const auto *region = stmt.as<RegionStmtObj>()) {
    return ExtractEvaluateCallInSimpleWrapper(region->body);
  }
  return std::nullopt;
}

class BufferRemapper : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit BufferRemapper(const BufferRemap &buffer_remap)
      : buffer_remap_(buffer_remap) {}

  static Stmt Rewrite(Stmt stmt, const BufferRemap &buffer_remap) {
    if (buffer_remap.empty()) {
      return stmt;
    }
    auto remapper = ffi::make_object<BufferRemapper>(buffer_remap);
    return remapper->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  Optional<TensorVar> LookupRemap(const Expr &expr) const {
    if (auto tv = expr.as<TensorVar>()) {
      auto it = buffer_remap_.find(tv.value());
      if (it != buffer_remap_.end()) {
        return it->second;
      }
    }
    return std::nullopt;
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Var v = GetRef<Var>(op);
    if (auto tv = v.as<TensorVar>()) {
      auto it = buffer_remap_.find(tv.value());
      if (it != buffer_remap_.end()) {
        return it->second;
      }
    }
    return ffi::Unchanged();
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    PrimExpr pe = std::move(mutated).ValueOrUnchanged(GetRef<PrimExpr>(op));
    TensorLoad load = pe.as_or_throw<TensorLoad>();
    if (auto new_tv = LookupRemap(load->source)) {
      return TensorLoad(new_tv.value(), load->indices, load->loc);
    }
    return is_unchanged ? UnchangedOr<PrimExpr>(ffi::Unchanged())
                        : UnchangedOr<PrimExpr>(std::move(load));
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Stmt s = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
    TensorStore store = s.as_or_throw<TensorStore>();
    if (auto new_tv = LookupRemap(store->dest)) {
      return TensorStore(new_tv.value(), store->indices, store->value,
                         store->loc);
    }
    return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                        : UnchangedOr<Stmt>(std::move(store));
  }

  UnchangedOr<Expr> Mutate_(const TensorRegionObj *op,
                            InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Expr e = std::move(mutated).ValueOrUnchanged(GetRef<Expr>(op));
    TensorRegion reg = e.as_or_throw<TensorRegion>();
    if (auto new_tv = LookupRemap(reg->source)) {
      return TensorRegion(new_tv.value(), reg->region, reg->ty, reg->loc);
    }
    return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                        : UnchangedOr<Expr>(std::move(reg));
  }

  Optional<Var> LookupVarRemap(const Var &v) const {
    if (auto tv = v.as<TensorVar>()) {
      auto it = buffer_remap_.find(tv.value());
      if (it != buffer_remap_.end()) {
        return it->second;
      }
    }
    return std::nullopt;
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    return MutateCallWithAttrs(
        StmtExprMutator::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) { return LookupVarRemap(v); });
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    return MutateForWithAnnotations(
        StmtExprMutator::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) { return LookupVarRemap(v); });
  }

  const BufferRemap &buffer_remap_;
};

class ManualWSDetector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static bool HasManualWS(const Stmt &stmt) {
    auto d = ffi::make_object<ManualWSDetector>();
    d->Visit(stmt);
    return d->found_;
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(region_op::warp_specialize()) &&
        (!op->attrs.defined() || !op->attrs->dict.count(kWSOpIdKey))) {
      found_ = true;
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  bool found_{false};
};

bool ContainsPtxCpAsync(const Stmt &stmt) {
  bool found = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (found) {
          return ffi::WalkResult::Interrupt();
        }
        if (call->op.same_as(tl::ptx_cp_async())) {
          found = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return found;
}

bool IsPtxCommitGroup(const Stmt &stmt) {
  Optional<Call> call = GetEvaluateCallInSimpleWrapper(stmt);
  return call.has_value() && call.value()->op.same_as(tl::ptx_commit_group());
}

bool IsPtxWaitGroup(const Stmt &stmt) {
  Optional<Call> call = GetEvaluateCallInSimpleWrapper(stmt);
  return call.has_value() && call.value()->op.same_as(tl::ptx_wait_group());
}

} // namespace

Optional<Call> GetEvaluateCallInSimpleWrapper(const Stmt &stmt) {
  return ExtractEvaluateCallInSimpleWrapper(stmt);
}

bool IsBarrierOrTmaControlCall(const CallObj *call) {
  return call->op.same_as(mbarrier_wait_parity()) ||
         call->op.same_as(mbarrier_expect_tx()) ||
         call->op.same_as(tl::ptx_arrive_barrier()) ||
         call->op.same_as(tl::ptx_arrive_cluster_barrier()) ||
         call->op.same_as(tl::ptx_arrive_barrier_expect_tx()) ||
         call->op.same_as(tl::named_barrier_arrive()) ||
         call->op.same_as(tl::ptx_fence_barrier_init()) ||
         call->op.same_as(tl::ptx_cp_async_barrier()) ||
         call->op.same_as(tl::ptx_cp_async_barrier_noinc()) ||
         call->op.same_as(tma_load()) || call->op.same_as(tma_load_im2col()) ||
         call->op.same_as(tma_load_multicast()) ||
         call->op.same_as(tma_load_gather4()) ||
         call->op.same_as(tma_store()) ||
         call->op.same_as(tma_store_scatter4()) ||
         call->op.same_as(tma_store_cluster()) ||
         call->op.same_as(tma_store_arrive()) ||
         call->op.same_as(tma_store_wait()) ||
         call->op.same_as(tirx::gpu_storage_sync_op()) ||
         call->op.same_as(tl::sync_grid()) ||
         call->op.same_as(tl::syncthreads_count()) ||
         call->op.same_as(tl::syncthreads_and()) ||
         call->op.same_as(tl::syncthreads_or());
}

std::optional<GemmInfo> GetGemmInfo(const TileOperator &op) {
  if (const auto *gemm = op.as<GemmNode>()) {
    return GemmInfo{gemm->c_, gemm->wgWait_};
  }
  if (const auto *gemm = op.as<GemmSPNode>()) {
    return GemmInfo{gemm->C, gemm->wg_wait};
  }
  return std::nullopt;
}

TileStmtKind ClassifyCopy(const CopyNode *copy, Target target) {
  if (copy == nullptr) {
    return TileStmtKind::kConsumer;
  }
  cuda::CopyInstSelection result =
      cuda::ClassifyWarpSpecializedCopy(*copy, target);
  if (!result.supported) {
    return TileStmtKind::kConsumer;
  }
  if (cuda::CopyInstIsTMAStore(result.inst)) {
    return TileStmtKind::kTmaStore;
  }
  if (cuda::CopyInstIsTMALoad(result.inst)) {
    return TileStmtKind::kTmaProducer;
  }
  if (cuda::CopyInstIsCPAsync(result.inst)) {
    return TileStmtKind::kCpAsyncProducer;
  }
  return TileStmtKind::kConsumer;
}

TileStmtKind ClassifyStmt(const Stmt &stmt, Target target) {
  if (const auto *eval = stmt.as<EvaluateObj>()) {
    if (const auto *call = eval->value.as<CallObj>()) {
      auto tile_op = ParseOperator(GetRef<Call>(call));
      if (tile_op.defined()) {
        if (const auto *copy = tile_op.as<CopyNode>()) {
          return ClassifyCopy(copy, target);
        }
        if (tile_op.as<Im2ColOpNode>()) {
          if (TargetIsHopper(target)) {
            return TileStmtKind::kTmaProducer;
          }
        }
        if (auto gemm = GetGemmInfo(tile_op)) {
          if (IsTmemBuffer(gemm->accumulator)) {
            return TileStmtKind::kTcgen05Mma;
          }
        }
        return TileStmtKind::kConsumer;
      }
    }
  }
  if (ContainsPtxCpAsync(stmt) || IsPtxCommitGroup(stmt) ||
      IsPtxWaitGroup(stmt)) {
    return TileStmtKind::kCpAsyncRaw;
  }
  if (SimtProducerDetector::Detect(stmt)) {
    return TileStmtKind::kSimtProducer;
  }
  return TileStmtKind::kConsumer;
}

bool IsProducer(TileStmtKind kind) {
  return kind == TileStmtKind::kTmaProducer ||
         kind == TileStmtKind::kCpAsyncProducer ||
         kind == TileStmtKind::kCpAsyncRaw ||
         kind == TileStmtKind::kSimtProducer;
}

bool HasManualWarpSpecialization(const Stmt &stmt) {
  return ManualWSDetector::HasManualWS(stmt);
}

Stmt RemapBuffers(Stmt stmt, const BufferRemap &remap) {
  return BufferRemapper::Rewrite(std::move(stmt), remap);
}

bool IsTmaCompatibleLayout(const Layout &layout, const TensorVar &buffer) {
  Optional<cute::ComposedLayout> composed =
      cute::ComposedLayoutFromTileLang(layout);
  if (!composed.has_value()) {
    return false;
  }
  cute::ComposedLayout composed_bytes =
      composed.value().Recast(buffer.dtype().bits(), /*new_bits=*/8);
  return composed_bytes->swizzle->IsTMACompatible();
}

void CollectAnnotatedLayouts(const RegionStmt &region,
                             BufferLayoutMap &layouts) {
  if (!region->attrs.defined()) {
    return;
  }
  auto anno = region->attrs->dict.Get(attr::kLayoutMap);
  if (!anno.has_value()) {
    return;
  }
  auto gmap = anno.value().try_cast<Map<Any, Any>>();
  if (!gmap.has_value()) {
    return;
  }

  // Collect tensor allocations inside this region for Var lookup.
  std::unordered_map<const VarObj *, TensorVar> local_tensors;
  for (const Stmt &s : region->body->seq) {
    if (const auto *bind = s.as<BindObj>()) {
      if (auto tv = bind->var.as<TensorVar>()) {
        local_tensors.emplace(bind->var.get(), tv.value());
      }
    }
  }

  for (const auto &[key, val] : gmap.value()) {
    Layout layout;
    if (auto l = val.try_cast<Layout>(); l.has_value()) {
      layout = l.value();
    }
    if (auto tv = key.try_cast<TensorVar>(); tv.has_value()) {
      layouts.insert_or_assign(tv.value(),
                               std::make_pair(tv.value(), layout));
    } else if (auto var = key.try_cast<Var>(); var.has_value()) {
      auto it = local_tensors.find(var.value().get());
      if (it != local_tensors.end()) {
        layouts.insert_or_assign(var.value(),
                                 std::make_pair(it->second, layout));
      }
    }
  }
}

} // namespace tl
} // namespace tvm
