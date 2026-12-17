/*!
 * \file role_based_scheduler.cc
 * \brief The "role_based" automatic warp-specialization scheduler.
 */

#include "./role_based_scheduler.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "./memory_detector.h"
#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "cuda/transform/ws_analysis.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/prim_expr_utils.h"
#include "transform/common/constr_visitor.h"
#include "transform/common/pipeline_utils.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {
namespace cuda {

using namespace tirx;
using namespace ffi;

namespace {

enum class Role : uint8_t { kWorker = 0, kLoad = 1, kMma = 2, kStore = 3 };
constexpr int kNumRoles = 4;
constexpr std::array<Role, kNumRoles> kAllRoles = {Role::kWorker, Role::kLoad,
                                                   Role::kMma, Role::kStore};

constexpr int kAuxiliaryRoleNumRegisters = 24;
constexpr int kCpAsyncLoadNumRegisters = 48;

constexpr int kHeuristicBlocksPerSM = 4;
constexpr int kMaxThreadsPerSM = 2048;
constexpr int kSmemBytesPerSM = 228 * 1024; // sm90 / sm100
constexpr int kTmemBytesPerSM = 256 * 1024; // 512 b32 columns of 128 rows

int AnnotatedMinBlocksPerSM(const RegionStmt &root_region, const Stmt &body) {
  int min_blocks = 0;
  auto check_attrs = [&](const DictAttrs &attrs) {
    if (!attrs.defined()) {
      return;
    }
    if (auto val = TryGetIntAnnotation(attrs->dict, attr::kMinBlocksPerSM)) {
      if (*val <= 0) {
        LOG(FATAL) << "min_blocks_per_sm must be positive, got: " << *val;
      }
      min_blocks = static_cast<int>(*val);
    }
  };
  check_attrs(root_region->attrs);
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body, [&](const RegionStmtObj *region) -> ffi::Expected<ffi::WalkResult> {
        check_attrs(region->attrs);
        return ffi::WalkResult::Advance();
      });
  return min_blocks;
}

struct RoleMask {
  uint8_t bits{0};

  static constexpr RoleMask Of(Role role) {
    return {static_cast<uint8_t>(1u << static_cast<unsigned>(role))};
  }
  bool Empty() const { return bits == 0; }
  int Count() const { return __builtin_popcount(bits); }
  bool Contains(Role role) const { return (bits & Of(role).bits) != 0; }
  bool ContainsAll(RoleMask other) const { return !(other.bits & ~bits); }
  void Add(Role role) { bits |= Of(role).bits; }
  void Add(RoleMask other) { bits |= other.bits; }
  Role TheRole() const {
    ICHECK_EQ(Count(), 1);
    return static_cast<Role>(__builtin_ctz(bits));
  }
  bool operator==(const RoleMask &other) const { return bits == other.bits; }
};

const char *RoleName(Role role) {
  switch (role) {
  case Role::kWorker:
    return "Worker";
  case Role::kLoad:
    return "Load";
  case Role::kMma:
    return "MMA";
  case Role::kStore:
    return "Store";
  }
  LOG(FATAL) << "invalid role";
  return "";
}

bool IsPrivateBuffer(const TensorVar &buffer) {
  return IsLocalBuffer(buffer, true) || IsFragmentBuffer(buffer);
}

bool IsPipelineBuffer(const TensorVar &buffer) {
  return IsSharedBuffer(buffer) || IsTmemBuffer(buffer);
}

int ScopeStages(const Optional<For> &loop) {
  if (!loop.has_value()) {
    return 1;
  }
  if (auto val = TryGetIntAnnotation(loop.value()->annotations, "num_stages")) {
    return static_cast<int>(std::max<int64_t>(1, *val));
  }
  return 1;
}

struct SchedScope;

struct Ownership {
  Role initial;
  Role final;
};

struct SchedOp {
  String id;
  TileStmtKind kind{TileStmtKind::kConsumer};
  TileOperator tile_op;
  SchedScope *parent{nullptr};
  bool is_bind{false};
  bool guarded{false};
  bool roleless{false};
  RoleMask roles;
  std::vector<TensorVar> reads, writes;
  std::vector<Var> read_vars, write_vars;
  std::vector<std::optional<Ownership>> ownership;

  virtual ~SchedOp() = default;
  virtual SchedScope *AsScope() { return nullptr; }
  const SchedScope *AsScope() const {
    return const_cast<SchedOp *>(this)->AsScope();
  }
  bool PlacedIn(Role role) const { return roles.Contains(role); }
};

Role RoleOf(const SchedOp &op) { return op.roles.TheRole(); }

struct SchedScope : SchedOp {
  Optional<For> loop;
  Optional<While> while_loop;
  std::vector<SchedOp *> entries;
  std::unordered_map<Var, int64_t, ObjectPtrHash, ObjectPtrEqual>
      pipeline_depth;

  SchedScope *AsScope() override { return this; }

  bool IsRoot() const { return parent == nullptr; }

  bool IsNestedIn(const SchedScope *ancestor) const {
    for (const SchedScope *s = this; s != nullptr; s = s->parent) {
      if (s == ancestor) {
        return true;
      }
    }
    return false;
  }
};

std::string ScopeName(const SchedScope *scope) {
  return scope->IsRoot() ? "root" : std::string(scope->id);
}

struct Pipeline {
  String name;
  TensorVar allocation{UnsafeInit{}};
  int depth{1};
  Role producer{Role::kWorker};
  Role consumer{Role::kWorker};
  const SchedScope *scope{nullptr};
  std::map<int, std::vector<WSSyncKind>> closes, opens;
};

void CollectAccess(const Stmt &stmt, std::vector<TensorVar> *reads,
                   std::vector<TensorVar> *writes, std::vector<Var> *read_vars,
                   std::vector<Var> *write_vars) {
  MemoryAccessDetector detector;
  detector.Analyze(stmt);
  for (const TensorRegion &region : detector.GetReadRegions()) {
    if (auto tv = region->source.as<TensorVar>()) {
      reads->push_back(tv.value());
    }
  }
  if (writes) {
    for (const TensorRegion &region : detector.GetWriteRegions()) {
      if (auto tv = region->source.as<TensorVar>()) {
        writes->push_back(tv.value());
      }
    }
  }
  for (const Var &var : detector.GetReadVars()) {
    read_vars->push_back(var);
  }
  if (write_vars) {
    for (const Var &var : detector.GetWriteVars()) {
      write_vars->push_back(var);
    }
  }
}

class StructureBuilder : public ConstrVisitor {
public:
  using ConstrVisitor::Visit;
  using ConstrVisitor::Visit_;

  explicit StructureBuilder(Target target) : target_(std::move(target)) {}

  std::vector<std::unique_ptr<SchedOp>> ops;
  std::vector<std::unique_ptr<SchedScope>> scopes; // [0] is the root

  bool Build(const Stmt &body) {
    auto root = std::make_unique<SchedScope>();
    root->id = kWSRootScopeId;
    scope_stack_.push_back(root.get());
    scopes.push_back(std::move(root));
    this->Visit(body);
    return ok_;
  }

private:
  void ChargeConditions(std::vector<TensorVar> *reads,
                        std::vector<Var> *read_vars) {
    for (const Constr &constr : constr_stack_) {
      if (constr.kind == Constr::kConstr && !constr.is_assume &&
          constr.value.has_value()) {
        CollectAccess(Evaluate(constr.value.value()), reads, nullptr, read_vars,
                      nullptr);
      }
    }
  }

  void MakeOp(const String &id, const Stmt &stmt) {
    ICHECK(op_ids_.insert(id).second)
        << "two statements carry ws op id '" << id << "'";
    auto op = std::make_unique<SchedOp>();
    op->id = id;
    op->parent = scope_stack_.back();
    op->is_bind = stmt.as<BindObj>() != nullptr;
    op->guarded = if_depth_ > 0;
    if (const auto *eval = stmt.as<EvaluateObj>()) {
      if (const auto *call = eval->value.as<CallObj>()) {
        op->tile_op = ParseOperator(GetRef<Call>(call));
      }
    }
    op->kind = ClassifyStmt(stmt, target_);
    CollectAccess(stmt, &op->reads, &op->writes, &op->read_vars,
                  &op->write_vars);
    ChargeConditions(&op->reads, &op->read_vars);
    scope_stack_.back()->entries.push_back(op.get());
    ops.push_back(std::move(op));
  }

  SchedScope *OpenScope(const String &id) {
    auto scope = std::make_unique<SchedScope>();
    SchedScope *child = scope.get();
    child->id = id;
    child->parent = scope_stack_.back();
    scope_stack_.back()->entries.push_back(child);
    scopes.push_back(std::move(scope));
    scope_stack_.push_back(child);
    return child;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
    if (!ok_) {
      return std::nullopt;
    }
    if (op->else_case.has_value()) {
      LOG(WARNING) << "AutoWarpSpecialization skipped: if-else branches are "
                      "not supported";
      ok_ = false;
      return std::nullopt;
    }
    ++if_depth_;
    auto intr = ConstrVisitor::Visit_(op);
    --if_depth_;
    return intr;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    if (!ok_) {
      return std::nullopt;
    }
    auto id = op->annotations.Get(kWSOpIdKey);
    ICHECK(id.has_value())
        << "AutoWarpSpecialization normalized loop is missing " << kWSOpIdKey;
    if (op->kind != ForKind::kDefault && op->kind != ForKind::kUnrolled) {
      MakeOp(ExtractOpId(id.value()), GetRef<For>(op));
      return std::nullopt;
    }
    SchedScope *child = OpenScope(ExtractOpId(id.value()));
    child->loop = GetRef<For>(op);
    CollectAccess(Evaluate(op->begin), &child->reads, nullptr,
                  &child->read_vars, nullptr);
    CollectAccess(Evaluate(op->end), &child->reads, nullptr, &child->read_vars,
                  nullptr);
    CollectAccess(Evaluate(op->step), &child->reads, nullptr, &child->read_vars,
                  nullptr);
    ChargeConditions(&child->reads, &child->read_vars);
    auto intr = ConstrVisitor::Visit_(op);
    scope_stack_.pop_back();
    return intr;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (!ok_) {
      return std::nullopt;
    }
    if (IsWSOpRegion(op)) {
      String id = GetWSOpId(op);
      if (auto wl_opt = MatchSingleWhile(op->body)) {
        While wl = wl_opt.value();
        SchedScope *child = OpenScope(id);
        child->while_loop = wl;
        CollectAccess(Evaluate(wl->condition), &child->reads, nullptr,
                      &child->read_vars, nullptr);
        ChargeConditions(&child->reads, &child->read_vars);
        auto intr = ConstrVisitor::Visit_(wl.get());
        scope_stack_.pop_back();
        return intr;
      }
      Stmt inner = op->body->size() == 1U ? op->body[0] : Stmt(op->body);
      MakeOp(id, inner);
      return std::nullopt;
    }
    if (op->attrs.defined() && op->attrs->dict.count(kWSPipelineDepthKey)) {
      auto gmap =
          op->attrs->dict.at(kWSPipelineDepthKey).try_cast<Map<Any, Any>>();
      ICHECK(gmap.has_value())
          << "T.annotate_ws_pipeline_depth must carry a map";
      for (const auto &[key, val] : gmap.value()) {
        auto var = key.try_cast<Var>();
        std::optional<int64_t> depth;
        if (const auto *imm = val.as<IntImmObj>()) {
          depth = IntImmVal(imm);
        } else if (auto i = val.try_cast<int64_t>()) {
          depth = *i;
        }
        ICHECK(var.has_value() && depth.has_value() && *depth >= 1)
            << "T.annotate_ws_pipeline_depth entries must map a tensor to a "
               "positive depth";
        scope_stack_.back()->pipeline_depth[var.value()] = *depth;
      }
    }
    return ConstrVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (!ok_) {
      return std::nullopt;
    }
    if (const auto *call = op->value.as<CallObj>()) {
      auto annos = GetCallAnnotations(call);
      if (auto id = annos.Get(kWSOpIdKey)) {
        MakeOp(ExtractOpId(id.value()), GetRef<Stmt>(op));
        return std::nullopt;
      }
    }
    LOG(FATAL) << "AutoWarpSpecialization: Evaluate carries no ws op id";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    (void)op;
    LOG(FATAL) << "AutoWarpSpecialization: TensorStore carries no ws op id";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (IsPipelineDeclarationStmt(GetRef<Stmt>(op))) {
      return std::nullopt;
    }
    LOG(FATAL) << "AutoWarpSpecialization: Bind carries no ws op id";
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const WhileObj *op) final {
    (void)op;
    LOG(FATAL) << "AutoWarpSpecialization: while loop carries no ws op id";
    return std::nullopt;
  }

  Target target_;
  bool ok_ = true;
  int if_depth_ = 0;
  std::vector<SchedScope *> scope_stack_;
  std::set<String> op_ids_;
};

Array<TensorVar> CollectRootAllocBuffers(const SeqStmt &body) {
  Array<TensorVar> allocs;
  for (const Stmt &stmt : body->seq) {
    if (const auto *bind = stmt.as<BindObj>()) {
      if (const auto *call = bind->value.as<CallObj>()) {
        if (call->op.same_as(tirx::alloc_tensor_op())) {
          if (auto tv = bind->var.as<TensorVar>()) {
            allocs.push_back(tv.value());
          }
        }
      }
    }
  }
  return allocs;
}

class RoleBasedScheduler {
public:
  RoleBasedScheduler(Target target, int worker_threads)
      : target_(std::move(target)), worker_threads_(worker_threads) {}

  Optional<WSSchedule> Run(const RegionStmt &root_region, const SeqStmt &body) {
    if (!TargetHasBulkCopy(target_)) {
      LOG(WARNING)
          << "AutoWarpSpecialization skipped: target has no bulk-copy (TMA) "
             "support";
      return std::nullopt;
    }
    if (worker_threads_ % 128 != 0) {
      LOG(WARNING) << "AutoWarpSpecialization skipped: worker threads must be "
                      "a multiple "
                      "of 128 so issuer warps start a fresh warpgroup";
      return std::nullopt;
    }
    CollectAnnotatedLayouts(root_region, layout_map_);
    annotated_min_blocks_ = AnnotatedMinBlocksPerSM(root_region, body);
    alloc_buffers_ = CollectRootAllocBuffers(body);
    if (!BuildStructure(body) || !ClassifyOps()) {
      return std::nullopt;
    }
    IndexBufferUses();
    if (!PlaceSlices()) {
      return std::nullopt;
    }
    for (const auto &op : ops_) {
      for (SchedScope *s = op->parent; s != nullptr; s = s->parent) {
        s->roles.Add(op->roles);
      }
    }
    if (!BuildPipelines()) {
      return std::nullopt;
    }
    if (pipelines_.empty()) {
      LOG(WARNING)
          << "AutoWarpSpecialization skipped: no cross-role on-chip handoff to "
             "pipeline";
      return std::nullopt;
    }
    return Emit();
  }

private:
  bool BuildStructure(const SeqStmt &body) {
    auto builder = ffi::make_object<StructureBuilder>(target_);
    if (!builder->Build(body)) {
      return false;
    }
    ops_ = std::move(builder->ops);
    scopes_ = std::move(builder->scopes);
    root_ = scopes_.front().get();
    return true;
  }

  bool TmaSharedLayoutCompatible(const SchedOp &op, bool store) const {
    const auto *copy = op.tile_op.as<CopyNode>();
    if (copy == nullptr) {
      return true;
    }
    const TensorVar &shared = store ? copy->src : copy->dst;
    auto it = layout_map_.find(shared);
    if (it == layout_map_.end()) {
      return true;
    }
    const auto &[buffer, layout] = it->second;
    return layout.defined() && IsTmaCompatibleLayout(layout, buffer);
  }

  bool ClassifyOps() {
    for (const auto &op_ptr : ops_) {
      SchedOp &op = *op_ptr;
      switch (op.kind) {
      case TileStmtKind::kTmaProducer:
        if (const auto *copy = op.tile_op.as<CopyNode>()) {
          if (copy->annotations.count("cluster_mask")) {
            auto mask_val =
                TryGetIntAnnotation(copy->annotations, "cluster_mask");
            if (!mask_val.has_value() || *mask_val != 0) {
              LOG(WARNING) << "AutoWarpSpecialization skipped: op '" << op.id
                           << "' is a cluster multicast copy";
              return false;
            }
          }
        }
        op.roles = RoleMask::Of(TmaSharedLayoutCompatible(op, /*store=*/false)
                                    ? Role::kLoad
                                    : Role::kWorker);
        continue;
      case TileStmtKind::kCpAsyncProducer:
        op.roles = RoleMask::Of(Role::kLoad);
        continue;
      case TileStmtKind::kCpAsyncRaw:
        LOG(WARNING) << "AutoWarpSpecialization skipped: op '" << op.id
                     << "': raw cp.async statements carry their own "
                        "thread-local completion protocol";
        return false;
      case TileStmtKind::kSimtProducer:
        op.roles = RoleMask::Of(Role::kWorker);
        continue;
      case TileStmtKind::kTmaStore:
        op.roles = RoleMask::Of(TmaSharedLayoutCompatible(op, /*store=*/true)
                                    ? Role::kStore
                                    : Role::kWorker);
        continue;
      case TileStmtKind::kTcgen05Mma:
        op.roles = RoleMask::Of(Role::kMma);
        continue;
      case TileStmtKind::kConsumer:
        break;
      }

      if (op.tile_op.defined()) {
        if (auto gemm = GetGemmInfo(op.tile_op)) {
          if (gemm->wg_wait != 0) {
            LOG(WARNING) << "AutoWarpSpecialization skipped: op '" << op.id
                         << "': gemm with wg_wait != 0 completes "
                            "asynchronously; delayed wgmma waits are not "
                            "supported yet";
            return false;
          }
        }
        op.roles = RoleMask::Of(Role::kWorker);
        continue;
      }

      bool private_writes = true;
      for (const TensorVar &buffer : op.writes) {
        private_writes = private_writes && IsPrivateBuffer(buffer);
      }
      bool duplicable_reads = true;
      for (const TensorVar &buffer : op.reads) {
        duplicable_reads =
            duplicable_reads &&
            (IsPrivateBuffer(buffer) || (op.is_bind && IsGlobalBuffer(buffer)));
      }
      if (private_writes && duplicable_reads) {
        op.roleless = true;
      } else {
        op.roles = RoleMask::Of(Role::kWorker);
      }
    }
    return true;
  }

  bool PlaceSlices() {
    std::unordered_map<Var, SchedOp *, ObjectPtrHash, ObjectPtrEqual> bind_def;
    for (const auto &op : ops_) {
      for (const Var &var : op->write_vars) {
        bind_def.emplace(var, op.get());
      }
    }

    auto slice = [&](Role role, const std::vector<SchedOp *> &seeds) {
      std::vector<SchedOp *> queue;
      for (SchedOp *op : seeds) {
        op->roles.Add(role);
        queue.push_back(op);
      }
      auto enqueue = [&](SchedOp *def, const String &user) {
        if (def->roles.Contains(role)) {
          return true;
        }
        if (!def->roleless) {
          LOG(WARNING) << "AutoWarpSpecialization skipped: '" << user
                       << "' needs op '" << def->id << "' in role "
                       << RoleName(role) << ", but that op is fixed to role "
                       << RoleName(RoleOf(*def));
          return false;
        }
        def->roles.Add(role);
        queue.push_back(def);
        return true;
      };
      auto enqueue_reads = [&](const std::vector<TensorVar> &reads,
                               const std::vector<Var> &read_vars,
                               const SchedOp *self, const String &user) {
        for (const Var &var : read_vars) {
          auto it = bind_def.find(var);
          if (it != bind_def.end() && it->second != self &&
              !enqueue(it->second, user)) {
            return false;
          }
        }
        for (const TensorVar &buffer : reads) {
          if (!IsPrivateBuffer(buffer)) {
            continue;
          }
          auto it = buffer_uses_.find(buffer);
          if (it == buffer_uses_.end()) {
            continue;
          }
          for (SchedOp *writer : it->second.writers) {
            if (writer != self && !enqueue(writer, user)) {
              return false;
            }
          }
        }
        return true;
      };
      std::unordered_set<const SchedScope *> entered;
      while (!queue.empty()) {
        SchedOp *op = queue.back();
        queue.pop_back();
        for (SchedScope *s = op->parent; s != nullptr && !entered.count(s);
             s = s->parent) {
          entered.insert(s);
          if (!enqueue_reads(s->reads, s->read_vars, /*self=*/nullptr, s->id)) {
            return false;
          }
        }
        if (!enqueue_reads(op->reads, op->read_vars, op, op->id)) {
          return false;
        }
      }
      return true;
    };

    for (Role role : kAllRoles) {
      std::vector<SchedOp *> seeds;
      for (const auto &op : ops_) {
        if (!op->roleless && op->roles == RoleMask::Of(role)) {
          seeds.push_back(op.get());
        }
      }
      if (!seeds.empty() && !slice(role, seeds)) {
        return false;
      }
    }

    RoleMask active;
    for (const auto &op : ops_) {
      active.Add(op->roles);
    }
    if (active.Empty()) {
      LOG(WARNING)
          << "AutoWarpSpecialization skipped: kernel has no schedulable work";
      return false;
    }
    std::vector<SchedOp *> leftovers;
    for (const auto &op : ops_) {
      if (op->roles.Empty()) {
        leftovers.push_back(op.get());
      }
    }
    for (Role role : kAllRoles) {
      if (leftovers.empty()) {
        break;
      }
      if (active.Contains(role) && !slice(role, leftovers)) {
        return false;
      }
    }
    return true;
  }

  struct BufferUses {
    std::vector<SchedOp *> touches;
    std::vector<SchedOp *> writers;
    std::vector<SchedOp *> readers;
  };

  void IndexBufferUses() {
    auto touch = [&](const TensorVar &buffer, SchedOp *op) -> BufferUses & {
      BufferUses &uses = buffer_uses_[buffer];
      if (uses.touches.empty() || uses.touches.back() != op) {
        uses.touches.push_back(op);
      }
      return uses;
    };
    for (const auto &op : ops_) {
      for (const TensorVar &buffer : op->reads) {
        touch(buffer, op.get()).readers.push_back(op.get());
      }
      for (const TensorVar &buffer : op->writes) {
        touch(buffer, op.get()).writers.push_back(op.get());
      }
    }
  }

  struct StorageResolution {
    TensorVar allocation{UnsafeInit{}};
    std::vector<Pipeline> pipelines;
    bool failed{false};
  };

  void ResolveOwnership(std::vector<StorageResolution> *resolutions,
                        SchedScope &scope) const {
    for (SchedOp *entry : scope.entries) {
      if (SchedScope *child = entry->AsScope()) {
        ResolveOwnership(resolutions, *child);
      }
    }

    for (size_t k = 0; k < resolutions->size(); ++k) {
      StorageResolution &resolution = (*resolutions)[k];
      if (resolution.failed) {
        continue;
      }
      std::vector<int> pos;
      for (int e = 0; e < static_cast<int>(scope.entries.size()); ++e) {
        if (scope.entries[e]->ownership[k].has_value()) {
          pos.push_back(e);
        }
      }
      if (pos.empty()) {
        continue;
      }
      auto own = [&](int e) -> const Ownership & {
        return *scope.entries[e]->ownership[k];
      };
      Ownership level{own(pos.front()).initial, own(pos.back()).final};
      if (pos.size() == 1U) {
        scope.ownership[k] = level;
        continue;
      }
      size_t m = pos.size();
      bool moves = false;
      for (size_t i = 0; i < m; ++i) {
        moves = moves || own(pos[i]).final != own(pos[(i + 1) % m]).initial;
      }
      if (!moves) {
        scope.ownership[k] = level;
        continue;
      }

      Role producer, consumer;
      {
        size_t i = 1;
        while (i < m && own(pos[i - 1]).final == own(pos[i]).initial) {
          ++i;
        }
        producer = i < m ? own(pos[i - 1]).final : own(pos.front()).initial;
        consumer = i < m ? own(pos[i]).initial : own(pos.back()).final;
      }
      bool two_roles = true;
      for (size_t i = 0; i < m; ++i) {
        for (Role role : {own(pos[i]).initial, own(pos[i]).final}) {
          two_roles = two_roles && (role == producer || role == consumer);
        }
      }
      if (!two_roles) {
        LOG(WARNING) << "AutoWarpSpecialization skipped: storage '"
                     << resolution.allocation->name
                     << "' is handed between more than two roles in scope '"
                     << scope.id << "'";
        resolution.failed = true;
        continue;
      }

      Pipeline pipeline;
      pipeline.allocation = resolution.allocation;
      pipeline.scope = &scope;
      pipeline.producer = producer;
      pipeline.consumer = consumer;
      pipeline.opens[pos[0]].push_back(WSSyncKind::ProducerAcquire());

      bool ok = true;
      bool handoff = true;
      const char *reason = nullptr;
      for (size_t i = 0; ok && i < m; ++i) {
        const Ownership &o = own(pos[i]);
        if (i > 0 && own(pos[i - 1]).final != o.initial) {
          Role giver = handoff ? producer : consumer;
          if (own(pos[i - 1]).final != giver ||
              (!handoff && own(pos[i - 1]).initial != consumer)) {
            reason = "ownership transfers do not alternate between one "
                     "producer and one consumer";
            ok = false;
            break;
          }
          pipeline.closes[pos[i - 1] + 1].push_back(
              handoff ? WSSyncKind::ProducerCommit()
                      : WSSyncKind::ConsumerRelease());
          pipeline.opens[pos[i]].push_back(handoff
                                               ? WSSyncKind::ConsumerWait()
                                               : WSSyncKind::ProducerAcquire());
          handoff = !handoff;
        }
        if (o.initial == o.final) {
          if (o.initial == consumer && handoff) {
            reason = "the consumer touches the storage before the "
                     "producer's handoff";
            ok = false;
          }
          continue;
        }
        if (!handoff) {
          reason = "ownership moves inside the consumer's span";
          ok = false;
          break;
        }
        if (o.final == consumer) {
          pipeline.closes[pos[i] + 1].push_back(WSSyncKind::ProducerCommit());
          if (i + 1 < m) {
            pipeline.opens[pos[i + 1]].push_back(WSSyncKind::ConsumerWait());
          } else {
            pipeline.closes[pos[m - 1] + 1].push_back(
                WSSyncKind::ConsumerWait());
          }
          handoff = false;
        }
      }
      if (ok && handoff) {
        reason = "the body ends in the producer's span";
        ok = false;
      }
      if (!ok) {
        LOG(WARNING) << "AutoWarpSpecialization skipped: storage '"
                     << resolution.allocation->name << "' in scope '"
                     << scope.id << "': " << reason;
        resolution.failed = true;
        continue;
      }
      pipeline.closes[pos[m - 1] + 1].push_back(WSSyncKind::ConsumerRelease());

      scope.ownership[k] = level;
      resolution.pipelines.push_back(std::move(pipeline));
    }
  }

  bool FinalizePipeline(Pipeline *pipeline,
                        const SchedScope *inner_scope) const {
    bool loop_carried = false;
    bool guarded_writer = false;
    std::optional<int64_t> annotated;
    if (auto vit = pipeline->scope->pipeline_depth.find(pipeline->allocation);
        vit != pipeline->scope->pipeline_depth.end()) {
      annotated = vit->second;
    }
    const BufferUses &uses = buffer_uses_.at(pipeline->allocation);
    for (const SchedOp *op : uses.writers) {
      if (!op->parent->IsNestedIn(pipeline->scope)) {
        guarded_writer = guarded_writer || op->guarded;
        continue;
      }
      loop_carried = loop_carried || RoleOf(*op) == pipeline->consumer;
      if (!(inner_scope && op->parent->IsNestedIn(inner_scope))) {
        guarded_writer = guarded_writer || op->guarded;
      }
    }
    for (const SchedOp *op : uses.readers) {
      if (op->parent->IsNestedIn(pipeline->scope)) {
        loop_carried = loop_carried || RoleOf(*op) == pipeline->producer;
      }
    }
    if (annotated) {
      pipeline->depth = static_cast<int>(*annotated);
    } else if (!loop_carried) {
      pipeline->depth = ScopeStages(pipeline->scope->loop);
    }
    if (guarded_writer && pipeline->depth > 1) {
      LOG(WARNING) << "AutoWarpSpecialization skipped: storage '"
                   << pipeline->name
                   << "' is written under a guard and would be "
                   << pipeline->depth
                   << "-way versioned; a skipped write would expose a "
                      "stale version instead of the previous value";
      return false;
    }
    return true;
  }

  bool FinalizeResolution(StorageResolution *resolution) {
    for (size_t i = 0; i < resolution->pipelines.size(); ++i) {
      Pipeline &pipeline = resolution->pipelines[i];
      std::string storage(resolution->allocation->name);
      pipeline.name =
          i == 0 ? storage : storage + "_" + ScopeName(pipeline.scope);
      const SchedScope *inner_scope =
          i == 0 ? nullptr : resolution->pipelines[i - 1].scope;
      if (!FinalizePipeline(&pipeline, inner_scope)) {
        return false;
      }
      pipelines_.push_back(std::move(pipeline));
    }
    return true;
  }

  bool BuildPipelines() {
    for (const auto &writer : ops_) {
      for (const TensorVar &buffer : writer->writes) {
        if (!IsGlobalBuffer(buffer)) {
          continue;
        }
        RoleMask others;
        for (const SchedOp *op : buffer_uses_[buffer].touches) {
          others.Add(op->roles);
        }
        if (!writer->roles.ContainsAll(others)) {
          LOG(WARNING) << "AutoWarpSpecialization skipped: global buffer '"
                       << buffer->name << "' is written by op '" << writer->id
                       << "' and touched by another role";
          return false;
        }
      }
    }

    std::vector<StorageResolution> resolutions;
    for (const TensorVar &allocation : alloc_buffers_) {
      if (!IsPipelineBuffer(allocation)) {
        continue;
      }
      auto it = buffer_uses_.find(allocation);
      if (it == buffer_uses_.end() || it->second.writers.empty()) {
        continue;
      }
      RoleMask roles;
      for (const SchedOp *op : it->second.touches) {
        ICHECK_EQ(op->roles.Count(), 1)
            << "op '" << op->id << "' touches shared storage '"
            << allocation->name << "' but is placed by several roles";
        roles.Add(op->roles);
      }
      if (roles.Count() < 2) {
        continue;
      }
      StorageResolution resolution;
      resolution.allocation = allocation;
      resolutions.push_back(std::move(resolution));
    }
    if (resolutions.empty()) {
      return true;
    }

    for (const auto &op : ops_) {
      op->ownership.assign(resolutions.size(), std::nullopt);
    }
    for (const auto &scope : scopes_) {
      scope->ownership.assign(resolutions.size(), std::nullopt);
    }
    for (size_t k = 0; k < resolutions.size(); ++k) {
      const TensorVar &allocation = resolutions[k].allocation;
      for (SchedOp *op : buffer_uses_.at(allocation).touches) {
        Role role = RoleOf(*op);
        op->ownership[k] = Ownership{role, role};
      }
    }
    ResolveOwnership(&resolutions, *root_);
    for (StorageResolution &resolution : resolutions) {
      if (resolution.failed) {
        return false;
      }
      ICHECK(!resolution.pipelines.empty());
      if (!FinalizeResolution(&resolution)) {
        return false;
      }
    }
    std::set<std::string> names;
    for (Pipeline &pipeline : pipelines_) {
      std::string base(pipeline.name);
      for (int i = 2; !names.insert(std::string(pipeline.name)).second; ++i) {
        pipeline.name = base + "_" + std::to_string(i);
      }
    }
    return true;
  }

  struct RolePlan {
    Role role;
    int warp_lo;
    int warp_hi;
    int nreg;
  };

  bool HasCpAsyncLoad() const {
    for (const auto &op : ops_) {
      if (op->kind == TileStmtKind::kCpAsyncProducer &&
          op->PlacedIn(Role::kLoad)) {
        return true;
      }
    }
    return false;
  }

  int WorkerNreg(const std::vector<RolePlan> &plans, int num_warps,
                 int avg) const {
    int worker_warps = worker_threads_ / 32;
    if (worker_warps % 4 != 0 || num_warps == worker_warps) {
      return 0;
    }
    int budget = num_warps / 4 * avg;
    for (int wg = worker_warps / 4; wg < num_warps / 4; ++wg) {
      int nreg = kAuxiliaryRoleNumRegisters;
      for (const RolePlan &p : plans) {
        if (p.role != Role::kWorker && p.warp_lo < (wg + 1) * 4 &&
            wg * 4 < p.warp_hi) {
          nreg = std::max(nreg, p.nreg);
        }
      }
      budget -= nreg;
    }
    int nreg = budget / (worker_warps / 4) / 8 * 8;
    if (nreg < std::max(avg, 24) || nreg > 256) {
      return 0;
    }
    return nreg;
  }

  int EstimateBlocksPerSM(int num_threads) const {
    if (annotated_min_blocks_ > 0) {
      return annotated_min_blocks_;
    }
    int64_t smem_bytes = 0;
    int64_t tmem_bytes = 0;
    for (const TensorVar &buf : alloc_buffers_) {
      if (!IsPipelineBuffer(buf)) {
        continue;
      }
      int64_t bytes = (buf.dtype().bits() * buf.dtype().lanes() + 7) / 8;
      for (const PrimExpr &extent : buf.shape()) {
        auto imm = AsConstInt(extent);
        if (!imm.has_value()) {
          return 1;
        }
        bytes *= *imm;
      }
      int64_t versions = 1;
      for (const Pipeline &pipeline : pipelines_) {
        if (pipeline.allocation.same_as(buf)) {
          versions = std::max<int64_t>(versions, pipeline.depth);
        }
      }
      if (IsSharedBuffer(buf)) {
        smem_bytes += bytes * versions;
      } else {
        tmem_bytes += bytes * versions;
      }
    }
    int64_t blocks = std::min<int64_t>(kHeuristicBlocksPerSM,
                                       kMaxThreadsPerSM / num_threads);
    if (smem_bytes > 0) {
      blocks = std::min<int64_t>(blocks, kSmemBytesPerSM / smem_bytes);
    }
    if (tmem_bytes > 0) {
      blocks = std::min<int64_t>(blocks, kTmemBytesPerSM / tmem_bytes);
    }
    return static_cast<int>(std::max<int64_t>(1, blocks));
  }

  std::vector<RolePlan> PlanRoles(RoleMask active) const {
    int worker_warps = worker_threads_ / 32;
    std::vector<RolePlan> plans;
    int cursor = active.Contains(Role::kWorker) ? worker_warps : 0;
    for (Role role : kAllRoles) {
      if (!active.Contains(role)) {
        continue;
      }
      if (role == Role::kWorker) {
        plans.push_back({role, 0, worker_warps, 0});
        continue;
      }
      bool wide = role == Role::kLoad && HasCpAsyncLoad();
      plans.push_back(
          {role, cursor, cursor + (wide ? 4 : 1),
           wide ? kCpAsyncLoadNumRegisters : kAuxiliaryRoleNumRegisters});
      cursor = plans.back().warp_hi;
    }
    int num_warps = (cursor + 3) / 4 * 4;
    int num_threads = num_warps * 32;
    int avg = 65536 / (EstimateBlocksPerSM(num_threads) * num_threads) / 8 * 8;
    int worker_nreg = 0;
    for (RolePlan &p : plans) {
      if (p.role == Role::kWorker) {
        p.nreg = worker_nreg = WorkerNreg(plans, num_warps, avg);
      }
    }
    if (worker_nreg == 0) {
      for (RolePlan &p : plans) {
        p.nreg = 0;
      }
    }
    return plans;
  }

  Optional<WSSchedule> Emit() const {
    RoleMask active;
    for (const auto &op : ops_) {
      active.Add(op->roles);
    }

    std::vector<RolePlan> plans = PlanRoles(active);
    int num_warps = 0;
    for (const RolePlan &p : plans) {
      num_warps = std::max(num_warps, p.warp_hi);
    }
    num_warps = (num_warps + 3) / 4 * 4;
    int max_threads = static_cast<int>(
        target_->GetAttr<int64_t>("max_num_threads").value_or(1024));
    if (num_warps * 32 > max_threads) {
      LOG(WARNING) << "AutoWarpSpecialization skipped: " << num_warps
                   << " warps exceed the target's " << max_threads
                   << "-thread block limit";
      return std::nullopt;
    }

    Array<WSRole> roles;
    for (const RolePlan &p : plans) {
      roles.push_back(WSRole(RoleName(p.role), p.warp_lo, p.warp_hi, p.nreg));
    }

    Array<WSPipeline> ws_pipelines;
    for (const Pipeline &pipeline : pipelines_) {
      ws_pipelines.push_back(WSPipeline(pipeline.name,
                                        Array<TensorVar>{pipeline.allocation},
                                        pipeline.depth));
    }

    Array<WSScope> scopes;
    for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
      scopes.push_back(EmitScope(**it, active));
    }

    return WSSchedule(num_warps, roles, ws_pipelines, scopes);
  }

  static Role SyncRole(const Pipeline &pipeline, const WSSyncKind &kind) {
    return kind.IsProducerAcquire() || kind.IsProducerCommit()
               ? pipeline.producer
               : pipeline.consumer;
  }

  WSScope EmitScope(const SchedScope &scope, RoleMask active) const {
    int num_entries = static_cast<int>(scope.entries.size());
    Map<String, Array<WSInstr>> bodies;
    for (Role role : kAllRoles) {
      if (!active.Contains(role)) {
        continue;
      }
      std::vector<char> mine(num_entries, 0);
      int count = 0;
      for (int e = 0; e < num_entries; ++e) {
        mine[e] = scope.entries[e]->PlacedIn(role) ? 1 : 0;
        count += mine[e];
      }
      if (count == 0) {
        continue;
      }

      Array<WSInstr> body;
      auto append = [&](int boundary, bool close) {
        for (const Pipeline &pipeline : pipelines_) {
          if (pipeline.scope != &scope) {
            continue;
          }
          const auto &at = close ? pipeline.closes : pipeline.opens;
          auto it = at.find(boundary);
          if (it == at.end()) {
            continue;
          }
          for (const WSSyncKind &kind : it->second) {
            if (SyncRole(pipeline, kind) == role) {
              body.push_back(WSSync(kind, pipeline.name, /*stage=*/0));
            }
          }
        }
      };
      for (int b = 0; b <= num_entries; ++b) {
        append(b, /*close=*/true);
        append(b, /*close=*/false);
        if (b < num_entries && mine[b]) {
          body.push_back(WSOpRef(scope.entries[b]->id));
        }
      }
      bodies.Set(RoleName(role), body);
    }
    return WSScope(scope.id, bodies);
  }

  Target target_;
  int worker_threads_;
  int annotated_min_blocks_ = 0;
  Array<TensorVar> alloc_buffers_;
  BufferLayoutMap layout_map_;
  std::vector<std::unique_ptr<SchedOp>> ops_;
  std::vector<std::unique_ptr<SchedScope>> scopes_;
  SchedScope *root_ = nullptr;
  std::unordered_map<Var, BufferUses, ObjectPtrHash, ObjectPtrEqual>
      buffer_uses_;
  std::vector<Pipeline> pipelines_;
};

} // namespace

ffi::Optional<WSSchedule> RoleBasedSchedule(const RegionStmt &root_region,
                                            const SeqStmt &body,
                                            int worker_threads,
                                            const Target &target) {
  return RoleBasedScheduler(target, worker_threads).Run(root_region, body);
}

} // namespace cuda
} // namespace tl
} // namespace tvm
