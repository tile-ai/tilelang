/*!
 * \file lower_shared_tmem.cc
 * \brief Convert shared.tmem tensors to plain shared + ptx init, and do
 *        coordinate translation (from logical address to physical address).
 */
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "layout/layout.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

Optional<Var> ExtractTmemVar(const Expr &expr) {
  if (auto v = expr.as<Var>()) {
    return v.value();
  }
  if (const auto *call = expr.as<CallObj>()) {
    if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
         call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op()) ||
         call->op.same_as(tirx::reinterpret_op())) &&
        !call->args.empty()) {
      return ExtractTmemVar(call->args[0]);
    }
  }
  return std::nullopt;
}

/*!
 * \brief Collect TMEM tensors explicitly deallocated on fallthrough paths.
 */
std::pair<VarSet, bool> CollectFallthroughDeallocs(const Stmt &stmt) {
  if (!stmt.defined()) {
    return {{}, true};
  }

  if (stmt.as<BindObj>()) {
    return {{}, true};
  }
  if (const auto *n = stmt.as<RegionStmtObj>()) {
    return CollectFallthroughDeallocs(n->body);
  }
  if (const auto *n = stmt.as<ForObj>()) {
    return CollectFallthroughDeallocs(n->body);
  }

  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    VarSet deallocs;
    for (const Stmt &child : seq->seq) {
      auto [d, ft] = CollectFallthroughDeallocs(child);
      if (!ft) {
        return {{}, false};
      }
      deallocs.insert(d.begin(), d.end());
    }
    return {std::move(deallocs), true};
  }

  if (const auto *iff = stmt.as<IfObj>()) {
    auto [then_d, then_ft] = CollectFallthroughDeallocs(iff->then_case);
    auto [else_d, else_ft] =
        iff->else_case.has_value()
            ? CollectFallthroughDeallocs(iff->else_case.value())
            : std::pair<VarSet, bool>{{}, true};
    VarSet deallocs;
    if (then_ft) {
      deallocs.insert(then_d.begin(), then_d.end());
    }
    if (else_ft) {
      deallocs.insert(else_d.begin(), else_d.end());
    }
    return {std::move(deallocs), then_ft || else_ft};
  }

  if (const auto *eval = stmt.as<EvaluateObj>()) {
    if (const auto *call = eval->value.as<CallObj>()) {
      if (call->op.same_as(tl::deallocate_tmem())) {
        ICHECK_EQ(call->args.size(), 1U);
        Optional<Var> buf = ExtractTmemVar(call->args[0]);
        ICHECK(buf.has_value())
            << "tl.deallocate_tmem expects a tensor var or tensor_data_ptr";
        return {{buf.value()}, true};
      }
      if (call->op.same_as(tirx::gpu_thread_return_op())) {
        return {{}, false};
      }
    }
  }

  return {{}, true};
}

VarSet CollectExplicitDeallocs(const Stmt &stmt) {
  VarSet deallocs;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (!call->op.same_as(tl::deallocate_tmem())) {
          return ffi::WalkResult::Advance();
        }
        ICHECK_EQ(call->args.size(), 1U);
        Optional<Var> buf = ExtractTmemVar(call->args[0]);
        ICHECK(buf.has_value())
            << "tl.deallocate_tmem expects a tensor var or tensor_data_ptr";
        deallocs.insert(buf.value());
        return ffi::WalkResult::Advance();
      });
  return deallocs;
}

static constexpr int kTmemNumDatapaths = 128;
static constexpr int kTmemNumColumns = 512;
static constexpr int kTmemMinAllocColumns = 32;
static constexpr int kTmemScaleFactorAlignment = 4;

int TmemAllocationSize(int num_cols) {
  int num_cols_allocated = kTmemMinAllocColumns;
  for (; num_cols_allocated < num_cols; num_cols_allocated *= 2) {
  }
  return num_cols_allocated;
}

int TmemSubAllocationAlignment(int num_cols) {
  return num_cols >= kTmemMinAllocColumns ? kTmemMinAllocColumns
                                          : kTmemScaleFactorAlignment;
}

struct TmemPlacement {
  int arena_index = -1;
  int col_offset = 0;
};

struct TmemArena {
  std::vector<int> members;
  int num_cols_used = 0;
  int num_cols_allocated = 0;
  bool open = true;
};

std::pair<std::vector<TmemArena>, std::vector<TmemPlacement>>
PlanTmemArenas(const std::vector<int> &num_cols,
               const std::vector<bool> &packable) {
  ICHECK_EQ(num_cols.size(), packable.size());

  std::vector<int> order(num_cols.size());
  for (size_t i = 0; i < order.size(); ++i) {
    order[i] = static_cast<int>(i);
  }
  std::stable_sort(order.begin(), order.end(), [&](int lhs, int rhs) {
    return num_cols[lhs] > num_cols[rhs];
  });

  std::vector<TmemArena> arenas;
  std::vector<TmemPlacement> placements(num_cols.size());

  for (int i : order) {
    int alignment = TmemSubAllocationAlignment(num_cols[i]);
    int best_arena = -1;
    int best_offset = 0;
    int best_delta = TmemAllocationSize(num_cols[i]);
    if (packable[i]) {
      for (size_t a = 0; a < arenas.size(); ++a) {
        if (!arenas[a].open) {
          continue;
        }
        int offset =
            (arenas[a].num_cols_used + alignment - 1) / alignment * alignment;
        if (offset + num_cols[i] > kTmemNumColumns) {
          continue;
        }
        int delta = TmemAllocationSize(offset + num_cols[i]) -
                    arenas[a].num_cols_allocated;
        if (delta < best_delta) {
          best_delta = delta;
          best_arena = static_cast<int>(a);
          best_offset = offset;
        }
      }
    }
    if (best_arena < 0) {
      TmemArena arena;
      arena.open = packable[i];
      arenas.push_back(arena);
      best_arena = static_cast<int>(arenas.size()) - 1;
      best_offset = 0;
    }
    TmemArena &arena = arenas[best_arena];
    arena.members.push_back(i);
    arena.num_cols_used = best_offset + num_cols[i];
    arena.num_cols_allocated = TmemAllocationSize(arena.num_cols_used);
    placements[i] = TmemPlacement{best_arena, best_offset};
  }
  return {std::move(arenas), std::move(placements)};
}

Expr MakeArenaAccessPtr(const TensorVar &arena_buffer) {
  return Call(arena_buffer.ty()->DataPtrType(), tl::access_ptr(),
              {TensorLoad(arena_buffer, {IntImm::Int32(0)}), IntImm::Int32(1),
               IntImm::Int32(1)});
}

class SharedTmemRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit SharedTmemRewriter(Target target) : target_(std::move(target)) {}

  static SeqStmt Rewrite(const SeqStmt &body, Target target) {
    auto rewriter = ffi::make_object<SharedTmemRewriter>(std::move(target));
    return rewriter->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
  }

private:
  static int GetValueBitWidth(const PrimType &dtype) {
    int value_bits = dtype.bits() * dtype.lanes();
    ICHECK_GT(value_bits, 0) << "Invalid TMEM value dtype " << dtype;
    return value_bits;
  }

  static PrimExpr ValueColumnOffsetToB32Column(PrimExpr value_col,
                                               const PrimType &dtype) {
    AnalyzerContext analyzer;
    PrimType index_dtype = value_col.ty();
    PrimExpr value_bits = IntImm(index_dtype, GetValueBitWidth(dtype));
    PrimExpr bits_per_column = IntImm(index_dtype, 32);
    PrimExpr bit_offset = analyzer.Simplify(value_col * value_bits);
    ICHECK(analyzer.CanProveEqual(prim::FloorMod(bit_offset, bits_per_column),
                                  IntImm(index_dtype, 0)))
        << "TMEM address must start on a b32 column, but value-column offset "
        << value_col << " of dtype " << dtype << " has bit offset "
        << bit_offset;
    return analyzer.Simplify(prim::FloorDiv(bit_offset, bits_per_column));
  }

  static int GetNumB32ColsRequired(const TensorVar &buffer) {
    ICHECK_EQ(buffer.shape().size(), 2U);

    AnalyzerContext analyzer;
    int64_t num_rows_required =
        analyzer.ConstIntBound(buffer.shape()[0])->max_value;
    ICHECK(num_rows_required <= kTmemNumDatapaths)
        << "The number of rows required for tmem tensor " << buffer->name
        << " is " << num_rows_required << ", which exceeds the maximum of "
        << kTmemNumDatapaths << " rows";

    int64_t num_value_cols_required =
        analyzer.ConstIntBound(buffer.shape()[1])->max_value;
    int64_t num_cols_required =
        (num_value_cols_required * GetValueBitWidth(buffer.dtype()) + 31) / 32;
    ICHECK(num_cols_required <= kTmemNumColumns)
        << "The number of columns required for tmem tensor " << buffer->name
        << " is " << num_cols_required << ", which exceeds the maximum of "
        << kTmemNumColumns << " columns";
    return static_cast<int>(num_cols_required);
  }

  int GetArenaColOffset(const Var &buffer_var) const {
    auto it = tmem_col_offsets_.find(buffer_var);
    return it == tmem_col_offsets_.end() ? 0 : it->second;
  }

  static Optional<TensorVar> MatchTmemAllocBind(const Stmt &stmt) {
    const auto *bind = stmt.as<BindObj>();
    if (bind == nullptr) {
      return std::nullopt;
    }
    const auto *call = bind->value.as<CallObj>();
    if (call == nullptr || !call->op.same_as(tirx::alloc_tensor_op())) {
      return std::nullopt;
    }
    auto tv = bind->var.as<TensorVar>();
    if (!tv.has_value() || tv.value().scope().name() != "shared.tmem") {
      return std::nullopt;
    }
    return tv.value();
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
        !op->body_params.empty()) {
      if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
        if (tag_imm->value == "threadIdx.x") {
          ICHECK(AsConstInt(op->args[1].as_or_throw<PrimExpr>()).has_value());
          Optional<PrimVar> prev_thread = thread_var_;
          thread_var_ = op->body_params[0].as<PrimVar>();
          auto res = StmtExprMutator::Mutate_(op, inplace_mode);
          thread_var_ = std::move(prev_thread);
          return res;
        }
      }
    }

    if (op->attrs.defined() && op->attrs->dict.count(attr::kLayoutMap)) {
      if (auto lm = op->attrs->dict.at(attr::kLayoutMap).try_cast<LayoutMap>()) {
        layout_map_ = lm.value();
      }
    }

    // Collect TMEM allocations directly inside this region's sequence, in
    // declaration order.
    Array<TensorVar> tmem_buffers;
    int last_tmem_bind_idx = -1;
    const Array<Stmt> &seq = op->body->seq;
    for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
      if (auto tv = MatchTmemAllocBind(seq[i])) {
        if (!buffer_remap_.count(tv.value())) {
          tmem_buffers.push_back(tv.value());
          last_tmem_bind_idx = i;
        }
      }
    }

    if (tmem_buffers.empty()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    ICHECK(thread_var_.has_value()) << "thread_var_ is not defined";

    auto [fallthrough_deallocs, _] = CollectFallthroughDeallocs(op->body);
    VarSet explicit_deallocs = CollectExplicitDeallocs(op->body);

    Map<String, Any> tmem_call_ann;
    if (op->attrs.defined()) {
      if (auto use_2cta = TryGetBoolAnnotation(op->attrs->dict, "use_2cta")) {
        if (*use_2cta) {
          tmem_call_ann.Set("use_2cta", IntImm::Int32(1));
        }
      }
    }

    // 1. Plan the physical TMEM allocations.
    std::vector<int> num_cols_required;
    std::vector<bool> packable;
    num_cols_required.reserve(tmem_buffers.size());
    packable.reserve(tmem_buffers.size());
    for (const TensorVar &buffer : tmem_buffers) {
      num_cols_required.push_back(GetNumB32ColsRequired(buffer));
      packable.push_back(!explicit_deallocs.count(buffer));
    }
    auto [arenas, placements] = PlanTmemArenas(num_cols_required, packable);

    // 2. Create one shared uint32[1] word per physical arena.
    std::vector<TensorVar> arena_buffers;
    arena_buffers.reserve(arenas.size());
    for (const TmemArena &arena : arenas) {
      const TensorVar &base_buffer = tmem_buffers[arena.members.front()];
      TensorType arena_ty({IntImm::Int32(1)}, tmem_dtype_,
                          runtime::MemoryScope::Get("shared"),
                          base_buffer.ty()->data_alignment);
      TensorVar arena_buffer(base_buffer->name, std::move(arena_ty),
                             base_buffer->loc);
      arena_buffers.push_back(arena_buffer);
      for (int member : arena.members) {
        const TensorVar &buffer = tmem_buffers[member];
        buffer_remap_.Set(buffer, arena_buffer);
        tmem_col_offsets_[buffer] = placements[member].col_offset;
        tmem_num_cols_allocated_[buffer] = arena.num_cols_allocated;
        tmem_call_annotations_[buffer] = tmem_call_ann;
      }
    }

    // 3. Create one init & dealloc call per arena.
    std::vector<Stmt> init_mtmem_calls;
    std::vector<Stmt> dealloc_tmem_calls;
    int num_cols_total = 0;
    for (size_t i = 0; i < arenas.size(); ++i) {
      const TmemArena &arena = arenas[i];
      int num_cols_allocated = arena.num_cols_allocated;
      num_cols_total += num_cols_allocated;

      Expr arena_access = MakeArenaAccessPtr(arena_buffers[i]);
      Call alloc_call(PrimType::Void(), tl::ptx_init_tensor_memory(),
                      {arena_access, IntImm::Int32(num_cols_allocated)},
                      MakeCallAttrs(tmem_call_ann));
      init_mtmem_calls.push_back(Evaluate(std::move(alloc_call)));

      bool released_by_hand =
          arena.members.size() == 1 &&
          fallthrough_deallocs.count(tmem_buffers[arena.members.front()]);
      if (!released_by_hand) {
        Call dealloc_call(PrimType::Void(), tl::ptx_deallocate_tensor_memory(),
                          {arena_access, IntImm::Int32(num_cols_allocated)},
                          MakeCallAttrs(tmem_call_ann));
        dealloc_tmem_calls.push_back(Evaluate(std::move(dealloc_call)));
      }
    }

    if (explicit_deallocs.empty()) {
      ICHECK(num_cols_total <= kTmemNumColumns)
          << "This region allocates " << num_cols_total
          << " TMEM columns across " << arenas.size()
          << " tcgen05.alloc calls, but a CTA only has " << kTmemNumColumns
          << " columns; shrink the TMEM footprint or release a tensor earlier "
             "with T.deallocate_tmem";
    }

    // Allocate the widest arena first (PTX requirement).
    auto compare_by_num_cols_desc = [](const Stmt &a, const Stmt &b) {
      const auto *call_a = a.as<EvaluateObj>()->value.as<CallObj>();
      const auto *call_b = b.as<EvaluateObj>()->value.as<CallObj>();
      int64_t num_cols_a =
          AsConstInt(call_a->args[1].as_or_throw<PrimExpr>()).value();
      int64_t num_cols_b =
          AsConstInt(call_b->args[1].as_or_throw<PrimExpr>()).value();
      return num_cols_a > num_cols_b;
    };
    std::sort(init_mtmem_calls.begin(), init_mtmem_calls.end(),
              compare_by_num_cols_desc);

    ICHECK(target_.defined()) << "LowerSharedTmem requires a bound target";
    int warp_size = TargetCudaGetWarpSize(target_);
    PrimVar tx = thread_var_.value();
    PrimExpr warp_zero =
        prim::FloorDiv(tx, IntImm(tx.ty(), warp_size)) == MakeZero(tx.ty());

    // 4. Rebuild region body sequence:
    //    - Replace each TMEM Bind with its arena Bind (once per arena)
    //    - After the last TMEM Bind, insert init + shared sync
    //    - Mutate remaining statements (rewriting TMEM accesses/calls)
    //    - Append dealloc calls at end of region
    Array<Stmt> new_seq;
    std::unordered_set<const VarObj *> declared_arenas;
    for (int i = 0; i <= last_tmem_bind_idx; ++i) {
      if (auto tv = MatchTmemAllocBind(seq[i])) {
        auto it = buffer_remap_.find(tv.value());
        if (it != buffer_remap_.end()) {
          TensorVar arena_tv = (*it).second;
          if (declared_arenas.insert(arena_tv.get()).second) {
            new_seq.push_back(MakeAllocTensorStmt(arena_tv, {}, seq[i]->loc));
          }
          continue;
        }
      }
      new_seq.push_back(
          this->Mutate(seq[i], inplace_mode).ValueOrUnchanged(seq[i]));
    }

    new_seq.push_back(If(warp_zero, SeqStmt(Array<Stmt>(
                                        init_mtmem_calls.begin(),
                                        init_mtmem_calls.end()))));
    new_seq.push_back(Evaluate(Call(PrimType::Int(32),
                                    tirx::gpu_storage_sync_op(),
                                    {StringImm("shared")})));

    for (int i = last_tmem_bind_idx + 1; i < static_cast<int>(seq.size());
         ++i) {
      new_seq.push_back(
          this->Mutate(seq[i], inplace_mode).ValueOrUnchanged(seq[i]));
    }

    if (!dealloc_tmem_calls.empty()) {
      if (tmem_call_ann.count("use_2cta")) {
        new_seq.push_back(
            Evaluate(Call(PrimType::Void(), tl::cluster_sync(), {})));
      }
      new_seq.push_back(If(warp_zero, SeqStmt(Array<Stmt>(
                                          dealloc_tmem_calls.begin(),
                                          dealloc_tmem_calls.end()))));
    }

    Map<String, Any> new_attrs =
        op->attrs.defined() ? op->attrs->dict : Map<String, Any>();
    new_attrs.erase(attr::kLayoutMap);

    return RegionStmt(op->op, op->args, op->body_params,
                      DictAttrs(std::move(new_attrs)),
                      SeqStmt(std::move(new_seq), op->body->loc),
                      op->result_vars, op->loc);
  }

  static PrimExpr GetTmemOffset(const TensorVar &buffer,
                                const Array<PrimExpr> &indices) {
    ICHECK_EQ(indices.size(), 2U)
        << "TMEM address for " << buffer->name
        << " must be a (datapath, value-column) coordinate";
    PrimExpr row = indices[0];
    PrimExpr col = ValueColumnOffsetToB32Column(indices[1], buffer.dtype());
    if (col.ty() != row.ty()) {
      col = prim::cast(col, row.ty());
    }
    return prim::BitwiseOr(prim::LShift(row, MakeConst(row.ty(), 16)), col);
  }

  PrimExpr GetArenaTmemOffset(const TensorVar &buffer,
                              const Array<PrimExpr> &indices) const {
    PrimExpr offset = GetTmemOffset(buffer, indices);
    int col_offset = GetArenaColOffset(buffer);
    if (col_offset != 0) {
      offset = offset + IntImm(offset.ty(), col_offset);
    }
    if (offset.ty() != tmem_dtype_) {
      offset = prim::cast(offset, tmem_dtype_);
    }
    AnalyzerContext analyzer;
    return analyzer.Simplify(offset);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op,
                            InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::decl_tensor_op()) &&
        !call->args.empty()) {
      if (auto view_tv = op->var.as<TensorVar>()) {
        Optional<Var> base_var = ExtractTmemVar(call->args[0]);
        if (base_var.has_value()) {
          if (auto base_tv = base_var.value().as<TensorVar>()) {
            if (auto remap_it = buffer_remap_.find(base_tv.value());
                remap_it != buffer_remap_.end()) {
              buffer_remap_.Set(view_tv.value(), (*remap_it).second);
              tmem_col_offsets_[view_tv.value()] =
                  GetArenaColOffset(base_tv.value());
              if (auto num_cols_it =
                      tmem_num_cols_allocated_.find(base_tv.value());
                  num_cols_it != tmem_num_cols_allocated_.end()) {
                tmem_num_cols_allocated_[view_tv.value()] = num_cols_it->second;
              }
              if (auto ann_it = tmem_call_annotations_.find(base_tv.value());
                  ann_it != tmem_call_annotations_.end()) {
                tmem_call_annotations_[view_tv.value()] = ann_it->second;
              }
              return Evaluate(0, op->loc);
            }
          }
        }
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    if (auto tv = op->source.as<TensorVar>()) {
      auto it = buffer_remap_.find(tv.value());
      if (it != buffer_remap_.end()) {
        TensorVar arena_tv = (*it).second;
        Array<PrimExpr> mutated_indices;
        mutated_indices.reserve(op->indices.size());
        for (const PrimExpr &idx : op->indices) {
          mutated_indices.push_back(
              this->Mutate(idx, inplace_mode).ValueOrUnchanged(idx));
        }
        PrimExpr offset = GetArenaTmemOffset(tv.value(), mutated_indices);
        PrimExpr base_load = TensorLoad(arena_tv, {IntImm::Int32(0)}, op->loc);
        if (IsConstInt(offset, 0)) {
          return base_load;
        }
        return base_load + std::move(offset);
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      ICHECK(!IsTmemBuffer(tv.value()))
          << "We should never directly store data into tmem!";
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    if (op->op.same_as(tl::deallocate_tmem())) {
      ICHECK_EQ(op->args.size(), 1U);
      Optional<Var> buf_var = ExtractTmemVar(op->args[0]);
      ICHECK(buf_var.has_value());
      auto num_cols_it = tmem_num_cols_allocated_.find(buf_var.value());
      ICHECK(num_cols_it != tmem_num_cols_allocated_.end())
          << "tl.deallocate_tmem expects a TMEM tensor allocated in the same "
             "or an enclosing region";
      TensorVar old_tv = buf_var.value().as_or_throw<TensorVar>();
      auto remap_it = buffer_remap_.find(old_tv);
      ICHECK(remap_it != buffer_remap_.end())
          << "TMEM tensor for tl.deallocate_tmem has not been remapped";
      TensorVar new_tv = (*remap_it).second;
      Expr new_buffer_access = MakeArenaAccessPtr(new_tv);

      Map<String, Any> ann;
      auto ann_it = tmem_call_annotations_.find(buf_var.value());
      if (ann_it != tmem_call_annotations_.end()) {
        ann = ann_it->second;
      }
      return Call(PrimType::Void(), tl::ptx_deallocate_tensor_memory(),
                  {new_buffer_access, IntImm::Int32(num_cols_it->second)},
                  MakeCallAttrs(ann), {}, op->loc);
    }

    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3U);
      // Intercept BEFORE recursing so Mutate_(TensorLoadObj) does not rewrite
      // TensorLoad(tmem, ...) into TensorLoad(arena_tv, {0}) + offset.
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          if (auto remap_it = buffer_remap_.find(tv.value());
              remap_it != buffer_remap_.end()) {
            CheckAddressableWithoutColOffset(tv.value());
            TensorVar arena_tv = (*remap_it).second;
            Array<Expr> new_args = op->args;
            new_args.Set(0,
                         TensorLoad(arena_tv, {IntImm::Int32(0)}, load->loc));
            for (size_t i = 1; i < new_args.size(); ++i) {
              new_args.Set(
                  i, this->Mutate(new_args[i], inplace_mode)
                         .ValueOrUnchanged(new_args[i]));
            }
            return Call(arena_tv.ty()->DataPtrType(), op->op,
                        std::move(new_args), op->attrs, op->ty_args, op->loc);
          }
        }
      } else if (Optional<Var> buf_var = ExtractTmemVar(op->args[0])) {
        if (auto tv = buf_var.value().as<TensorVar>()) {
          if (auto remap_it = buffer_remap_.find(tv.value());
              remap_it != buffer_remap_.end()) {
            CheckAddressableWithoutColOffset(tv.value());
            TensorVar arena_tv = (*remap_it).second;
            Array<Expr> new_args = op->args;
            new_args.Set(0, arena_tv.data());
            for (size_t i = 1; i < new_args.size(); ++i) {
              new_args.Set(
                  i, this->Mutate(new_args[i], inplace_mode)
                         .ValueOrUnchanged(new_args[i]));
            }
            return Call(arena_tv.ty()->DataPtrType(), op->op,
                        std::move(new_args), op->attrs, op->ty_args, op->loc);
          }
        }
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (op->op.same_as(tirx::tensor_data_ptr_op()) && op->args.size() == 1U) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        if (auto remap_it = buffer_remap_.find(tv.value());
            remap_it != buffer_remap_.end()) {
          CheckAddressableWithoutColOffset(tv.value());
          return (*remap_it).second.data();
        }
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (HasPackedTmemOperand(op)) {
      ICHECK(TakesTmemBaseOffsetPairs(op->op))
          << op->op
          << " names a TMEM tensor that shares a physical allocation, but only "
             "the tl.ptx_tcgen05_* intrinsics pass tensor memory as a "
             "(base, offset) pair this pass can shift";
      return RebaseTmemOperands(op, inplace_mode);
    }

    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  bool HasPackedTmemOperand(const CallObj *op) const {
    for (const Expr &arg : op->args) {
      if (Optional<Var> v = ExtractTmemVar(arg)) {
        if (GetArenaColOffset(v.value()) != 0) {
          return true;
        }
      }
    }
    return false;
  }

  static bool TakesTmemBaseOffsetPairs(const Expr &op) {
    const auto *op_node = op.as<OpObj>();
    if (op_node == nullptr) {
      return false;
    }
    const std::string name(op_node->name);
    return name.rfind("tl.ptx_tcgen05_", 0) == 0;
  }

  Expr RebaseTmemOperands(const CallObj *op, InplaceMode inplace_mode) {
    Array<Expr> args;
    args.reserve(op->args.size());
    for (size_t i = 0; i < op->args.size(); ++i) {
      Optional<Var> maybe_var = ExtractTmemVar(op->args[i]);
      Optional<TensorVar> remapped_arena = std::nullopt;
      if (maybe_var.has_value()) {
        if (auto tv = maybe_var.value().as<TensorVar>()) {
          if (auto it = buffer_remap_.find(tv.value());
              it != buffer_remap_.end()) {
            remapped_arena = (*it).second;
          }
        }
      }
      if (!remapped_arena.has_value()) {
        args.push_back(
            this->Mutate(op->args[i], inplace_mode).ValueOrUnchanged(op->args[i]));
        continue;
      }

      Var buffer_var = maybe_var.value();
      ICHECK_LT(i + 1, op->args.size())
          << op->op << " passes TMEM tensor " << buffer_var
          << " without the address offset that has to follow it";
      PrimExpr offset = this->Mutate(op->args[i + 1], inplace_mode)
                            .ValueOrUnchanged(op->args[i + 1])
                            .as_or_throw<PrimExpr>();
      ICHECK(IsIntType(offset.ty()) || IsUIntType(offset.ty()))
          << op->op << " expects an integer TMEM address offset after tensor "
          << buffer_var << ", got " << offset << " of type " << offset.ty();
      int col_offset = GetArenaColOffset(buffer_var);
      Expr base_replacement = op->args[i].as<VarObj>() != nullptr
                                  ? Expr(remapped_arena.value())
                                  : remapped_arena.value().data();
      args.push_back(std::move(base_replacement));
      args.push_back(col_offset == 0 ? offset
                                     : offset + IntImm(offset.ty(), col_offset));
      ++i;
    }
    return Call(op->ty, op->op, std::move(args), op->attrs, op->ty_args,
                op->loc);
  }

  void CheckAddressableWithoutColOffset(const Var &buffer_var) const {
    int col_offset = GetArenaColOffset(buffer_var);
    ICHECK_EQ(col_offset, 0)
        << "TMEM tensor " << buffer_var
        << " shares a physical TMEM allocation and starts at column "
        << col_offset
        << " of it, but its base address reaches an operation LowerSharedTmem "
           "cannot offset; teach RebaseTmemOperands about that operation";
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Var var = GetRef<Var>(op);
    if (auto tv = var.as<TensorVar>()) {
      if (auto it = buffer_remap_.find(tv.value()); it != buffer_remap_.end()) {
        CheckAddressableWithoutColOffset(var);
        return (*it).second;
      }
    }
    return ffi::Unchanged();
  }

  const PrimType tmem_dtype_ = PrimType::UInt(32);
  Optional<PrimVar> thread_var_;
  Target target_;
  Map<TensorVar, TensorVar> buffer_remap_;
  std::unordered_map<Var, int, ObjectPtrHash, ObjectPtrEqual>
      tmem_num_cols_allocated_;
  std::unordered_map<Var, int, ObjectPtrHash, ObjectPtrEqual> tmem_col_offsets_;
  std::unordered_map<Var, Map<String, Any>, ObjectPtrHash, ObjectPtrEqual>
      tmem_call_annotations_;
  LayoutMap layout_map_;
};

} // namespace

tirx::Function LowerSharedTmem(tirx::Function f) {
  auto target = f->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target.has_value()) << "LowerSharedTmem: Require the target attribute";
  SeqStmt new_body = SharedTmemRewriter::Rewrite(f->body, target.value());
  if (!new_body.same_as(f->body)) {
    f.CopyOnWrite()->body = std::move(new_body);
  }
  return f;
}

namespace transform {
using namespace tirx::transform;

tvm::transform::Pass LowerSharedTmem() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return tl::LowerSharedTmem(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerSharedTmem");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.LowerSharedTmem", LowerSharedTmem);
}

} // namespace transform
} // namespace tl
} // namespace tvm
