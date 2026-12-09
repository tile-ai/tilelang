/*!
 *  Lower allreduce to device implementable ir.
 * \file lower_thread_allreduce.cc
 */
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/support/gpu_thread_tag.h>
#include <tvm/sym/analyzer.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/tile/thread_scope.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "op/builtin.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

inline Optional<Var> GetBufferDataVar(const Any &data) {
  if (auto var = data.as<Var>()) {
    return var;
  }
  if (const auto *call = data.as<CallObj>();
      call != nullptr && call->op.same_as(tirx::tensor_data_ptr_op()) &&
      call->args.size() == 1U) {
    return call->args[0].as<Var>();
  }
  return std::nullopt;
}

inline bool IsSharedMemoryScope(const runtime::MemoryScope &scope) {
  const String &name = scope.name();
  return name == "shared" || name == "shared.dyn";
}

/*!
 * \brief Collect the mapping from shared tensor vars to their alloc_tensor bind.
 */
class AllocateCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
      if (auto tv = op->var.as<TensorVar>()) {
        const String &scope = tv.value().scope().name();
        if (scope == "metal.cooperative_tensor") {
          return StmtExprVisitor::Visit_(op);
        }
        if (scope == "shared.dyn") {
          dyn_shmem_allocs_[tv.value().get()] = op;
        } else if (scope == "shared") {
          static_shmem_allocs_[tv.value().get()] = op;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  // The dynamic mapping from the original tensor var to its alloc bind.
  std::unordered_map<const VarObj *, const BindObj *> dyn_shmem_allocs_;
  // The static mapping from the original tensor var to its alloc bind.
  std::unordered_map<const VarObj *, const BindObj *> static_shmem_allocs_;
};

class ThreadAllreduceBuilder final : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ThreadAllreduceBuilder(const TargetObj *target,
                                  const Array<Var> &params,
                                  bool is_dynamic = false)
      : target_(target),
        is_rocm_target_(target->kind->name == "rocm" ||
                        target->kind->name == "hip"),
        warp_size_(static_cast<int>(
            target->GetAttr<int64_t>("thread_warp_size", 1).value())),
        max_num_threads_(static_cast<int>(
            target->GetAttr<int64_t>("max_num_threads", -1).value())) {
    RegisterTileLangMemoryScopes();
    shared_scope_ =
        runtime::MemoryScope::Get(is_dynamic ? "shared.dyn" : "shared");
    shared_scope_name_ = shared_scope_.name();
    for (const Var &param : params) {
      if (param->ty.as<TensorTypeObj>() != nullptr) {
        tensor_aliases_.Set(param, param);
      }
    }
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (!op->op.same_as(tirx::launch_thread_op()) || op->args.empty()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    const auto *tag_imm = op->args[0].as<StringImmObj>();
    if (tag_imm == nullptr || tag_imm->value.starts_with("vthread")) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    thread_extents_.push_back(op);
    auto result = StmtExprMutator::Mutate_(op, inplace_mode);
    thread_extents_.pop_back();
    return result;
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    Stmt stmt = StmtExprMutator::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(GetRef<Stmt>(op));
    op = stmt.as<EvaluateObj>();
    const CallObj *call = op->value.as<CallObj>();
    if (call != nullptr && call->op.same_as(tirx::gpu_thread_allreduce_op())) {
      return MakeAllreduce(call);
    }
    return stmt;
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op,
                            InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>(); call != nullptr) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return MutateAllocTensor(op, inplace_mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        return MutateDeclTensor(op, call, inplace_mode);
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> MutateAllocTensor(const BindObj *op,
                                      InplaceMode inplace_mode) {
    tensor_aliases_.Set(op->var, op->var);
    const VarObj *orig_data_ptr = op->var.get();
    auto node = StmtExprMutator::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(GetRef<Stmt>(op))
                    .as_or_throw<Bind>();

    if (auto it = alloc_remap_.find(orig_data_ptr); it != alloc_remap_.end()) {
      return RemapAllocTensor(node, it->second);
    }
    pending_alloc_tensors_.emplace_back(orig_data_ptr);
    return node;
  }

  Stmt RemapAllocTensor(Bind node, const TensorVar &replacement) {
    const CallObj *call = node->value.as<CallObj>();
    DictAttrs annotations = call->attrs.has_value()
                                ? call->attrs.value().as_or_throw<DictAttrs>()
                                : DictAttrs();
    if (IsSharedMemoryScope(replacement.scope())) {
      annotations.CopyOnWrite()->dict.Set(tvm::tirx::attr::kVolatile.name,
                                          true);
    }
    Array<Expr> args = call->args;
    return Bind(replacement,
                Call(replacement.ty(), tirx::alloc_tensor_op(), args,
                     annotations, {replacement.ty()}, call->loc),
                node->loc);
  }

  Optional<TensorVar> GetRemappedTensor(const TensorVar &buf) {
    Var root = tensor_aliases_.Get(buf).value_or(buf);
    if (auto it = allreduce_var_remap_.find(root.get());
        it != allreduce_var_remap_.end()) {
      return it->second.as_or_throw<TensorVar>();
    }
    return std::nullopt;
  }

  UnchangedOr<Stmt> MutateDeclTensor(const BindObj *op,
                                     const CallObj *tensor_call,
                                     InplaceMode inplace_mode) {
    RegisterTensorAlias(op->var.as_or_throw<TensorVar>(), tensor_call->args[0]);
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    const VarObj *allocation =
        GetAllocationKey(op->source.as_or_throw<TensorVar>().get());
    if (auto it = load_remap_.find(allocation); it != load_remap_.end()) {
      for (const PrimExpr &index : op->indices) {
        ICHECK(prim::IsZero(index))
            << "The index of tensor " << op->source << " is " << index;
      }
      return it->second;
    }

    TensorLoad load = StmtExprMutator::Mutate_(op, inplace_mode)
                          .ValueOrUnchanged(GetRef<PrimExpr>(op))
                          .as_or_throw<TensorLoad>();

    if (auto opt = GetRemappedTensor(load->source.as_or_throw<TensorVar>())) {
      return TensorLoad(opt.value(), load->indices, load->loc);
    }
    return load;
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    const VarObj *allocation =
        GetAllocationKey(op->dest.as_or_throw<TensorVar>().get());
    TensorStore store = StmtExprMutator::Mutate_(op, inplace_mode)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();

    if (auto it = load_remap_.find(allocation); it != load_remap_.end()) {
      const auto *replacement = it->second.as<TensorLoadObj>();
      ICHECK(replacement != nullptr);
      for (const PrimExpr &index : store->indices) {
        ICHECK(prim::IsZero(index))
            << "The index of tensor " << store->dest << " is " << index;
      }
      auto *writer = store.CopyOnWrite();
      writer->dest = replacement->source.as_or_throw<TensorVar>();
      writer->indices = replacement->indices;
    } else if (auto opt =
                   GetRemappedTensor(store->dest.as_or_throw<TensorVar>())) {
      store.CopyOnWrite()->dest = opt.value();
    }
    return store;
  }

private:
  struct ThreadEntry {
    support::GPUThreadTag scope;
    Optional<PrimVar> var;
    int extent{1};

    bool operator<(const ThreadEntry &other) const {
      return scope.dim_index < other.scope.dim_index;
    }
  };

  static Array<PrimExpr> ApplyCombiner(const LambdaExpr &combiner,
                                       const Array<PrimExpr> &lhs,
                                       const Array<PrimExpr> &rhs) {
    Array<Expr> arguments;
    arguments.reserve(lhs.size() + rhs.size());
    for (const PrimExpr &value : lhs) {
      arguments.push_back(value);
    }
    for (const PrimExpr &value : rhs) {
      arguments.push_back(value);
    }
    Expr result = combiner->Apply(arguments);
    const auto *tuple = result.as<TupleObj>();
    Array<Expr> fields = tuple != nullptr ? tuple->fields : Array<Expr>{result};
    return fields.Map(
        [](const Expr &value) { return value.as_or_throw<PrimExpr>(); });
  }

  Stmt MakeAllreduce(const CallObj *call) {
    ICHECK_EQ(call->args.size(), 6U)
        << "gpu_thread_allreduce expects 6 arguments, got "
        << call->args.size();
    LambdaExpr combiner = call->args[0].as_or_throw<LambdaExpr>();
    const auto *inits_tuple = call->args[1].as<TupleObj>();
    Array<Expr> inits = inits_tuple != nullptr ? inits_tuple->fields
                                               : Array<Expr>{call->args[1]};
    const auto *inputs_tuple = call->args[2].as<TupleObj>();
    Array<Expr> inputs = inputs_tuple != nullptr ? inputs_tuple->fields
                                                 : Array<Expr>{call->args[2]};
    PrimExpr cond = call->args[3].as_or_throw<PrimExpr>();
    const auto *destinations_tuple = call->args[4].as<TupleObj>();
    Array<Expr> destinations = destinations_tuple != nullptr
                                   ? destinations_tuple->fields
                                   : Array<Expr>{call->args[4]};
    const auto *thread_axes_tuple = call->args[5].as<TupleObj>();
    Array<Expr> thread_axes = thread_axes_tuple != nullptr
                                  ? thread_axes_tuple->fields
                                  : Array<Expr>{call->args[5]};

    size_t size = inputs.size();
    ICHECK_EQ(inits.size(), size);
    ICHECK_EQ(destinations.size(), size);

    std::vector<PrimExpr> values;
    values.reserve(size);
    std::vector<PrimType> dtypes;
    dtypes.reserve(size);
    for (size_t idx = 0; idx < size; ++idx) {
      PrimExpr val = inputs[idx].as_or_throw<PrimExpr>();
      if (!prim::IsOne(cond)) {
        val = prim::Select(cond, val, inits[idx].as_or_throw<PrimExpr>());
      }
      dtypes.push_back(val.ty());
      values.push_back(std::move(val));
    }

    std::vector<TensorVar> tensors;
    tensors.reserve(size);
    for (size_t idx = 0; idx < size; ++idx) {
      PrimExpr arg = destinations[idx].as_or_throw<PrimExpr>();
      // Loads from boolean tensors may have cast nodes inserted by earlier
      // passes.
      if (const auto *cast = arg.as<prim::CastObj>()) {
        arg = cast->value;
      }
      tensors.push_back(
          arg.as_or_throw<TensorLoad>()->source.as_or_throw<TensorVar>());
    }

    std::unordered_set<const VarObj *> reduce_set;
    for (const Expr &axis : thread_axes) {
      if (auto var = axis.as<PrimVar>()) {
        reduce_set.insert(var.value().get());
      } else {
        auto imm = axis.as<IntImmObj>();
        ICHECK(imm != nullptr && IntImmVal(imm) == 0)
            << "Reduction thread axis should be a PrimVar or zero IntImm, "
               "while it is "
            << axis;
      }
    }

    size_t nmatch = 0;
    std::vector<ThreadEntry> vred, vpar;
    std::map<int, std::pair<ThreadEntry, bool>> thread_axes_by_dim;
    for (const RegionStmtObj *launch : thread_extents_) {
      ThreadEntry e;
      PrimVar var = launch->body_params[0].as_or_throw<PrimVar>();
      String tag = launch->args[0].as_or_throw<StringImm>()->value;
      ICHECK(!tag.starts_with("vthread"))
          << "vthread do not work with cross thread reduction";
      e.scope = support::GPUThreadTag::Parse(tag);
      e.var = var;
      ICHECK_LE(e.scope.rank, 1);
      ICHECK_GE(e.scope.dim_index, 0)
          << "vthread do not work with cross thread reduction";
      if (e.scope.rank == 1) {
        auto ext_opt = AsConstInt(launch->args[1].as_or_throw<PrimExpr>());
        ICHECK(ext_opt.has_value())
            << "Need constant extent for reduce set " << var;
        e.extent = static_cast<int>(*ext_opt);
        bool is_reduce = reduce_set.count(var.get()) > 0;
        nmatch += is_reduce ? 1U : 0U;
        auto [it, inserted] = thread_axes_by_dim.emplace(
            e.scope.dim_index, std::make_pair(e, is_reduce));
        if (!inserted) {
          ICHECK_EQ(it->second.first.extent, e.extent)
              << "Incompatible extents for nested bindings of " << tag;
          it->second.first = e;
          it->second.second |= is_reduce;
        }
      }
    }

    for (const auto &[dim, entry] : thread_axes_by_dim) {
      (void)dim;
      if (entry.first.extent != 1) {
        (entry.second ? vred : vpar).push_back(entry.first);
      }
    }

    ICHECK_EQ(nmatch, reduce_set.size())
        << "Not all reduce index are presented in the context";
    std::sort(vred.begin(), vred.end());
    std::sort(vpar.begin(), vpar.end());

    int reduce_extent = 1;
    int group_extent = 1;
    PrimExpr reduce_index = FlattenThread(vred, &reduce_extent);
    PrimExpr group_index = FlattenThread(vpar, &group_extent);

    // Longest contiguous reduce extent after flattening.
    int contiguous_reduce_extent = 1;
    std::vector<std::tuple<int, int, bool>> block_threads;
    for (const ThreadEntry &thr : vred) {
      if (thr.scope.rank == 1) {
        block_threads.emplace_back(thr.scope.dim_index, thr.extent, true);
      }
    }
    for (const ThreadEntry &thr : vpar) {
      if (thr.scope.rank == 1) {
        block_threads.emplace_back(thr.scope.dim_index, thr.extent, false);
      }
    }
    std::sort(block_threads.begin(), block_threads.end());
    for (auto &&thr_attr : block_threads) {
      auto [dim_index, extent, is_reduce] = thr_attr;
      (void)dim_index;
      if (is_reduce) {
        contiguous_reduce_extent *= extent;
      } else {
        break;
      }
    }

    std::vector<Stmt> seq;
    std::vector<TensorVar> new_alloc_bufs;
    std::unordered_set<const VarObj *> new_alloc_buf_set;
    auto push_alloc_buf = [&](const TensorVar &buf) {
      if (new_alloc_buf_set.insert(buf.get()).second) {
        new_alloc_bufs.push_back(buf);
      }
    };
    auto append_alloc_bufs = [&](const std::vector<TensorVar> &bufs) {
      for (const TensorVar &buf : bufs) {
        push_alloc_buf(buf);
      }
    };

    PrimExpr zero_index = MakeZero(reduce_index.ty());

    if (IsWarpReduction(dtypes, group_extent, reduce_extent,
                        contiguous_reduce_extent)) {
      std::vector<PrimExpr> reduce_results;
      PrimType mask_dtype =
          is_rocm_target_ ? PrimType::UInt(64) : PrimType::UInt(32);
      PrimExpr mask =
          Call(mask_dtype, tirx::gpu_warp_activemask_op(), {})
              .as_or_throw<PrimExpr>();

      if (reduce_extent <= warp_size_) {
        std::vector<TensorVar> local_bufs;
        std::tie(reduce_results, local_bufs) =
            MakeWarpAllreduce(values, dtypes, combiner, reduce_index,
                              reduce_extent, group_index, mask, std::nullopt,
                              &seq);
        append_alloc_bufs(local_bufs);

        Optional<TensorVar> mask_tensor =
            (need_warp_shuffle_mask_ && !local_bufs.empty())
                ? Optional<TensorVar>(local_bufs.back())
                : std::nullopt;

        // Broadcast the reduction result from lane 0 to all other lanes.
        for (size_t i = 0; i < size; ++i) {
          TensorVar buf = reduce_results[i]
                              .as_or_throw<TensorLoad>()
                              ->source.as_or_throw<TensorVar>();
          PrimExpr val = TensorLoad(buf, {zero_index});
          ICHECK_EQ(val.ty(), dtypes[i]);
          PrimExpr splat = WarpShuffle(tirx::gpu_warp_shuffle_op(), mask_tensor,
                                       val, reduce_extent * group_index);
          seq.push_back(TensorStore(buf, {zero_index}, splat));
        }
      } else {
        int n_warps = reduce_extent / warp_size_;
        std::vector<TensorVar> local_bufs;

        // 1. Create the staging tensor in shared memory.
        std::vector<TensorVar> staging_shared_bufs;
        staging_shared_bufs.reserve(size);
        for (size_t i = 0; i < size; ++i) {
          TensorVar staging_shared_buf(
              "red_buf_staging",
              TensorType({MakeConst(reduce_index.ty(), n_warps * group_extent)},
                         tensors[i].dtype(), shared_scope_));
          staging_shared_bufs.push_back(staging_shared_buf);
          push_alloc_buf(staging_shared_buf);
        }

        // 2. First round of allreduce.
        std::tie(reduce_results, local_bufs) =
            MakeWarpAllreduce(values, dtypes, combiner, reduce_index,
                              warp_size_, group_index, mask, std::nullopt,
                              &seq);
        append_alloc_bufs(local_bufs);

        // 3. Write allreduce results to staging tensor.
        Array<Stmt> write_staging_buf;
        write_staging_buf.reserve(size);
        for (size_t i = 0; i < size; ++i) {
          push_alloc_buf(reduce_results[i]
                             .as_or_throw<TensorLoad>()
                             ->source.as_or_throw<TensorVar>());
          write_staging_buf.push_back(TensorStore(
              staging_shared_bufs[i],
              {group_index * n_warps + tvm::floordiv(reduce_index, warp_size_)},
              reduce_results[i]));
        }
        PrimExpr cond = tvm::floormod(reduce_index, warp_size_) == zero_index;
        seq.push_back(If(cond, SeqStmt(std::move(write_staging_buf))));
        seq.push_back(SyncThread(shared_scope_name_));

        // 4. Load staging tensor and run second round of allreduce.
        for (size_t i = 0; i < size; ++i) {
          values[i] = TensorLoad(staging_shared_bufs[i],
                                 {group_index * n_warps + reduce_index});
        }
        std::tie(reduce_results, local_bufs) = MakeWarpAllreduce(
            values, dtypes, combiner, reduce_index, n_warps, group_index, mask,
            reduce_index < MakeConst(reduce_index.ty(), n_warps), &seq);
        append_alloc_bufs(local_bufs);

        // 5. Create shared memory tensor(s) of `group_extent` elements so each
        // thread can access the allreduce result.
        Array<Stmt> write_result;
        write_result.reserve(size);
        for (size_t i = 0; i < size; ++i) {
          push_alloc_buf(reduce_results[i]
                             .as_or_throw<TensorLoad>()
                             ->source.as_or_throw<TensorVar>());
          TensorVar broadcast_shared_buf(
              "red_result",
              TensorType({MakeConst(reduce_index.ty(), group_extent)},
                         tensors[i].dtype(), shared_scope_));
          write_result.push_back(TensorStore(broadcast_shared_buf,
                                             {group_index}, reduce_results[i]));
          reduce_results[i] = TensorLoad(broadcast_shared_buf, {group_index});
        }
        seq.push_back(If(reduce_index == zero_index,
                         SeqStmt(std::move(write_result))));
        seq.push_back(SyncThread(shared_scope_name_));
      }

      // Write back allreduce results and update existing allocations.
      for (size_t i = 0; i < size; ++i) {
        const VarObj *alloc_key = GetAllocationKey(tensors[i].get());
        ICHECK(!load_remap_.count(alloc_key));
        TensorVar buf = reduce_results[i]
                            .as_or_throw<TensorLoad>()
                            ->source.as_or_throw<TensorVar>();
        ICHECK_EQ(reduce_results[i].ty(), dtypes[i]);
        load_remap_.insert_or_assign(alloc_key, reduce_results[i]);
        alloc_remap_.insert_or_assign(alloc_key, buf);
        allreduce_var_remap_.insert_or_assign(alloc_key, buf);
        allreduce_var_remap_.insert_or_assign(tensors[i].get(), buf);
      }
    } else {
      Array<TensorVar> shared_bufs;
      shared_bufs.reserve(size);
      if (reduce_extent == 1) {
        // Special case: no reduction is needed.
        Array<Stmt> stores;
        stores.reserve(size);
        for (size_t i = 0; i < size; ++i) {
          stores.push_back(
              TensorStore(tensors[i], {IntImm::Int32(0)}, values[i]));
        }
        return SeqStmt(std::move(stores));
      }
      // Sync before writing to prevent hazards with prior iterations.
      seq.emplace_back(SyncThread(shared_scope_name_));
      for (size_t idx = 0; idx < size; ++idx) {
        TensorVar shared_buf(
            "red_buf" + std::to_string(idx),
            TensorType({MakeConst(group_index.ty(),
                                  group_extent * reduce_extent)},
                       dtypes[idx], shared_scope_));
        shared_bufs.push_back(shared_buf);
        seq.emplace_back(TensorStore(
            shared_buf, {BufIndex(reduce_index, group_index, reduce_extent)},
            values[idx]));
      }
      seq.emplace_back(SyncThread(shared_scope_name_));
      seq.emplace_back(MakeBufAllreduce(
          combiner, dtypes, shared_bufs, reduce_index, group_index,
          reduce_extent, group_extent, contiguous_reduce_extent));
      for (size_t idx = 0; idx < size; ++idx) {
        const VarObj *alloc_key = GetAllocationKey(tensors[idx].get());
        ICHECK(!load_remap_.count(alloc_key));
        TensorLoad load(
            shared_bufs[idx],
            {BufIndex(MakeZero(reduce_index.ty()), group_index, reduce_extent)});
        ICHECK_EQ(load.ty(), dtypes[idx]);
        load_remap_.insert_or_assign(alloc_key, load);
        alloc_remap_.insert_or_assign(alloc_key, shared_bufs[idx]);
        allreduce_var_remap_.insert_or_assign(alloc_key, shared_bufs[idx]);
        allreduce_var_remap_.insert_or_assign(tensors[idx].get(),
                                              shared_bufs[idx]);
      }
    }

    Array<Stmt> alloc_stmts;
    alloc_stmts.reserve(new_alloc_bufs.size() + seq.size());
    for (const TensorVar &buf : new_alloc_bufs) {
      alloc_stmts.push_back(
          Bind(buf, Call(buf.ty(), tirx::alloc_tensor_op(), {}, DictAttrs(),
                         {buf.ty()})));
    }
    for (const Stmt &s : seq) {
      alloc_stmts.push_back(s);
    }
    return SeqStmt(std::move(alloc_stmts));
  }

  std::pair<std::vector<PrimExpr>, std::vector<TensorVar>>
  MakeWarpAllreduce(std::vector<PrimExpr> src_values,
                    std::vector<PrimType> dtypes, const LambdaExpr &combiner,
                    const PrimExpr &reduce_index, int reduce_extent,
                    const PrimExpr &group_index, const PrimExpr &mask,
                    const Optional<PrimExpr> &predicate,
                    std::vector<Stmt> *seq) {
    (void)group_index;
    static const auto local_scope = runtime::MemoryScope::Get("local");
    size_t n_tensors = src_values.size();

    std::vector<TensorVar> shared_bufs;
    std::vector<TensorVar> local_bufs;
    shared_bufs.reserve(n_tensors);

    Array<PrimExpr> zero_indices = {IntImm::Int32(0)};
    Array<PrimExpr> shape = {IntImm::Int32(1)};

    Array<Stmt> load_values;
    load_values.reserve(n_tensors);
    for (size_t idx = 0; idx < n_tensors; ++idx) {
      shared_bufs.emplace_back("red_buf" + std::to_string(idx),
                               TensorType(shape, dtypes[idx], local_scope));
      load_values.push_back(
          TensorStore(shared_bufs[idx], zero_indices, src_values[idx]));

      // Uses a local variable to store the shuffled data.
      local_bufs.emplace_back("t" + std::to_string(idx),
                              TensorType(shape, dtypes[idx], local_scope));
    }

    if (predicate.has_value()) {
      seq->push_back(If(predicate.value(), SeqStmt(std::move(load_values))));
    } else {
      for (const Stmt &s : load_values) {
        seq->push_back(s);
      }
    }

    // Cache active lane mask before divergent control flow.
    Optional<TensorVar> mask_tensor;
    if (need_warp_shuffle_mask_) {
      mask_tensor = TensorVar("mask", TensorType(shape, mask.ty(), local_scope));
      seq->emplace_back(TensorStore(mask_tensor.value(), zero_indices, mask));
      local_bufs.push_back(mask_tensor.value());
    }

    // Emit reductions within a warp.
    int start_offset = 1;
    while (start_offset * 2 < reduce_extent) {
      start_offset *= 2;
    }
    for (int offset = start_offset; offset > 0; offset /= 2) {
      Array<PrimExpr> a, b;
      a.reserve(n_tensors);
      b.reserve(n_tensors);
      for (size_t i = 0; i < n_tensors; ++i) {
        const TensorVar &shared_buf = shared_bufs[i];
        TensorLoad val(shared_buf, zero_indices);
        ICHECK_EQ(val.ty(), dtypes[i]);
        a.push_back(val);

        PrimExpr other = WarpShuffle(tirx::gpu_warp_shuffle_down_op(),
                                     mask_tensor, val, IntImm::Int32(offset));
        const TensorVar &local_buf = local_bufs[i];
        seq->push_back(TensorStore(local_buf, zero_indices, other));

        TensorLoad load(local_buf, zero_indices);
        ICHECK_EQ(load.ty(), dtypes[i]);
        b.push_back(load);
      }

      Array<PrimExpr> ret = ApplyCombiner(combiner, a, b);

      Array<Stmt> stores;
      stores.reserve(n_tensors);
      for (size_t i = 0; i < n_tensors; ++i) {
        stores.push_back(TensorStore(shared_bufs[i], zero_indices, ret[i]));
      }

      if (offset * 2 > reduce_extent) {
        PrimExpr cond =
            reduce_index + MakeConst(reduce_index.ty(), offset) <
            MakeConst(reduce_index.ty(), reduce_extent);
        seq->push_back(If(cond, SeqStmt(std::move(stores))));
      } else {
        seq->push_back(SeqStmt(std::move(stores)));
      }
    }

    std::vector<PrimExpr> reduce_results;
    reduce_results.reserve(n_tensors);
    for (size_t i = 0; i < n_tensors; ++i) {
      reduce_results.push_back(TensorLoad(shared_bufs[i], zero_indices));
    }

    return {std::move(reduce_results), std::move(local_bufs)};
  }

  Stmt MakeBufAllreduce(const LambdaExpr &combiner,
                        const std::vector<PrimType> &dtypes,
                        const Array<TensorVar> &shared_bufs,
                        PrimExpr reduce_index, PrimExpr group_index,
                        int reduce_extent, int group_extent,
                        int contiguous_reduce_extent) {
    // Get next power of two.
    int reduce_align = 1;
    while (reduce_extent > reduce_align) {
      reduce_align = reduce_align << 1;
    }
    ICHECK_GT(reduce_align, 1);
    Array<Stmt> seq;

    size_t size = shared_bufs.size();
    PrimExpr buf_index = BufIndex(reduce_index, group_index, reduce_extent);

    auto fload = [&](int offset) {
      Array<PrimExpr> a, b;
      a.reserve(size);
      b.reserve(size);
      for (size_t i = 0; i < size; ++i) {
        TensorLoad b_load(
            shared_bufs[i],
            {BufIndex(reduce_index + MakeConst(reduce_index.ty(), offset),
                      group_index, reduce_extent)});
        ICHECK_EQ(b_load.ty(), dtypes[i]);
        b.push_back(b_load);

        TensorLoad a_load(shared_bufs[i], {buf_index});
        ICHECK_EQ(a_load.ty(), dtypes[i]);
        a.push_back(a_load);
      }
      return ApplyCombiner(combiner, a, b);
    };
    auto fstore = [&](const Array<PrimExpr> &ret) {
      Array<Stmt> stores;
      stores.reserve(size);
      for (size_t i = 0; i < size; ++i) {
        stores.push_back(TensorStore(shared_bufs[i], {buf_index}, ret[i]));
      }
      return SeqStmt(std::move(stores));
    };
    auto freduce = [&](int offset) { return fstore(fload(offset)); };

    // Step one: boundary condition reduction if not a power of two.
    if (reduce_align > reduce_extent) {
      reduce_align = reduce_align >> 1;
      PrimExpr cond =
          reduce_index < MakeConst(reduce_index.ty(), reduce_extent - reduce_align);
      seq.push_back(If(cond, freduce(reduce_align)));
      seq.push_back(SyncThread(shared_scope_name_));
    }

    // Normal cross-warp synchronization.
    bool warp_align =
        group_extent == 1 || contiguous_reduce_extent % warp_size_ == 0;
    while (reduce_align > contiguous_reduce_extent ||
           reduce_align > warp_size_ || !warp_align) {
      if (reduce_align == 1) {
        break;
      }
      reduce_align = reduce_align >> 1;
      PrimExpr cond = reduce_index < MakeConst(reduce_index.ty(), reduce_align);
      seq.push_back(If(cond, freduce(reduce_align)));
      seq.push_back(SyncThread(shared_scope_name_));
    }

    // In-warp synchronization using exact active participant mask.
    if (reduce_align > 1) {
      PrimExpr in_warp_cond =
          reduce_index < MakeConst(reduce_index.ty(), reduce_align >> 1);

      PrimType buf_mask_dtype =
          is_rocm_target_ ? PrimType::UInt(64) : PrimType::UInt(32);
      PrimVar active_mask("allreduce_active_mask", buf_mask_dtype);
      PrimVar participant_mask("allreduce_participant_mask", buf_mask_dtype);

      Array<Stmt> in_warp_seq;
      while (reduce_align > 1) {
        reduce_align = reduce_align >> 1;
        Array<PrimExpr> loads = fload(reduce_align);

        Array<PrimExpr> in_warp_local_vars;
        Array<Stmt> step_stmts;
        in_warp_local_vars.reserve(size);
        step_stmts.reserve(size + 3);
        for (size_t i = 0; i < size; ++i) {
          PrimVar var("w_" + std::to_string(reduce_align) + "_" +
                          std::to_string(i),
                      loads[i].ty());
          in_warp_local_vars.push_back(var);
          step_stmts.push_back(Bind(var, loads[i]));
        }
        step_stmts.push_back(SyncWarp(participant_mask));
        step_stmts.push_back(fstore(in_warp_local_vars));
        step_stmts.push_back(SyncWarp(participant_mask));
        in_warp_seq.push_back(SeqStmt(std::move(step_stmts)));
      }

      SeqStmt warp_body(std::move(in_warp_seq));

      PrimExpr active_mask_value =
          Call(PrimType::UInt(64), tl::activemask(), {}).as_or_throw<PrimExpr>();
      PrimExpr participant_mask_value =
          Call(PrimType::UInt(64), tl::ballot_sync(),
               {active_mask, in_warp_cond})
              .as_or_throw<PrimExpr>();

      seq.push_back(Bind(active_mask,
                         is_rocm_target_
                             ? active_mask_value
                             : prim::cast(active_mask_value, PrimType::UInt(32))));
      seq.push_back(
          Bind(participant_mask,
               is_rocm_target_
                   ? participant_mask_value
                   : prim::cast(participant_mask_value, PrimType::UInt(32))));
      seq.push_back(If(in_warp_cond, std::move(warp_body)));
      seq.push_back(SyncThread(shared_scope_name_));
    }
    return SeqStmt(std::move(seq));
  }

  PrimExpr FlattenThread(const std::vector<ThreadEntry> &tvec,
                         int *out_total_extent) {
    int &total_extent = *out_total_extent;
    total_extent = 1;
    if (tvec.empty()) {
      return IntImm::Int32(0);
    }

    PrimExpr ret = tvec.front().var.value();
    total_extent = tvec.front().extent;
    for (size_t i = 1; i < tvec.size(); ++i) {
      const ThreadEntry &e = tvec[i];
      ret = ret + e.var.value() * MakeConst(e.var.value().ty(), total_extent);
      total_extent *= e.extent;
    }
    return ret;
  }

  PrimExpr BufIndex(PrimExpr reduce_index, const PrimExpr &group_index,
                    int reduce_extent) {
    if (!prim::IsZero(group_index)) {
      return analyzer_->Simplify(
          group_index * MakeConst(group_index.ty(), reduce_extent) +
          reduce_index);
    }
    return reduce_index;
  }

  static Stmt SyncThread(const String &sync) {
    return Evaluate(
        Call(PrimType::Int(32), tirx::gpu_storage_sync_op(), {StringImm(sync)})
            .as_or_throw<PrimExpr>());
  }

  static Stmt SyncWarp(PrimExpr mask) {
    return Evaluate(
        Call(PrimType::Void(), tl::sync_warp(), {std::move(mask)}));
  }

  PrimExpr WarpShuffle(const Op &op, const Optional<TensorVar> &mask_tensor,
                       const PrimExpr &val, PrimExpr delta_or_lane) {
    Array<PrimExpr> indices = {IntImm::Int32(0)};
    PrimExpr mask{UnsafeInit{}};
    if (need_warp_shuffle_mask_ && mask_tensor.has_value()) {
      mask = TensorLoad(mask_tensor.value(), indices);
    } else {
      mask = MakeZero(is_rocm_target_ ? PrimType::UInt(64) : PrimType::UInt(32));
    }
    PrimExpr width = IntImm::Int32(warp_size_);
    Array<Expr> args{mask, val, std::move(delta_or_lane), width, width};
    return Call(val.ty(), op, std::move(args)).as_or_throw<PrimExpr>();
  }

  bool IsWarpReduction(const std::vector<PrimType> &dtypes, int group_extent,
                       int reduce_extent, int contiguous_reduce_extent) {
    const bool is_rocm_target =
        target_->kind->name == "rocm" || target_->kind->name == "hip";
    if ((target_->kind->name != "cuda") && !is_rocm_target &&
        (target_->kind->name != "metal") && (target_->kind->name != "webgpu")) {
      return false;
    }

    need_warp_shuffle_mask_ =
        target_->kind->name != "metal" && target_->kind->name != "webgpu";

    // ROCm only supports 32-bit operands for shuffling at the moment.
    if (is_rocm_target &&
        std::any_of(dtypes.begin(), dtypes.end(), [](const PrimType &ty) {
          int lanes = ty.lanes();
          if (lanes > 1) {
            return ty.bits() * lanes != 32;
          }
          return ty.bits() != 32;
        })) {
      return false;
    }

    // Supported types: {u}int, {u}long, {u}long long, float, double, half/half2
    if (std::any_of(dtypes.begin(), dtypes.end(), [](const PrimType &ty) {
          int lanes = ty.lanes();
          if (ty.MatchesElementType(DLDataTypeCode::kDLFloat, 16)) {
            return lanes > 2;
          }
          if (lanes > 1) {
            return true;
          }
          size_t bytes = ty.StorageBytes();
          return bytes < 4 || bytes > 8;
        })) {
      return false;
    }

    if (thread_extents_.empty()) {
      return false;
    }

    // Reduce region must be contiguous.
    if (contiguous_reduce_extent != reduce_extent) {
      return false;
    }

    if (is_rocm_target) {
      return reduce_extent == warp_size_;
    }
    if (reduce_extent == 1) {
      return false;
    }
    bool is_subwarp_reduction = warp_size_ % reduce_extent == 0;
    bool is_multiwarp_reduction = max_num_threads_ != -1 &&
                                  max_num_threads_ <= warp_size_ * warp_size_ &&
                                  reduce_extent % warp_size_ == 0;
    if (is_subwarp_reduction || is_multiwarp_reduction) {
      return true;
    }
    return group_extent == 1 && reduce_extent <= warp_size_;
  }

  void RegisterTensorAlias(TensorVar tensor, const Expr &data) {
    Var root = tensor;
    if (auto source = GetBufferDataVar(data);
        source.has_value() && source.value()->ty.as<TensorTypeObj>() != nullptr) {
      auto source_root = tensor_aliases_.Get(source.value());
      ICHECK(source_root.has_value())
          << "Tensor alias source " << source.value()->name
          << " must be registered before its DeclTensor alias";
      root = source_root.value();
    }
    tensor_aliases_.Set(tensor, root);
  }

  const TargetObj *target_{nullptr};
  bool is_rocm_target_{false};
  runtime::MemoryScope shared_scope_;
  String shared_scope_name_;
  int warp_size_{1};
  int max_num_threads_{-1};
  bool need_warp_shuffle_mask_{false};

  std::vector<const RegionStmtObj *> thread_extents_;
  std::unordered_map<const VarObj *, PrimExpr> load_remap_;
  sym::Analyzer analyzer_;

public:
  const VarObj *GetAllocationKey(const VarObj *tensor) const {
    if (tensor->ty.as<TensorTypeObj>() != nullptr) {
      Var var = GetRef<Var>(tensor);
      return tensor_aliases_.Get(var).value_or(var).get();
    }
    return tensor;
  }

  std::unordered_map<const VarObj *, TensorVar> alloc_remap_;
  std::unordered_map<const VarObj *, Var> allreduce_var_remap_;
  std::vector<const VarObj *> pending_alloc_tensors_;
  Map<Var, Var> tensor_aliases_;
};

/*!
 * \brief Post-processing pass to apply deferred remappings for flat IR.
 */
class DeferredRemapper : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  DeferredRemapper(
      const std::unordered_map<const VarObj *, TensorVar> &alloc_remap,
      const std::unordered_map<const VarObj *, Var> &var_remap,
      const Map<Var, Var> &tensor_aliases,
      const std::vector<const VarObj *> &pending)
      : alloc_remap_(alloc_remap), allreduce_var_remap_(var_remap),
        tensor_aliases_(tensor_aliases) {
    for (const VarObj *ptr : pending) {
      pending_set_.insert(ptr);
    }
  }

  bool HasPendingRemaps() const {
    for (const VarObj *ptr : pending_set_) {
      if (alloc_remap_.count(ptr)) {
        return true;
      }
    }
    return false;
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op,
                            InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>(); call != nullptr) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        return MutateAllocTensor(op, inplace_mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        return MutateDeclTensor(op, inplace_mode);
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

private:
  UnchangedOr<Stmt> MutateAllocTensor(const BindObj *op,
                                      InplaceMode inplace_mode) {
    auto node = StmtExprMutator::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(GetRef<Stmt>(op))
                    .as_or_throw<Bind>();
    const VarObj *data_ptr = op->var.get();
    if (pending_set_.count(data_ptr)) {
      if (auto it = alloc_remap_.find(data_ptr); it != alloc_remap_.end()) {
        const TensorVar &replacement = it->second;
        const CallObj *call = node->value.as<CallObj>();
        DictAttrs annotations =
            call->attrs.has_value()
                ? call->attrs.value().as_or_throw<DictAttrs>()
                : DictAttrs();
        if (IsSharedMemoryScope(replacement.scope())) {
          annotations.CopyOnWrite()->dict.Set(tvm::tirx::attr::kVolatile.name,
                                              true);
        }
        return Bind(replacement,
                    Call(replacement.ty(), tirx::alloc_tensor_op(), call->args,
                         annotations, {replacement.ty()}, call->loc),
                    node->loc);
      }
    }
    return node;
  }

  UnchangedOr<Stmt> MutateDeclTensor(const BindObj *op,
                                     InplaceMode inplace_mode) {
    const VarObj *root = tensor_aliases_.Get(op->var).value_or(op->var).get();
    if (pending_set_.count(root) && alloc_remap_.count(root)) {
      return Evaluate(0);
    }
    auto node = StmtExprMutator::Mutate_(op, inplace_mode)
                    .ValueOrUnchanged(GetRef<Stmt>(op))
                    .as_or_throw<Bind>();
    if (auto new_buf = GetRemappedTensor(node->var.as_or_throw<TensorVar>())) {
      const CallObj *call = node->value.as<CallObj>();
      return Bind(new_buf.value(),
                  Call(new_buf.value().ty(), tirx::decl_tensor_op(),
                       {call->args[0]}, call->attrs, {new_buf.value().ty()},
                       call->loc),
                  node->loc);
    }
    return node;
  }

  Optional<TensorVar> GetRemappedTensor(const TensorVar &buf) {
    Var root = tensor_aliases_.Get(buf).value_or(buf);
    if (auto it = allreduce_var_remap_.find(root.get());
        it != allreduce_var_remap_.end()) {
      return it->second.as_or_throw<TensorVar>();
    }
    return std::nullopt;
  }

  const std::unordered_map<const VarObj *, TensorVar> &alloc_remap_;
  const std::unordered_map<const VarObj *, Var> &allreduce_var_remap_;
  const Map<Var, Var> &tensor_aliases_;
  std::unordered_set<const VarObj *> pending_set_;
};

} // namespace

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass LowerThreadAllreduce() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    auto collector = ffi::make_object<AllocateCollector>();
    collector->Visit(f->body);
    bool is_dynamic = collector->dyn_shmem_allocs_.size() > 1;

    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.has_value())
        << "LowerThreadAllreduce: Require the target attribute";
    const TargetObj *target_node = target.value().get();

    auto *n = f.CopyOnWrite();
    auto thread_all_reduce = ffi::make_object<ThreadAllreduceBuilder>(
        target_node, f->params, is_dynamic);
    n->body = thread_all_reduce->Mutate(n->body, InplaceMode::kDisallow)
                  .ValueOrUnchanged(n->body);

    auto remapper = ffi::make_object<DeferredRemapper>(
        thread_all_reduce->alloc_remap_,
        thread_all_reduce->allreduce_var_remap_,
        thread_all_reduce->tensor_aliases_,
        thread_all_reduce->pending_alloc_tensors_);
    if (remapper->HasPendingRemaps()) {
      n->body = remapper->Mutate(n->body, InplaceMode::kDisallow)
                    .ValueOrUnchanged(n->body);
    }
    return f;
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.LowerThreadAllreduce");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerThreadAllreduce",
                        LowerThreadAllreduce);
}

} // namespace transform
} // namespace tl
} // namespace tvm
