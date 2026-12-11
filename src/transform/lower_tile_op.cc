/*!
 * \file lower_tile_op.cc
 * \brief Lower the tile op for further codegen.
 */

#include "support/check.h"
#include <optional>
#include <tvm/ir/cast.h>
#include <tvm/relax/analysis.h>
#include <tvm/runtime/logging.h>
#include <tvm/s_tir/utils.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../layout/layout.h"
#include "../layout/utils.h"
#include "../op/builtin.h"
#include "../op/gemm.h"
#include "../op/gemm_sp.h"
#include "../op/operator.h"
#include "../op/utils.h"
#include "../span_utils.h"
#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "cuda/transform/ptx_async_copy_injector.h"

#include "../op/reducer.h"
#include "arith/ir_mutator_with_analyzer.h"
#include "common/constr_visitor.h"
#include "common/mbarrier.h"
#include "common/pipeline_utils.h"
#include "loop_partition.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

static Buffer makeBufferWithLayout(const Buffer &buffer, const Layout &layout,
                                   Map<Var, Var> &var_remap) {
  const auto *ptr_type =
      TVM_TYPE_AS(buffer->data->type_annotation, PointerTypeNode);
  Type new_type;
  // convert fragments to normal local buffer
  if (IsFragmentBuffer(buffer)) {
    new_type = PointerType(ptr_type->element_type, "local");
  } else {
    new_type = buffer->data->type_annotation;
  }
  Var new_var;
  if (IsGlobalBuffer(buffer)) {
    new_var = buffer->data;
  } else {
    if (var_remap.count(buffer->data)) {
      new_var = var_remap[buffer->data];
    } else {
      new_var = Var(buffer->data->name_hint, new_type);
      var_remap.Set(buffer->data, new_var);
    }
  }
  Array<PrimExpr> layout_shape = layout->OutputShape();
  Array<PrimExpr> output_shape = layout_shape;
  if (IsSharedBuffer(buffer)) {
    // A shared tile only carries a layout with compile-time extents: the
    // replication factor below, swizzles, TMA boxes and the shared-memory
    // budget all need constant sizes. Symbolic extents reach here both from
    // T.annotate_layout and from ops that infer shared layouts (scan), so the
    // check lives at the remap site rather than on the annotation path.
    int buffer_extent = 1;
    for (const PrimExpr &shape : buffer->shape) {
      const auto *extent = shape.as<IntImmNode>();
      if (extent == nullptr) {
        TVM_FFI_THROW(ValueError)
            << "Shared buffer `" << buffer->name << "` has symbolic extent "
            << shape << ", but a layout on a shared buffer requires "
            << "compile-time constant tile extents. Allocate the tile with "
            << "static extents, or drop the layout on it.";
      }
      buffer_extent *= extent->value;
    }
    int layout_extent = 1;
    for (const PrimExpr &shape : layout_shape) {
      const auto *extent = shape.as<IntImmNode>();
      if (extent == nullptr) {
        TVM_FFI_THROW(ValueError)
            << "Layout for shared buffer `" << buffer->name
            << "` has symbolic output extent " << shape
            << ", but shared layouts require compile-time constant extents.";
      }
      layout_extent *= extent->value;
    }
    int replicate_extent = buffer_extent / layout_extent;
    if (replicate_extent > 1) {
      output_shape.insert(output_shape.begin(), replicate_extent);
    }
  }
  return Buffer(new_var, buffer->dtype, output_shape, {}, buffer->elem_offset,
                buffer->name, buffer->data_alignment, buffer->offset_factor,
                buffer->buffer_type, {}, buffer->span);
}

// The function `makeBufferWithLayout` creates a new Buffer object based on the
// given buffer and layout. It handles remapping of buffer variables, adjusts
// the storage scope if needed (e.g., from "local.fragment" to "local"), and
// computes the output shape according to the layout. For shared memory buffers,
// it also handles replication if the buffer's extent is larger than the
// layout's extent.
class LayoutRemapRewriter : public arith::IRMutatorWithAnalyzer {
public:
  static Stmt Substitute(Stmt stmt, Map<Buffer, Layout> layout_remap) {
    arith::Analyzer analyzer;
    LayoutRemapRewriter substituter(&analyzer);
    substituter.layout_remap_ = std::move(layout_remap);
    return substituter.VisitStmt(stmt);
  }

private:
  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  Stmt VisitStmt_(const SBlockNode *op) final {
    auto block = Downcast<SBlock>(arith::IRMutatorWithAnalyzer::VisitStmt_(op));
    if (op->annotations.count(attr::kLayoutMap)) {
      block.CopyOnWrite()->annotations.Set(attr::kLayoutMap, layout_remap_);
    }
    return block;
  }

  Map<Buffer, Layout> layout_remap_;
};

/*!
 * \brief A class that rewrites buffer references in a statement based on a
 * given buffer remapping.
 *
 * This class is used to update buffer references in a statement after buffer
 * transformations have been applied. It specifically handles the remapping of
 * padding annotations.
 */
class RemapBufferRewriter : public arith::IRMutatorWithAnalyzer {
public:
  /*!
   * \brief Substitute buffer references in a statement based on a given buffer
   * remapping. \param stmt The statement to rewrite. \param buffer_remap A map
   * from old buffers to new buffers. \return The rewritten statement.
   */
  static Stmt Substitute(const Stmt &stmt, Map<Buffer, Buffer> buffer_remap) {
    arith::Analyzer analyzer;
    RemapBufferRewriter substituter(&analyzer);
    substituter.remap_ = std::move(buffer_remap);
    return substituter.VisitStmt(stmt);
  }

private:
  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  Stmt VisitStmt_(const SBlockNode *op) final {
    if (op->annotations.count(attr::kSafeValueMap)) {
      return RewritePaddingMap(op);
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt RewritePaddingMap(const SBlockNode *op) {
    auto safe_value_map = op->annotations.Get(attr::kSafeValueMap);
    if (!safe_value_map) {
      LOG(FATAL) << "Padding map annotation is missing";
    }

    Map<Var, Var> var_remap = CreateVarRemap();
    Map<Var, PrimExpr> new_safe_value_map = RemapPaddingMap(
        Downcast<Map<Var, PrimExpr>>(safe_value_map.value()), var_remap);

    auto block = Downcast<SBlock>(IRMutatorWithAnalyzer::VisitStmt_(op));
    auto block_ptr = block.CopyOnWrite();
    block_ptr->annotations.Set(attr::kSafeValueMap, new_safe_value_map);
    return block;
  }

  Map<Var, Var> CreateVarRemap() const {
    Map<Var, Var> var_remap;
    for (const auto &[buffer, remapped] : remap_) {
      var_remap.Set(buffer->data, remapped->data);
    }
    return var_remap;
  }

  Map<Var, PrimExpr> RemapPaddingMap(const Map<Var, PrimExpr> &safe_value_map,
                                     const Map<Var, Var> &var_remap) const {
    Map<Var, PrimExpr> new_safe_value_map;
    for (const auto &[var, padding] : safe_value_map) {
      if (var_remap.count(var)) {
        new_safe_value_map.Set(var_remap.at(var), padding);
      } else {
        new_safe_value_map.Set(var, padding);
      }
    }
    return new_safe_value_map;
  }

  Map<Buffer, Buffer> remap_;
};

class LowerTileOpPass : arith::IRMutatorWithAnalyzer {
public:
  static PrimFunc Substitute(PrimFunc f) {
    arith::Analyzer analyzer;
    LowerTileOpPass substituter(&analyzer);
    // Trace the buffer map for tvm_access_ptr
    // Insert both handle var and data var as keys for lookup
    for (const auto &[param_var, buffer] : f->buffer_map) {
      substituter.buffer_map_.insert(
          {param_var, buffer}); // handle key (e.g., dQ_handle)
      substituter.buffer_map_.insert(
          {buffer->data, buffer}); // data key (e.g., dQ)
    }
    for (const auto &[_, buffer] : f->buffer_map) {
      substituter.buffer_data_to_buffer_.Set(buffer->data, buffer);
      // Symbolic dimensions in the function signature are kernel arguments.
      for (const PrimExpr &dim : buffer->shape) {
        if (auto var = dim.as<Var>()) {
          substituter.uniform_vars_.insert(var.value());
        }
      }
    }
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.defined()) << "LowerTileOpPass: Require the target attribute";
    substituter.target_ = target.value();
    substituter.uniform_vars_.insert(f->params.begin(), f->params.end());
    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = substituter.VisitStmt(f->body);
    fptr->body =
        RemapBufferRewriter::Substitute(fptr->body, substituter.buffer_remap_);
    fptr->body =
        LayoutRemapRewriter::Substitute(fptr->body, substituter.layout_remap_);
    // Record whether TMA was actually used as a PrimFunc attribute so that
    // later phases (OptimizeForTarget) can choose the right pass pipeline
    // without relying on pass-context side-channel mutation.
    f = WithAttr(std::move(f), kHasTMA, Bool(substituter.has_tma_));
    // Propagate per-buffer shared-memory alignment requirements collected
    // during lowering (swizzle-dependent TMA/MMA constraints) so that
    // MergeSharedMemoryAllocations can honor them when laying out the merged
    // dynamic shared memory buffer.
    if (!substituter.smem_alignment_map_.empty()) {
      f = WithAttr(std::move(f), kSmemAlignmentMap,
                   substituter.smem_alignment_map_);
    }
    fptr = f.CopyOnWrite();

    // If any tile ops allocated mbarriers, inject their barrier buffer into
    // the tilelang_root block. Each lowered tile-op site owns one slot;
    // LowerSharedBarrier emits the corresponding initialization.
    if (substituter.mbarrier_count_ > 0) {
      ICHECK(substituter.mbarrier_buffer_.defined())
          << "mbarrier_buffer_ must have been created by alloc_mbarrier "
             "callback";
      Buffer mbar_buf = substituter.mbarrier_buffer_.value();
      // Update buffer shape in-place to final count. We use const_cast
      // because CopyOnWrite would create a new BufferNode, breaking identity
      // with BufferLoad references already in the body. Pipeline buffer
      // versioning relies on buffer identity to remap accesses correctly.
      const_cast<BufferNode *>(mbar_buf.get())->shape = {
          IntImm(DataType::Int(32), substituter.mbarrier_count_)};

      Array<PrimExpr> counts;
      counts.reserve(substituter.mbarrier_count_);
      for (auto c : substituter.mbarrier_arrive_counts_)
        counts.push_back(IntImm(DataType::Int(32), c));

      // Walk the body to find the inner "tilelang_root" SBlockRealize
      // (inside the threadIdx.x scope) and inject the barrier buffer
      // + barrier_init annotation.
      struct RootBlockInjector : public StmtMutator {
        Buffer barrier_buf;
        Array<PrimExpr> arrive_counts;
        bool injected{false};

        Stmt VisitStmt_(const SBlockRealizeNode *op) final {
          if (injected)
            return StmtMutator::VisitStmt_(op);
          if (op->block->name_hint == "root") {
            return StmtMutator::VisitStmt_(op);
          }
          injected = true;
          SBlock block = op->block;
          auto block_ptr = block.CopyOnWrite();
          block_ptr->alloc_buffers.push_back(barrier_buf);
          Map<Var, Array<PrimExpr>> barrier_init_map;
          if (block_ptr->annotations.count("barrier_init")) {
            barrier_init_map = Downcast<Map<Var, Array<PrimExpr>>>(
                block_ptr->annotations.at("barrier_init"));
          }
          barrier_init_map.Set(barrier_buf->data, arrive_counts);
          block_ptr->annotations.Set("barrier_init", barrier_init_map);
          auto realize = GetRef<SBlockRealize>(op);
          auto realize_ptr = realize.CopyOnWrite();
          realize_ptr->block = block;
          return realize;
        }
      };

      RootBlockInjector injector;
      injector.barrier_buf = mbar_buf;
      injector.arrive_counts = counts;
      fptr->body = injector(fptr->body);
      ICHECK(injector.injected)
          << "Failed to find root SBlockRealize for barrier injection";
    }

    return f;
  }

private:
  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  Stmt VisitStmt_(const SBlockNode *op) final {
    Map<String, Any> previous_block_annotations = block_annotations_;
    Map<Var, PrimExpr> previous_safe_value_map = safe_value_map_;
    block_annotations_ = op->annotations;

    // Record the mapping from buffer data var to buffer for later lookup
    for (auto buffer : op->alloc_buffers) {
      buffer_map_.insert({buffer->data, buffer});
    }
    for (auto match_buffer : op->match_buffers) {
      buffer_map_.insert({match_buffer->buffer->data, match_buffer->buffer});
      buffer_data_to_buffer_.Set(match_buffer->buffer->data,
                                 match_buffer->buffer);
    }
    for (auto buffer : op->alloc_buffers) {
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    RecordSafeValueAnnotations(op);
    if (!safe_value_map_.empty()) {
      block_annotations_.Set(attr::kSafeValueMap, safe_value_map_);
    } else {
      block_annotations_.erase(attr::kSafeValueMap);
    }
    Map<Var, Layout> vmap;
    if (op->annotations.count(attr::kLayoutMap)) {
      auto layout_map = op->annotations.at(attr::kLayoutMap)
                            .as<Map<Buffer, Layout>>()
                            .value();
      for (auto [buffer, layout] : layout_map) {
        buffer_remap_.Set(buffer,
                          makeBufferWithLayout(buffer, layout, var_remap_));
        layout_map_.Set(buffer, layout);
      }
    }
    // Extract cluster_size from cluster_dims annotation
    if (op->annotations.count("cluster_dims")) {
      if (auto arr =
              op->annotations.Get("cluster_dims")->try_cast<Array<Integer>>()) {
        int sz = 1;
        for (auto d : arr.value())
          sz *= static_cast<int>(d->value);
        cluster_size_ = sz;
      }
    }
    // Detect 2D/3D thread blocks from block-level launch metadata so
    // single-slice shared staging does not alias across threadIdx.y / z.
    bool saved_multi_dim_thread_block = has_multi_dim_thread_block_;
    if (op->annotations.count("tl.launch_threads")) {
      if (auto arr =
              op->annotations.Get("tl.launch_threads")->as<Array<IntImm>>()) {
        for (size_t i = 1; i < arr.value().size(); ++i) {
          if (arr.value()[i]->value > 1) {
            has_multi_dim_thread_block_ = true;
          }
        }
      }
    }
    // Begin a new workspace collection frame for this block scope
    workspace_stack_.emplace_back();

    auto block = Downcast<SBlock>(arith::IRMutatorWithAnalyzer::VisitStmt_(op));
    has_multi_dim_thread_block_ = saved_multi_dim_thread_block;
    auto block_ptr = block.CopyOnWrite();
    for (size_t i = 0; i < block->alloc_buffers.size(); i++) {
      auto buffer = block->alloc_buffers[i];
      if (buffer_remap_.count(buffer)) {
        block_ptr->alloc_buffers.Set(i, buffer_remap_[buffer]);
      } else if (IsFragmentBuffer(buffer)) {
        const auto *ptr_type =
            TVM_TYPE_AS(buffer->data->type_annotation, PointerTypeNode);
        Type new_type = PointerType(ptr_type->element_type, "local");
        Var new_var;
        if (var_remap_.count(buffer->data)) {
          new_var = var_remap_[buffer->data];
        } else {
          new_var = Var(buffer->data->name_hint, new_type);
          var_remap_.Set(buffer->data, new_var);
        }
        Buffer new_buf(new_var, buffer->dtype, buffer->shape, buffer->strides,
                       buffer->elem_offset, buffer->name,
                       buffer->data_alignment, buffer->offset_factor,
                       buffer->buffer_type);
        buffer_remap_.Set(buffer, new_buf);
        block_ptr->alloc_buffers.Set(i, new_buf);
      }
    }
    // Attach any workspaces requested within this block to its alloc_buffers
    if (!workspace_stack_.empty()) {
      for (const auto &buffer : workspace_stack_.back()) {
        block_ptr->alloc_buffers.push_back(buffer);
      }
      workspace_stack_.pop_back();
    }

    // Apply arrive-count overrides before LowerSharedBarrier consumes them.
    if (!barrier_arrive_updates_.empty() &&
        block->annotations.count("barrier_init")) {
      auto barrier_init_map = Downcast<Map<Var, Array<PrimExpr>>>(
          block->annotations.Get("barrier_init").value());
      bool updated = false;
      for (auto it = barrier_arrive_updates_.begin();
           it != barrier_arrive_updates_.end();) {
        if (barrier_init_map.count(it->first)) {
          auto old_counts = barrier_init_map.at(it->first);
          Array<PrimExpr> new_counts;
          for (size_t i = 0; i < old_counts.size(); i++) {
            new_counts.push_back(it->second);
          }
          barrier_init_map.Set(it->first, new_counts);
          updated = true;
          it = barrier_arrive_updates_.erase(it);
        } else {
          ++it;
        }
      }
      if (updated) {
        block_ptr->annotations.Set("barrier_init", barrier_init_map);
      }
    }

    block_annotations_ = std::move(previous_block_annotations);
    safe_value_map_ = std::move(previous_safe_value_map);
    return block;
  }

  Array<PrimExpr> RemapAccessIndices(const Array<PrimExpr> &indices,
                                     const Array<PrimExpr> &old_shape,
                                     const Array<PrimExpr> &new_shape,
                                     const Layout &layout,
                                     const Optional<PrimExpr> &offset) {
    ICHECK_EQ(indices.size(), old_shape.size())
        << "The access rank must match the original buffer rank, but got "
        << indices << " and " << old_shape;
    ICHECK(!old_shape.empty())
        << "Layout-remapped access pointers do not support scalar buffers";
    const Array<PrimExpr> input_shape = layout->InputShape();
    const Array<PrimExpr> output_shape = layout->OutputShape();
    ICHECK(relax::CanProveShapeEqual(old_shape, input_shape, analyzer_))
        << "The original buffer shape must match the layout input shape, but "
           "got "
        << old_shape << " and " << input_shape;
    ICHECK(relax::CanProveShapeEqual(new_shape, output_shape, analyzer_))
        << "The remapped buffer shape must match the layout output shape, but "
           "got "
        << new_shape << " and " << output_shape;

    // Delinearize only the additional offset. Keeping the original indices in
    // multidimensional form preserves slice-local expressions for the layout.
    PrimExpr remaining_offset =
        analyzer_->Simplify(offset.value_or(make_zero(indices[0].dtype())));
    Array<PrimExpr> multi_dim_indices;
    for (int i = static_cast<int>(old_shape.size()) - 1; i >= 0; --i) {
      multi_dim_indices.insert(multi_dim_indices.begin(),
                               floormod(remaining_offset, old_shape[i]));
      remaining_offset = floordiv(remaining_offset, old_shape[i]);
    }
    for (size_t i = 0; i < indices.size(); ++i) {
      multi_dim_indices.Set(
          i, analyzer_->Simplify(indices[i] + multi_dim_indices[i]));
    }
    return layout->Forward(multi_dim_indices);
  }

  struct AccessPtrResult {
    PrimExpr expr;
    bool rewritten{false};
  };

  AccessPtrResult
  HandleAccessPtrAndOffset(const PrimExpr &access_ptr,
                           const Optional<PrimExpr> &offset = std::nullopt,
                           DataType dtype = DataType::Int(32)) {
    AccessPtrResult result{access_ptr, false};
    // The 2th arg of T.tvm_access_ptr call is offset, we set it to 0 and
    // accumulate it to smem_offset
    ICHECK(access_ptr->IsInstance<CallNode>())
        << "Invalid access ptr for permuted layout: " << access_ptr;
    auto access_ptr_call = Downcast<Call>(access_ptr);
    if (access_ptr_call->op.same_as(builtin::tvm_access_ptr())) {
      // tvm_access_ptr format: (dtype, data, offset, extent, rw_mask)
      auto buffer_var = Downcast<Var>(access_ptr_call->args[1]);

      // Find original buffer from buffer_map_ using buffer_var
      auto it = buffer_map_.find(buffer_var);
      if (it == buffer_map_.end()) {
        // If not found, buffer_var might be a new var after remap
        // Do reverse lookup in var_remap_
        for (const auto &[old_var, new_var] : var_remap_) {
          if (new_var.same_as(buffer_var)) {
            it = buffer_map_.find(old_var);
            break;
          }
        }
      }

      if (it == buffer_map_.end()) {
        return result; // Buffer not found, no transformation needed
      }

      Buffer original_buffer = it->second;

      // Check if this buffer has a layout
      if (!layout_map_.count(original_buffer)) {
        return result; // No layout, no transformation needed
      }

      Layout layout = layout_map_[original_buffer];
      Buffer new_buffer = buffer_remap_[original_buffer];

      // In TMA context, swizzle is encoded in TMA descriptor parameters
      // rather than in memory indices, so we only update buffer data
      // without recomputing indices.
      if (in_tma_context_) {
        Array<PrimExpr> new_args = access_ptr_call->args;
        new_args.Set(1, new_buffer->data); // Only replace data var
        layout_remap_.Set(new_buffer, layout);
        result.rewritten = true;
        result.expr =
            Call(access_ptr_call->dtype, access_ptr_call->op, new_args,
                 access_ptr_call->annotations, access_ptr_call->span);
        return result;
      }

      // Get the offset from tvm_access_ptr args[2]
      PrimExpr elem_offset = access_ptr_call->args[2];
      if (offset.defined()) {
        elem_offset = elem_offset + offset.value();
      }
      // Get original and new buffer shapes.
      Array<PrimExpr> old_shape = original_buffer->shape;
      Array<PrimExpr> new_shape = new_buffer->shape;
      Array<PrimExpr> zero_indices;
      for (size_t i = 0; i < old_shape.size(); ++i) {
        zero_indices.push_back(make_zero(elem_offset.dtype()));
      }
      Array<PrimExpr> forward_indices = RemapAccessIndices(
          zero_indices, old_shape, new_shape, layout, elem_offset);
      PrimExpr new_offset = 0;
      PrimExpr stride_offset = 1;
      for (int i = static_cast<int>(new_shape.size()) - 1; i >= 0; --i) {
        new_offset += forward_indices[i] * stride_offset;
        stride_offset *= new_shape[i];
      }
      new_offset = analyzer_->Simplify(new_offset);
      Array<PrimExpr> new_indices;
      layout_remap_.Set(new_buffer, layout);

      // Build new tvm_access_ptr call with new buffer and offset
      Array<PrimExpr> new_args = access_ptr_call->args;
      new_args.Set(1, new_buffer->data); // Replace data var
      new_args.Set(2, new_offset);       // Replace offset
      result.rewritten = true;
      result.expr = Call(access_ptr_call->dtype, access_ptr_call->op, new_args,
                         access_ptr_call->annotations, access_ptr_call->span);
      return result;
    } else if (access_ptr_call->op.same_as(builtin::address_of())) {
      Optional<PrimExpr> resolved = ResolveBufferLoad(access_ptr_call->args[0]);
      ICHECK(resolved.defined())
          << "Invalid access op for permuted layout: " << access_ptr;
      PrimExpr load_expr = resolved.value();
      if (!load_expr.same_as(access_ptr_call->args[0])) {
        auto node = access_ptr_call.CopyOnWrite();
        node->args.Set(0, load_expr);
        access_ptr_call =
            Call(access_ptr_call->dtype, access_ptr_call->op, {load_expr},
                 access_ptr_call->annotations, access_ptr_call->span);
      }
      BufferLoad load = Downcast<BufferLoad>(access_ptr_call->args[0]);
      Array<PrimExpr> indices = load->indices;
      Array<PrimExpr> old_shape = load->buffer->shape;

      ICHECK_EQ(indices.size(), old_shape.size())
          << "Indices size and shape size must match for general N-dimensional "
             "buffer "
          << "but got indices size: " << indices.size()
          << " and shape size: " << old_shape.size();

      Buffer remap_key = FindRemapBuffer(load->buffer).value_or(load->buffer);
      Optional<Layout> layout = FindLayout(remap_key);
      if (!layout.defined() || !buffer_map_.count(remap_key->data)) {
        return result;
      }
      auto new_buffer = buffer_remap_.count(remap_key)
                            ? buffer_remap_[remap_key]
                            : load->buffer;
      auto new_shape = new_buffer->shape;

      // In TMA context, swizzle is encoded in TMA descriptor parameters
      // rather than in memory indices, so we only update buffer data
      // without recomputing indices.
      if (in_tma_context_) {
        Array<PrimExpr> new_args = {BufferLoad(new_buffer, indices)};
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        result.rewritten = true;
        result.expr =
            Call(access_ptr_call->dtype, access_ptr_call->op, new_args,
                 access_ptr_call->annotations, access_ptr_call->span);
        return result;
      }

      Array<PrimExpr> new_indices = RemapAccessIndices(
          indices, old_shape, new_shape, layout.value(), offset);

      Array<PrimExpr> new_args = {BufferLoad(new_buffer, new_indices)};
      if (buffer_remap_.count(remap_key)) {
        layout_remap_.Set(new_buffer, layout.value());
      }
      result.rewritten = true;
      result.expr = Call(access_ptr_call->dtype, access_ptr_call->op, new_args,
                         access_ptr_call->annotations, access_ptr_call->span);
      return result;
    } else if (access_ptr_call->op.same_as(tl::access_ptr())) {
      // tl.access_ptr format: (base_load, extent, rw_mask)
      ICHECK_EQ(access_ptr_call->args.size(), 3U)
          << "tl.access_ptr expects 3 args: (BufferLoad, extent, rw_mask)";
      Optional<PrimExpr> resolved = ResolveBufferLoad(access_ptr_call->args[0]);
      ICHECK(resolved.defined())
          << "Invalid tl.access_ptr argument for permuted layout: "
          << access_ptr_call->args[0];
      PrimExpr load_expr = resolved.value();
      if (!load_expr.same_as(access_ptr_call->args[0])) {
        Array<PrimExpr> new_args = access_ptr_call->args;
        new_args.Set(0, load_expr);
        access_ptr_call =
            Call(access_ptr_call->dtype, access_ptr_call->op, new_args,
                 access_ptr_call->annotations, access_ptr_call->span);
      }

      BufferLoad load = Downcast<BufferLoad>(access_ptr_call->args[0]);
      PrimExpr extent = access_ptr_call->args[1];
      PrimExpr rw_mask = access_ptr_call->args[2];

      Array<PrimExpr> indices = load->indices;
      Array<PrimExpr> old_shape = load->buffer->shape;

      ICHECK_EQ(indices.size(), old_shape.size())
          << "Indices size and shape size must match for general N-dimensional "
             "buffer "
          << "but got indices size: " << indices.size()
          << " and shape size: " << old_shape.size();

      Buffer remap_key = FindRemapBuffer(load->buffer).value_or(load->buffer);
      Optional<Layout> layout = FindLayout(remap_key);
      if (!layout.defined() || !buffer_map_.count(remap_key->data)) {
        return result;
      }
      auto new_buffer = buffer_remap_.count(remap_key)
                            ? buffer_remap_[remap_key]
                            : load->buffer;
      auto new_shape = new_buffer->shape;

      // In TMA context, swizzle is encoded in TMA descriptor parameters
      // rather than in memory indices, so we only update buffer data
      // without recomputing indices.
      if (in_tma_context_) {
        Array<PrimExpr> new_args = {BufferLoad(new_buffer, indices), extent,
                                    rw_mask};
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        result.rewritten = true;
        result.expr =
            Call(access_ptr_call->dtype, access_ptr_call->op, new_args,
                 access_ptr_call->annotations, access_ptr_call->span);
        return result;
      }

      Array<PrimExpr> new_indices = RemapAccessIndices(
          indices, old_shape, new_shape, layout.value(), offset);

      Array<PrimExpr> new_args = {BufferLoad(new_buffer, new_indices), extent,
                                  rw_mask};
      if (buffer_remap_.count(remap_key)) {
        layout_remap_.Set(new_buffer, layout.value());
      }
      result.rewritten = true;
      result.expr = Call(access_ptr_call->dtype, access_ptr_call->op, new_args,
                         access_ptr_call->annotations, access_ptr_call->span);
      return result;
    } else {
      LOG(FATAL) << "Invalid access op for permuted layout: " << access_ptr;
    }

    return result;
  }

  Optional<PrimExpr> ResolveBufferLoad(const PrimExpr &expr) const {
    if (expr->IsInstance<BufferLoadNode>()) {
      return expr;
    }
    if (const auto *var_node = expr.as<VarNode>()) {
      Var var = GetRef<Var>(var_node);
      auto it = bind_var_to_expr_.find(var);
      if (it != bind_var_to_expr_.end()) {
        return it->second;
      }
    }
    return Optional<PrimExpr>();
  }

  Optional<Buffer> FindRemapBuffer(const Buffer &buffer) const {
    if (buffer_remap_.count(buffer)) {
      return buffer;
    }
    auto it = buffer_map_.find(buffer->data);
    if (it != buffer_map_.end() && buffer_remap_.count(it->second)) {
      return it->second;
    }
    for (const auto &kv : buffer_remap_) {
      if (kv.first->data.same_as(buffer->data)) {
        return kv.first;
      }
      if (kv.first->name == buffer->name) {
        return kv.first;
      }
    }
    return Optional<Buffer>();
  }

  Optional<Layout> FindLayout(const Buffer &buffer) const {
    if (layout_map_.count(buffer)) {
      return layout_map_[buffer];
    }
    auto it = buffer_map_.find(buffer->data);
    if (it != buffer_map_.end() && layout_map_.count(it->second)) {
      return layout_map_[it->second];
    }
    for (const auto &kv : layout_map_) {
      if (kv.first->data.same_as(buffer->data)) {
        return kv.second;
      }
      if (kv.first->name == buffer->name) {
        return kv.second;
      }
    }
    return Optional<Layout>();
  }

  PrimExpr VisitExpr_(const tirx::CallNode *op) final {
    if (op->op.same_as(tl::tma_load()) ||
        op->op.same_as(tl::tma_load_im2col()) ||
        op->op.same_as(tl::tma_load_multicast()) ||
        op->op.same_as(tl::tma_store()) ||
        op->op.same_as(tl::tma_load_gather4()) ||
        op->op.same_as(tl::tma_store_scatter4())) {
      // skip tma related calls, as they were transformed implicitly.
      has_tma_ = true;
      in_tma_context_ = true;
      auto call = Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
      in_tma_context_ = false;
      return call;
    }
    if (op->op.same_as(tl::tma_store_cluster())) {
      // SM-to-SM bulk async copy does not use a tensor-map descriptor, so
      // shared-memory swizzle must still be reflected in pointer/index
      // remapping.
      return Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
    }

    if (is_ptx_) {
      return Downcast<Call>(op);
    }

    // Handle ptx_ldmatrix
    if (op->op.same_as(builtin::ptx_ldmatrix())) {
      is_ptx_ = true;
      auto call = Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
      is_ptx_ = false;
      // form: T.ptx_ldmatrix(..., smem_ptr, smem_offset)
      // smem_ptr: T.tvm_access_ptr(ptype, data, offset, extent, rw_mask)
      // or T.address_of(buffer, offset)
      PrimExpr access_ptr = call->args[5];
      PrimExpr smem_offset = call->args[6];
      Call access_ptr_call = Downcast<Call>(access_ptr);

      // Handle both tvm_access_ptr and address_of
      if (access_ptr_call->op.same_as(builtin::tvm_access_ptr())) {
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, smem_offset, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(5, new_access_ptr.expr);
          new_call->args.Set(6, IntImm(smem_offset->dtype, 0));
        }
      } else if (access_ptr_call->op.same_as(builtin::address_of())) {
        Optional<PrimExpr> resolved =
            ResolveBufferLoad(access_ptr_call->args[0]);
        ICHECK(resolved.defined())
            << "Invalid address_of argument for permuted layout: "
            << access_ptr_call->args[0];
        PrimExpr load_expr = resolved.value();
        if (!load_expr.same_as(access_ptr_call->args[0])) {
          auto call_node = call.CopyOnWrite();
          call_node->args.Set(
              5, Call(access_ptr_call->dtype, access_ptr_call->op, {load_expr},
                      access_ptr_call->annotations, access_ptr_call->span));
          access_ptr_call = Downcast<Call>(call->args[5]);
          access_ptr = call->args[5];
        }
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, smem_offset, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(5, new_access_ptr.expr);
          new_call->args.Set(6, IntImm(smem_offset->dtype, 0));
        }
      } else if (access_ptr_call->op.same_as(tl::access_ptr())) {
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, smem_offset, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(5, new_access_ptr.expr);
          new_call->args.Set(6, IntImm(smem_offset->dtype, 0));
        }
      } else {
        LOG(FATAL) << "Invalid access ptr for permuted layout: " << access_ptr;
      }
      return call;
    }

    if (op->op.same_as(tl::ptx_ldmatrix())) {
      is_ptx_ = true;
      auto call = Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
      is_ptx_ = false;
      // form: T.ptx_ldmatrix(..., smem_ptr, smem_offset)
      // smem_ptr: T.tvm_access_ptr(ptype, data, offset, extent, rw_mask)
      // or T.address_of(buffer, offset)
      PrimExpr access_ptr = call->args[2];
      Call access_ptr_call = Downcast<Call>(access_ptr);

      // Handle both tvm_access_ptr and address_of
      if (access_ptr_call->op.same_as(builtin::tvm_access_ptr())) {
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, std::nullopt, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(2, new_access_ptr.expr);
        }
      } else if (access_ptr_call->op.same_as(builtin::address_of())) {
        Optional<PrimExpr> resolved =
            ResolveBufferLoad(access_ptr_call->args[0]);
        ICHECK(resolved.defined())
            << "Invalid address_of argument for permuted layout: "
            << access_ptr_call->args[0];
        PrimExpr load_expr = resolved.value();
        if (!load_expr.same_as(access_ptr_call->args[0])) {
          auto call_node = call.CopyOnWrite();
          call_node->args.Set(
              2, Call(access_ptr_call->dtype, access_ptr_call->op, {load_expr},
                      access_ptr_call->annotations, access_ptr_call->span));
          access_ptr_call = Downcast<Call>(call->args[2]);
          access_ptr = call->args[2];
        }
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, std::nullopt, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(2, new_access_ptr.expr);
        }
      } else if (access_ptr_call->op.same_as(tl::access_ptr())) {
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, std::nullopt, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(2, new_access_ptr.expr);
        }
      } else {
        LOG(FATAL) << "Invalid access ptr for permuted layout: " << access_ptr;
      }
      return call;
    }

    // Handle tl::ptx_stmatrix
    if (op->op.same_as(tl::ptx_stmatrix())) {
      is_ptx_ = true;
      auto call = Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
      is_ptx_ = false;
      // form: T.ptx_stmatrix(trans, num, smem_ptr, value0, value1, ...,
      // [shape]) smem_ptr: T.tvm_access_ptr(ptype, data, offset, extent,
      // rw_mask) or T.address_of(buffer, offset)
      PrimExpr access_ptr = call->args[2];
      Call access_ptr_call = Downcast<Call>(access_ptr);

      // Handle both tvm_access_ptr and address_of
      if (access_ptr_call->op.same_as(builtin::tvm_access_ptr())) {
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, std::nullopt, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(2, new_access_ptr.expr);
        }
      } else if (access_ptr_call->op.same_as(builtin::address_of())) {
        Optional<PrimExpr> resolved =
            ResolveBufferLoad(access_ptr_call->args[0]);
        ICHECK(resolved.defined())
            << "Invalid address_of argument for permuted layout: "
            << access_ptr_call->args[0];
        PrimExpr load_expr = resolved.value();
        if (!load_expr.same_as(access_ptr_call->args[0])) {
          auto call_node = call.CopyOnWrite();
          call_node->args.Set(
              2, Call(access_ptr_call->dtype, access_ptr_call->op, {load_expr},
                      access_ptr_call->annotations, access_ptr_call->span));
          access_ptr_call = Downcast<Call>(call->args[2]);
          access_ptr = call->args[2];
        }
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, std::nullopt, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(2, new_access_ptr.expr);
        }
      } else if (access_ptr_call->op.same_as(tl::access_ptr())) {
        auto new_access_ptr =
            HandleAccessPtrAndOffset(access_ptr, std::nullopt, call->dtype);
        if (new_access_ptr.rewritten) {
          auto new_call = call.CopyOnWrite();
          new_call->args.Set(2, new_access_ptr.expr);
        }
      } else {
        LOG(FATAL) << "Invalid access ptr for permuted layout: " << access_ptr;
      }
      return call;
    }

    // Handle mma_store
    if (op->op.same_as(builtin::mma_store())) {
      is_ptx_ = true;
      auto call = Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
      is_ptx_ = false;
      // because we will directly store result to Buffer instead of calling
      // mma_store now
      auto access_ptr = call->args[2];
      auto new_access_ptr =
          HandleAccessPtrAndOffset(access_ptr, std::nullopt, call->dtype);
      if (new_access_ptr.rewritten) {
        auto new_call = call.CopyOnWrite();
        new_call->args.Set(2, new_access_ptr.expr);
      }
      return call;
    }

    // Handle standalone tvm_access_ptr calls with layout transformation
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      auto call = Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
      auto new_access_ptr =
          HandleAccessPtrAndOffset(call, std::nullopt, call->dtype);
      if (new_access_ptr.rewritten) {
        return new_access_ptr.expr;
      }
      return call;
    }

    // Default: visit normally
    auto call = Downcast<Call>(IRMutatorWithAnalyzer::VisitExpr_(op));
    return call;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(IRMutatorWithAnalyzer::VisitExpr_(op));
    if (is_ptx_) {
      return load;
    }
    auto buffer = load->buffer;
    if (buffer_remap_.count(buffer)) {
      auto new_indices = layout_map_[buffer]->Forward(load->indices);
      auto new_buffer = buffer_remap_[load->buffer];
      layout_remap_.Set(new_buffer, layout_map_[load->buffer]);
      return BufferLoad(new_buffer, new_indices, /*predicate=*/std::nullopt,
                        load->span);
    } else if (var_remap_.count(buffer->data)) {
      auto new_buffer =
          Buffer(var_remap_[buffer->data], buffer->dtype, buffer->shape,
                 buffer->strides, buffer->elem_offset, buffer->name,
                 buffer->data_alignment, buffer->offset_factor,
                 buffer->buffer_type, {}, buffer->span);
      return BufferLoad(new_buffer, load->indices, /*predicate=*/std::nullopt,
                        load->span);
    }
    return load;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto store = Downcast<BufferStore>(IRMutatorWithAnalyzer::VisitStmt_(op));
    auto buffer = store->buffer;
    if (buffer_remap_.count(buffer)) {
      auto new_indices = layout_map_[buffer]->Forward(store->indices);
      auto new_buffer = buffer_remap_[store->buffer];
      layout_remap_.Set(new_buffer, layout_map_[store->buffer]);
      return BufferStore(new_buffer, store->value, new_indices,
                         /*predicate=*/std::nullopt, store->span);
    } else if (var_remap_.count(buffer->data)) {
      auto new_buffer =
          Buffer(var_remap_[buffer->data], buffer->dtype, buffer->shape,
                 buffer->strides, buffer->elem_offset, buffer->name,
                 buffer->data_alignment, buffer->offset_factor,
                 buffer->buffer_type, {}, buffer->span);
      return BufferStore(new_buffer, store->value, store->indices,
                         /*predicate=*/std::nullopt, store->span);
    }
    return store;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    auto var = Downcast<Var>(IRMutatorWithAnalyzer::VisitExpr_(op));
    if (buffer_data_to_buffer_.count(var)) {
      auto buffer = buffer_data_to_buffer_[var];
      if (buffer_remap_.count(buffer))
        return buffer_remap_[buffer]->data;
    }
    return var;
  }

  bool IsBlockUniform(const PrimExpr &expr) const {
    ConstrSet constraints;
    bool supported = true;
    bool uses_thread = false;
    std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> visited;
    std::function<void(const PrimExpr &)> collect = [&](const PrimExpr &value) {
      PostOrderVisit(value, [&](const ObjectRef &node) {
        if (auto var = node.as<Var>()) {
          if (!visited.insert(var.value()).second ||
              uniform_vars_.count(var.value())) {
            return;
          }
          if (thread_binding_.defined() &&
              var.value().same_as(thread_binding_->var)) {
            uses_thread = true;
          } else if (auto bind = uniformity_bindings_.Get(var.value())) {
            collect(bind.value());
            constraints.AddConstr(var.value(), bind.value());
          } else {
            supported = false;
          }
        } else if (node.as<BufferLoadNode>() || node.as<CallNode>() ||
                   node.as<ProducerLoadNode>() || node.as<ReduceNode>()) {
          supported = false;
        }
      });
    };
    collect(expr);
    if (!supported || !uses_thread) {
      return supported;
    }
    if (!expr.dtype().is_scalar() ||
        !(expr.dtype().is_bool() || expr.dtype().is_int() ||
          expr.dtype().is_uint())) {
      return false;
    }
    constraints.AddConstr(thread_binding_->var, thread_binding_->dom);
    return constraints.CanProveBlockUniform(expr, {thread_binding_->var});
  }

  // A divergent break affects the rest of this iteration and the start of
  // later iterations. Inspect the whole body before lowering its first copy.
  class LoopExitDetector : public StmtVisitor {
  public:
    explicit LoopExitDetector(LowerTileOpPass &lowering)
        : lowering_(lowering) {}

    bool MayDiverge(const Stmt &body) {
      VisitStmt(body);
      return divergent_;
    }

  private:
    // Exits in nested loops target the nested loop.
    void VisitStmt_(const ForNode *) final {}
    void VisitStmt_(const WhileNode *) final {}

    void VisitStmt_(const BindNode *op) final {
      lowering_.uniformity_bindings_.Set(op->var, op->value);
    }

    void VisitStmt_(const EvaluateNode *op) final {
      if (const auto *call = op->value.as<CallNode>()) {
        if (call->op.same_as(tl::loop_break()) ||
            call->op.same_as(builtin::break_loop()) ||
            call->op.same_as(builtin::continue_loop())) {
          ++exits_;
        }
      }
    }

    template <typename Node>
    void VisitGuard(const Node *op, const PrimExpr &predicate) {
      int previous = exits_;
      StmtVisitor::VisitStmt_(op);
      if (exits_ != previous && !lowering_.IsBlockUniform(predicate)) {
        divergent_ = true;
      }
    }

    void VisitStmt_(const IfThenElseNode *op) final {
      VisitGuard(op, op->condition);
    }

    void VisitStmt_(const SBlockRealizeNode *op) final {
      VisitGuard(op, op->predicate);
    }

    LowerTileOpPass &lowering_;
    int exits_{0};
    bool divergent_{false};
  };

  template <typename Node>
  Stmt VisitGuardedStmt(const Node *op, const PrimExpr &predicate) {
    bool saved = in_divergent_branch_;
    in_divergent_branch_ = saved || !IsBlockUniform(predicate);
    Stmt stmt = IRMutatorWithAnalyzer::VisitStmt_(op);
    in_divergent_branch_ = saved;
    return stmt;
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    if (ws_partition_branch_.same_as(GetRef<IfThenElse>(op))) {
      // Each side is a contiguous group of whole warps. The base visitor
      // narrows thread_bounds per side; staging checks both fragment owners
      // against those bounds and ThreadSync emits the group's partial barrier.
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }
    return VisitGuardedStmt(op, op->condition);
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    bool saved = in_divergent_branch_;
    in_divergent_branch_ =
        saved || LoopExitDetector(*this).MayDiverge(op->body);
    Stmt result = VisitGuardedStmt(op, op->condition);
    in_divergent_branch_ = saved;
    return result;
  }

  Stmt VisitStmt_(const SBlockRealizeNode *op) final {
    return VisitGuardedStmt(op, op->predicate);
  }

  Stmt VisitStmt_(const BindNode *op) final {
    uniformity_bindings_.Set(op->var, op->value);
    PrimExpr value = this->VisitExpr(op->value);
    bool recorded = false;
    if (value->IsInstance<BufferLoadNode>()) {
      bind_var_to_expr_[op->var] = value;
      recorded = true;
    }
    if (SideEffect(value) <= CallEffectKind::kPure) {
      analyzer_->Bind(op->var, value);
    }
    if (value.same_as(op->value)) {
      return GetRef<Stmt>(op);
    } else {
      auto n = this->CopyOnWrite(op);
      n->value = value;
      return Stmt(n);
    }
  }

  /**
   * @brief Handle an Evaluate node, lowering a detected tile operator to TIR.
   *
   * This visit implementation detects whether the Evaluate node represents a
   * tile operator invocation (via ParseOperator). If no tile operator is found
   * or the call targets a global function, the node is delegated to the base
   * visitor.
   *
   * When a tile operator is present, the method:
   * - Builds a workspace-allocation callback that creates a dynamic shared
   * buffer named "workspace" (storage scope "shared.dyn") and returns its write
   *   access pointer.
   * - Determines thread bounds for lowering from the analyzer's constant-int
   *   information for the thread binding; if unavailable, a default range
   *   [0,1) is used.
   * - Invokes tile_op->Lower(...) with LowerArgs containing target, thread
   *   bounds, the logical thread index, the workspace callback, layout and
   *   buffer remap maps, and the list of GEMM-involved buffer vars; the
   *   analyzer is passed through for use during lowering.
   *
   * The lowered statement returned by the operator is then visited by the base
   * IRMutatorWithAnalyzer and that result is returned.
   *
   * @return Stmt The (possibly transformed) statement after lowering or base
   * visitor processing.
   */
  Stmt VisitStmt_(const AllocBufferNode *op) final {
    auto buffer = op->buffer;
    if (buffer_remap_.count(buffer)) {
      auto node = Downcast<AllocBuffer>(IRMutatorWithAnalyzer::VisitStmt_(op));
      node.CopyOnWrite()->buffer = buffer_remap_[buffer];
      return std::move(node);
    }
    if (IsFragmentBuffer(buffer)) {
      const auto *ptr_type =
          TVM_TYPE_AS(buffer->data->type_annotation, PointerTypeNode);
      Type new_type = PointerType(ptr_type->element_type, "local");
      Var new_var;
      if (var_remap_.count(buffer->data)) {
        new_var = var_remap_[buffer->data];
      } else {
        new_var = Var(buffer->data->name_hint, new_type);
        var_remap_.Set(buffer->data, new_var);
      }
      Buffer new_buf(new_var, buffer->dtype, buffer->shape, buffer->strides,
                     buffer->elem_offset, buffer->name, buffer->data_alignment,
                     buffer->offset_factor, buffer->buffer_type, {},
                     buffer->span);
      buffer_remap_.Set(buffer, new_buf);
      auto node = Downcast<AllocBuffer>(IRMutatorWithAnalyzer::VisitStmt_(op));
      node.CopyOnWrite()->buffer = new_buf;
      return std::move(node);
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const CallNode *call = op->value.as<CallNode>();
    // Do not analysis the call node to the global function.
    if (call && call->op.as<GlobalVarNode>())
      return Downcast<Evaluate>(IRMutatorWithAnalyzer::VisitStmt_(op));

    auto tile_op = ParseOperator(GetRef<Stmt>(op), block_annotations_);
    if (!tile_op.defined())
      return IRMutatorWithAnalyzer::VisitStmt_(op);

    Range thread_bounds = CurrentThreadBounds();

    // Convert bind_var_to_expr_ to Map<Var, PrimExpr> for LowerArgs
    Map<Var, PrimExpr> bind_var_to_expr;
    for (const auto &[var, expr] : bind_var_to_expr_) {
      bind_var_to_expr.Set(var, expr);
    }

    AllocSharedWorkspaceCallback alloc_shared_workspace_callback =
        [this](Array<PrimExpr> shape, DataType dtype, std::string name) {
          String shared_scope = "shared.dyn";
          if (target_->GetTargetDeviceType() == kDLWebGPU) {
            // WebGPU workgroup memory cannot vary in size per dispatch.
            // Its codegen emits workgroupBarrier() for the "shared" scope.
            shared_scope = "shared";
            for (size_t i = 0; i < shape.size(); ++i) {
              PrimExpr extent = analyzer_->Simplify(shape[i]);
              ICHECK(extent.as<IntImmNode>())
                  << "WebGPU shared workspace requires a constant shape, got "
                  << shape;
              shape.Set(i, extent);
            }
          }
          auto workspace = decl_buffer(std::move(shape), dtype, std::move(name),
                                       shared_scope);
          // Record workspace under the innermost block scope so its lifetime
          // covers the statements that requested it and does not sink into
          // subsequently created inner blocks (e.g., GEMM macro blocks).
          if (!workspace_stack_.empty()) {
            workspace_stack_.back().push_back(workspace);
          } else {
            // Fallback: create a temporary frame (should be rare)
            workspace_stack_.emplace_back(Array<Buffer>{workspace});
          }
          return workspace;
        };

    AddWorkspaceCallback add_workspace_callback =
        [alloc_shared_workspace_callback](int num_elem, DataType dtype) {
          return alloc_shared_workspace_callback({PrimExpr(num_elem)}, dtype,
                                                 "workspace")
              .access_ptr(kAccessReadWrite);
        };

    AllocMBarrierCallback mbarrier_callback =
        [this](int arrive_count, std::optional<std::string> name) -> int {
      if (!mbarrier_buffer_.defined()) {
        mbarrier_buffer_ =
            CreateMBarrierBuffer(name.value_or(injected_mbarrier_name_), 1);
      }
      int id = mbarrier_count_++;
      mbarrier_arrive_counts_.push_back(arrive_count);
      return id;
    };

    UpdateBarrierArriveCallback barrier_arrive_callback = [this](Var data_var,
                                                                 PrimExpr n) {
      barrier_arrive_updates_[data_var] = n;
    };

    RequireSmemAlignmentCallback require_smem_alignment_callback =
        [this](Var data_var, int alignment) {
          String key = data_var->name_hint;
          auto it = smem_alignment_map_.find(key);
          int64_t prev =
              it != smem_alignment_map_.end() ? (*it).second->value : 0;
          if (alignment > prev) {
            smem_alignment_map_.Set(key, IntImm(DataType::Int(32), alignment));
          }
        };

    LowerArgs lower_args;
    lower_args.target = target_;
    lower_args.thread_bounds = thread_bounds;
    lower_args.thread_index = CurrentThreadIndex();
    lower_args.layout_map = layout_map_;
    lower_args.buffer_remap = buffer_remap_;
    lower_args.bind_var_to_expr = bind_var_to_expr;
    lower_args.mbar_phase_expr = loop_mbar_phase_stack_.empty()
                                     ? PrimExpr(IntImm(DataType::Int(32), 0))
                                     : loop_mbar_phase_stack_.back();
    lower_args.mbarrier_buffer = &mbarrier_buffer_;
    lower_args.cluster_size = cluster_size_;
    lower_args.is_block_uniform = [this](const PrimExpr &expr) {
      return IsBlockUniform(expr);
    };
    lower_args.in_divergent_branch = in_divergent_branch_;
    lower_args.has_multi_dim_thread_block = has_multi_dim_thread_block_;
    lower_args.add_workspace = add_workspace_callback;
    lower_args.alloc_shared_workspace = alloc_shared_workspace_callback;
    lower_args.alloc_mbarrier = mbarrier_callback;
    lower_args.update_barrier_arrive = barrier_arrive_callback;
    lower_args.require_smem_alignment = require_smem_alignment_callback;

    auto lowered = tile_op->Lower(lower_args, analyzer_);
    // Let the whole lowered subtree inherit the source location of the tile
    // op statement, keeping any finer-grained spans already present.
    StampSubtreeSpans(lowered, op->span);

    return IRMutatorWithAnalyzer::VisitStmt(lowered);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    IfThenElse saved_partition = ws_partition_branch_;
    if (op->attr_key == attr::kWarpSpecializationScope &&
        thread_binding_.defined() && TargetIsCuda(target_)) {
      if (auto branch = op->body.as<IfThenElse>()) {
        const auto *split = branch.value()->condition.as<LTNode>();
        if (split && split->a.same_as(thread_binding_->var)) {
          const auto *cut = split->b.as<IntImmNode>();
          int warp_size = TargetCudaGetWarpSize(target_);
          if (cut && cut->value > 0 && cut->value < thread_block_size_ &&
              cut->value % warp_size == 0 &&
              thread_block_size_ % warp_size == 0) {
            ws_partition_branch_ = branch.value();
          }
        }
      }
    }
    bool saved_multi_dim_thread_block = has_multi_dim_thread_block_;
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      ICHECK_NE(iv->thread_tag.length(), 0U);
      if (iv->thread_tag == "blockIdx.x" || iv->thread_tag == "blockIdx.y" ||
          iv->thread_tag == "blockIdx.z") {
        uniform_vars_.insert(iv->var);
      } else if (iv->thread_tag == "threadIdx.x") {
        thread_binding_ = iv;
        ICHECK(iv->dom->extent.as<IntImmNode>());
        thread_block_size_ = iv->dom->extent.as<IntImmNode>()->value;
      } else if (iv->thread_tag == "threadIdx.y" ||
                 iv->thread_tag == "threadIdx.z") {
        if (!is_one(op->value)) {
          has_multi_dim_thread_block_ = true;
        }
      }
    }
    Stmt res = arith::IRMutatorWithAnalyzer::VisitStmt_(op);
    has_multi_dim_thread_block_ = saved_multi_dim_thread_block;
    ws_partition_branch_ = saved_partition;
    return res;
  }

  /**
   * @brief Handle a Parallel For node, lowering it based on the layout
   * annotation.
   *
   * This method checks if the For node has a parallel_loop_layout annotation.
   * If the For node is a parallel loop (ForKind::kParallel):
   * - It must have the parallel_loop_layout annotation, otherwise an error is
   *   raised.
   * - The loop is partitioned and vectorized based on the annotated layout.
   * - If a predicate annotation exists, the loop is wrapped with an IfThenElse.
   *
   * Special handling for reducers and local buffers:
   * - If the loop stores into local buffers, thread partitioning is skipped.
   * - If the loop only manipulates local buffers, thread partitioning is
   * skipped.
   * - If reducers are present, vectorization is skipped.
   * - Vectorization is only applied if non-local buffers or vectorizable casts
   *   are present.
   *
   * @return Stmt The lowered statement.
   */
  Stmt VisitStmt_(const ForNode *op) final {
    bool uniform_loop =
        op->kind != ForKind::kParallel && op->kind != ForKind::kThreadBinding &&
        IsBlockUniform(op->min) && IsBlockUniform(op->extent) &&
        (!op->step.defined() || IsBlockUniform(op->step.value()));
    if (uniform_loop) {
      uniform_vars_.insert(op->loop_var);
    }
    bool pushed_loop_mbar_phase = false;
    if (op->kind == ForKind::kSerial) {
      // Compiler-generated barriers are allocated per lowered tile-op site, so
      // their phase follows this loop's invocation count, not pipeline depth.
      DataType loop_dtype = op->loop_var.dtype();
      PrimExpr step = op->step.defined() ? op->step.value()
                                         : PrimExpr(make_const(loop_dtype, 1));
      PrimExpr loop_epoch =
          analyzer_->Simplify(FloorDiv(op->loop_var - op->min, step));
      PrimExpr phase =
          analyzer_->Simplify(FloorMod(loop_epoch, make_const(loop_dtype, 2)));
      loop_mbar_phase_stack_.push_back(phase);
      pushed_loop_mbar_phase = true;
    }

    // Save the enclosing bindings before visiting the body. Partitioning
    // substitutes logical indices in nested loop ranges without changing their
    // Var identities, so lowering must not reuse the original body's bindings.
    auto lowering_analyzer = analyzer_->Clone();
    bool saved = in_divergent_branch_;
    in_divergent_branch_ =
        saved || !uniform_loop || LoopExitDetector(*this).MayDiverge(op->body);
    For for_node = Downcast<For>(arith::IRMutatorWithAnalyzer::VisitStmt_(op));
    in_divergent_branch_ = saved;
    if (pushed_loop_mbar_phase) {
      loop_mbar_phase_stack_.pop_back();
    }

    // Only process parallel loops
    if (op->kind != ForKind::kParallel) {
      return for_node;
    }

    // For nested parallel loops, the annotation is placed on the outermost
    // loop. Inner parallel loops without annotation should be skipped here –
    // they will be processed as part of the outer loop's partitioning.
    // Rationale: inner loops cannot govern their outer loops; the outermost
    // loop is the correct place to carry layout so we can rewrite the whole
    // nested region in one place.
    if (!op->annotations.count(attr::kParallelLoopLayout)) {
      return for_node;
    }

    auto loop_layout = Downcast<Fragment>(
        op->annotations.Get(attr::kParallelLoopLayout).value());
    // Get predicate if it exists
    Optional<PrimExpr> predicate;
    if (op->annotations.count(attr::kParallelLoopPredicate)) {
      predicate = Downcast<PrimExpr>(
          op->annotations.Get(attr::kParallelLoopPredicate).value());
    }
    bool require_padding_guard = false;
    if (auto padding_guard_anno =
            op->annotations.Get(attr::kParallelLoopRequiresPaddingGuard)) {
      if (auto padding_guard_bool =
              padding_guard_anno.value().try_cast<Bool>()) {
        require_padding_guard = padding_guard_bool.value()->value;
      } else if (auto padding_guard_int =
                     padding_guard_anno.value().as<IntImmNode>()) {
        require_padding_guard = padding_guard_int->value != 0;
      } else {
        LOG(WARNING) << "Loop annotation `"
                     << attr::kParallelLoopRequiresPaddingGuard
                     << "` expects Bool value (True/False), but got "
                     << padding_guard_anno.value().GetTypeKey()
                     << ". Ignore override.";
      }
    }
    bool parallel_prefer_async = false;
    if (auto prefer_async_anno = op->annotations.Get(attr::kLoopPreferAsync)) {
      if (auto prefer_async_bool = prefer_async_anno.value().try_cast<Bool>()) {
        parallel_prefer_async = prefer_async_bool.value()->value;
      } else {
        LOG(WARNING) << "Loop annotation `" << attr::kLoopPreferAsync
                     << "` expects Bool value (True/False), but got "
                     << prefer_async_anno.value().GetTypeKey()
                     << ". Ignore override.";
      }
    }
    bool parallel_async_without_async_commit_wait = false;
    if (auto no_commit_wait_anno =
            op->annotations.Get(attr::kParallelAsyncWithoutAsyncCommitWait)) {
      if (auto no_commit_wait_bool =
              no_commit_wait_anno.value().try_cast<Bool>()) {
        parallel_async_without_async_commit_wait =
            no_commit_wait_bool.value()->value;
      } else {
        LOG(WARNING) << "Loop annotation `"
                     << attr::kParallelAsyncWithoutAsyncCommitWait
                     << "` expects Bool value (True/False), but got "
                     << no_commit_wait_anno.value().GetTypeKey()
                     << ". Ignore override.";
      }
    }

    auto root = GetRef<For>(op);

    // Check if the loop writes to any non-local buffer or touches a fragment.
    // Thread partitioning is unnecessary when all stores target local buffers
    // and there are no fragment accesses.
    // For example:
    //   for i in T.Parallel(1024):
    //     A_local[i] = A_global[i]
    // Here, A_local is a register-local buffer held independently by each
    // thread, so explicit thread binding is not required.

    // NOTE: For cases when stores to both local and non-local buffers exist
    // (mixed case), we still conservatively assume that thread partitioning is
    // needed. In such case, the programmer should carefully consider the
    // access patterns of the mixed accesses to ensure correctness.

    // Element-level intrinsics (e.g. atomic_add) pass non-local buffer
    // pointers via tvm_access_ptr / tl::access_ptr inside CallNodes.
    bool has_non_local_store = false;
    bool has_fragment_access = false;
    PostOrderVisit(root, [&](const ObjectRef &obj) {
      if (const auto *load = obj.as<BufferLoadNode>()) {
        if (IsFragmentBuffer(load->buffer)) {
          has_fragment_access = true;
        }
      } else if (const auto *store = obj.as<BufferStoreNode>()) {
        if (IsFragmentBuffer(store->buffer)) {
          has_fragment_access = true;
        }
        if (!IsLocalBuffer(store->buffer)) {
          has_non_local_store = true;
        }
      } else if (const auto *call = obj.as<CallNode>()) {
        if (call->op.same_as(builtin::tvm_access_ptr())) {
          // tvm_access_ptr format: (dtype, data, offset, extent, rw_mask)
          auto buffer_var = call->args[1].as<VarNode>();
          if (buffer_var) {
            Var var = GetRef<Var>(buffer_var);
            auto it = buffer_map_.find(var);
            if (it != buffer_map_.end()) {
              if (IsFragmentBuffer(it->second)) {
                has_fragment_access = true;
              }
              if (!IsLocalBuffer(it->second)) {
                has_non_local_store = true;
              }
            }
          }
        } else if (call->op.same_as(tl::access_ptr())) {
          // tl::access_ptr format: (BufferLoad, extent, rw_mask)
          if (const auto *load = call->args[0].as<BufferLoadNode>()) {
            if (IsFragmentBuffer(load->buffer)) {
              has_fragment_access = true;
            }
            if (!IsLocalBuffer(load->buffer)) {
              has_non_local_store = true;
            }
          }
        } else if (call->op.same_as(builtin::address_of())) {
          // call_extern may pass address_of(non-local-buffer) pointers, and
          // PostOrderVisit reaches the address_of call directly.
          if (const auto *load = call->args[0].as<BufferLoadNode>()) {
            if (IsFragmentBuffer(load->buffer)) {
              has_fragment_access = true;
            }
            if (!IsLocalBuffer(load->buffer)) {
              has_non_local_store = true;
            }
          }
        }
      }
    });

    // Determine if this loop requires thread partitioning. Fragment accesses
    // must be partitioned together with their layout rewrite: once a logical
    // fragment index is lowered to a physical per-thread slot, the logical loop
    // iteration has to be owned by the corresponding thread.
    bool parallel_loop = has_non_local_store || has_fragment_access;

    Stmt lowered = LowerParallelLoop(
        for_node, loop_layout, CurrentThreadIndex(), lowering_analyzer.get(),
        layout_map_, predicate, parallel_loop, require_padding_guard);

    // Only parallel-loop lowering needs PTX cp.async injection. Thread-level
    // lowering does not require converting eligible global->shared copies to
    // `tir.ptx_cp_async`.
    if (TargetCudaHasAsyncCopy(target_)) {
      tvm::transform::PassContext ctx = tvm::transform::PassContext::Current();
      bool auto_async_copy_enabled =
          ctx->GetConfig<Bool>(kEnableAsyncCopy, Bool(true)).value();
      bool should_inject_async_copy =
          parallel_prefer_async ||
          (auto_async_copy_enabled && parallel_async_without_async_commit_wait);
      if (should_inject_async_copy) {
        auto inject_result = InjectPTXAsyncCopy(
            lowered, parallel_async_without_async_commit_wait);
        lowered = inject_result.stmt;
      }
    }
    // Stamp after PTX async-copy injection so injected nodes are covered too.
    StampSubtreeSpans(lowered, op->span);
    return lowered;
  }

  Range CurrentThreadBounds() const {
    return ComputeThreadBounds(thread_binding_, *analyzer_);
  }

  // Logical thread index handed to lowering helpers: the real threadIdx.x
  // Var when a thread_extent binding exists, otherwise constant 0 (e.g. CPU
  // serial launch). Never an unbound synthetic Var.
  PrimExpr CurrentThreadIndex() const {
    if (thread_binding_.defined()) {
      return thread_binding_->var;
    }
    return IntImm(DataType::Int(32), 0);
  }

  void RecordSafeValueAnnotations(const SBlockNode *op) {
    if (!op->annotations.count(attr::kSafeValueMap)) {
      return;
    }
    auto map = Downcast<Map<Var, PrimExpr>>(
        op->annotations.Get(attr::kSafeValueMap).value());
    for (const auto &[var, safe_value] : map) {
      safe_value_map_.Set(var, safe_value);
    }
  }

  Target target_;
  Map<String, Any> block_annotations_;
  Map<Var, Buffer> buffer_data_to_buffer_;
  Map<Var, PrimExpr> safe_value_map_;
  Map<Buffer, Layout> layout_map_;
  Map<Buffer, Layout> layout_remap_;
  Map<Buffer, Buffer> buffer_remap_;
  // Real threadIdx.x binding of the enclosing thread_extent scope, when one
  // exists. Stays undefined for targets without thread bindings (e.g. CPU).
  Map<Var, PrimExpr> uniformity_bindings_;
  IterVar thread_binding_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> uniform_vars_;
  IfThenElse ws_partition_branch_{nullptr};
  bool in_divergent_branch_{false};
  bool has_multi_dim_thread_block_{false};
  size_t thread_block_size_ = 0;
  // Product of cluster_dims from block annotation (default 1).
  int cluster_size_ = 1;
  // Stack of per-Block workspace buffers gathered while visiting children
  std::vector<Array<Buffer>> workspace_stack_;
  // Counter and arrive-counts for mbarrier allocation via
  // alloc_mbarrier callback. Used to inject a barrier buffer with
  // barrier_init annotation into the root block after all tile ops are lowered.
  int mbarrier_count_{0};
  std::vector<int> mbarrier_arrive_counts_;
  // The shared.barrier scope buffer created lazily by alloc_mbarrier callback.
  Optional<Buffer> mbarrier_buffer_;
  // Fallback phase for a tile-op barrier local to the nearest serial loop.
  std::vector<PrimExpr> loop_mbar_phase_stack_;
  // For ptx Node, we need to remap the buffer and indices
  // By access CallNode instead of BufferLoad Node.
  bool is_ptx_{false};
  std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>
      bind_var_to_expr_;
  // Mapping from data Var of a Buffer to Buffer, for lookup
  std::unordered_map<Var, Buffer, ObjectPtrHash, ObjectPtrEqual> buffer_map_;
  Map<Var, Var> var_remap_;
  bool has_tma_{false};
  // Flag to indicate we are inside a TMA context (tma_load, tma_load_im2col,
  // tma_store). When true, HandleAccessPtrAndOffset only updates buffer data
  // without recomputing indices, since swizzle is encoded in TMA descriptor
  // parameters rather than in memory indices.
  bool in_tma_context_{false};
  // Pending barrier arrive-count overrides from multi-TMA cluster copies.
  std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>
      barrier_arrive_updates_;
  // Per-buffer shared-memory alignment requirements (bytes) reported by op
  // lowerings via the require_smem_alignment callback, keyed by the data Var's
  // name hint. Written back as the kSmemAlignmentMap PrimFunc attribute.
  Map<String, IntImm> smem_alignment_map_;
};

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass LowerTileOp() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    return LowerTileOpPass::Substitute(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.LowerTileOp", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerTileOp", LowerTileOp);
}
} // namespace transform

} // namespace tl
} // namespace tvm
