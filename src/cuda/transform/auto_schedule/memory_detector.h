#pragma once

#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/int_set.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <utility>
#include <vector>

#include "op/builtin.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"

namespace tvm {
namespace tl {
namespace cuda {

using namespace tirx;
using ffi::Array;
using ffi::GetRef;
using ffi::Map;
using ffi::Optional;

// Collect direct tensor regions and scalar-variable accesses from a statement.
// Indices are relaxed over surrounding loop domains, and repeated accesses to
// the same TensorVar are unioned dimension by dimension.
class MemoryAccessDetector {
public:
  MemoryAccessDetector() : impl_(ffi::make_object<Impl>()) {}

  void Analyze(const Stmt &stmt) { impl_->Analyze(stmt); }
  void Analyze(const PrimExpr &expr) { impl_->Analyze(expr); }

  std::vector<TensorRegion> GetReadRegions() const {
    return impl_->GetReadRegions();
  }
  std::vector<TensorRegion> GetWriteRegions() const {
    return impl_->GetWriteRegions();
  }
  std::vector<Var> GetReadVars() const { return impl_->GetReadVars(); }
  std::vector<Var> GetWriteVars() const { return impl_->GetWriteVars(); }

private:
  class Impl : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    void Reset() {
      read_buffers_.clear();
      write_buffers_.clear();
      read_regions_.clear();
      write_regions_.clear();
      dom_map_.clear();
      let_bindings_.clear();
      read_vars_.clear();
      write_vars_.clear();
    }

    void Analyze(const Stmt &stmt) {
      Reset();
      this->Visit(stmt);
    }

    void Analyze(const PrimExpr &expr) {
      Reset();
      this->Visit(expr);
    }

    std::vector<TensorRegion> GetReadRegions() const {
      return CollectRegions(read_buffers_, read_regions_);
    }

    std::vector<TensorRegion> GetWriteRegions() const {
      return CollectRegions(write_buffers_, write_regions_);
    }

    std::vector<Var> GetReadVars() const { return read_vars_; }
    std::vector<Var> GetWriteVars() const { return write_vars_; }

  private:
    Map<Var, sym::IntSet> dom_map_;
    std::vector<TensorVar> read_buffers_;
    std::vector<TensorVar> write_buffers_;
    std::vector<std::vector<sym::IntSet>> read_regions_;
    std::vector<std::vector<sym::IntSet>> write_regions_;
    Map<Var, PrimExpr> let_bindings_;
    std::vector<Var> read_vars_;
    std::vector<Var> write_vars_;

    void Update(std::vector<TensorVar> *buffers,
                std::vector<std::vector<sym::IntSet>> *regions,
                const TensorVar &buffer, std::vector<sym::IntSet> region) {
      UpdateReadVar(buffer);
      for (size_t i = 0; i < buffers->size(); ++i) {
        if ((*buffers)[i].same_as(buffer)) {
          ICHECK_EQ((*regions)[i].size(), region.size());
          for (size_t j = 0; j < region.size(); ++j) {
            (*regions)[i][j] = sym::Union({(*regions)[i][j], region[j]});
          }
          return;
        }
      }
      buffers->push_back(buffer);
      regions->push_back(std::move(region));
    }

    void UpdateReadVar(const Var &var) {
      for (const auto &v : read_vars_) {
        if (v.same_as(var)) {
          return;
        }
      }
      read_vars_.push_back(var);
    }

    void UpdateWriteVar(const Var &var) {
      for (const auto &v : write_vars_) {
        if (v.same_as(var)) {
          return;
        }
      }
      write_vars_.push_back(var);
    }

    void ProcessAccessRegion(const AccessRegion &access) {
      if (!access.region.defined()) {
        return;
      }
      auto tv_opt = access.region->source.as<TensorVar>();
      if (!tv_opt.has_value()) {
        return;
      }
      const TensorVar &buffer = tv_opt.value();
      std::vector<sym::IntSet> int_sets;
      int_sets.reserve(access.region->region.size());
      for (const Range &range : access.region->region) {
        int_sets.push_back(RelaxAccessIndex(range->begin, range->extent));
        this->Visit(range->begin);
        this->Visit(range->extent);
      }
      if (access.access_mask & kAccessRead) {
        Update(&read_buffers_, &read_regions_, buffer, int_sets);
      }
      if (access.access_mask & kAccessWrite) {
        Update(&write_buffers_, &write_regions_, buffer, int_sets);
      }
    }

    void ProcessBufferRegion(const Expr &arg, bool is_read) {
      ProcessAccessRegion(
          NormalizeToAccessRegion(arg, is_read ? kAccessRead : kAccessWrite));
    }

    std::vector<TensorRegion>
    CollectRegions(const std::vector<TensorVar> &buffers,
                   const std::vector<std::vector<sym::IntSet>> &regions) const {
      std::vector<TensorRegion> result;
      result.reserve(buffers.size());
      for (size_t i = 0; i < buffers.size(); ++i) {
        const TensorVar &buffer = buffers[i];
        const std::vector<sym::IntSet> &int_sets = regions[i];
        Array<Range> region;
        size_t ndim = buffer.shape().size();
        size_t region_ndim = int_sets.size();
        ICHECK_EQ(region_ndim, ndim) << "Region dimension " << region_ndim
                                     << " must equal tensor dimension " << ndim;

        region.reserve(ndim);
        for (size_t j = 0; j < ndim; ++j) {
          const sym::IntSet &int_set = int_sets[j];
          Range full = Range::FromMinExtent(MakeZero(buffer.shape()[j].ty()),
                                            buffer.shape()[j]);
          region.push_back(int_set.CoverRange(full).value_or(full));
        }
        result.push_back(
            TensorRegion(buffer, std::move(region), TensorRegionType()));
      }
      return result;
    }

    PrimExpr ResolveLets(const PrimExpr &e) const {
      if (let_bindings_.empty()) {
        return e;
      }
      PrimExpr current = e;
      PrimExpr remapped = SubstituteMap(current, let_bindings_);
      while (!remapped.same_as(current)) {
        current = remapped;
        remapped = SubstituteMap(current, let_bindings_);
      }
      return current;
    }

    sym::IntSet RelaxAccessIndex(const PrimExpr &index,
                                 PrimExpr extent = IntImm::Int32(1)) const {
      PrimExpr base = ResolveLets(index);
      sym::IntSet lo_set = sym::EvalSet(sym::IntSet::Vector(base), dom_map_);
      if (auto ext_val = AsConstInt(extent);
          ext_val.has_value() && *ext_val <= 1) {
        return lo_set;
      }
      PrimExpr ext = ResolveLets(extent);
      if (ext.ty() != base.ty()) {
        ext = prim::cast(ext, base.ty());
      }
      PrimExpr hi = base + ext - MakeOne(base.ty());
      sym::IntSet hi_set = sym::EvalSet(sym::IntSet::Vector(hi), dom_map_);
      return sym::IntSet::Interval(lo_set.min(), hi_set.max());
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
      PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
      Range range = Range::FromMinExtent(op->begin, extent);
      dom_map_.Set(op->var, sym::IntSet::FromRange(range));
      auto intr = StmtExprVisitor::Visit_(op);
      dom_map_.erase(op->var);
      return intr;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
      if (auto intr = this->Visit(op->condition)) {
        return intr;
      }
      if (auto intr = this->Visit(op->then_case)) {
        return intr;
      }
      if (op->else_case.has_value()) {
        if (auto intr = this->Visit(op->else_case.value())) {
          return intr;
        }
      }
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
      if (auto intr = this->Visit(op->value)) {
        return intr;
      }
      if (auto prim_val = op->value.as<PrimExpr>()) {
        let_bindings_.Set(op->var, prim_val.value());
      }
      UpdateWriteVar(op->var);
      return std::nullopt;
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
      UpdateReadVar(GetRef<Var>(op));
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
      if (auto tv_opt = op->source.as<TensorVar>()) {
        const TensorVar &buffer = tv_opt.value();
        size_t num_indices = op->indices.size();
        size_t buffer_ndim = buffer.shape().size();
        ICHECK_EQ(num_indices, buffer_ndim)
            << "TensorLoad indices count " << num_indices
            << " must equal tensor dimension " << buffer_ndim;
        std::vector<sym::IntSet> relaxed_region;
        relaxed_region.reserve(num_indices);
        for (const PrimExpr &index : op->indices) {
          relaxed_region.push_back(RelaxAccessIndex(index));
        }
        Update(&read_buffers_, &read_regions_, buffer,
               std::move(relaxed_region));
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
      if (auto tv_opt = op->dest.as<TensorVar>()) {
        const TensorVar &buffer = tv_opt.value();
        size_t num_indices = op->indices.size();
        size_t buffer_ndim = buffer.shape().size();
        ICHECK_EQ(num_indices, buffer_ndim)
            << "TensorStore indices count " << num_indices
            << " must equal tensor dimension " << buffer_ndim;
        std::vector<sym::IntSet> relaxed_region;
        relaxed_region.reserve(num_indices);
        for (const PrimExpr &index : op->indices) {
          relaxed_region.push_back(RelaxAccessIndex(index));
        }
        Update(&write_buffers_, &write_regions_, buffer,
               std::move(relaxed_region));
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
      static const Op reduce_op = Op::Get("tl.tileop.reduce");

      if (op->op.same_as(tl::region())) {
        ProcessAccessRegion(NormalizeToAccessRegion(GetRef<Expr>(op)));
        return std::nullopt;
      }

      if (op->op.same_as(reduce_op)) {
        if (op->args.size() >= 2U) {
          ProcessBufferRegion(op->args[0], true);
          ProcessBufferRegion(op->args[1], false);
        }
        return std::nullopt;
      }

      if (op->op.same_as(tl::access_ptr())) {
        if (op->args.size() >= 3U) {
          const auto *buffer_load = op->args[0].as<TensorLoadObj>();
          auto mask_opt = AsConstInt(op->args[2].as_or_throw<PrimExpr>());
          if (buffer_load && mask_opt.has_value()) {
            if (auto tv_opt = buffer_load->source.as<TensorVar>()) {
              const TensorVar &buffer = tv_opt.value();
              int rw_mask = static_cast<int>(*mask_opt);
              size_t ndim = buffer.shape().size();
              std::vector<sym::IntSet> region(ndim, sym::IntSet::Nothing());

              auto ext_opt = AsConstInt(op->args[1].as_or_throw<PrimExpr>());
              if (ext_opt.has_value() && buffer_load->indices.size() == ndim) {
                int64_t rem = *ext_opt;
                for (size_t k = ndim; k-- > 0;) {
                  PrimExpr base = buffer_load->indices[k];
                  auto dim_opt = AsConstInt(buffer.shape()[k]);
                  if (rem <= 1) {
                    region[k] = RelaxAccessIndex(base);
                  } else if (dim_opt.has_value()) {
                    int64_t d = *dim_opt;
                    if (rem >= d) {
                      region[k] = sym::IntSet::FromRange(Range::FromMinExtent(
                          MakeZero(buffer.shape()[k].ty()), buffer.shape()[k]));
                      rem = (rem + d - 1) / d;
                    } else {
                      region[k] =
                          RelaxAccessIndex(base, IntImm(base.ty(), rem));
                      rem = 1;
                    }
                  } else {
                    region[k] = sym::IntSet::FromRange(Range::FromMinExtent(
                        MakeZero(buffer.shape()[k].ty()), buffer.shape()[k]));
                    rem = 1;
                  }
                }
              } else {
                for (size_t k = 0; k < ndim; ++k) {
                  region[k] = sym::IntSet::FromRange(Range::FromMinExtent(
                      MakeZero(buffer.shape()[k].ty()), buffer.shape()[k]));
                }
              }

              if (rw_mask & 1) {
                Update(&read_buffers_, &read_regions_, buffer, region);
              }
              if (rw_mask & 2) {
                Update(&write_buffers_, &write_regions_, buffer, region);
              }
              for (const PrimExpr &index : buffer_load->indices) {
                if (auto intr = this->Visit(index)) {
                  return intr;
                }
              }
              return this->Visit(op->args[1]);
            }
          } else if (mask_opt.has_value()) {
            if (auto root_var = ExtractPointerRootVar(op->args[0])) {
              if (auto tv_opt = root_var.value().as<TensorVar>()) {
                const TensorVar &buffer = tv_opt.value();
                int rw_mask = static_cast<int>(*mask_opt);
                size_t ndim = buffer.shape().size();
                std::vector<sym::IntSet> region(ndim, sym::IntSet::Nothing());
                for (size_t k = 0; k < ndim; ++k) {
                  region[k] = sym::IntSet::FromRange(Range::FromMinExtent(
                      MakeZero(buffer.shape()[k].ty()), buffer.shape()[k]));
                }
                if (rw_mask & 1) {
                  Update(&read_buffers_, &read_regions_, buffer, region);
                }
                if (rw_mask & 2) {
                  Update(&write_buffers_, &write_regions_, buffer, region);
                }
                if (auto intr = this->Visit(op->args[0])) {
                  return intr;
                }
                return this->Visit(op->args[1]);
              }
            }
          }
        }
        return StmtExprVisitor::Visit_(op);
      }

      if (TileOperator tile_op = ParseOperator(GetRef<Call>(op));
          tile_op.defined()) {
        AccessRegions accesses = tile_op->GetAccessRegions();
        auto add_regions = [&](const Array<TensorRegion> &regions,
                               bool is_read) {
          for (const TensorRegion &buffer_region : regions) {
            auto tv_opt = buffer_region->source.as<TensorVar>();
            if (!tv_opt.has_value()) {
              continue;
            }
            std::vector<sym::IntSet> int_sets;
            int_sets.reserve(buffer_region->region.size());
            for (const Range &range : buffer_region->region) {
              int_sets.push_back(RelaxAccessIndex(range->begin, range->extent));
              this->Visit(range->begin);
              this->Visit(range->extent);
            }
            if (is_read) {
              Update(&read_buffers_, &read_regions_, tv_opt.value(),
                     std::move(int_sets));
            } else {
              Update(&write_buffers_, &write_regions_, tv_opt.value(),
                     std::move(int_sets));
            }
          }
        };
        add_regions(accesses.reads, true);
        add_regions(accesses.writes, false);
        return std::nullopt;
      }

      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      return StmtExprVisitor::Visit_(op);
    }
  };

  ffi::ObjectPtr<Impl> impl_;
};

} // namespace cuda
} // namespace tl
} // namespace tvm
