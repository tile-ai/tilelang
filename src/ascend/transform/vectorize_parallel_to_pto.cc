// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vectorize_parallel_to_pto.cc
 * \brief VectorizeParallelToPTO: rewrite verified T.Parallel loops inside
 * PTO SIMD_VF blocks into logical VMI code.
 *
 * Consumes the pto_parallel_loop_layout fragment written by
 * LayoutInference and verified by VerifyParallelToPTO. Per parallel unit:
 *   1. invert the lane fragment through the shared helper (the inverse
 *      layout's own Forward result is the single source of truth);
 *   2. build the chunk loop for q in [0, E/L), mapping the loop variable
 *      to q * L + lane;
 *   3. classify every access via the shared MemoryAccess analysis
 *      (continuous -> vload/vstore via tl.access_ptr(start, L, rw);
 *      lane-uniform -> scalar BufferLoad with lane bound to 0);
 *   4. convert value expressions (value roles tracked by result dtype);
 *      every VMI with a return value is bound through EmitBind before use;
 *   5. delete the consumed layout annotation, keep the SIMD_VF block
 *      annotations, and leave no unconverted Parallel behind.
 *
 * Supported shapes: 1D parallel units and two-layer adjacent Parallel nests
 * (2D — the nest converts as one unit with the layout
 * annotation on its outermost For); sequential units allowed; static
 * divisible extents; full masks. A third parallel layer or any other
 * unsupported structure is rejected by Verify.
 *
 * Non-divisible extents emit a tail chunk whose vload reads the full L
 * lanes from its chunk base: the ISA intentionally keeps load instructions
 * unmasked for performance, so the per-chunk tail mask constrains
 * computation and stores only, never the load. Reading the full L lanes
 * past the logical tail is still safe on device — the top 8K of UB is
 * reserved as stack space, so the extra read-only lanes cannot fault; they
 * carry undefined values that the compute and store masks keep out of the
 * valid outputs. Compact outputs of exactly E elements remain safe because
 * the masked store never writes past E.
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "../../op/utils.h"
#include "../../transform/common/attr.h"
#include "../../transform/common/stmt_attr_utils.h"
#include "ascend/transform/vf_regions.h"
#include "parallel_to_pto_utils.h"
#include "support/analyzer_context.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
namespace pto_analysis = ::tvm::tl::pto;

namespace {

PrimType VectorDType(PrimType elem, int64_t lanes) {
  return tl::WithLanes(elem, static_cast<int>(lanes));
}

Op VmiOp(const std::string &tail) { return Op::Get("tl.vmi." + tail); }

void FlattenSeqAppend(const Stmt &stmt, Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      FlattenSeqAppend(s, out);
    }
  } else {
    out->push_back(stmt);
  }
}

Stmt FlattenSeq(const Array<Stmt> &stmts) {
  Array<Stmt> flat;
  for (const Stmt &s : stmts) {
    FlattenSeqAppend(s, &flat);
  }
  if (flat.empty()) {
    return Evaluate(IntImm::Int32(0));
  }
  if (flat.size() == 1U) {
    return flat[0];
  }
  return SeqStmt(std::move(flat));
}

Stmt FlattenTwo(const Stmt &a, const Stmt &b) {
  return FlattenSeq(Array<Stmt>{a, b});
}

class DeadBindElim {
 public:
  Stmt operator()(const Stmt &stmt) {
    std::set<const VarObj *> live;
    Optional<Stmt> out = Run(stmt, &live);
    return out.value_or(NoOp());
  }

 private:
  static Stmt NoOp() { return Evaluate(IntImm::Int32(0)); }

  static void CollectExprVars(const Expr &expr,
                              std::set<const VarObj *> *live) {
    class VarCollector : public StmtExprVisitor {
     public:
      using StmtExprVisitor::Visit;
      using StmtExprVisitor::Visit_;
      explicit VarCollector(std::set<const VarObj *> *live) : live_(live) {}
      Optional<VisitInterrupt> Visit_(const VarObj *v) final {
        live_->insert(v);
        return std::nullopt;
      }
      Optional<VisitInterrupt> Visit_(const CallObj *op) final {
        VisitCallAttrsWith(
            op->attrs, [this](const Expr &e) { Visit(e); },
            [this](const Var &v) { live_->insert(v.get()); });
        return StmtExprVisitor::Visit_(op);
      }
      std::set<const VarObj *> *live_;
    };
    auto collector = ffi::make_object<VarCollector>(live);
    collector->Visit(expr);
  }

  static void CollectStmtVars(const Stmt &stmt,
                              std::set<const VarObj *> *live) {
    class StmtVarCollector : public StmtExprVisitor {
     public:
      using StmtExprVisitor::Visit;
      using StmtExprVisitor::Visit_;
      explicit StmtVarCollector(std::set<const VarObj *> *live) : live_(live) {}
      Optional<VisitInterrupt> Visit_(const VarObj *v) final {
        live_->insert(v);
        return std::nullopt;
      }
      Optional<VisitInterrupt> Visit_(const CallObj *op) final {
        VisitCallAttrsWith(
            op->attrs, [this](const Expr &e) { Visit(e); },
            [this](const Var &v) { live_->insert(v.get()); });
        return StmtExprVisitor::Visit_(op);
      }
      std::set<const VarObj *> *live_;
    };
    auto collector = ffi::make_object<StmtVarCollector>(live);
    collector->Visit(stmt);
  }

  static bool DiscardableRhs(const PrimExpr &rhs) {
    static const std::set<std::string> kDiscardable = {
        "tl.vmi.vload",
        "tl.vmi.vbrc",
        "tl.vmi.vci",
        "tl.vmi.vadd",
        "tl.vmi.vsub",
        "tl.vmi.vmul",
        "tl.vmi.vdiv",
        "tl.vmi.vabs",
        "tl.vmi.vexp",
        "tl.vmi.vln",
        "tl.vmi.vsqrt",
        "tl.vmi.vcvt",
        "tl.vmi.vinterpret_cast",
        "tl.access_ptr",
    };
    class DiscardCheck : public StmtExprVisitor {
     public:
      using StmtExprVisitor::Visit;
      using StmtExprVisitor::Visit_;
      bool discardable = true;
      Optional<VisitInterrupt> Visit_(const CallObj *call) final {
        const auto *op = call->op.as<OpObj>();
        const std::string name = op != nullptr ? op->name : "";
        if (kDiscardable.count(name) == 0) {
          discardable = false;
          return VisitInterrupt{};
        }
        return StmtExprVisitor::Visit_(call);
      }
    };
    auto checker = ffi::make_object<DiscardCheck>();
    checker->Visit(rhs);
    return checker->discardable;
  }

  Optional<Stmt> Run(const Stmt &stmt, std::set<const VarObj *> *live) {
    if (const auto *bind = stmt.as<BindObj>()) {
      if (!bind->var.as<TensorVar>().has_value() &&
          live->count(bind->var.get()) == 0) {
        if (auto rhs = bind->value.as<PrimExpr>()) {
          if (DiscardableRhs(rhs.value())) {
            return std::nullopt;
          }
        }
      }
      live->erase(bind->var.get());
      CollectExprVars(bind->value, live);
      return stmt;
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      Array<Stmt> kept;
      for (auto it = seq->seq.rbegin(); it != seq->seq.rend(); ++it) {
        Optional<Stmt> sub = Run(*it, live);
        if (sub.has_value()) {
          kept.push_back(sub.value());
        }
      }
      if (kept.empty()) {
        return NoOp();
      }
      Array<Stmt> forward;
      for (auto it = kept.rbegin(); it != kept.rend(); ++it) {
        forward.push_back(*it);
      }
      return FlattenSeq(forward);
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      std::set<const VarObj *> body_live;
      Stmt body = Run(region->body, &body_live).value_or(NoOp());
      for (const Var &p : region->body_params) {
        body_live.erase(p.get());
      }
      live->insert(body_live.begin(), body_live.end());
      for (const Expr &arg : region->args) {
        CollectExprVars(arg, live);
      }
      if (region->attrs.defined()) {
        VisitCallAttrsWith(
            region->attrs,
            [live](const Expr &e) { CollectExprVars(e, live); },
            [live](const Var &v) { live->insert(v.get()); });
      }
      if (body.same_as(region->body)) {
        return stmt;
      }
      return RegionStmt(region->op, region->args, region->body_params,
                        region->attrs, SeqStmt(std::move(body)),
                        region->result_vars, region->loc);
    }
    CollectStmtVars(stmt, live);
    return stmt;
  }
};

class VectorizeParallelToPTOImpl : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    auto mutator = ffi::make_object<VectorizeParallelToPTOImpl>();
    auto res = mutator->Mutate(f->body, InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    return f;
  }

 private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (!ascend::IsSimdVFRegion(op)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.has_any_parallel) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    ICHECK(!scan.has_unsupported_wrapper)
        << "[VectorizeParallelToPTO] internal error: unsupported wrapper "
           "structure passed Verify: "
        << scan.issue;
    ICHECK(!scan.units.empty())
        << "[VectorizeParallelToPTO] internal error: parallel units lost "
           "after scan";

    std::vector<pto_analysis::PtoInverseMapping> mappings;
    mappings.reserve(scan.units.size());
    for (const For &unit : scan.units) {
      mappings.push_back(pto_analysis::InvertPtoLaneLayout(unit));
    }
    int64_t lanes = mappings[0].lanes;
    bool any_divisible = false;
    for (const pto_analysis::PtoInverseMapping &mapping : mappings) {
      if (mapping.tail_lanes == 0) {
        any_divisible = true;
        break;
      }
    }
    Stmt new_region = region;
    if (any_divisible) {
      PrimType mask_ty = PrimType::Bool(static_cast<int>(lanes));
      shared_mask_ = PrimVar("mask", mask_ty);
      Expr mask_value = Call(
          mask_ty, VmiOp("create_mask"),
          {IntImm::Int32(lanes)},
          DictAttrs({{"size", IntImm::Int32(lanes)}}));
      Stmt mask_bind = Bind(shared_mask_, std::move(mask_value));

      bool inserted_in_scope = false;
      if (const auto *seq = new_region.as<SeqStmtObj>()) {
        if (seq->seq.size() == 1U) {
          if (const auto *scope_region = seq->seq[0].as<RegionStmtObj>()) {
            if (ascend::IsVFScopeMarker(scope_region)) {
              Stmt inner = FlattenTwo(mask_bind, scope_region->body);
              new_region = SeqStmt(RegionStmt(
                  scope_region->op, scope_region->args,
                  scope_region->body_params, scope_region->attrs,
                  SeqStmt(std::move(inner)), scope_region->result_vars,
                  scope_region->loc));
              inserted_in_scope = true;
            }
          }
        }
      }
      if (!inserted_in_scope) {
        new_region = FlattenTwo(mask_bind, new_region);
      }
    }

    for (size_t i = 0; i < scan.units.size(); ++i) {
      Stmt converted = ConvertUnit(scan.units[i], mappings[i]);
      new_region = ReplaceStmt(new_region, scan.units[i], converted);
    }

    return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                      SeqStmt(std::move(new_region)), op->result_vars, op->loc);
  }

  Stmt ReplaceStmt(const Stmt &body, const For &target,
                   const Stmt &replacement) {
    if (const auto *for_node = body.as<ForObj>()) {
      if (for_node == target.get()) {
        return replacement;
      }
      Stmt nb = ReplaceStmt(for_node->body, target, replacement);
      if (nb.same_as(for_node->body)) {
        return body;
      }
      For nf = GetRef<For>(for_node);
      nf.CopyOnWrite()->body = SeqStmt(std::move(nb));
      return nf;
    }
    if (const auto *seq = body.as<SeqStmtObj>()) {
      Array<Stmt> new_seq;
      bool changed = false;
      for (const auto &s : seq->seq) {
        Stmt ns = ReplaceStmt(s, target, replacement);
        changed |= !ns.same_as(s);
        new_seq.push_back(ns);
      }
      return changed ? FlattenSeq(new_seq) : body;
    }
    if (const auto *region = body.as<RegionStmtObj>()) {
      Stmt nb = ReplaceStmt(region->body, target, replacement);
      if (nb.same_as(region->body)) {
        return body;
      }
      return RegionStmt(region->op, region->args, region->body_params,
                        region->attrs, SeqStmt(std::move(nb)),
                        region->result_vars, region->loc);
    }
    return body;
  }

  Stmt ConvertUnit(const For &loop,
                   const pto_analysis::PtoInverseMapping &mapping) {
    bind_env_.clear();
    value_map_.clear();
    tmp_counter_ = 0;
    unit_mapping_ = mapping;

    const ForObj *inner = nullptr;
    if (auto body_for = tl::UnwrapSingleFor(loop->body)) {
      if (body_for.value()->kind == ForKind::kParallel) {
        inner = body_for.value().get();
      }
    }
    const PrimVar vector_var =
        mapping.is_2d
            ? (mapping.select_inner ? mapping.inner_var : mapping.outer_var)
            : loop->var;
    loop_var_ = vector_var;
    lanes_ = mapping.lanes;
    nchunks_ = mapping.chunk_count;
    // Chunk var matches mapping.chunk_var dtype (PrimType::Int(32)).
    chunk_var_ = PrimVar("q", mapping.chunk_var.ty());
    lane_var_ = mapping.lane_var;
    chunk_analysis_ = mapping.chunk_var;
    lane_indexed_expr_ = mapping.index_expr;

    const bool has_tail = mapping.tail_lanes != 0;
    if (!has_tail) {
      mask_var_ = shared_mask_;
    } else {
      TensorType rem_ty({IntImm::Int32(1)}, PrimType::Int(32),
                        runtime::MemoryScope::Get("local.var"));
      remaining_buffer_ = TensorVar("remaining", rem_ty);
      mask_var_ = PrimVar("mask", PrimType::Bool(static_cast<int>(lanes_)));
    }

    Array<Stmt> unit_stmts;
    ConvertBody(inner != nullptr ? static_cast<const Stmt &>(inner->body)
                                 : static_cast<const Stmt &>(loop->body),
                &unit_stmts);

    Stmt eliminated = DeadBindElim()(FlattenSeq(unit_stmts));
    Array<Stmt> chunk_seq;
    if (!has_tail) {
      chunk_seq.push_back(std::move(eliminated));
    } else {
      PrimExpr remaining_load = TensorLoad(
          remaining_buffer_, {tl::MakeZero(PrimType::Int(32))});
      Expr mask_value = Call(
          PrimType::Bool(static_cast<int>(lanes_)), VmiOp("create_mask"),
          {remaining_load},
          DictAttrs({{"size", IntImm::Int32(lanes_)}}));
      chunk_seq.push_back(Bind(mask_var_, std::move(mask_value)));
      chunk_seq.push_back(std::move(eliminated));
      PrimExpr next_remaining = remaining_load - IntImm::Int32(lanes_);
      chunk_seq.push_back(TensorStore(remaining_buffer_,
                                      {tl::MakeZero(PrimType::Int(32))},
                                      next_remaining));
    }
    Stmt chunk_body = FlattenSeq(chunk_seq);
    Stmt chunk_loop = For(
        chunk_var_, tl::MakeZero(chunk_var_.ty()),
        IntImm(chunk_var_.ty(), nchunks_), tl::MakeOne(chunk_var_.ty()),
        ForKind::kDefault, SeqStmt(std::move(chunk_body)));
    if (inner == nullptr) {
      if (!has_tail) {
        return chunk_loop;
      }
      Stmt init = TensorStore(remaining_buffer_,
                              {tl::MakeZero(PrimType::Int(32))},
                              IntImm::Int32(mapping.logical_extent));
      return FlattenSeq(
          {tl::MakeAllocTensorStmt(remaining_buffer_), init, chunk_loop});
    }
    const PrimVar kept_var =
        mapping.select_inner ? loop->var : inner->var;
    const int64_t kept_extent =
        mapping.select_inner ? mapping.outer_extent : mapping.inner_extent;
    Stmt kept_body = chunk_loop;
    if (has_tail) {
      Stmt init = TensorStore(remaining_buffer_,
                              {tl::MakeZero(PrimType::Int(32))},
                              IntImm::Int32(mapping.logical_extent));
      kept_body = FlattenTwo(init, chunk_loop);
    }
    Stmt kept_loop = For(
        kept_var, tl::MakeZero(kept_var.ty()),
        IntImm(kept_var.ty(), kept_extent), tl::MakeOne(kept_var.ty()),
        ForKind::kDefault, SeqStmt(std::move(kept_body)));
    if (!has_tail) {
      return kept_loop;
    }
    return FlattenTwo(tl::MakeAllocTensorStmt(remaining_buffer_), kept_loop);
  }

  PrimExpr BindChunkToQ(const PrimExpr &expr) const {
    return pto_analysis::SubstituteVar(expr, chunk_analysis_.get(), chunk_var_);
  }

  PrimExpr RemapMetadataVars(const PrimExpr &expr) const {
    class RemapVars : public StmtExprMutator {
     public:
      using StmtExprMutator::Mutate;
      using StmtExprMutator::Mutate_;
      explicit RemapVars(const Map<Var, Var> &vmap) : vmap_(vmap) {}
      UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode) final {
        auto it = vmap_.find(GetRef<Var>(op));
        if (it != vmap_.end()) {
          return Expr((*it).second);
        }
        return ffi::Unchanged();
      }
      UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
        return MutateCallWithAttrs(
            StmtExprMutator::Mutate_(op, mode), op,
            [this](const Expr &e) {
              return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
            },
            [this](const Var &v) -> Optional<Var> {
              auto it = vmap_.find(v);
              if (it != vmap_.end()) {
                return (*it).second;
              }
              return std::nullopt;
            });
      }

     private:
      const Map<Var, Var> &vmap_;
    };
    auto remapper = ffi::make_object<RemapVars>(value_map_);
    return remapper->Mutate(expr, InplaceMode::kDisallow)
        .ValueOrUnchanged(expr);
  }

  PrimExpr SubstituteLaneZero(const PrimExpr &expr) const {
    return pto_analysis::SubstituteVar(expr, lane_var_.get(),
                                       tl::MakeZero(lane_var_.ty()));
  }

  void ConvertBody(const Stmt &body, Array<Stmt> *out) {
    if (const auto *seq = body.as<SeqStmtObj>()) {
      for (const auto &s : seq->seq) {
        ConvertBody(s, out);
      }
      return;
    }
    if (const auto *bind = body.as<BindObj>()) {
      Array<Stmt> pre;
      PrimExpr value =
          ConvertExpr(bind->value.as_or_throw<PrimExpr>(), &pre);
      for (const auto &s : pre) {
        out->push_back(s);
      }
      PrimVar new_var(bind->var->name, value.ty());
      bind_env_.Set(bind->var, bind->value.as_or_throw<PrimExpr>());
      value_map_.Set(bind->var, new_var);
      out->push_back(Bind(new_var, value));
      return;
    }
    if (const auto *store = body.as<TensorStoreObj>()) {
      Array<Stmt> pre;
      PrimExpr value = ConvertExpr(store->value, &pre);
      TensorVar tv = store->dest.as_or_throw<TensorVar>();
      auto access = pto_analysis::AnalyzeBufferAccess(
          tv, store->indices, /*is_write=*/true, loop_var_,
          CurrentMapping(), &analyzer_, bind_env_);
      if (access.pattern == pto_analysis::AccessPattern::kContinuous) {
        if (value.ty().lanes() == 1) {
          value = EmitBind(
              "vbrc_val",
              Call(VectorDType(value.ty(), lanes_), VmiOp("vbrc"), {value},
                   DictAttrs({{"size", IntImm::Int32(lanes_)}})),
              &pre);
        }
        Array<PrimExpr> start_idx;
        for (const auto &idx : access.start_indices) {
          start_idx.push_back(
              analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx))));
        }
        Expr ptr =
            Call(tv.ty()->DataPtrType(), tl::access_ptr(),
                 {TensorLoad(tv, start_idx), IntImm::Int32(lanes_),
                  IntImm::Int32(2)});
        for (const auto &s : pre) {
          out->push_back(s);
        }
        out->push_back(Evaluate(
            Call(PrimType::Void(), VmiOp("vstore"),
                 {value, ptr, IntImm::Int32(0), mask_var_})));
      } else {
        ICHECK(false)
            << "[VectorizeParallelToPTO] internal error: lane-uniform store `"
            << tv->name
            << "` passed Verify; lane-uniform stores must be rejected by "
               "VerifyParallelToPTO";
      }
      return;
    }
    if (const auto *region = body.as<RegionStmtObj>()) {
      Array<Stmt> stmts;
      Map<Var, PrimExpr> saved_env = bind_env_;
      Map<Var, Var> saved_map = value_map_;
      ConvertBody(region->body, &stmts);
      bind_env_ = std::move(saved_env);
      value_map_ = std::move(saved_map);
      Stmt inner = FlattenSeq(stmts);
      Array<Expr> new_args;
      new_args.reserve(region->args.size());
      for (const Expr &arg : region->args) {
        if (auto pe = arg.as<PrimExpr>()) {
          new_args.push_back(RemapMetadataVars(pe.value()));
        } else {
          new_args.push_back(arg);
        }
      }
      Optional<Attrs> new_attrs = region->attrs;
      if (region->attrs.defined()) {
        bool changed = false;
        new_attrs = MutateCallAttrsWith(
            region->attrs,
            [this](const Expr &e) -> Expr {
              if (auto pe = e.as<PrimExpr>()) {
                return RemapMetadataVars(pe.value());
              }
              return e;
            },
            [this](const Var &v) -> Optional<Var> {
              auto it = value_map_.find(v);
              if (it != value_map_.end()) {
                return (*it).second;
              }
              return std::nullopt;
            },
            &changed);
      }
      out->push_back(RegionStmt(
          region->op, std::move(new_args), region->body_params,
          new_attrs.has_value() ? new_attrs.value().as_or_throw<DictAttrs>()
                                : region->attrs,
          SeqStmt(std::move(inner)), region->result_vars, region->loc));
      return;
    }
    if (const auto *eval = body.as<EvaluateObj>()) {
      Array<Stmt> pre;
      PrimExpr value =
          ConvertExpr(eval->value.as_or_throw<PrimExpr>(), &pre);
      for (const auto &s : pre) {
        out->push_back(s);
      }
      out->push_back(Evaluate(value));
      return;
    }
    LOG(FATAL) << "[VectorizeParallelToPTO] internal error: unsupported "
                  "statement passed Verify: "
               << body->GetTypeKey();
  }

  pto_analysis::PtoInverseMapping CurrentMapping() const {
    return unit_mapping_;
  }

  PrimExpr ConvertCast(const PrimExpr &cast_expr, const PrimExpr &raw_src,
                       PrimType dst_ty, const Location &loc,
                       Array<Stmt> *pre) {
    PrimExpr value = ConvertExpr(raw_src, pre);
    pto_analysis::CastContext context;
    if (value.ty().lanes() == 1) {
      context.value_kind = pto_analysis::CastValueKind::kScalar;
      context.logical_lanes = 1;
    } else {
      ICHECK_EQ(value.ty().lanes(), lanes_)
          << "[VectorizeParallelToPTO] internal error: Cast input has "
             "unexpected lanes "
          << value.ty().lanes() << " (current VL " << lanes_ << ")";
      context.value_kind = pto_analysis::CastValueKind::kVectorVmi;
      context.logical_lanes = lanes_;
    }
    ICHECK_EQ(tl::ElementOf(value.ty()), raw_src.ty())
        << "[VectorizeParallelToPTO] internal error: converted Cast input "
           "element type "
        << tl::ElementOf(value.ty()) << " does not match the original "
        << raw_src.ty();
    std::string plan_why;
    auto plan = pto_analysis::PlanValueCast(cast_expr, context, &plan_why);
    ICHECK(plan.has_value())
        << "[VectorizeParallelToPTO] internal error: Cast passed Verify "
           "without a conversion plan: "
        << plan_why;
    if (const auto *scalar =
            std::get_if<pto_analysis::ScalarCastPlan>(&plan.value())) {
      ICHECK_EQ(value.ty().lanes(), 1)
          << "[VectorizeParallelToPTO] internal error: scalar Cast plan "
             "for a vector input";
      if (scalar->action == pto_analysis::ScalarCastAction::kKeepInput) {
        return value;
      }
      if (!scalar->annotations.empty()) {
        return Call(dst_ty, tl::tl_cast_op(), {value},
                    DictAttrs(scalar->annotations), {}, loc)
            .as_or_throw<PrimExpr>();
      }
      return prim::cast(value, dst_ty, loc);
    }
    const auto &vector = std::get<pto_analysis::VectorCastPlan>(plan.value());
    PrimExpr current = value;
    for (const auto &step : vector.steps) {
      ICHECK_EQ(tl::ElementOf(current.ty()), step.from)
          << "[VectorizeParallelToPTO] internal error: Cast step expects "
          << step.from << ", got " << tl::ElementOf(current.ty());
      Map<String, Any> attrs;
      attrs.Set("to_dtype", StringImm(TvmDtypeName(step.to)));
      Expr call = [&]() -> Expr {
        if (step.op == pto_analysis::VectorCastOp::kIntegerReinterpret) {
          return Call(VectorDType(step.to, lanes_), VmiOp("vinterpret_cast"),
                      {current}, DictAttrs(std::move(attrs)));
        }
        if (!step.saturate.empty()) {
          attrs.Set("saturate", StringImm(step.saturate));
        }
        if (!step.rounding.empty()) {
          attrs.Set("rounding", StringImm(step.rounding));
        }
        return Call(VectorDType(step.to, lanes_), VmiOp("vcvt"), {current},
                    DictAttrs(std::move(attrs)));
      }();
      current = EmitBind("cast", call, pre);
    }
    ICHECK_EQ(current.ty(), VectorDType(dst_ty, lanes_))
        << "[VectorizeParallelToPTO] internal error: Cast plan ended at "
        << current.ty() << ", expected " << VectorDType(dst_ty, lanes_);
    return current;
  }

  PrimExpr ConvertExpr(const PrimExpr &expr, Array<Stmt> *pre) {
    if (const auto *load = expr.as<TensorLoadObj>()) {
      TensorVar tv = load->source.as_or_throw<TensorVar>();
      auto access = pto_analysis::AnalyzeBufferAccess(
          tv, load->indices, /*is_write=*/false, loop_var_,
          CurrentMapping(), &analyzer_, bind_env_);
      if (access.pattern == pto_analysis::AccessPattern::kContinuous) {
        Array<PrimExpr> start_idx;
        for (const auto &idx : access.start_indices) {
          start_idx.push_back(
              analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx))));
        }
        Expr ptr =
            Call(tv.ty()->DataPtrType(), tl::access_ptr(),
                 {TensorLoad(tv, start_idx), IntImm::Int32(lanes_),
                  IntImm::Int32(1)});
        return EmitBind(
            "vload",
            Call(VectorDType(load->ty.as_or_throw<PrimType>(), lanes_),
                 VmiOp("vload"), {ptr, IntImm::Int32(0)},
                 DictAttrs({{"size", IntImm::Int32(lanes_)}})),
            pre);
      }
      Array<PrimExpr> indices;
      for (const auto &idx : access.indices_after_inverse) {
        indices.push_back(
            analyzer_.Simplify(BindChunkToQ(SubstituteLaneZero(idx))));
      }
      return EmitBind("sload", TensorLoad(tv, indices), pre);
    }
    if (const auto *var = expr.as<VarObj>()) {
      auto it = value_map_.find(GetRef<Var>(var));
      if (it != value_map_.end()) {
        return (*it).second.as_or_throw<PrimExpr>();
      }
      if (var == loop_var_.get()) {
        PrimExpr base = analyzer_.Simplify(
            BindChunkToQ(SubstituteLaneZero(lane_indexed_expr_)));
        return EmitBind(
            "vci",
            Call(VectorDType(var->ty.as_or_throw<PrimType>(), lanes_),
                 VmiOp("vci"), {base},
                 DictAttrs({{"size", IntImm::Int32(lanes_)}})),
            pre);
      }
      return GetRef<Var>(var).as_or_throw<PrimExpr>();
    }
    if (expr.as<IntImmObj>() || expr.as<FloatImmObj>()) {
      return expr;
    }
    if (const auto *add = expr.as<prim::AddObj>()) {
      return ConvertBinary(add->a, add->b, "vadd", pre);
    }
    if (const auto *sub = expr.as<prim::SubObj>()) {
      return ConvertBinary(sub->a, sub->b, "vsub", pre);
    }
    if (const auto *mul = expr.as<prim::MulObj>()) {
      return ConvertBinary(mul->a, mul->b, "vmul", pre);
    }
    if (const auto *div = expr.as<prim::DivObj>()) {
      return ConvertBinary(div->a, div->b, "vdiv", pre);
    }
    if (const auto *call = expr.as<CallObj>()) {
      if (call->op.same_as(tl::tl_cast_op())) {
        ICHECK(!call->args.empty())
            << "[VectorizeParallelToPTO] internal error: empty tl.cast call";
        return ConvertCast(expr, call->args[0].as_or_throw<PrimExpr>(),
                           call->ty.as_or_throw<PrimType>(), call->loc, pre);
      }
      static const std::unordered_map<std::string, std::string> kUnaryMap = {
          {"prim.fabs", "vabs"},
          {"prim.exp", "vexp"},
          {"prim.log", "vln"},
          {"prim.sqrt", "vsqrt"}};
      auto call_op = call->op.as<Op>();
      ICHECK(call_op.has_value())
          << "[VectorizeParallelToPTO] internal error: non-Op call passed "
             "Verify: "
          << expr;
      auto it = kUnaryMap.find(call_op.value()->name);
      ICHECK(it != kUnaryMap.end())
          << "[VectorizeParallelToPTO] internal error: call passed Verify "
             "without a VMI mapping: "
          << call_op.value()->name;
      PrimExpr a = ConvertExpr(call->args[0].as_or_throw<PrimExpr>(), pre);
      if (a.ty().lanes() == 1) {
        return Call(call->ty, call->op, {a}, call->attrs, call->ty_args,
                    call->loc)
            .as_or_throw<PrimExpr>();
      }
      return EmitBind(
          it->second,
          Call(VectorDType(tl::ElementOf(expr.ty()), lanes_),
               VmiOp(it->second), {a, mask_var_}),
          pre);
    }
    if (const auto *cast = expr.as<prim::CastObj>()) {
      return ConvertCast(expr, cast->value, cast->ty.as_or_throw<PrimType>(),
                         cast->loc, pre);
    }
    LOG(FATAL) << "[VectorizeParallelToPTO] internal error: unsupported "
                  "expression passed Verify: "
               << expr->GetTypeKey();
    TVM_FFI_UNREACHABLE();
  }

  PrimExpr ConvertBinary(const PrimExpr &lhs, const PrimExpr &rhs,
                         const std::string &vmi_name, Array<Stmt> *pre) {
    PrimExpr a = ConvertExpr(lhs, pre);
    PrimExpr b = ConvertExpr(rhs, pre);
    bool a_vec = a.ty().lanes() > 1;
    bool b_vec = b.ty().lanes() > 1;
    if (!a_vec && !b_vec) {
      if (vmi_name == "vadd") {
        return a + b;
      }
      if (vmi_name == "vsub") {
        return a - b;
      }
      if (vmi_name == "vmul") {
        return a * b;
      }
      if (vmi_name == "vdiv") {
        return div(a, b);
      }
      ICHECK(false) << "[VectorizeParallelToPTO] internal error: unknown "
                       "binary op "
                    << vmi_name;
    }
    if (a_vec && !b_vec) {
      b = EmitBind("brc",
                   Call(VectorDType(b.ty(), lanes_), VmiOp("vbrc"), {b},
                        DictAttrs({{"size", IntImm::Int32(lanes_)}})),
                   pre);
    } else if (!a_vec && b_vec) {
      a = EmitBind("brc",
                   Call(VectorDType(a.ty(), lanes_), VmiOp("vbrc"), {a},
                        DictAttrs({{"size", IntImm::Int32(lanes_)}})),
                   pre);
    }
    return EmitBind(vmi_name,
                    Call(VectorDType(tl::ElementOf(a.ty()), lanes_),
                         VmiOp(vmi_name), {a, b, mask_var_}),
                    pre);
  }

  static std::string TvmDtypeName(PrimType dtype) {
    std::ostringstream os;
    if (dtype.MatchesCode(DLDataTypeCode::kDLBfloat)) {
      return "bfloat16";
    }
    if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fn)) {
      return "float8_e4m3fn";
    }
    if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2)) {
      return "float8_e5m2";
    }
    if (dtype.MatchesCode(DLDataTypeCode::kDLFloat)) {
      os << "float" << dtype.bits();
    } else if (tl::IsIntType(dtype)) {
      os << "int" << dtype.bits();
    } else if (tl::IsUIntType(dtype)) {
      os << "uint" << dtype.bits();
    } else if (tl::IsBoolType(dtype)) {
      return "bool";
    } else {
      os << dtype;
    }
    return os.str();
  }

  PrimVar EmitBind(const std::string &name, const Expr &value,
                   Array<Stmt> *pre) {
    PrimExpr prim_val = value.as_or_throw<PrimExpr>();
    PrimVar result(name + "_" + std::to_string(tmp_counter_++),
                   prim_val.ty());
    pre->push_back(Bind(result, prim_val));
    return result;
  }

  AnalyzerContext analyzer_;
  PrimVar shared_mask_{ffi::UnsafeInit{}};

  // Per-unit state.
  PrimVar loop_var_{ffi::UnsafeInit{}};
  PrimVar chunk_var_{ffi::UnsafeInit{}};
  PrimVar chunk_analysis_{ffi::UnsafeInit{}};
  PrimVar lane_var_{ffi::UnsafeInit{}};
  PrimExpr lane_indexed_expr_{ffi::UnsafeInit{}};
  pto_analysis::PtoInverseMapping unit_mapping_;
  int64_t lanes_ = 0;
  int64_t nchunks_ = 0;
  PrimVar mask_var_{ffi::UnsafeInit{}};
  TensorVar remaining_buffer_{ffi::UnsafeInit{}};
  int tmp_counter_ = 0;
  Map<Var, PrimExpr> bind_env_;
  Map<Var, Var> value_map_;
};

} // namespace

namespace transform {

tvm::transform::Pass VectorizeParallelToPTO() {
  auto pass_func = [](tirx::Function f, const IRModule &,
                      const tvm::transform::PassContext &) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value() || !TargetIsPTO(target.value())) {
      return f;
    }
    return VectorizeParallelToPTOImpl::Substitute(std::move(f));
  };
  return tvm::tirx::transform::CreateFunctionPass(
      pass_func, 0, "tl.VectorizeParallelToPTO");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.VectorizeParallelToPTO",
                        VectorizeParallelToPTO);
}

} // namespace transform

} // namespace tl
} // namespace tvm
