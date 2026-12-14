/*!
 * \file tl/op/gemm.cc
 * \brief Implementation of General Matrix Multiplication (GEMM) operators
 */

#include "gemm.h"

#include <vector>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

#include "builtin.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

std::vector<GemmImpl> &GemmImplRegistry() {
  static std::vector<GemmImpl> registry;
  return registry;
}

TileOperator ApplyGemmBlockAnnotations(TileOperator op,
                                       BlockAnnotations block_annotations) {
  auto tags_opt = block_annotations.Get(kDtypeTagsAttr);
  if (!tags_opt.has_value()) {
    return op;
  }
  auto tags_map = tags_opt.value().try_cast<Map<Var, String>>();
  if (!tags_map.has_value() || tags_map.value().empty()) {
    return op;
  }
  TileOperator cloned = op->Clone();
  auto *node = const_cast<GemmNode *>(cloned.as<GemmNode>());
  ICHECK(node != nullptr);
  node->dtype_tags_ = tags_map.value();
  return cloned;
}

} // namespace

const GemmImpl &ResolveGemmImpl(const Target &target) {
  const auto &registry = GemmImplRegistry();
  const GemmImpl *matched_impl = nullptr;
  for (const GemmImpl &impl : registry) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.gemm found multiple target-specific implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
  ICHECK(matched_impl != nullptr)
      << "tl.gemm requires a target-specific implementation, but no gemm "
         "implementation is registered for "
      << target->str();
  return *matched_impl;
}

void RegisterGemmImpl(GemmImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.select_inst != nullptr);
  ICHECK(impl.compute_warp_partition != nullptr);
  ICHECK(impl.reuse_existing_shared_layout != nullptr);
  GemmImplRegistry().push_back(impl);
}

void GemmNode::InitFromDenseArgs(GemmNode *node, const Array<Expr> &args,
                                 const OpAnnotations &annotations) {
  auto a_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto b_access = NormalizeToAccessRegion(args[1], kAccessRead);
  auto c_access = NormalizeToAccessRegion(args[2], kAccessReadWrite);

  node->aRegion_ = a_access.region;
  node->bRegion_ = b_access.region;
  node->cRegion_ = c_access.region;
  node->SetAccessRegions({a_access, b_access, c_access});

  node->a_ = node->aRegion_->source.as_or_throw<tirx::TensorVar>();
  node->b_ = node->bRegion_->source.as_or_throw<tirx::TensorVar>();
  node->c_ = node->cRegion_->source.as_or_throw<tirx::TensorVar>();
  node->transA_ = IntImmVal(args[3].as_or_throw<IntImm>()) != 0;
  node->transB_ = IntImmVal(args[4].as_or_throw<IntImm>()) != 0;
  node->m_ = static_cast<int>(IntImmVal(args[5].as_or_throw<IntImm>()));
  node->n_ = static_cast<int>(IntImmVal(args[6].as_or_throw<IntImm>()));
  node->k_ = static_cast<int>(IntImmVal(args[7].as_or_throw<IntImm>()));
  node->policy_ =
      GemmWarpPolicy(static_cast<int>(IntImmVal(args[8].as_or_throw<IntImm>())));
  node->clearAccum_ = args[9].as_or_throw<PrimExpr>();
  // k_pack rides in the annotations (a ROCm MFMA/WMMA lowering knob set by
  // the ROCm dialect), not in the positional call protocol.
  if (auto val = TryGetIntAnnotation(annotations, "k_pack")) {
    node->kPack_ = static_cast<int>(*val);
    ICHECK(node->kPack_ == 1 || node->kPack_ == 2) << "kPack must be 1 or 2";
  } else {
    ICHECK(!annotations.count("k_pack"))
        << "k_pack annotation must be an integer";
  }
  // wg_wait is a Hopper warpgroup knob set by the CUDA dialect; like k_pack
  // it rides in the annotations rather than the positional call protocol.
  if (auto val = TryGetIntAnnotation(annotations, "wg_wait")) {
    node->wgWait_ = static_cast<int>(*val);
  } else {
    ICHECK(!annotations.count("wg_wait"))
        << "wg_wait annotation must be an integer";
  }
  if (auto val = TryGetIntAnnotation(annotations, "is_wgmma")) {
    node->isWgmma_ = (*val != 0);
  } else {
    ICHECK(!annotations.count("is_wgmma"))
        << "is_wgmma annotation must be an integer";
  }
  if (auto val = TryGetIntAnnotation(annotations, "is_tcgen05")) {
    node->isTcgen05_ = (*val != 0);
  } else {
    ICHECK(!annotations.count("is_tcgen05"))
        << "is_tcgen05 annotation must be an integer";
  }
  if (args.size() > 10) {
    if (args[10]->IsInstance<TensorLoadObj>()) {
      node->mbar_ = args[10].as_or_throw<TensorLoad>();
    } else if (const auto *region = args[10].as<TensorRegionObj>()) {
      ICHECK(region->source.as<tirx::TensorVar>().has_value())
          << "Gemm mbar TensorRegion must have a TensorVar source, but got "
          << region->source;
      Array<PrimExpr> mins;
      mins.reserve(region->region.size());
      for (const Range &r : region->region) {
        mins.push_back(r->begin);
      }
      node->mbar_ = TensorLoad(region->source, std::move(mins));
    } else {
      ICHECK(args[10]->IsInstance<IntImmObj>() &&
             IntImmVal(args[10].as_or_throw<IntImm>()) == 0)
          << "Gemm mbar slot (args[10]) must be TensorLoad, TensorRegion, or "
             "IntImm(0), but got "
          << args[10];
    }
  }
  node->cCoords_ = Array<PrimExpr>(
      {args[11].as_or_throw<PrimExpr>(), args[12].as_or_throw<PrimExpr>()});
  node->annotations_ = annotations;
}

Gemm::Gemm(Array<Expr> args, OpAnnotations annotations) {
  ICHECK_EQ(args.size(), 13)
      << "tl.tileop.gemm expects exactly 13 positional slots, but got "
      << args.size()
      << "; a block-scaled GEMM (SFA, SFB, k_start) must be built as "
         "tl.tileop.gemm_blockscaled so the scale factors are not silently "
         "ignored.";
  ObjectPtr<GemmNode> node = make_object<GemmNode>();
  GemmNode::InitFromDenseArgs(node.get(), args, annotations);
  data_ = std::move(node);
}

AccessRegions GemmNode::GetAccessRegions() const {
  AccessRegions result;
  result.reads.push_back(aRegion_);
  result.reads.push_back(bRegion_);
  if (!prim::IsOne(clearAccum_)) {
    result.reads.push_back(cRegion_);
  }
  result.writes.push_back(cRegion_);
  return result;
}

ffi::Array<TensorRegion> GemmNode::GetReadBeforeWriteRegions() const {
  ffi::Array<TensorRegion> result;
  result.push_back(aRegion_);
  result.push_back(bRegion_);
  // The accumulator's old contents are consumed only when the clear is
  // provably absent. GetAccessRegions() uses !IsOne() because a clear that
  // cannot be proven still creates a read dependency for pipelining; here the
  // question is whether the op definitely reads, so the pipelined idiom
  // `clear_accum=(k == 0)` must not count.
  if (prim::IsZero(clearAccum_)) {
    result.push_back(cRegion_);
  }
  return result;
}

TileOperator GemmNode::Clone() const {
  auto op = make_object<GemmNode>(*this);
  return Gemm(op);
}

String GemmNode::GetGemmInstructionKey(int block_size, Target target) const {
  return ResolveGemmImpl(target).select_inst(*this, block_size, target);
}

std::pair<int, int> GemmWarpPolicyNode::ComputeWarpPartition(
    int M, int N, int block_size, Target target, String gemm_inst) const {
  return ResolveGemmImpl(target).compute_warp_partition(*this, M, N, block_size,
                                                        target, gemm_inst);
}

Stmt GemmNode::Lower(const LowerArgs &lower_args,
                     AnalyzerContext *analyzer) const {
  if (const auto f = ffi::Function::GetGlobal("tl.gemm.lower")) {
    PrimExpr mbar_phase = lower_args.mbar_phase_expr;
    if (auto explicit_phase = GetAnnotatedMbarPhaseExpr(annotations_)) {
      mbar_phase = explicit_phase.value();
    }
    Gemm op = GetRef<Gemm>(this);
    if (!lower_args.dtype_tags.empty() && dtype_tags_.empty()) {
      TileOperator cloned = Clone();
      const_cast<GemmNode *>(cloned.as<GemmNode>())->dtype_tags_ =
          lower_args.dtype_tags;
      op = cloned.as_or_throw<Gemm>();
    }
    // NOTE(wt): Decide the instruction key and compute warp partition on Python
    // side.
    auto prim_func =
        (*f)(op, lower_args.layout_map, lower_args.target,
             lower_args.thread_bounds, lower_args.thread_index, mbar_phase)
            .cast<tirx::Function>();
    auto global_symbol = prim_func->GetAttr(tvm::attr::kGlobalSymbol);
    ICHECK(global_symbol.has_value());
    if (prim_func->body->size() == 1) {
      if (auto region_stmt = prim_func->body[0].as<RegionStmt>()) {
        if (region_stmt.value()->op.same_as(region_op::lexical_alloc_scope()) ||
            region_stmt.value()->op.same_as(region_op::code_block())) {
          Map<String, Any> merged = region_stmt.value()->attrs->dict;
          merged.Set("name_hint", global_symbol.value());
          merged.Set(tl::attr::kLexicalAllocScope, IntImm::Int32(1));
          return RegionStmt(region_op::lexical_alloc_scope(),
                            region_stmt.value()->args,
                            region_stmt.value()->body_params, DictAttrs(merged),
                            region_stmt.value()->body,
                            region_stmt.value()->result_vars,
                            region_stmt.value()->loc);
        }
      }
    }
    Map<String, Any> scope_attrs;
    scope_attrs.Set("name_hint", global_symbol.value());
    scope_attrs.Set(tl::attr::kLexicalAllocScope, IntImm::Int32(1));
    return RegionStmt(region_op::lexical_alloc_scope(), {}, {},
                      DictAttrs(scope_attrs), prim_func->body);
  } else {
    LOG(FATAL) << "No lower function found for gemm";
    return SeqStmt({});
  }
}

LayoutMap GemmNode::InferLayout(const LayoutInferArgs &layout_args,
                                InferLevel level) const {
  if (completed_)
    return {};
  LayoutMap results;
  if (const auto f = ffi::Function::GetGlobal("tl.gemm.infer_layout")) {
    Gemm op = GetRef<Gemm>(this);
    if (!layout_args.dtype_tags.empty() && dtype_tags_.empty()) {
      TileOperator cloned = Clone();
      const_cast<GemmNode *>(cloned.as<GemmNode>())->dtype_tags_ =
          layout_args.dtype_tags;
      op = cloned.as_or_throw<Gemm>();
    }
    auto inferred_layouts =
        (*f)(op, layout_args.target, layout_args.thread_bounds)
            .cast<LayoutMap>();
    // The backend decides whether its operand loads can honor an existing
    // shared layout. Some instructions require a fixed layout; others can
    // reuse compatible annotations or layouts inferred by prior operators.
    auto block_size =
        static_cast<int>(*AsConstInt(layout_args.thread_bounds->extent));
    String gemm_inst = op->GetGemmInstructionKey(block_size, layout_args.target);
    const GemmImpl &impl = ResolveGemmImpl(layout_args.target);
    for (auto kv : inferred_layouts) {
      const tirx::TensorVar &buf = kv.first;
      const Layout &layout = kv.second;
      if (IsSharedBuffer(buf) && layout_args.layout_map.count(buf) &&
          impl.reuse_existing_shared_layout(gemm_inst, op, buf,
                                            layout_args.layout_map.at(buf),
                                            layout_args.target)) {
        continue;
      }
      if (auto frag = layout.as<Fragment>()) {
        results.Set(buf,
                    frag.value()->BindThreadRange(layout_args.thread_bounds));
      } else {
        results.Set(buf, layout);
      }
    }
  } else {
    LOG(FATAL) << "No infer layout function found for gemm";
  }

  completed_ = true;
  return results;
}

TIR_REGISTER_TL_TILE_OP(Gemm, gemm)

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.tileop.gemm")
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyGemmBlockAnnotations,
                                              /*override=*/true);

  OpDef("tl.tileop.wgmma_gemm")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            OpAnnotations ann = annotations;
            ann.Set("is_wgmma", IntImm::Int32(1));
            return Gemm(std::move(args), std::move(ann));
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyGemmBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  OpDef("tl.tileop.tcgen05_gemm")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            OpAnnotations ann = annotations;
            ann.Set("is_tcgen05", IntImm::Int32(1));
            return Gemm(std::move(args), std::move(ann));
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyGemmBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  OpDef("tl.GemmWarpPolicy").expose();

  GemmNode::RegisterReflection();
  GemmWarpPolicyNode::RegisterReflection();
  RegisterMetadataDocTranslate<GemmNode>();
  RegisterMetadataDocTranslate<GemmWarpPolicyNode>();

  namespace refl = reflection;
  refl::GlobalDef().def("tl.GemmWarpPolicyComputeWarpPartition",
                        [](GemmWarpPolicy policy, int M, int N, int block_size,
                           Target target, String gemm_inst) {
                          policy->ComputeWarpPartition(M, N, block_size, target,
                                                       gemm_inst);
                        });
  refl::GlobalDef().def("tl.GemmGetGemmInstructionKey",
                        [](Gemm gemm, int block_size, Target target) {
                          return gemm->GetGemmInstructionKey(block_size,
                                                             target);
                        });
}

} // namespace tl
} // namespace tvm
