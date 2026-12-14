/*!
 * \file tl/op/gemm_sp.cc
 *
 * Define gemm_sp operator.
 */

#include "gemm_sp.h"

#include <vector>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

#include "backend/common/target_utils.h"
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

std::vector<GemmSPImpl> &GemmSPImplRegistry() {
  static std::vector<GemmSPImpl> registry;
  return registry;
}

const GemmSPImpl &ResolveGemmSPImpl(Target target) {
  const auto &registry = GemmSPImplRegistry();
  const GemmSPImpl *matched_impl = nullptr;
  for (const GemmSPImpl &impl : registry) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.gemm_sp found multiple target-specific implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
  ICHECK(matched_impl != nullptr)
      << "tl.gemm_sp requires a target-specific implementation, but no "
         "gemm_sp implementation is registered for "
      << target->str();
  return *matched_impl;
}

TileOperator ApplyGemmSPBlockAnnotations(TileOperator op,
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
  auto *node = const_cast<GemmSPNode *>(cloned.as<GemmSPNode>());
  ICHECK(node != nullptr);
  node->dtype_tags_ = tags_map.value();
  return cloned;
}

} // namespace

std::pair<int, int> GemmSPWarpPolicyNode::ComputeWarpPartition(
    int M, int N, int block_size, Target target, String gemm_inst) const {
  return ResolveGemmSPImpl(target).compute_warp_partition(
      *this, M, N, block_size, target, gemm_inst);
}

void RegisterGemmSPImpl(GemmSPImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.select_inst != nullptr);
  ICHECK(impl.compute_warp_partition != nullptr);
  ICHECK(impl.reuse_existing_shared_layout != nullptr);
  GemmSPImplRegistry().push_back(impl);
}

GemmSP::GemmSP(Array<Expr> args, OpAnnotations annotations) {
  ObjectPtr<GemmSPNode> node = make_object<GemmSPNode>();
  auto a_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto e_access = NormalizeToAccessRegion(args[1], kAccessRead);
  auto b_access = NormalizeToAccessRegion(args[2], kAccessRead);
  auto c_access = NormalizeToAccessRegion(args[3], kAccessReadWrite);

  node->aRegion_ = a_access.region;
  node->eRegion_ = e_access.region;
  node->bRegion_ = b_access.region;
  node->cRegion_ = c_access.region;
  node->SetAccessRegions({a_access, e_access, b_access, c_access});

  node->A = node->aRegion_->source.as_or_throw<tirx::TensorVar>();
  node->E = node->eRegion_->source.as_or_throw<tirx::TensorVar>();
  node->B = node->bRegion_->source.as_or_throw<tirx::TensorVar>();
  node->C = node->cRegion_->source.as_or_throw<tirx::TensorVar>();

  node->trans_A = IntImmVal(args[4].as_or_throw<IntImm>()) != 0;
  node->trans_E = IntImmVal(args[5].as_or_throw<IntImm>()) != 0;
  node->trans_B = IntImmVal(args[6].as_or_throw<IntImm>()) != 0;
  node->M = static_cast<int>(IntImmVal(args[7].as_or_throw<IntImm>()));
  node->N = static_cast<int>(IntImmVal(args[8].as_or_throw<IntImm>()));
  node->K = static_cast<int>(IntImmVal(args[9].as_or_throw<IntImm>()));
  node->policy = GemmSPWarpPolicy(
      static_cast<int>(IntImmVal(args[10].as_or_throw<IntImm>())));
  node->clear_accum = args[11].as_or_throw<PrimExpr>();
  // wg_wait is a Hopper warpgroup knob set by the CUDA dialect; it rides in
  // the annotations rather than the positional call protocol.
  if (auto val = TryGetIntAnnotation(annotations, "wg_wait")) {
    node->wg_wait = static_cast<int>(*val);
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

  data_ = std::move(node);
}

AccessRegions GemmSPNode::GetAccessRegions() const {
  AccessRegions result;
  result.reads.push_back(aRegion_);
  result.reads.push_back(eRegion_);
  result.reads.push_back(bRegion_);
  if (!prim::IsOne(clear_accum)) {
    result.reads.push_back(cRegion_);
  }
  result.writes.push_back(cRegion_);
  return result;
}

ffi::Array<TensorRegion> GemmSPNode::GetReadBeforeWriteRegions() const {
  ffi::Array<TensorRegion> result;
  result.push_back(aRegion_);
  result.push_back(eRegion_);
  result.push_back(bRegion_);
  // See GemmNode::GetReadBeforeWriteRegions: only a provable absence of the
  // clear makes the accumulator's old contents a definite read.
  if (prim::IsZero(clear_accum)) {
    result.push_back(cRegion_);
  }
  return result;
}

TileOperator GemmSPNode::Clone() const {
  auto op = make_object<GemmSPNode>(*this);
  return GemmSP(op);
}

String GemmSPNode::GetGemmSPInstructionKey(int block_size,
                                           Target target) const {
  return ResolveGemmSPImpl(target).select_inst(*this, block_size, target);
}

Stmt GemmSPNode::Lower(const LowerArgs &lower_args,
                       AnalyzerContext *analyzer) const {
  if (const auto f = ffi::Function::GetGlobal("tl.gemm_sp.lower")) {
    GemmSP op = GetRef<GemmSP>(this);
    if (!lower_args.dtype_tags.empty() && dtype_tags_.empty()) {
      TileOperator cloned = Clone();
      const_cast<GemmSPNode *>(cloned.as<GemmSPNode>())->dtype_tags_ =
          lower_args.dtype_tags;
      op = cloned.as_or_throw<GemmSP>();
    }
    auto prim_func =
        (*f)(op, lower_args.target, lower_args.layout_map,
             lower_args.thread_bounds, lower_args.thread_index)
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
    LOG(FATAL) << "No lower function found for gemm_sp";
    return SeqStmt({});
  }
}

LayoutMap GemmSPNode::InferLayout(const LayoutInferArgs &layout_args,
                                  InferLevel level) const {
  if (completed_)
    return {};
  LayoutMap results;
  if (const auto f = ffi::Function::GetGlobal("tl.gemm_sp.infer_layout")) {
    GemmSP op = GetRef<GemmSP>(this);
    if (!layout_args.dtype_tags.empty() && dtype_tags_.empty()) {
      TileOperator cloned = Clone();
      const_cast<GemmSPNode *>(cloned.as<GemmSPNode>())->dtype_tags_ =
          layout_args.dtype_tags;
      op = cloned.as_or_throw<GemmSP>();
    }
    auto inferred_layouts =
        (*f)(op, layout_args.target, layout_args.thread_bounds)
            .cast<LayoutMap>();
    auto block_size =
        static_cast<int>(*AsConstInt(layout_args.thread_bounds->extent));
    String gemm_inst =
        op->GetGemmSPInstructionKey(block_size, layout_args.target);
    bool reuse_existing_shared_layout =
        ResolveGemmSPImpl(layout_args.target)
            .reuse_existing_shared_layout(gemm_inst);
    for (auto kv : inferred_layouts) {
      const tirx::TensorVar &buf = kv.first;
      const Layout &layout = kv.second;
      if (reuse_existing_shared_layout && IsSharedBuffer(buf) &&
          layout_args.layout_map.count(buf)) {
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
    LOG(FATAL) << "No infer layout function found for gemm_sp";
  }

  completed_ = true;
  return results;
}

TIR_REGISTER_TL_TILE_OP(GemmSP, gemm_sp)

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.tileop.gemm_sp")
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyGemmSPBlockAnnotations,
                                              /*override=*/true);

  OpDef("tl.tileop.wgmma_gemm_sp")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            OpAnnotations ann = annotations;
            ann.Set("is_wgmma", IntImm::Int32(1));
            return GemmSP(std::move(args), std::move(ann));
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyGemmSPBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  OpDef("tl.tileop.tcgen05_gemm_sp")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            OpAnnotations ann = annotations;
            ann.Set("is_tcgen05", IntImm::Int32(1));
            return GemmSP(std::move(args), std::move(ann));
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(kTLOpBlockAnnotationHandler,
                                              ApplyGemmSPBlockAnnotations,
                                              /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  GemmSPWarpPolicyNode::RegisterReflection();
  GemmSPNode::RegisterReflection();
  RegisterMetadataDocTranslate<GemmSPWarpPolicyNode>();
  RegisterMetadataDocTranslate<GemmSPNode>();

  namespace refl = reflection;
  refl::GlobalDef().def("tl.GemmSPWarpPolicyComputeWarpPartition",
                        [](GemmSPWarpPolicy policy, int M, int N,
                           int block_size, Target target, String gemm_inst) {
                          policy->ComputeWarpPartition(M, N, block_size, target,
                                                       gemm_inst);
                        });
  refl::GlobalDef().def("tl.GemmSPGetGemmInstructionKey",
                        [](GemmSP gemm, int block_size, Target target) {
                          return gemm->GetGemmSPInstructionKey(block_size,
                                                               target);
                        });
}
} // namespace tl
} // namespace tvm
