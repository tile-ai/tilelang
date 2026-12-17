/*!
 * \file tl/ir.cc
 * \brief Extension for the TVMScript / TileLang eager frontend frames and
 *        warp-specialization schedule objects.
 */
#include "ir.h"

#include <tvm/ffi/reflection/creator.h>
#include <tvm/ffi/reflection/enum_def.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "transform/common/attr.h"
#include "transform/common/warp_specialize.h"

namespace tvm {
namespace tl {

using namespace script::ir_builder::ir;
using namespace ffi;

namespace {

// Allocate ForFrameObj through tvm_tirx's exported factory so libtilelang.so
// does not reference the hidden vtable of ForFrameObj.
ForFrame MakeEmptyForFrame() {
  ForFrame frame = script::ir_builder::ir::For(
      ForKind::kDefault, IntImm::Int32(0), IntImm::Int32(1));
  auto *n = const_cast<ForFrameObj *>(frame.get());
  n->vars.clear();
  n->doms.clear();
  n->steps.clear();
  return frame;
}

} // namespace

ForFrame MakeThreadBindingFrame(const std::string &name,
                                const String &thread_tag,
                                const PrimExpr &extent,
                                const Map<String, Any> &annotations) {
  PrimVar var(name, extent.ty());
  ForFrame frame = MakeEmptyForFrame();
  auto *n = const_cast<ForFrameObj *>(frame.get());
  n->vars.push_back(var);
  n->doms.push_back(Range::FromMinExtent(MakeZero(extent.ty()), extent));
  n->f_make_for_loop = [thread_tag,
                        annotations](Array<Var> vars, Array<Range> doms,
                                     Array<Optional<PrimExpr>> steps,
                                     SeqStmt body, Location loc) -> Stmt {
    ICHECK_EQ(vars.size(), 1U);
    ICHECK_EQ(doms.size(), 1U);
    Map<String, Any> attrs = annotations;
    attrs.Set("thread_tag", thread_tag);
    return RegionStmt(region_op::grid_launch(),
                      {StringImm(thread_tag), doms[0]->extent}, {vars[0]},
                      DictAttrs(attrs), std::move(body), {}, loc);
  };
  return frame;
}

ForFrame MakeLaunchThreadFrame() {
  static const char *kThreadVarNames[3] = {"tx", "ty", "tz"};
  PrimType dtype = PrimType::Int(32);
  ForFrame frame = MakeEmptyForFrame();
  auto *n = const_cast<ForFrameObj *>(frame.get());
  for (int axis = 0; axis < 3; axis++) {
    n->vars.push_back(PrimVar(kThreadVarNames[axis], dtype));
    n->doms.push_back(Range::FromMinExtent(MakeZero(dtype), MakeOne(dtype)));
  }
  n->f_make_for_loop = [](Array<Var> vars, Array<Range> doms,
                          Array<Optional<PrimExpr>> steps, SeqStmt body,
                          Location loc) -> Stmt {
    Array<Stmt> seq;
    const Op &launch_idx_op = Op::Get("tl.launch_thread_idx");
    for (size_t axis = 0; axis < vars.size(); axis++) {
      PrimExpr thread_idx =
          Call(vars[axis]->ty.as_or_throw<PrimType>(), launch_idx_op,
               {IntImm(PrimType::Int(32), static_cast<int64_t>(axis))})
              .as_or_throw<PrimExpr>();
      seq.push_back(tvm::Bind(vars[axis], thread_idx, loc));
    }
    for (const Stmt &s : body->seq) {
      seq.push_back(s);
    }
    return SeqStmt(std::move(seq), loc);
  };
  return frame;
}

ForFrame ParallelFor(const Array<PrimExpr> &extents,
                     const Map<String, Any> &annotations) {
  ForFrame frame = MakeEmptyForFrame();
  auto *n = const_cast<ForFrameObj *>(frame.get());
  n->vars.reserve(extents.size());
  n->doms.reserve(extents.size());
  for (const auto &extent : extents) {
    PrimType dtype = extent.ty();
    n->vars.push_back(PrimVar("v", dtype));
    n->doms.push_back(Range::FromMinExtent(MakeZero(dtype), extent));
  }
  n->f_make_for_loop = [annotations](Array<Var> vars, Array<Range> doms,
                                     Array<Optional<PrimExpr>> steps,
                                     SeqStmt body, Location loc) -> Stmt {
    ICHECK_EQ(vars.size(), doms.size());
    int n_loops = static_cast<int>(vars.size());
    Stmt current = std::move(body);
    for (int i = n_loops - 1; i >= 0; --i) {
      Range dom = doms[i];
      PrimVar var = vars[i].as_or_throw<PrimVar>();
      PrimExpr step =
          (static_cast<size_t>(i) < steps.size() && steps[i].has_value())
              ? steps[i].value()
              : MakeOne(var.ty());
      Map<String, Any> loop_annotations;
      if (i == 0) {
        loop_annotations = annotations;
      }
      current = tvm::For(var, dom->begin, dom->begin + dom->extent, step,
                         ForKind::kParallel, SeqStmt(std::move(current)),
                         loop_annotations, loc);
    }
    return current;
  };
  return frame;
}

ForFrame PipelinedFor(PrimExpr start, const PrimExpr &stop, int num_stages,
                      const Array<PrimExpr> &order,
                      const Array<PrimExpr> &stages,
                      const Map<String, Any> &annotations) {
  ForFrame frame = MakeEmptyForFrame();
  auto *n = const_cast<ForFrameObj *>(frame.get());
  PrimType dtype = stop.ty();
  n->vars.push_back(PrimVar("v", dtype));
  n->doms.push_back(Range(std::move(start), stop));
  n->f_make_for_loop = [=](Array<Var> vars, Array<Range> doms,
                           Array<Optional<PrimExpr>> steps, SeqStmt body,
                           Location loc) -> Stmt {
    ICHECK_EQ(vars.size(), 1U);
    ICHECK_EQ(doms.size(), 1U);
    Map<String, Any> anno = annotations;
    if (num_stages > 0)
      anno.Set("num_stages", IntImm(PrimType::Int(32), num_stages));
    if (!order.empty())
      anno.Set("tl_pipeline_order", order);
    if (!stages.empty())
      anno.Set("tl_pipeline_stage", stages);
    PrimVar var = vars[0].as_or_throw<PrimVar>();
    PrimExpr step = (!steps.empty() && steps[0].has_value())
                        ? steps[0].value()
                        : MakeOne(var.ty());
    return tvm::For(var, doms[0]->begin, doms[0]->begin + doms[0]->extent, step,
                    ForKind::kDefault, std::move(body), anno, loc);
  };
  return frame;
}

ForFrame PersistentFor(const Array<PrimExpr> &domain, const PrimExpr &wave_size,
                       const PrimExpr &index, PrimExpr group_size,
                       int num_stages, const Map<String, Any> &annotations) {
  ICHECK(!domain.empty());
  ForFrame frame = MakeEmptyForFrame();
  auto *n = const_cast<ForFrameObj *>(frame.get());
  n->vars.reserve(domain.size());
  n->doms.reserve(domain.size());

  PrimExpr last_extent = domain[domain.size() - 1];
  group_size =
      prim::Max(MakeOne(group_size.ty()), prim::Min(group_size, last_extent));
  Array<PrimExpr> grouped_domain;
  grouped_domain.push_back(tvm::ceildiv(last_extent, group_size));
  for (size_t i = 0; i + 1 < domain.size(); ++i) {
    grouped_domain.push_back(domain[i]);
  }
  grouped_domain.push_back(group_size);
  PrimExpr padded_domain_size = grouped_domain[0];
  for (size_t i = 1; i < grouped_domain.size(); ++i) {
    padded_domain_size = padded_domain_size * grouped_domain[i];
  }

  auto waves = tvm::ceildiv(padded_domain_size, wave_size);
  PrimVar loop_var("w", waves.ty());

  for (size_t i = 0; i < domain.size(); ++i) {
    PrimType dtype = domain[i].ty();
    PrimVar coord("v" + std::to_string(i), dtype);
    n->vars.push_back(coord);
    n->doms.push_back(Range::FromMinExtent(MakeZero(dtype), domain[i]));
  }

  n->f_make_for_loop = [=](Array<Var> vars, Array<Range> doms,
                           Array<Optional<PrimExpr>> steps, SeqStmt body,
                           Location loc) -> Stmt {
    ICHECK_EQ(vars.size(), doms.size());
    Map<String, Any> anno = annotations;
    if (num_stages > 0) {
      anno.Set("num_stages", IntImm(PrimType::Int(32), num_stages));
    }
    std::vector<PrimExpr> idxs(grouped_domain.size(), MakeZero(waves.ty()));
    PrimExpr rem = loop_var * wave_size + index;

    for (size_t i = grouped_domain.size() - 1; i >= 1; --i) {
      idxs[i] = prim::Mod(rem, grouped_domain[i]);
      rem = prim::Div(rem, grouped_domain[i]);
    }
    idxs[0] = rem;
    PrimExpr last_coord =
        idxs[0] * group_size + idxs[grouped_domain.size() - 1];
    PrimExpr in_range = last_coord < domain[domain.size() - 1];

    Array<Stmt> inner_seq;
    for (size_t i = 0; i + 1 < vars.size(); ++i) {
      inner_seq.push_back(tvm::Bind(vars[i], idxs[i + 1], loc));
    }
    inner_seq.push_back(tvm::Bind(vars[vars.size() - 1], last_coord, loc));
    for (const Stmt &s : body->seq) {
      inner_seq.push_back(s);
    }
    Stmt guarded_body = tvm::If(in_range, SeqStmt(std::move(inner_seq), loc),
                                std::nullopt, loc);

    sym::Analyzer analyzer;
    Stmt new_body = guarded_body;
    if (analyzer->CanProveGreaterEqual(waves, 2)) {
      PrimExpr in_padded_domain =
          (loop_var * wave_size + index) < padded_domain_size;
      new_body = tvm::If(in_padded_domain, SeqStmt(guarded_body, loc),
                         std::nullopt, loc);
    }
    PrimExpr step = (!steps.empty() && steps[0].has_value())
                        ? steps[0].value()
                        : MakeOne(loop_var.ty());
    return tvm::For(loop_var, MakeZero(waves.ty()), waves, step,
                    ForKind::kDefault, SeqStmt(std::move(new_body), loc), anno,
                    loc);
  };

  return frame;
}

KernelLaunchFrame KernelLaunch(const Array<PrimExpr> &grid_size,
                               const Optional<Array<PrimExpr>> &block_size_opt,
                               const Map<String, Any> &attrs) {
  ObjectPtr<KernelLaunchFrameObj> n = make_object<KernelLaunchFrameObj>();
  ICHECK(grid_size.size() <= 3U);

  static const char *kBlockVarNames[3] = {"bx", "by", "bz"};
  static const char *kBlockTags[3] = {"blockIdx.x", "blockIdx.y", "blockIdx.z"};

  Map<String, Any> block_annotations = attrs;
  block_annotations.Set(kBlockNameAttr, String(DeviceMainBlockName));

  for (size_t i = 0; i < grid_size.size(); i++) {
    ForFrame frame =
        MakeThreadBindingFrame(kBlockVarNames[i], kBlockTags[i], grid_size[i]);
    n->grid_vars.push_back(frame->vars[0]);
    n->grid_extents.push_back(grid_size[i]);
    n->frames.push_back(frame);
  }

  ForFrame thread_frame = MakeLaunchThreadFrame();
  n->thread_vars = thread_frame->vars;
  n->frames.push_back(thread_frame);

  if (block_size_opt.has_value()) {
    Array<PrimExpr> block_size = block_size_opt.value();
    ICHECK(block_size.size() <= 3U);
    while (block_size.size() < 3U) {
      block_size.push_back(IntImm(PrimType::Int(32), 1));
    }
    n->thread_extents = block_size;
    block_annotations.Set("tl.launch_threads", block_size);
  }

  RegionFrame root_region = Region(region_op::kernel_root(), {}, Array<Var>{},
                                   DictAttrs(block_annotations));
  n->frames.push_back(root_region);

  return KernelLaunchFrame(n);
}

class WarpSpecializeFrameObj : public StmtFrameObj {
public:
  Array<StmtFrame> frames;

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<WarpSpecializeFrameObj>().def_ro(
        "frames", &WarpSpecializeFrameObj::frames);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.WarpSpecializeFrame",
                                    WarpSpecializeFrameObj, StmtFrameObj);

public:
  TL_DLL void EnterWithScope() final {
    for (auto frame = frames.begin(); frame != frames.end(); ++frame)
      (*frame)->EnterWithScope();
  }
  TL_DLL void ExitWithScope() final {
    for (auto frame = frames.rbegin(); frame != frames.rend(); ++frame)
      (*frame)->ExitWithScope();
  }
};

class WarpSpecializeFrame : public StmtFrame {
public:
  explicit WarpSpecializeFrame(ObjectPtr<WarpSpecializeFrameObj> data)
      : StmtFrame(UnsafeInit{}) {
    ICHECK(data != nullptr);
    data_ = std::move(data);
  }
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(WarpSpecializeFrame, StmtFrame,
                                                WarpSpecializeFrameObj);
};

WarpSpecializeFrame WarpSpecialize(const Array<IntImm> &warp_group_ids,
                                   const PrimExpr &thread_idx,
                                   int warp_group_size = 128) {
  ObjectPtr<WarpSpecializeFrameObj> n = make_object<WarpSpecializeFrameObj>();
  Optional<PrimExpr> condition = std::nullopt;
  std::vector<int> warp_groups;
  warp_groups.reserve(warp_group_ids.size());
  for (size_t i = 0; i < warp_group_ids.size(); i++) {
    warp_groups.push_back(static_cast<int>(IntImmVal(warp_group_ids[i])));
  }
  std::sort(warp_groups.begin(), warp_groups.end());

  if (std::find(warp_groups.begin(), warp_groups.end(), -1) !=
      warp_groups.end()) {
    condition = IntImm(PrimType::Bool(), 1);
  } else {
    std::vector<std::pair<int, int>> merged;
    for (int group : warp_groups) {
      if (merged.empty() || group != merged.back().second) {
        merged.emplace_back(group, group + 1);
      } else {
        merged.back().second = group + 1;
      }
    }
    for (const auto &[start, end] : merged) {
      PrimExpr min_bound = IntImm(thread_idx.ty(), start) * warp_group_size;
      PrimExpr max_bound = IntImm(thread_idx.ty(), end) * warp_group_size;
      PrimExpr range_cond =
          (thread_idx >= min_bound) && (thread_idx < max_bound);
      condition = condition.has_value()
                      ? prim::Or(condition.value(), range_cond)
                      : range_cond;
    }
  }
  IfFrame if_frame = script::ir_builder::ir::If(
      condition.value_or(IntImm(PrimType::Bool(), 1)));
  RegionFrame ws_region =
      Region(region_op::warp_specialize(), {}, Array<Var>{}, DictAttrs());
  n->frames.push_back(if_frame);
  n->frames.push_back(Then());
  n->frames.push_back(ws_region);
  return WarpSpecializeFrame(n);
}

// ---------------------------------------------------------------------------
// Warp-specialization schedule objects
// ---------------------------------------------------------------------------

WSRole::WSRole(String name, int64_t warp_lo, int64_t warp_hi,
               int64_t max_nreg) {
  auto n = make_object<WSRoleNode>();
  n->name = std::move(name);
  n->warp_lo = warp_lo;
  n->warp_hi = warp_hi;
  n->max_nreg = max_nreg;
  data_ = std::move(n);
}

void WSRoleNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<WSRoleNode>()
      .def_ro("name", &WSRoleNode::name)
      .def_ro("warp_lo", &WSRoleNode::warp_lo)
      .def_ro("warp_hi", &WSRoleNode::warp_hi)
      .def_ro("max_nreg", &WSRoleNode::max_nreg);
}

WSPipeline::WSPipeline(String name, Array<tirx::TensorVar> buffers,
                       int64_t depth) {
  auto n = make_object<WSPipelineNode>();
  n->name = std::move(name);
  n->buffers = std::move(buffers);
  n->depth = depth;
  data_ = std::move(n);
}

void WSPipelineNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<WSPipelineNode>()
      .def_ro("name", &WSPipelineNode::name)
      .def_ro("buffers", &WSPipelineNode::buffers)
      .def_ro("depth", &WSPipelineNode::depth);
}

void WSInstrNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<WSInstrNode>();
}

WSOpRef::WSOpRef(String id) {
  auto n = make_object<WSOpRefNode>();
  n->id = std::move(id);
  data_ = std::move(n);
}

void WSOpRefNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<WSOpRefNode>().def_ro("id", &WSOpRefNode::id);
}

WSSync::WSSync(WSSyncKind kind, String pipeline, int64_t stage) {
  data_ = make_object<WSSyncNode>(std::move(kind), std::move(pipeline), stage);
}

void WSSyncNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<WSSyncNode>()
      .def_ro("kind", &WSSyncNode::kind)
      .def_ro("pipeline", &WSSyncNode::pipeline)
      .def_ro("stage", &WSSyncNode::stage);
}

WSScope::WSScope(String id, Map<String, Array<WSInstr>> bodies) {
  auto n = make_object<WSScopeNode>();
  n->id = std::move(id);
  n->bodies = std::move(bodies);
  data_ = std::move(n);
}

void WSScopeNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<WSScopeNode>()
      .def_ro("id", &WSScopeNode::id)
      .def_ro("bodies", &WSScopeNode::bodies);
}

WSSchedule::WSSchedule(int64_t num_warps, Array<WSRole> roles,
                       Array<WSPipeline> pipelines, Array<WSScope> scopes) {
  auto n = make_object<WSScheduleNode>();
  n->num_warps = num_warps;
  n->roles = std::move(roles);
  n->pipelines = std::move(pipelines);
  n->scopes = std::move(scopes);
  data_ = std::move(n);
}

void WSScheduleNode::RegisterReflection() {
  namespace refl = reflection;
  refl::ObjectDef<WSScheduleNode>()
      .def_ro("num_warps", &WSScheduleNode::num_warps)
      .def_ro("roles", &WSScheduleNode::roles)
      .def_ro("pipelines", &WSScheduleNode::pipelines)
      .def_ro("scopes", &WSScheduleNode::scopes);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::ObjectDef<WSSyncKindObj>(refl::init(false));
  refl::TypeAttrDef<WSSyncKindObj>().def_convert<WSSyncKind>();
  refl::EnumDef<WSSyncKindObj>("PRODUCER_ACQUIRE");
  refl::EnumDef<WSSyncKindObj>("PRODUCER_COMMIT");
  refl::EnumDef<WSSyncKindObj>("CONSUMER_WAIT");
  refl::EnumDef<WSSyncKindObj>("CONSUMER_RELEASE");

  KernelLaunchFrameObj::RegisterReflection();
  WarpSpecializeFrameObj::RegisterReflection();
  WSRoleNode::RegisterReflection();
  WSPipelineNode::RegisterReflection();
  WSInstrNode::RegisterReflection();
  WSOpRefNode::RegisterReflection();
  WSSyncNode::RegisterReflection();
  WSScopeNode::RegisterReflection();
  WSScheduleNode::RegisterReflection();

  // Register DocTranslator metadata hooks so func.script(show_meta=True) never
  // throws.
  RegisterMetadataDocTranslate<WSRoleNode>();
  RegisterMetadataDocTranslate<WSPipelineNode>();
  RegisterMetadataDocTranslate<WSOpRefNode>();
  RegisterMetadataDocTranslate<WSSyncKindObj>();
  RegisterMetadataDocTranslate<WSSyncNode>();
  RegisterMetadataDocTranslate<WSScopeNode>();
  RegisterMetadataDocTranslate<WSScheduleNode>();

  refl::GlobalDef()
      .def("tl.Parallel", ParallelFor)
      .def("tl.Pipelined", PipelinedFor)
      .def("tl.Persistent", PersistentFor)
      .def("tl.KernelLaunch", KernelLaunch)
      .def("tl.WarpSpecialize", WarpSpecialize)
      .def("tl.SideEffect",
           [](const Expr &e) { return static_cast<int>(tvm::SideEffect(e)); })
      .def("tl.WSRole",
           [](String name, int64_t warp_lo, int64_t warp_hi, int64_t max_nreg) {
             return WSRole(std::move(name), warp_lo, warp_hi, max_nreg);
           })
      .def("tl.WSPipeline",
           [](String name, Array<tirx::TensorVar> buffers, int64_t depth) {
             return WSPipeline(std::move(name), std::move(buffers), depth);
           })
      .def("tl.WSOpRef", [](String id) { return WSOpRef(std::move(id)); })
      .def("tl.WSSync",
           [](WSSyncKind kind, String pipeline, int64_t stage) {
             return WSSync(std::move(kind), std::move(pipeline), stage);
           })
      .def("tl.WSScope",
           [](String id, Map<String, Array<WSInstr>> bodies) {
             return WSScope(std::move(id), std::move(bodies));
           })
      .def("tl.WSSchedule",
           [](int64_t num_warps, Array<WSRole> roles,
              Array<WSPipeline> pipelines, Array<WSScope> scopes) {
             return WSSchedule(num_warps, std::move(roles),
                               std::move(pipelines), std::move(scopes));
           });
}

} // namespace tl
} // namespace tvm
