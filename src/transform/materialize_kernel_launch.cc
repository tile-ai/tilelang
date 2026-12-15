/*!
 * \file materialize_kernel_launch.cc
 * \brief Materialize the target-neutral kernel launch nest emitted by
 *        T.Kernel into a backend-specific form.
 *
 * T.Kernel traces into
 *
 *   region tl.grid_launch("blockIdx.x", extent) (bx): # one per grid axis
 *     tx = tl.launch_thread_idx(0)                    # x, y, z placeholders
 *     ty = tl.launch_thread_idx(1)
 *     tz = tl.launch_thread_idx(2)
 *     region tl.kernel_root { tl.block_name: "tilelang_root",
 * tl.launch_threads?, ... }
 *
 * The grid regions are the program-index space every backend shares. The
 * thread placeholders only reserve Var identities the body may reference;
 * what they mean, and how many threads run, is decided here once the Target
 * is bound. Each backend pipeline chooses the mode for itself (no target
 * dispatch happens in this pass).
 *
 * "How a launch dimension is lowered" and "whether SIMT threads exist" are
 * independent axes, so they are two flags rather than one:
 *  - lower_grid_binding = true: every launch region becomes a
 *    `tirx.launch_thread` RegionStmt carrying that region's own thread tag.
 *    false (e.g. CPU): the launch regions become plain serial For loops.
 *  - lower_thread_binding = true (SIMT backends, e.g. CUDA/ROCm/Metal):
 *    each thread placeholder is rebound as a `threadIdx.*` `tirx.launch_thread`
 *    RegionStmt over the same Var, with the extent taken from the
 *    `tl.launch_threads` annotation or `default_threads`.
 *    false (backends without SIMT, e.g. CPU and Ascend): thread placeholders
 *    are dropped and `tl.launch_threads` is ignored. A body that references a
 *    thread index has no meaning on such a target and is rejected.
 */

#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/utils.h"
#include "common/attr.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using ffi::Any;
using ffi::Array;
using ffi::GetRef;
using ffi::Map;
using ffi::Optional;
using ffi::String;

namespace {

constexpr int kNumThreadAxes = 3;
constexpr const char *kThreadTags[kNumThreadAxes] = {
    "threadIdx.x", "threadIdx.y", "threadIdx.z"};

Optional<String> GetGridLaunchTag(const RegionStmtObj *op) {
  if (!op->op.same_as(region_op::grid_launch())) {
    return std::nullopt;
  }
  if (!op->args.empty()) {
    if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
      return tag_imm->value;
    }
  }
  if (auto val = op->attrs->dict.Get("thread_tag")) {
    if (auto s = val.value().try_cast<String>()) {
      return s.value();
    }
  }
  return std::nullopt;
}

bool IsBlockBindingTag(const String &tag) {
  std::string s = tag;
  return s.rfind("blockIdx.", 0) == 0;
}

// `v = tl.launch_thread_idx(axis)` emitted by T.Kernel.
bool IsLaunchThreadPlaceholder(const Stmt &stmt) {
  const BindObj *bind = stmt.as<BindObj>();
  if (!bind) {
    return false;
  }
  const CallObj *call = bind->value.as<CallObj>();
  return call && call->op.same_as(launch_thread_idx());
}

int ThreadAxisOf(const BindObj *bind) {
  const CallObj *call = bind->value.as<CallObj>();
  ICHECK(call && call->args.size() == 1);
  auto axis = AsConstInt(call->args[0].as_or_throw<PrimExpr>());
  ICHECK(axis.has_value() && *axis >= 0 && *axis < kNumThreadAxes)
      << "tl.launch_thread_idx expects a constant axis in [0, 3), got "
      << call->args[0];
  return static_cast<int>(*axis);
}

// Unwrap a single-element SeqStmt wrapper when inspecting the direct child.
Stmt UnwrapSingleStmt(const Stmt &stmt) {
  Stmt cur = stmt;
  while (const auto *seq = cur.as<SeqStmtObj>()) {
    if (seq->size() == 1) {
      cur = seq->seq[0];
    } else {
      break;
    }
  }
  return cur;
}

// The tilelang_root RegionStmt that carries the launch annotations, if `body`
// is the kernel body directly below the launch nest.
const RegionStmtObj *GetLaunchBlock(const Stmt &body) {
  Stmt unwrapped = UnwrapSingleStmt(body);
  const auto *region = unwrapped.as<RegionStmtObj>();
  if (!region || !IsDeviceMainBlock(region)) {
    return nullptr;
  }
  return region;
}

Optional<Array<PrimExpr>> GetLaunchThreads(const Stmt &body) {
  const RegionStmtObj *block = GetLaunchBlock(body);
  if (!block) {
    return std::nullopt;
  }
  if (auto threads = block->attrs->dict.Get(attr::kLaunchThreads)) {
    if (auto arr = threads.value().try_cast<Array<PrimExpr>>()) {
      return arr.value();
    }
    LOG(FATAL) << "Expected `" << attr::kLaunchThreads
               << "` to be an Array<PrimExpr>, but got "
               << threads.value().GetTypeKey();
  }
  return std::nullopt;
}

class KernelLaunchMaterializer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  KernelLaunchMaterializer(bool lower_grid_binding, bool lower_thread_binding,
                           Optional<Array<PrimExpr>> default_threads,
                           Array<String> unsupported_annotations,
                           Array<String> launch_dim_tags, String target_name)
      : lower_grid_binding_(lower_grid_binding),
        lower_thread_binding_(lower_thread_binding),
        default_threads_(std::move(default_threads)),
        unsupported_annotations_(std::move(unsupported_annotations)),
        launch_dim_tags_(std::move(launch_dim_tags)),
        target_name_(std::move(target_name)) {}

  ffi::UnchangedOr<ffi::Any> Mutate(ffi::AnyView input,
                                    ffi::InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (IsLaunchDimRegion(op)) {
      return ConvertNest(GetRef<Stmt>(op));
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  // A launch without grid axes starts directly at the thread placeholders.
  ffi::UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (op->size() > 0 && IsLaunchThreadPlaceholder(op->seq[0])) {
      return SeqStmt(ConvertNest(GetRef<Stmt>(op)), op->loc);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

private:
  // A launch dimension: the blockIdx.* grid axes every target shares, plus the
  // tags this backend declared in `launch_dim_tags` (e.g. Ascend's `cthread`).
  bool IsLaunchDimRegion(const RegionStmtObj *op) const {
    auto tag_opt = GetGridLaunchTag(op);
    if (!tag_opt.has_value()) {
      return false;
    }
    const String &tag = tag_opt.value();
    if (IsBlockBindingTag(tag)) {
      return true;
    }
    return std::find(launch_dim_tags_.begin(), launch_dim_tags_.end(), tag) !=
           launch_dim_tags_.end();
  }

  // Peel the contiguous launch nest rooted at `root` without descending into
  // the kernel body below it, then rebuild it in the backend's form.
  Stmt ConvertNest(const Stmt &root) {
    std::vector<const RegionStmtObj *> grid_regions;
    Stmt body = root;
    while (true) {
      Stmt inner = UnwrapSingleStmt(body);
      const auto *region = inner.as<RegionStmtObj>();
      if (!region || !IsLaunchDimRegion(region)) {
        break;
      }
      grid_regions.push_back(region);
      body = region->body;
    }

    std::vector<const BindObj *> thread_binds;
    body = PeelThreadPlaceholders(body, &thread_binds);
    RejectUnsupportedAnnotations(body);

    body = lower_thread_binding_ ? BindThreads(thread_binds, body)
                                 : DropThreads(thread_binds, body);

    for (auto it = grid_regions.rbegin(); it != grid_regions.rend(); ++it) {
      const RegionStmtObj *region = *it;
      ICHECK_GE(region->args.size(), 2U)
          << "tl.grid_launch expects (tag, extent) args";
      ICHECK_EQ(region->body_params.size(), 1U)
          << "tl.grid_launch expects a single grid body_param";
      String tag = GetGridLaunchTag(region).value();
      PrimExpr extent = region->args[1].as_or_throw<PrimExpr>();
      PrimVar grid_var = region->body_params[0].as_or_throw<PrimVar>();
      if (extent.ty() != grid_var.ty()) {
        extent = prim::cast(extent, grid_var.ty());
      }
      if (lower_grid_binding_) {
        body = RegionStmt(tirx::launch_thread_op(), {StringImm(tag), extent},
                          {grid_var}, DictAttrs(), SeqStmt(std::move(body)), {},
                          region->loc);
      } else {
        Map<String, Any> loop_annos = region->attrs->dict;
        loop_annos.erase("thread_tag");
        body =
            For(grid_var, MakeZero(grid_var.ty()), extent,
                MakeOne(grid_var.ty()), ForKind::kDefault,
                SeqStmt(std::move(body)), std::move(loop_annos), region->loc);
      }
    }
    return body;
  }

  // Split the leading `v = tl.launch_thread_idx(axis)` binds off `stmt` and
  // return what follows them.
  static Stmt PeelThreadPlaceholders(const Stmt &stmt,
                                     std::vector<const BindObj *> *binds) {
    const SeqStmtObj *seq = stmt.as<SeqStmtObj>();
    if (!seq) {
      return stmt;
    }
    size_t i = 0;
    while (i < seq->size() && IsLaunchThreadPlaceholder(seq->seq[i])) {
      binds->push_back(seq->seq[i].as<BindObj>());
      ++i;
    }
    if (i == 0) {
      return stmt;
    }
    ICHECK_LT(i, seq->size())
        << "T.Kernel launch has thread placeholders but no body";
    if (i + 1 == seq->size()) {
      return seq->seq[i];
    }
    return SeqStmt(Array<Stmt>(seq->seq.begin() + i, seq->seq.end()), seq->loc);
  }

  // SIMT: every placeholder becomes a threadIdx.* launch_thread RegionStmt over
  // the same Var so body references stay valid.
  Stmt BindThreads(const std::vector<const BindObj *> &thread_binds,
                   Stmt body) {
    if (thread_binds.empty()) {
      return body;
    }
    Array<PrimExpr> extents = ResolveThreadExtents(body);
    for (auto it = thread_binds.rbegin(); it != thread_binds.rend(); ++it) {
      const BindObj *bind = *it;
      int axis = ThreadAxisOf(bind);
      PrimVar thread_var = bind->var.as_or_throw<PrimVar>();
      PrimExpr extent = extents[axis];
      if (extent.ty() != thread_var.ty()) {
        extent = prim::cast(extent, thread_var.ty());
      }
      body = RegionStmt(tirx::launch_thread_op(),
                        {StringImm(kThreadTags[axis]), extent}, {thread_var},
                        DictAttrs(), SeqStmt(std::move(body)), {}, bind->loc);
    }
    return body;
  }

  // No SIMT: thread placeholders carry no meaning, so they are removed. A body
  // that reads one would otherwise silently run as a single thread.
  Stmt DropThreads(const std::vector<const BindObj *> &thread_binds,
                   Stmt body) {
    for (const BindObj *bind : thread_binds) {
      const VarObj *var = bind->var.get();
      bool used = false;
      ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
          body,
          [&](const VarObj *v,
              TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
            if (kind == kTVMFFIDefRegionKindNone) {
              if (v == var) {
                used = true;
                return ffi::WalkResult::Interrupt();
              }
              return ffi::WalkResult::Skip();
            }
            return ffi::WalkResult::Advance();
          });
      if (used) {
        LOG(FATAL) << "T.Kernel body references thread index `"
                   << bind->var->name << "`, but target `" << target_name_
                   << "` has no SIMT threads. Express the computation with "
                      "tile-level operators (T.Parallel, T.copy, ...) instead "
                      "of per-thread indexing.";
      }
    }
    return body;
  }

  void RejectUnsupportedAnnotations(const Stmt &body) const {
    const RegionStmtObj *block = GetLaunchBlock(body);
    if (!block) {
      return;
    }
    for (const String &key : unsupported_annotations_) {
      if (block->attrs->dict.count(key)) {
        LOG(FATAL) << "T.Kernel launch annotation `" << key
                   << "` is not supported on target `" << target_name_ << "`";
      }
    }
  }

  Array<PrimExpr> ResolveThreadExtents(const Stmt &body) {
    Optional<Array<PrimExpr>> threads = GetLaunchThreads(body);
    if (!threads.has_value()) {
      threads = default_threads_;
    }
    ICHECK(threads.has_value())
        << "T.Kernel did not specify threads= and target `" << target_name_
        << "` provides no default thread-block size";
    Array<PrimExpr> extents = threads.value();
    ICHECK_LE(extents.size(), static_cast<size_t>(kNumThreadAxes));
    while (extents.size() < static_cast<size_t>(kNumThreadAxes)) {
      extents.push_back(IntImm::Int32(1));
    }
    return extents;
  }

  bool lower_grid_binding_;
  bool lower_thread_binding_;
  Optional<Array<PrimExpr>> default_threads_;
  Array<String> unsupported_annotations_;
  Array<String> launch_dim_tags_;
  String target_name_;
};

} // namespace

tvm::transform::Pass
MaterializeKernelLaunch(bool lower_grid_binding, bool lower_thread_binding,
                        Optional<Array<PrimExpr>> default_threads,
                        Optional<Array<String>> unsupported_annotations,
                        Optional<Array<String>> launch_dim_tags) {
  using namespace tirx::transform;
  Array<String> unsupported = unsupported_annotations.value_or(Array<String>());
  Array<String> dim_tags = launch_dim_tags.value_or(Array<String>());
  auto pass_func =
      [lower_grid_binding, lower_thread_binding, default_threads, unsupported,
       dim_tags](tirx::Function func, const IRModule &mod,
                 const tvm::transform::PassContext &ctx) -> tirx::Function {
    (void)mod;
    (void)ctx;
    String target_name = "<unbound>";
    if (auto target = func->GetAttr(tvm::attr::kTarget)) {
      target_name = target.value()->kind->name;
    }
    auto mutator = ffi::make_object<KernelLaunchMaterializer>(
        lower_grid_binding, lower_thread_binding, default_threads, unsupported,
        dim_tags, target_name);
    auto body_result = mutator->Mutate(
        func->body,
        func.unique() ? ffi::InplaceMode::kAllow : ffi::InplaceMode::kDisallow);
    if (!body_result.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body =
          SeqStmt(std::move(body_result).ValueUnchecked());
    }
    return func;
  };
  return CreateFunctionPass(pass_func, 0, "tl.MaterializeKernelLaunch");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MaterializeKernelLaunch",
                        MaterializeKernelLaunch);
}

} // namespace tl
} // namespace tvm
