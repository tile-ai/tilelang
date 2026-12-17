/*!
 * \file lower_device_kernel_launch.cc
 * \brief Lower host-to-device calls to packed kernel launches and attach kernel
 *        launch metadata to device functions.
 */
#include <tvm/backend/cuda/attr.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/attr.h"
#include "common/storage_size.h"
#include "op/builtin.h"
#include "support/check.h"
#include "support/memory_scope.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char *kUseDynamicSharedMemoryTag = "tirx.use_dyn_shared_memory";
constexpr const char *kUseProgramaticDependentLaunch =
    "tirx.use_programtic_dependent_launch";
constexpr const char *kUseCooperativeLaunch = "tirx.use_cooperative_launch";
constexpr const char *kUseRequiredBlockDimension =
    "tirx.use_required_block_dimension";
constexpr const char *kClusterDimX = "clusterCtaIdx.x";
constexpr const char *kClusterDimY = "clusterCtaIdx.y";
constexpr const char *kClusterDimZ = "clusterCtaIdx.z";

Optional<String> MapThreadTagToCudaLaunchField(const String &tag) {
  if (tag == "blockIdx.x")
    return String("grid.x");
  if (tag == "blockIdx.y")
    return String("grid.y");
  if (tag == "blockIdx.z")
    return String("grid.z");
  if (tag == "threadIdx.x")
    return String("block.x");
  if (tag == "threadIdx.y")
    return String("block.y");
  if (tag == "threadIdx.z")
    return String("block.z");
  return std::nullopt;
}

// Whether the target launches only a grid: thread domains stay local to
// device-side regions and must not become runtime launch dimensions.
bool LaunchGridOnly(const Target &target) {
  return target->GetAttr<bool>("launch_grid_only", false).value_or(false);
}

Optional<Array<IntImm>> ExtractClusterDims(const tirx::Function &func) {
  auto raw_opt = func->attrs->dict.Get("cluster_dims");
  if (!raw_opt.has_value())
    return std::nullopt;
  auto arr = raw_opt.value().try_cast<Array<Any>>();
  if (!arr.has_value())
    return std::nullopt;
  Array<IntImm> result;
  for (const Any &elem : arr.value()) {
    if (auto v = TryExtractIntAny(elem)) {
      result.push_back(IntImm::Int32(v.value()));
    } else {
      TVM_FFI_THROW(TypeError) << "cluster_dims expects integer entries";
    }
  }
  return result;
}

struct KernelInfo {
  explicit KernelInfo(Target target) : target(std::move(target)) {}

  // The device on which the Function runs.
  Target target;

  // The externally visible symbol which may refer to the Function
  // when launching a device kernel.
  String global_symbol;

  // The parameters accepted by the Function. Used to rewrite
  // `launch_args` to be in terms of the calling scope.
  Array<Var> params;

  // The launch parameters that should annotate the Function, if the
  // kernel is ever called from the host.
  Array<String> launch_params;

  // Additional arguments which must be provided to the host-side
  // packed function.
  Array<PrimExpr> launch_args;

  // The extent of each thread axis.
  Map<String, PrimExpr> thread_extent;

  // The amount of dynamic shared memory used.
  Optional<PrimExpr> dyn_shmem_size{std::nullopt};

  // Cluster dimensions for SM90+ cluster launch.
  Optional<Array<IntImm>> cluster_dims{std::nullopt};

  // Whether the kernel uses grid-wide cooperative synchronization.
  bool use_cooperative_launch{false};

  // Whether launch metadata is encoded with upstream `cuda.launch_fields`.
  bool use_cuda_launch_fields{false};
};

/*!
 * \brief Visitor class to collect device-side program information.
 */
class DeviceInfoCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit DeviceInfoCollector(Target target) : info_(std::move(target)) {}

  Optional<VisitInterrupt> Visit(AnyView value) override {
    if (value.as<ExprObj>())
      return std::nullopt;
    return StmtExprVisitor::Visit(value);
  }

  static KernelInfo Collect(const GlobalVar &gvar, const tirx::Function &func) {
    auto opt_target = func->GetAttr(tvm::attr::kTarget);
    ICHECK(opt_target.has_value())
        << "LowerDeviceKernelLaunch: Function " << gvar->name_hint
        << " is missing target attribute";
    auto collector =
        ffi::make_object<DeviceInfoCollector>(opt_target.value().WithoutHost());
    collector->info_.params = func->params;

    if (func->HasNonzeroAttr("use_cooperative_groups")) {
      collector->use_cooperative_launch_ = true;
    }
    if (func->HasNonzeroAttr(tl::attr::kHasGridSync) ||
        func->HasNonzeroAttr(tl::attr::kHasTriggerLaunch)) {
      collector->use_programmatic_dependent_launch_ = true;
    }

    if (auto requested = func->GetAttr(tvm::tirx::attr::kKernelLaunchParams)) {
      for (const String &tag : requested.value()) {
        if (tag == kUseProgramaticDependentLaunch) {
          collector->use_programmatic_dependent_launch_ = true;
        } else if (tag == kUseCooperativeLaunch) {
          collector->use_cooperative_launch_ = true;
        } else if (tag == kUseRequiredBlockDimension) {
          collector->use_required_block_dimension_ = true;
        }
      }
    }
    if (auto requested =
            func->GetAttr(tvm::backend::cuda::attr::kLaunchFields)) {
      for (const String &field : requested.value()) {
        if (field == "programmatic_stream_serialization") {
          collector->use_programmatic_dependent_launch_ = true;
        } else if (field == "cooperative") {
          collector->use_cooperative_launch_ = true;
        }
      }
    }

    collector->Visit(func->body);

    if (auto cluster = ExtractClusterDims(func)) {
      collector->info_.cluster_dims = cluster.value();
    }

    collector->info_.global_symbol =
        func->GetAttr(tvm::attr::kGlobalSymbol).value_or(gvar->name_hint);
    collector->info_.dyn_shmem_size = collector->dyn_shmem_size;
    collector->info_.thread_extent = collector->thread_extent;
    collector->info_.use_cooperative_launch =
        collector->use_cooperative_launch_;

    const bool is_cuda =
        collector->info_.target->GetTargetDeviceType() == kDLCUDA;
    collector->info_.use_cuda_launch_fields = is_cuda;

    if (is_cuda) {
      Array<String> cuda_fields;
      Array<PrimExpr> cuda_args;
      if (collector->info_.cluster_dims.has_value()) {
        auto dims = collector->info_.cluster_dims.value();
        ICHECK_EQ(dims.size(), 3U) << "cluster_dims must have 3 entries";
        cuda_fields.push_back(String("cluster.x"));
        cuda_fields.push_back(String("cluster.y"));
        cuda_fields.push_back(String("cluster.z"));
        cuda_args.push_back(PrimExpr(dims[0]));
        cuda_args.push_back(PrimExpr(dims[1]));
        cuda_args.push_back(PrimExpr(dims[2]));
      }
      for (const String &tag : collector->info_.launch_params) {
        auto mapped = MapThreadTagToCudaLaunchField(tag);
        ICHECK(mapped.has_value())
            << "Unsupported CUDA launch thread tag: " << tag;
        cuda_fields.push_back(mapped.value());
        cuda_args.push_back(collector->GetArgument(tag));
      }
      if (collector->use_programmatic_dependent_launch_) {
        cuda_fields.push_back(String("programmatic_stream_serialization"));
        cuda_args.push_back(IntImm::Int32(1));
      }
      if (collector->use_cooperative_launch_) {
        cuda_fields.push_back(String("cooperative"));
        cuda_args.push_back(IntImm::Int32(1));
      }
      if (collector->dyn_shmem_size.has_value()) {
        cuda_fields.push_back(String("dynamic_smem_bytes"));
        cuda_args.push_back(collector->dyn_shmem_size.value());
      }
      collector->info_.launch_params = std::move(cuda_fields);
      collector->info_.launch_args = std::move(cuda_args);
      return collector->info_;
    }

    if (collector->use_programmatic_dependent_launch_) {
      collector->info_.launch_params.push_back(
          String(kUseProgramaticDependentLaunch));
    }
    if (collector->use_cooperative_launch_) {
      collector->info_.launch_params.push_back(String(kUseCooperativeLaunch));
    }
    if (collector->use_required_block_dimension_) {
      collector->info_.launch_params.push_back(
          String(kUseRequiredBlockDimension));
    }

    // Dynamic shared memory is required to be the last launch parameter.
    if (collector->dyn_shmem_size.has_value()) {
      collector->info_.launch_params.push_back(
          String(kUseDynamicSharedMemoryTag));
    }

    for (const String &param : collector->info_.launch_params) {
      if (param == kUseProgramaticDependentLaunch ||
          param == kUseCooperativeLaunch ||
          param == kUseRequiredBlockDimension) {
        continue;
      }
      collector->info_.launch_args.push_back(collector->GetArgument(param));
    }

    // Prepend cluster dim tags and static values so the runtime can read them
    // from packed-function args at launch time.
    if (collector->info_.cluster_dims.has_value()) {
      auto dims = collector->info_.cluster_dims.value();
      ICHECK_EQ(dims.size(), 3U) << "cluster_dims must have 3 entries";
      Array<PrimExpr> new_launch_args = {PrimExpr(dims[0]), PrimExpr(dims[1]),
                                         PrimExpr(dims[2])};
      for (const PrimExpr &arg : collector->info_.launch_args) {
        new_launch_args.push_back(arg);
      }
      collector->info_.launch_args = std::move(new_launch_args);

      Array<String> new_launch_params = {
          String(kClusterDimX), String(kClusterDimY), String(kClusterDimZ)};
      for (const String &param : collector->info_.launch_params) {
        new_launch_params.push_back(param);
      }
      collector->info_.launch_params = std::move(new_launch_params);
    }

    return collector->info_;
  }

private:
  PrimExpr SubstituteBoundVars(const PrimExpr &expr) const {
    return SubstituteMap(expr, bind_map_);
  }

  PrimExpr GetArgument(const String &launch_param) const {
    if (launch_param == kUseDynamicSharedMemoryTag) {
      ICHECK(dyn_shmem_size.has_value())
          << "Compute kernel requires launch parameter \"" << launch_param
          << "\", but Function did not contain a shared.dyn tensor allocation.";
      return dyn_shmem_size.value();
    }

    auto extent = thread_extent.Get(launch_param);
    ICHECK(extent.has_value())
        << "Compute kernel requires launch parameter \"" << launch_param
        << "\", but Function does not contain a tirx.launch_thread region "
           "defining this extent";
    return extent.value();
  }

  Optional<VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tl::sync_grid())) {
        use_cooperative_launch_ = true;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op()) &&
        !call->ty_args.empty()) {
      TensorType tensor_ty = call->ty_args[0].as_or_throw<TensorType>();
      if (tensor_ty->scope != memory_scope::MetalCooperativeTensor()) {
        static const auto scope_shared_dyn =
            runtime::MemoryScope::Get("shared.dyn");
        if (tensor_ty->scope == scope_shared_dyn) {
          ICHECK(!dyn_shmem_size.has_value())
              << "Only one dynamic shared memory allocation is allowed.";
          ICHECK_GT(tensor_ty->shape.size(), 0U);
          dyn_shmem_size =
              SubstituteBoundVars(GetBufferStorageSizeBytes(tensor_ty));
        }
      }
      return StmtExprVisitor::Visit_(op);
    }

    if (auto prim_value = op->value.as<PrimExpr>()) {
      bind_map_.Set(op->var, SubstituteBoundVars(prim_value.value()));
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U) {
      String thread_tag = op->args[0].as_or_throw<StringImm>()->value;
      std::string tag_str(thread_tag);
      ICHECK_NE(tag_str.length(), 0U);
      if (tag_str.rfind("vthread", 0) != 0) {
        PrimExpr extent =
            SubstituteBoundVars(op->args[1].as_or_throw<PrimExpr>());
        if (!thread_extent.count(thread_tag)) {
          thread_extent.Set(thread_tag, extent);
          // Grid-only launch targets keep thread domains local to device-side
          // regions; only the blockIdx.* grid axes are runtime launch dims.
          if (!LaunchGridOnly(info_.target) ||
              tag_str.rfind("blockIdx.", 0) == 0) {
            info_.launch_params.push_back(thread_tag);
          }
        }
      }
    }
    auto outer_bindings = bind_map_;
    auto result = StmtExprVisitor::Visit_(op);
    bind_map_ = std::move(outer_bindings);
    return result;
  }

  KernelInfo info_;
  Map<String, PrimExpr> thread_extent;
  Optional<PrimExpr> dyn_shmem_size{std::nullopt};
  bool use_programmatic_dependent_launch_{false};
  bool use_cooperative_launch_{false};
  bool use_required_block_dimension_{false};
  Map<Var, PrimExpr> bind_map_;
};

class ReturnRemover : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static SeqStmt Apply(const SeqStmt &stmt) {
    auto mutator = ffi::make_object<ReturnRemover>();
    return mutator->Mutate(stmt, InplaceMode::kAllow).ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<Stmt> Mutate_(const ReturnObj *op,
                            InplaceMode inplace_mode) override {
    (void)inplace_mode;
    const auto *as_int = op->value.as<IntImmObj>();
    ICHECK(as_int != nullptr && as_int->value == 0)
        << "Device kernel may only contain successful return, return 0";
    return Evaluate(0);
  }
};

class DeviceKernelMutator : public StmtExprMutator {
public:
  using Parent = StmtExprMutator;
  using Parent::Mutate;
  using Parent::Mutate_;

  explicit DeviceKernelMutator(
      std::unordered_map<const GlobalVarObj *, KernelInfo> device_info_map)
      : device_info_map_(std::move(device_info_map)) {}

  tirx::Function RewriteKernelLaunchSite(const GlobalVar &gvar,
                                         tirx::Function func) {
    ICHECK(!current_target_.has_value());
    auto full_target = func->GetAttr(tvm::attr::kTarget).value();
    current_target_ = full_target.WithoutHost();
    if (full_target->GetHost().has_value()) {
      current_caller_host_target_ = full_target->GetHost().value();
    } else {
      current_caller_host_target_ = std::nullopt;
    }

    auto body_res = Mutate(func->body, InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }

    current_target_ = std::nullopt;
    current_caller_host_target_ = std::nullopt;
    return func;
  }

  tirx::Function UpdateKernelAttributes(const GlobalVar &gvar,
                                        tirx::Function func) const {
    bool is_kernel_launch = device_kernel_launch_.count(gvar.get()) != 0;
    bool is_call_extern = extern_function_call_.count(gvar.get()) != 0;
    ICHECK(!is_kernel_launch || !is_call_extern)
        << "Function " << gvar << " has multiple callees, "
        << "and would need to be lowered into a call_extern at some call "
           "sites, "
        << "and a device kernel launch at others. This case is not yet "
           "supported.";

    if (is_kernel_launch || is_call_extern) {
      func = WithAttr(std::move(func), tvm::tirx::attr::kIsGlobalFunc, true);
    }

    if (is_kernel_launch) {
      const auto &info = device_info_map_.at(gvar.get());

      // Kernel launches provide an int32 error code to the caller,
      // but do not accept any return type from the callee.
      {
        auto *write_ptr = func.CopyOnWrite();
        write_ptr->ret_type = VoidType();
        write_ptr->body = ReturnRemover::Apply(write_ptr->body);
      }

      func = WithAttr(std::move(func), tvm::attr::kCallingConv,
                      tvm::CallingConv::kDeviceKernelLaunch);
      if (info.use_cuda_launch_fields) {
        if (func->GetAttr(tvm::tirx::attr::kKernelLaunchParams).has_value()) {
          func = WithoutAttr(std::move(func),
                             tvm::tirx::attr::kKernelLaunchParams);
        }
        func =
            WithAttr(std::move(func), tvm::backend::cuda::attr::kLaunchFields,
                     info.launch_params);
      } else {
        func = WithAttr(std::move(func), tvm::tirx::attr::kKernelLaunchParams,
                        info.launch_params);
      }
      func = WithAttr(std::move(func), tvm::attr::kGlobalSymbol,
                      info.global_symbol);
    }

    // Preserve any global_symbol chosen earlier during device splitting.
    if (!func->GetAttr(tvm::attr::kGlobalSymbol).has_value()) {
      func =
          WithAttr(std::move(func), tvm::attr::kGlobalSymbol, gvar->name_hint);
    }

    const auto &info = device_info_map_.at(gvar.get());
    if (info.use_cooperative_launch) {
      func = WithAttr(std::move(func), "use_cooperative_groups", true);
    }
    Target eff_target = func->GetAttr(tvm::attr::kTarget).value_or(info.target);
    if (LaunchGridOnly(eff_target)) {
      // Grid-only launch: keep blockIdx extents (grid shape) but drop
      // threadIdx extents, which are managed inside device-side regions.
      Map<String, PrimExpr> grid_extent;
      for (const auto &[tag, ext] : info.thread_extent) {
        if (std::string(tag).find("blockIdx") != std::string::npos) {
          grid_extent.Set(tag, ext);
        }
      }
      if (!grid_extent.empty()) {
        func = WithAttr(std::move(func), "thread_extent", grid_extent);
      }
    } else {
      func = WithAttr(std::move(func), "thread_extent", info.thread_extent);
    }
    if (info.dyn_shmem_size.has_value()) {
      func = WithAttr(std::move(func), "dyn_shared_memory_buf",
                      info.dyn_shmem_size.value());
    }
    if (info.cluster_dims.has_value()) {
      func =
          WithAttr(std::move(func), "cluster_dims", info.cluster_dims.value());
    }
    return func;
  }

private:
  template <typename StmtObjT>
  UnchangedOr<Stmt> MutateWithPendingAsserts_(const StmtObjT *op,
                                              InplaceMode inplace_mode) {
    std::vector<Stmt> saved;
    saved.swap(pending_launch_asserts_);
    auto res = Parent::Mutate_(op, inplace_mode);
    std::vector<Stmt> asserts;
    asserts.swap(pending_launch_asserts_);
    pending_launch_asserts_.swap(saved);
    if (asserts.empty()) {
      return res;
    }
    Stmt mutated = std::move(res).ValueOrUnchanged(ffi::GetRef<Stmt>(op));
    Array<Stmt> seq;
    seq.reserve(asserts.size() + 1);
    for (Stmt &a : asserts) {
      seq.push_back(std::move(a));
    }
    seq.push_back(std::move(mutated));
    return SeqStmt(std::move(seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) override {
    return MutateWithPendingAsserts_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op,
                            InplaceMode inplace_mode) override {
    return MutateWithPendingAsserts_(op, inplace_mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op,
                            InplaceMode inplace_mode) override {
    auto res = Parent::Mutate_(op, inplace_mode);
    Call node = res.UnchangedOrSameAs(ffi::GetRef<Expr>(op))
                    ? ffi::GetRef<Call>(op)
                    : std::move(res).ValueUnchecked().as_or_throw<Call>();

    const auto *gvar = op->op.as<GlobalVarObj>();
    if (gvar == nullptr) {
      return node.same_as(ffi::GetRef<Expr>(op))
                 ? UnchangedOr<Expr>(Unchanged())
                 : UnchangedOr<Expr>(node);
    }

    auto it = device_info_map_.find(gvar);
    ICHECK(it != device_info_map_.end())
        << "CallObj attempted subroutine call to " << gvar->name_hint
        << ", but " << gvar->name_hint << " did not appear within the IRModule";
    const KernelInfo &dev_info = it->second;

    Target callee_target = dev_info.target;
    bool callee_is_kernel = !dev_info.launch_params.empty();
    bool caller_is_host = current_caller_host_target_.has_value();
    Target caller_target = caller_is_host ? current_caller_host_target_.value()
                                          : current_target_.value();

    bool force_kernel_launch = callee_is_kernel && caller_is_host;

    if (!force_kernel_launch) {
      bool same_target = StructuralEqual()(caller_target, callee_target) ||
                         caller_target->str() == callee_target->str();
      if (same_target) {
        return node;
      }

      bool same_device_type = caller_target->GetTargetDeviceType() ==
                              callee_target->GetTargetDeviceType();
      if (same_device_type) {
        extern_function_call_.insert(gvar);
        Array<Expr> args;
        args.push_back(StringImm(dev_info.global_symbol));
        for (const Expr &arg : node->args) {
          args.push_back(arg);
        }
        Type ret_ty = IsVoidType(node->ty) ? PrimType::Void() : node->ty;
        return Call(ret_ty, tirx::call_extern_op(), std::move(args));
      }
    }

    // Substitute callee parameters with caller arguments in launch_args.
    Map<Var, PrimExpr> param_map;
    ICHECK_EQ(node->args.size(), dev_info.params.size())
        << "Function " << gvar->name_hint << " accepts "
        << dev_info.params.size() << " arguments as input, but is called using "
        << node->args.size() << " arguments";
    for (size_t i = 0; i < node->args.size(); ++i) {
      if (auto prim_arg = node->args[i].as<PrimExpr>()) {
        param_map.Set(dev_info.params[i], prim_arg.value());
      }
    }

    device_kernel_launch_.insert(gvar);

    Array<Expr> call_args;
    call_args.push_back(StringImm(dev_info.global_symbol));
    for (const Expr &arg : node->args) {
      call_args.push_back(arg);
    }
    auto f_substitute =
        [&param_map](const Var &var) -> Expected<UnchangedOr<Any>> {
      if (auto repl = param_map.Get(var))
        return Any(*std::move(repl));
      return Unchanged();
    };
    size_t launch_arg_idx = 0;
    for (const String &param : dev_info.launch_params) {
      if (!dev_info.use_cuda_launch_fields &&
          (param == kUseProgramaticDependentLaunch ||
           param == kUseCooperativeLaunch ||
           param == kUseRequiredBlockDimension)) {
        continue;
      }
      ICHECK_LT(launch_arg_idx, dev_info.launch_args.size());
      PrimExpr subst_arg =
          StructuralMap<WalkOrder::kPostOrder>(
              dev_info.launch_args[launch_arg_idx++], f_substitute)
              .as_or_throw<PrimExpr>();
      std::string param_str(param);
      if (param_str.rfind("blockIdx.", 0) == 0 ||
          param_str.rfind("threadIdx.", 0) == 0 ||
          param_str.rfind("grid.", 0) == 0 ||
          param_str.rfind("block.", 0) == 0) {
        auto const_dim = AsConstInt(subst_arg);
        if (!const_dim.has_value() || *const_dim <= 0) {
          pending_launch_asserts_.push_back(
              AssertStmt(prim::GT(subst_arg, MakeZero(subst_arg.ty())),
                         StringImm("RuntimeError"),
                         {StringImm("Invalid launch dimension " + param_str +
                                    ": must be positive")},
                         op->loc));
        }
      }
      call_args.push_back(std::move(subst_arg));
    }

    Type ret_ty = IsVoidType(node->ty) ? PrimType::Void() : node->ty;
    return Call(ret_ty, tirx::call_packed_op(), std::move(call_args));
  }

  Optional<Target> current_target_;
  Optional<Target> current_caller_host_target_;
  std::unordered_map<const GlobalVarObj *, KernelInfo> device_info_map_;
  std::unordered_set<const GlobalVarObj *> device_kernel_launch_;
  std::unordered_set<const GlobalVarObj *> extern_function_call_;
  std::vector<Stmt> pending_launch_asserts_;
};

} // namespace

namespace transform {

tvm::transform::Pass LowerDeviceKernelLaunch() {
  auto pass_func = [](IRModule mod,
                      tvm::transform::PassContext ctx) -> IRModule {
    (void)ctx;
    auto mutator = [&mod]() {
      std::unordered_map<const GlobalVarObj *, KernelInfo> device_info_map;
      for (const auto &[gvar, base_func] : mod->functions) {
        if (auto func = base_func.as<tirx::Function>()) {
          device_info_map.emplace(
              gvar.get(), DeviceInfoCollector::Collect(gvar, func.value()));
        }
      }
      return ffi::make_object<DeviceKernelMutator>(std::move(device_info_map));
    }();

    {
      IRModule updates = IRModule(Map<GlobalVar, BaseFunc>({}));
      for (const auto &[gvar, base_func] : mod->functions) {
        if (const auto *ptr = base_func.as<tirx::FunctionObj>()) {
          tirx::Function updated = mutator->RewriteKernelLaunchSite(
              gvar, GetRef<tirx::Function>(ptr));
          if (!updated.same_as(base_func)) {
            updates->Add(gvar, updated);
          }
        }
      }
      if (!updates->functions.empty()) {
        mod.CopyOnWrite()->Update(updates);
      }
    }

    {
      IRModule updates = IRModule(Map<GlobalVar, BaseFunc>({}));
      for (const auto &[gvar, base_func] : mod->functions) {
        if (const auto *ptr = base_func.as<tirx::FunctionObj>()) {
          tirx::Function updated = mutator->UpdateKernelAttributes(
              gvar, GetRef<tirx::Function>(ptr));
          if (!updated.same_as(base_func)) {
            updates->Add(gvar, updated);
          }
        }
      }
      if (!updates->functions.empty()) {
        mod.CopyOnWrite()->Update(updates);
      }
    }

    return mod;
  };

  return tvm::transform::CreateModulePass(pass_func, 0,
                                          "tl.LowerDeviceKernelLaunch");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerDeviceKernelLaunch",
                        LowerDeviceKernelLaunch);
}

} // namespace transform
} // namespace tl
} // namespace tvm
