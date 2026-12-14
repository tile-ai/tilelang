// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file verify_parallel_to_pto.cc
 * \brief Read-only input-contract verification for the PTO Parallel
 * vectorize path. Runs on the PTO target only.
 *
 * The pass checks every SIMD_VF block that contains a T.Parallel unit:
 * lanes validity, loop structure/ranges, lane fragment presence and
 * invertibility, per-access patterns (continuous / lane-uniform), the
 * value-expression whitelist, element dtype constraints and region-level
 * rules (no GM access, no mixed hand-written VMI, no threadIdx binding).
 * References are checked against a lexical definition environment:
 * params and buffer data pointers at entry; outer loop vars,
 * thread_extent bindings, flat binds and buffer allocations registered
 * at their statement position and restored on scope exit, so a unit
 * sees exactly what is defined where it appears. The first error
 * terminates compilation with a `[VerifyParallelToPTO]` diagnostic.
 *
 * Pure hand-written VMI regions (no T.Parallel) and SIMT_VF blocks are
 * skipped entirely; a region without T.Parallel does not need the lanes
 * annotation.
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
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <functional>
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
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;
namespace pto_analysis = ::tvm::tl::pto;

namespace {

bool ContainsVar(const Expr &expr, const VarObj *target) {
  bool found = false;
  class Finder : public StmtExprVisitor {
   public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;
    Finder(const VarObj *target, bool *found)
        : target_(target), found_(found) {}
    Optional<VisitInterrupt> Visit_(const VarObj *op) final {
      if (op == target_) {
        *found_ = true;
        return VisitInterrupt{};
      }
      return std::nullopt;
    }
    const VarObj *target_;
    bool *found_;
  };
  auto finder = ffi::make_object<Finder>(target, &found);
  finder->Visit(expr);
  return found;
}

class VerifyParallelToPTOImpl : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  void Verify(const tirx::Function &f) {
    for (const auto &p : f->params) {
      defs_.insert(p.get());
    }
    CollectVolatileAllocs(f->body);
    Visit(f->body);
  }

 private:
  void CollectVolatileAllocs(const Stmt &body) {
    class VolatileCollector : public StmtExprVisitor {
     public:
      using StmtExprVisitor::Visit;
      using StmtExprVisitor::Visit_;
      explicit VolatileCollector(std::set<const VarObj *> *out) : out_(out) {}
      Optional<VisitInterrupt> Visit_(const BindObj *op) final {
        if (const auto *call = op->value.as<CallObj>()) {
          if (call->op.same_as(tirx::alloc_tensor_op())) {
            if (GetCallAnnotations(call).count(tvm::tirx::attr::kVolatile.name)) {
              out_->insert(op->var.get());
            }
          } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                     !call->args.empty()) {
            // Propagate volatile status through decl_tensor views over volatile
            // allocations.
            if (ContainsVolatileRoot(call->args[0])) {
              out_->insert(op->var.get());
            }
          }
        }
        return std::nullopt;
      }

     private:
      bool ContainsVolatileRoot(const Expr &ptr) const {
        Expr cur = ptr;
        while (true) {
          if (auto v = cur.as<Var>()) {
            return out_->count(v.value().get()) != 0;
          }
          if (const auto *load = cur.as<TensorLoadObj>()) {
            cur = load->source;
            continue;
          }
          if (const auto *call = cur.as<CallObj>()) {
            if (call->op.same_as(tl::tvm_access_ptr()) &&
                call->args.size() >= 2U) {
              cur = call->args[1];
              continue;
            }
            if (!call->args.empty() &&
                (call->op.same_as(tirx::tensor_data_ptr_op()) ||
                 call->op.same_as(tirx::reinterpret_op()) ||
                 call->op.same_as(tirx::ptr_byte_offset_op()) ||
                 call->op.same_as(tirx::handle_add_byte_offset_op()) ||
                 call->op.same_as(tl::access_ptr()))) {
              cur = call->args[0];
              continue;
            }
          }
          return false;
        }
      }
      std::set<const VarObj *> *out_;
    };
    auto collector = ffi::make_object<VolatileCollector>(&volatile_allocs_);
    collector->Visit(body);
  }

  [[noreturn]] void Fail(const std::string &category,
                         const std::string &message) {
    std::ostringstream oss;
    oss << "[VerifyParallelToPTO] " << category << ": " << message;
    if (!unit_context_.empty()) {
      oss << " [at " << unit_context_ << "]";
    }
    LOG(FATAL) << oss.str();
    TVM_FFI_UNREACHABLE();
  }

  void SetRegionContext() {
    std::ostringstream oss;
    oss << "region #" << current_region_;
    if (current_lanes_ > 0) {
      oss << " (lanes " << current_lanes_ << ")";
    }
    unit_context_ = oss.str();
  }

  int64_t ReadLanes(const RegionStmtObj *block) {
    if (!block->attrs.defined()) {
      Fail("lanes", "SIMD_VF block with T.Parallel must carry the "
                    "tl.simdvf_lanes annotation (written by "
                    "T.SimdVF(lanes=...))");
    }
    auto anno = block->attrs->dict.Get("tl.simdvf_lanes");
    if (!anno.has_value()) {
      Fail("lanes", "SIMD_VF block with T.Parallel must carry the "
                    "tl.simdvf_lanes annotation (written by "
                    "T.SimdVF(lanes=...))");
    }
    int64_t lanes = 0;
    if (const auto *imm = anno.value().as<IntImmObj>()) {
      if (imm->ty != PrimType::Int(64)) {
        Fail("lanes", "tl.simdvf_lanes must be an Int64 constant");
      }
      lanes = tl::IntImmVal(imm);
    } else if (auto raw = anno.value().try_cast<int64_t>()) {
      lanes = raw.value();
    } else {
      Fail("lanes", "tl.simdvf_lanes must be an Int64 constant");
    }
    if (lanes != 64 && lanes != 128 && lanes != 256) {
      std::ostringstream oss;
      oss << "T.SimdVF lanes must be one of {64, 128, 256}, got " << lanes;
      Fail("lanes", oss.str());
    }
    return lanes;
  }

  // ------------------------------------------------------------------
  // Region-level checks
  // ------------------------------------------------------------------
  class RegionVisitor : public StmtExprVisitor {
   public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    explicit RegionVisitor(VerifyParallelToPTOImpl *parent) : parent_(parent) {}

    Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
      if (auto tv = op->dest.as<TensorVar>()) {
        CheckScope(tv.value());
      }
      return StmtExprVisitor::Visit_(op);
    }

    Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
      if (auto tv = op->source.as<TensorVar>()) {
        CheckScope(tv.value());
      }
      return StmtExprVisitor::Visit_(op);
    }

    Optional<VisitInterrupt> Visit_(const CallObj *op) final {
      if (op->op.same_as(tirx::masked_load_op()) ||
          op->op.same_as(tirx::masked_store_op())) {
        if (!op->args.empty()) {
          if (auto tv = op->args[0].as<TensorVar>()) {
            CheckScope(tv.value());
          }
        }
      }
      if (const auto *op_node = op->op.as<OpObj>()) {
        std::string name = op_node->name;
        if (name.rfind("tl.vmi.", 0) == 0) {
          parent_->Fail(
              "mixing",
              "hand-written tl.vmi.* calls cannot be mixed with T.Parallel "
              "inside a converting SIMD_VF block");
        }
        if (name == "tl.tileop.reduce") {
          parent_->Fail("expression", "cross-lane reduce is not supported");
        }
      }
      return StmtExprVisitor::Visit_(op);
    }

    Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      if (op->op.same_as(tirx::launch_thread_op())) {
        std::ostringstream oss;
        oss << "thread bindings are not allowed inside a converting "
               "SIMD_VF block (found `tirx.launch_thread` on binding `";
        if (!op->body_params.empty()) {
          oss << op->body_params[0]->name;
        } else if (!op->args.empty()) {
          oss << op->args[0];
        }
        oss << "`)";
        parent_->Fail("region", oss.str());
      }
      if (op->op.same_as(tl::region_op::volatile_scope())) {
        parent_->Fail("memory access",
                      "volatile_scope attribute inside a converting region "
                      "marks accesses volatile; volatile accesses are not "
                      "yet supported");
      }
      // Scan region metadata expressions (args and DictAttrs) so any
      // TensorLoad in metadata reaches CheckScope.
      if (op->attrs.defined()) {
        VisitCallAttrsWith(
            op->attrs, [this](const Expr &e) { Visit(e); },
            [](const Var &) {});
      }
      return StmtExprVisitor::Visit_(op);
    }

   private:
    void CheckScope(const TensorVar &buffer) {
      if (parent_->volatile_allocs_.count(buffer.get()) != 0) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name
            << "` is allocated with the tirx.volatile annotation; volatile "
               "accesses are not yet supported";
        parent_->Fail("memory access", oss.str());
      }
      const ffi::String scope = buffer.scope().name();
      if (scope == "global") {
        std::ostringstream oss;
        oss << "SIMD_VF block must not access GM directly (buffer `"
            << buffer->name << "` has scope global); stage through UB first";
        parent_->Fail("memory access", oss.str());
      }
      if (scope != "shared" && scope != "shared.dyn") {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` has scope `" << scope
            << "`; only UB (shared/shared.dyn) accesses are supported";
        parent_->Fail("memory access", oss.str());
      }
      if (!pto_analysis::IsSupportedElementDType(buffer.dtype())) {
        std::ostringstream oss;
        oss << "buffer `" << buffer->name << "` element dtype "
            << buffer.dtype()
            << " is not supported by the unified element "
               "addressing (no sub-byte packed types, no "
               "pre-vectorized elements, no FP64, 8/16/32-bit widths only)";
        parent_->Fail("dtype", oss.str());
      }
    }
    VerifyParallelToPTOImpl *parent_;
  };

  // ------------------------------------------------------------------
  // Unit-level checks
  // ------------------------------------------------------------------
  class UnitVisitor : public StmtExprVisitor {
   public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    UnitVisitor(VerifyParallelToPTOImpl *parent, const PrimVar &loop_var,
                const pto_analysis::PtoInverseMapping &mapping,
                const std::set<const VarObj *> &external_defs)
        : parent_(parent),
          loop_var_(loop_var),
          mapping_(mapping),
          external_defs_(external_defs) {
      if (mapping.is_2d) {
        serial_var_ =
            mapping.select_inner ? mapping.outer_var : mapping.inner_var;
      }
    }

    Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
      if (op->op.same_as(tl::region_op::code_block()) ||
          op->op.same_as(tl::region_op::kernel_root()) ||
          op->op.same_as(tirx::launch_thread_op()) ||
          op->op.same_as(tl::region_op::grid_launch())) {
        parent_->Fail("loop structure",
                      "nested blocks inside T.Parallel are not yet supported");
      }

      auto check_meta_expr = [&](const PrimExpr &meta) {
        auto checker = ffi::make_object<RefCheck>(this, /*metadata=*/true);
        checker->Visit(meta);
        pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
        std::string why;
        pto_analysis::LaneUse use =
            pto_analysis::AnalyzeLaneUseMeta(meta, &ctx, &why);
        if (use == pto_analysis::LaneUse::kVarying) {
          parent_->Fail("expression",
                        "RegionStmt metadata depends on lane-varying values; "
                        "metadata cannot yet be given lane semantics");
        }
        if (use == pto_analysis::LaneUse::kUnknown) {
          std::ostringstream oss;
          oss << "RegionStmt metadata cannot be analyzed: " << why;
          parent_->Fail("expression", oss.str());
        }
      };

      for (const Expr &arg : op->args) {
        if (auto pe = arg.as<PrimExpr>()) {
          check_meta_expr(pe.value());
        } else {
          parent_->Fail("expression",
                        "RegionStmt metadata must be a PrimExpr (containers "
                        "cannot be given lane semantics)");
        }
      }
      if (op->attrs.defined()) {
        for (const auto &[k, v] : op->attrs->dict) {
          (void)k;
          if (auto pe = v.as<PrimExpr>()) {
            check_meta_expr(pe.value());
          } else if (v.type_index() != ffi::TypeIndex::kTVMFFINone &&
                     !v.try_cast<ffi::String>().has_value() &&
                     !v.try_cast<int64_t>().has_value() &&
                     !v.try_cast<bool>().has_value()) {
            parent_->Fail("expression",
                          "RegionStmt metadata must be a PrimExpr (containers "
                          "cannot be given lane semantics)");
          }
        }
      }

      Map<Var, PrimExpr> saved_env = bind_env_;
      Map<Var, IntImm> saved_classified = classified_;
      auto res = StmtExprVisitor::Visit_(op);
      bind_env_ = std::move(saved_env);
      classified_ = std::move(saved_classified);
      return res;
    }

    Optional<VisitInterrupt> Visit_(const ForObj *) final {
      parent_->Fail("loop structure",
                    "loops (serial/pipelined/while) inside T.Parallel are "
                    "not yet supported");
    }
    Optional<VisitInterrupt> Visit_(const IfObj *) final {
      parent_->Fail("loop structure",
                    "conditional branches inside T.Parallel are not yet "
                    "supported");
    }
    Optional<VisitInterrupt> Visit_(const WhileObj *) final {
      parent_->Fail("loop structure",
                    "while loops inside T.Parallel are not yet supported");
    }
    Optional<VisitInterrupt> Visit_(const AssertStmtObj *) final {
      parent_->Fail("loop structure",
                    "assert statements inside T.Parallel are not yet "
                    "supported");
    }
    Optional<VisitInterrupt> Visit_(const ReturnObj *) final {
      parent_->Fail("loop structure",
                    "return statements inside T.Parallel are not yet "
                    "supported");
    }
    Optional<VisitInterrupt> Visit_(const BreakObj *) final {
      parent_->Fail("loop structure",
                    "break statements inside T.Parallel are not yet "
                    "supported");
    }
    Optional<VisitInterrupt> Visit_(const ContinueObj *) final {
      parent_->Fail("loop structure",
                    "continue statements inside T.Parallel are not yet "
                    "supported");
    }

    Optional<VisitInterrupt> Visit_(const BindObj *op) final {
      if (const auto *call = op->value.as<CallObj>()) {
        if (call->op.same_as(tirx::alloc_tensor_op())) {
          parent_->Fail("loop structure",
                        "buffer allocation inside T.Parallel is not yet "
                        "supported");
        }
        if (call->op.same_as(tirx::decl_tensor_op())) {
          parent_->Fail("loop structure",
                        "buffer declaration inside T.Parallel is not yet "
                        "supported");
        }
      }
      if (op->var.as<TensorVar>().has_value()) {
        parent_->Fail("loop structure",
                      "tensor binding inside T.Parallel is not yet supported");
      }
      auto rhs = op->value.as<PrimExpr>();
      if (!rhs.has_value()) {
        parent_->Fail("expression",
                      "Bind inside T.Parallel must bind a PrimExpr value");
      }
      if (ContainsVar(rhs.value(), op->var.get())) {
        std::ostringstream oss;
        oss << "bind `" << op->var->name
            << "` references itself in its definition";
        parent_->Fail("expression", oss.str());
      }
      pto_analysis::LaneUse use = CheckComputeValue(
          rhs.value(), "bind `" + std::string(op->var->name) + "` value");
      bind_env_.Set(op->var, rhs.value());
      classified_.Set(
          op->var,
          IntImm::Int32(use == pto_analysis::LaneUse::kUniform ? 0 : 1));
      return StmtExprVisitor::Visit_(op);
    }

    Optional<VisitInterrupt> Visit_(const EvaluateObj *op) final {
      if (auto pe = op->value.as<PrimExpr>()) {
        CheckComputeValue(pe.value(), "evaluate value");
      } else {
        parent_->Fail("expression",
                      "Evaluate inside T.Parallel must hold a PrimExpr");
      }
      return StmtExprVisitor::Visit_(op);
    }

    Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
      CheckComputeValue(op->value, "store value");
      CheckDefinedVars(op->indices);
      auto tv = op->dest.as<TensorVar>();
      if (!tv.has_value()) {
        parent_->Fail("memory access", "TensorStore dest must be a TensorVar");
      }
      VerifyAccess(tv.value(), op->indices, /*is_write=*/true, std::nullopt);
      return StmtExprVisitor::Visit_(op);
    }

    Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
      CheckDefinedVars(op->indices);
      auto tv = op->source.as<TensorVar>();
      if (!tv.has_value()) {
        parent_->Fail("memory access", "TensorLoad source must be a TensorVar");
      }
      VerifyAccess(tv.value(), op->indices, /*is_write=*/false, std::nullopt);
      return StmtExprVisitor::Visit_(op);
    }

   private:
    pto_analysis::LaneUseContext MakeLaneUseContext() {
      pto_analysis::LaneUseContext ctx;
      ctx.loop_var = loop_var_;
      ctx.serial_var = serial_var_;
      ctx.mapping = mapping_;
      ctx.analyzer = &analyzer_;
      ctx.bind_env = bind_env_;
      ctx.external_defs = external_defs_;
      ctx.classified = classified_;
      return ctx;
    }

    class RefCheck : public StmtExprVisitor {
     public:
      using StmtExprVisitor::Visit;
      using StmtExprVisitor::Visit_;

      RefCheck(UnitVisitor *parent, bool metadata)
          : parent_(parent), metadata_(metadata) {}

      Optional<VisitInterrupt> Visit_(const VarObj *v) final {
        if (parent_->serial_var_.has_value() &&
            v == parent_->serial_var_.value().get()) {
          return std::nullopt;
        }
        if (v == parent_->loop_var_.get()) {
          if (metadata_) {
            parent_->parent_->Fail(
                "expression",
                "RegionStmt metadata directly references the loop variable "
                "(even if algebraically uniform); the metadata path cannot "
                "rewrite it");
          }
          return std::nullopt;
        }
        if (parent_->bind_env_.count(GetRef<Var>(v))) {
          if (metadata_ && parent_->classified_.count(GetRef<Var>(v))) {
            IntImm cls = parent_->classified_[GetRef<Var>(v)];
            if (tl::IntImmVal(cls) != 0) {
              std::ostringstream oss;
              oss << "RegionStmt metadata references bind `" << v->name
                  << "` whose value converts to a vector; metadata must "
                     "stay scalar";
              parent_->parent_->Fail("expression", oss.str());
            }
          }
          return std::nullopt;
        }
        if (parent_->external_defs_.count(v) != 0) {
          return std::nullopt;
        }
        std::ostringstream oss;
        oss << "variable `" << v->name
            << "` is used but never defined in this kernel";
        parent_->parent_->Fail("expression", oss.str());
      }

     private:
      UnitVisitor *parent_;
      bool metadata_;
    };

    void CheckDefinedVars(const PrimExpr &expr) {
      auto checker = ffi::make_object<RefCheck>(this, /*metadata=*/false);
      checker->Visit(expr);
    }
    void CheckDefinedVars(const Array<PrimExpr> &indices) {
      auto checker = ffi::make_object<RefCheck>(this, /*metadata=*/false);
      for (const auto &idx : indices) {
        checker->Visit(idx);
      }
    }

    pto_analysis::LaneUse CheckComputeValue(const PrimExpr &value,
                                            const std::string &what) {
      if (auto reason = pto_analysis::FindUnsupportedExprNode(value)) {
        parent_->Fail("expression", what + ": " + reason.value());
      }
      CheckValueCasts(value);
      CheckBinaryOpTypes(value);
      CheckDefinedVars(value);
      pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
      std::string why;
      pto_analysis::LaneUse use =
          pto_analysis::AnalyzeLaneUse(value, &ctx, &why);
      if (use == pto_analysis::LaneUse::kUnknown) {
        std::ostringstream oss;
        oss << what << " cannot be classified: " << why;
        parent_->Fail("expression", oss.str());
      }
      return use;
    }

    void CheckBinaryOpTypes(const PrimExpr &expr) {
      std::function<void(const PrimExpr &)> check = [&](const PrimExpr &e) {
        if (const auto *add = e.as<prim::AddObj>()) {
          check(add->a);
          check(add->b);
          CheckOneOp("vadd", add->ty.as_or_throw<PrimType>(), add->a, add->b);
          return;
        }
        if (const auto *sub = e.as<prim::SubObj>()) {
          check(sub->a);
          check(sub->b);
          CheckOneOp("vsub", sub->ty.as_or_throw<PrimType>(), sub->a, sub->b);
          return;
        }
        if (const auto *mul = e.as<prim::MulObj>()) {
          check(mul->a);
          check(mul->b);
          CheckOneOp("vmul", mul->ty.as_or_throw<PrimType>(), mul->a, mul->b);
          return;
        }
        if (const auto *div = e.as<prim::DivObj>()) {
          check(div->a);
          check(div->b);
          CheckOneOp("vdiv", div->ty.as_or_throw<PrimType>(), div->a, div->b);
          return;
        }
        if (const auto *cast = e.as<prim::CastObj>()) {
          check(cast->value);
          return;
        }
        if (const auto *call = e.as<CallObj>()) {
          if (call->op.same_as(tl::tl_cast_op())) {
            if (!call->args.empty()) {
              check(call->args[0].as_or_throw<PrimExpr>());
            }
            return;
          }
          if (auto call_op = call->op.as<Op>()) {
            const std::string name = call_op.value()->name;
            if (name == "prim.fabs" || name == "prim.exp" ||
                name == "prim.log" || name == "prim.sqrt") {
              PrimExpr arg = call->args[0].as_or_throw<PrimExpr>();
              check(arg);
              CheckOneUnaryOp(name.c_str(), call->ty.as_or_throw<PrimType>(),
                              arg);
              return;
            }
          }
        }
        if (const auto *load = e.as<TensorLoadObj>()) {
          (void)load;
          return;
        }
      };
      check(expr);
    }

    void CheckOneUnaryOp(const char *op_name, PrimType dtype,
                         const PrimExpr &arg) {
      pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
      std::string why;
      pto_analysis::LaneUse a = pto_analysis::AnalyzeLaneUse(arg, &ctx, &why);
      if (a == pto_analysis::LaneUse::kUnknown) {
        return;
      }
      const bool vector_op = a == pto_analysis::LaneUse::kVarying;
      if (pto_analysis::IsSupportedFloat8(dtype)) {
        std::ostringstream oss;
        oss << op_name << " on "
            << (vector_op ? "lane-varying " : "lane-uniform ") << dtype
            << " is not supported (FP8 arithmetic is out of scope; convert "
               "to float32 explicitly first)";
        parent_->Fail("dtype", oss.str());
      }
      if (vector_op) {
        if (!pto_analysis::IsSupportedVectorUnaryOp(op_name, dtype)) {
          std::ostringstream oss;
          oss << op_name << " on " << dtype
              << " elements is not supported by the VMI operation matrix";
          parent_->Fail("dtype", oss.str());
        }
        return;
      }
      if (pto_analysis::IsFloatFamily(dtype) &&
          pto_analysis::ContainsRuntimeValue(arg)) {
        std::ostringstream oss;
        oss << op_name << " on " << dtype
            << " is a runtime lane-uniform float computation; it stays "
               "scalar inside SIMD_VF (no scalar float ALU by design). "
               "Compute it outside the SimdVF region, or wait for the "
               "gather/scatter milestone for vector write-back";
        parent_->Fail("dtype", oss.str());
      }
    }

    void CheckOneOp(const char *op_name, PrimType dtype, const PrimExpr &lhs,
                    const PrimExpr &rhs) {
      pto_analysis::LaneUseContext ctx = MakeLaneUseContext();
      std::string why;
      pto_analysis::LaneUse a = pto_analysis::AnalyzeLaneUse(lhs, &ctx, &why);
      pto_analysis::LaneUse b = pto_analysis::AnalyzeLaneUse(rhs, &ctx, &why);
      if (a == pto_analysis::LaneUse::kUnknown ||
          b == pto_analysis::LaneUse::kUnknown) {
        return;
      }
      bool vector_op = (a == pto_analysis::LaneUse::kVarying ||
                        b == pto_analysis::LaneUse::kVarying);
      if (pto_analysis::IsSupportedFloat8(dtype)) {
        std::ostringstream oss;
        oss << op_name << " on "
            << (vector_op ? "lane-varying " : "lane-uniform ") << dtype
            << " is not supported (FP8 arithmetic is not supported; convert "
               "to float32 explicitly first)";
        parent_->Fail("dtype", oss.str());
      }
      if (vector_op) {
        if (!pto_analysis::IsSupportedVectorBinaryOp(op_name, dtype)) {
          std::ostringstream oss;
          oss << op_name << " on " << dtype
              << " elements is not supported by the VMI operation matrix";
          parent_->Fail("dtype", oss.str());
        }
        return;
      }
      if (pto_analysis::IsFloatFamily(dtype) &&
          (pto_analysis::ContainsRuntimeValue(lhs) ||
           pto_analysis::ContainsRuntimeValue(rhs))) {
        std::ostringstream oss;
        oss << op_name << " on " << dtype
            << " is a runtime lane-uniform float computation; it stays "
               "scalar inside SIMD_VF (no scalar float ALU by design). "
               "Compute it outside the SimdVF region, or wait for the "
               "gather/scatter milestone for vector write-back";
        parent_->Fail("dtype", oss.str());
      }
      if (!pto_analysis::IsSupportedElementDType(dtype)) {
        std::ostringstream oss;
        oss << "scalar " << op_name << " on " << dtype
            << " is not supported by the base element dtype rule";
        parent_->Fail("dtype", oss.str());
      }
    }

   public:
    void CheckValueCasts(const PrimExpr &expr) {
      class CastCheck : public StmtExprVisitor {
       public:
        using StmtExprVisitor::Visit;
        using StmtExprVisitor::Visit_;

        explicit CastCheck(UnitVisitor *parent) : parent_(parent) {}

        Optional<VisitInterrupt> Visit_(const prim::CastObj *op) final {
          CheckCastInputAndPlan(GetRef<PrimExpr>(op), op->value,
                                op->ty.as_or_throw<PrimType>());
          return Visit(op->value);
        }

        Optional<VisitInterrupt> Visit_(const CallObj *op) final {
          if (op->op.same_as(tl::tl_cast_op())) {
            if (op->args.empty() || !op->args[0].as<PrimExpr>().has_value() ||
                !op->ty.as<PrimType>().has_value()) {
              parent_->parent_->Fail(
                  "dtype",
                  "tl.cast must have a PrimExpr operand and PrimType result");
            }
            PrimExpr src = op->args[0].as_or_throw<PrimExpr>();
            PrimType dst_ty = op->ty.as_or_throw<PrimType>();
            CheckCastInputAndPlan(GetRef<Expr>(op).as_or_throw<PrimExpr>(),
                                  src, dst_ty);
            return Visit(src);
          }
          return StmtExprVisitor::Visit_(op);
        }

        Optional<VisitInterrupt> Visit_(const TensorLoadObj *) final {
          // Index casts belong to address analysis; do not descend.
          return std::nullopt;
        }

       private:
        void CheckCastInputAndPlan(const PrimExpr &cast_expr,
                                   const PrimExpr &src, PrimType dst_ty) {
          pto_analysis::LaneUseContext ctx = parent_->MakeLaneUseContext();
          std::string lane_why;
          pto_analysis::LaneUse use =
              pto_analysis::AnalyzeLaneUse(src, &ctx, &lane_why);
          if (use == pto_analysis::LaneUse::kUnknown) {
            std::ostringstream oss;
            oss << "Cast " << src.ty() << " -> " << dst_ty
                << " cannot classify its input: " << lane_why;
            parent_->parent_->Fail("dtype", oss.str());
            return;
          }
          pto_analysis::CastContext context;
          if (use == pto_analysis::LaneUse::kUniform) {
            context.value_kind = pto_analysis::CastValueKind::kScalar;
            context.logical_lanes = 1;
          } else {
            context.value_kind = pto_analysis::CastValueKind::kVectorVmi;
            context.logical_lanes = parent_->mapping_.lanes;
          }
          std::string why;
          auto plan = pto_analysis::PlanValueCast(cast_expr, context, &why);
          if (!plan.has_value()) {
            std::ostringstream oss;
            oss << "Cast " << src.ty() << " -> " << dst_ty
                << " has no supported conversion";
            if (!why.empty()) {
              oss << ": " << why;
            }
            parent_->parent_->Fail("dtype", oss.str());
          }
        }

        UnitVisitor *parent_;
      };
      auto checker = ffi::make_object<CastCheck>(this);
      checker->Visit(expr);
    }

    void VerifyAccess(const TensorVar &buffer, const Array<PrimExpr> &indices,
                      bool is_write, const Optional<PrimExpr> &predicate) {
      if (predicate.has_value()) {
        CheckDefinedVars(predicate.value());
        AnalyzerContext probe;
        PrimExpr simplified = probe.Simplify(predicate.value());
        if (!tl::IsConstInt(simplified, 1)) {
          std::ostringstream oss;
          oss << "buffer `" << buffer->name
              << "` has a non-trivial access predicate; predicated "
                 "load/store is not yet supported";
          parent_->Fail("memory access", oss.str());
        }
      }
      try {
        auto access = pto_analysis::AnalyzeBufferAccess(
            buffer, indices, is_write, loop_var_, mapping_, &analyzer_,
            bind_env_);
        if (access.pattern != pto_analysis::AccessPattern::kContinuous &&
            access.pattern != pto_analysis::AccessPattern::kLaneUniform) {
          std::ostringstream oss;
          oss << "buffer `" << buffer->name << "` access pattern "
              << pto_analysis::AccessPatternToString(access.pattern)
              << " is not supported";
          parent_->Fail("memory access", oss.str());
        }
        if (access.pattern == pto_analysis::AccessPattern::kLaneUniform &&
            is_write) {
          std::ostringstream oss;
          oss << "buffer `" << buffer->name
              << "`: lane-uniform stores are not yet supported";
          parent_->Fail("memory access", oss.str());
        }
      } catch (const pto_analysis::PtoAnalysisError &err) {
        parent_->Fail("memory access", err.what());
      }
    }

    VerifyParallelToPTOImpl *parent_;
    const PrimVar &loop_var_;
    Optional<PrimVar> serial_var_;
    const pto_analysis::PtoInverseMapping &mapping_;
    AnalyzerContext analyzer_;
    Map<Var, PrimExpr> bind_env_;
    Map<Var, IntImm> classified_;
    std::set<const VarObj *> external_defs_;
  };

  // ------------------------------------------------------------------
  // Scope tracking
  // ------------------------------------------------------------------
  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    if (op->kind != ForKind::kParallel) {
      std::set<const VarObj *> saved = defs_;
      defs_.insert(op->var.get());
      auto res = StmtExprVisitor::Visit_(op);
      defs_ = std::move(saved);
      return res;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    defs_.insert(op->var.get());
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    if (auto res = Visit(op->condition)) {
      return res;
    }
    {
      std::set<const VarObj *> saved = defs_;
      if (auto res = Visit(op->then_case)) {
        defs_ = std::move(saved);
        return res;
      }
      defs_ = std::move(saved);
    }
    if (op->else_case.has_value()) {
      std::set<const VarObj *> saved = defs_;
      if (auto res = Visit(op->else_case.value())) {
        defs_ = std::move(saved);
        return res;
      }
      defs_ = std::move(saved);
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const WhileObj *op) final {
    if (auto res = Visit(op->condition)) {
      return res;
    }
    std::set<const VarObj *> saved = defs_;
    auto res = Visit(op->body);
    defs_ = std::move(saved);
    return res;
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (ascend::IsSimdVFRegion(op)) {
      HandleSimdVF(op);
      return std::nullopt;
    }
    std::set<const VarObj *> saved = defs_;
    for (const Var &p : op->body_params) {
      defs_.insert(p.get());
    }
    auto res = StmtExprVisitor::Visit_(op);
    defs_ = std::move(saved);
    for (const Var &r : op->result_vars) {
      defs_.insert(r.get());
    }
    return res;
  }

  // ------------------------------------------------------------------
  // SIMD_VF region entry
  // ------------------------------------------------------------------
  void HandleSimdVF(const RegionStmtObj *op) {
    std::set<const VarObj *> saved = defs_;
    for (const Var &p : op->body_params) {
      defs_.insert(p.get());
    }

    const Stmt &region = op->body;
    pto_analysis::PtoRegionScan scan = pto_analysis::ScanPtoRegion(region);
    if (!scan.has_any_parallel) {
      defs_ = std::move(saved);
      return;
    }
    current_region_ = region_seq_++;
    current_lanes_ = 0;
    SetRegionContext();
    if (scan.has_unsupported_wrapper) {
      Fail("loop structure", scan.issue);
    }
    const std::vector<For> &units = scan.units;

    int64_t lanes = ReadLanes(op);
    current_lanes_ = lanes;
    SetRegionContext();

    auto region_visitor = ffi::make_object<RegionVisitor>(this);
    region_visitor->Visit(region);

    size_t next_unit = 0;
    WalkRegion(region, units, lanes, &next_unit);
    ICHECK(next_unit == units.size())
        << "[VerifyParallelToPTO] internal error: region walk and unit "
           "scan disagree on the unit count";
    defs_ = std::move(saved);
  }

  // ------------------------------------------------------------------
  // Per-unit checks
  // ------------------------------------------------------------------
  void VerifyUnit(const For &unit, int64_t lanes, size_t unit_index) {
    PrimExpr unit_extent =
        Range::GetExtentFromBeginEnd(unit->begin, unit->end);
    {
      std::ostringstream oss;
      oss << "region #" << current_region_ << ", unit #" << unit_index
          << " (loop var `" << unit->var->name << "`, extent " << unit_extent
          << ", lanes " << lanes << ")";
      unit_context_ = oss.str();
    }
    if (!tl::IsConstInt(unit->begin, 0)) {
      std::ostringstream oss;
      oss << "loop min must be 0, got " << unit->begin;
      Fail("loop range", oss.str());
    }
    if (!tl::IsConstInt(analyzer_.Simplify(unit->step), 1)) {
      std::ostringstream oss;
      oss << "T.Parallel step must be 1, got " << unit->step;
      Fail("loop range", oss.str());
    }
    auto extent = tl::AsConstInt(unit_extent);
    if (!extent.has_value() || *extent <= 0) {
      std::ostringstream oss;
      oss << "loop extent must be a positive compile-time constant, got "
          << unit_extent;
      Fail("loop range", oss.str());
    }
    if (!unit->annotations.count(attr::kPtoParallelLoopLayout)) {
      Fail("layout", "pto_parallel_loop_layout is missing on the "
                     "outermost T.Parallel");
    }

    const ForObj *inner_probe = nullptr;
    if (auto body_for = tl::UnwrapSingleFor(unit->body)) {
      if (body_for.value()->kind == ForKind::kParallel) {
        inner_probe = body_for.value().get();
      }
    }
    if (inner_probe != nullptr) {
      PrimExpr inner_extent =
          Range::GetExtentFromBeginEnd(inner_probe->begin, inner_probe->end);
      if (!tl::IsConstInt(inner_probe->begin, 0)) {
        std::ostringstream oss;
        oss << "inner loop min must be 0, got " << inner_probe->begin;
        Fail("loop range", oss.str());
      }
      if (!tl::IsConstInt(analyzer_.Simplify(inner_probe->step), 1)) {
        std::ostringstream oss;
        oss << "inner T.Parallel step must be 1, got " << inner_probe->step;
        Fail("loop range", oss.str());
      }
      auto inner_ext_val = tl::AsConstInt(inner_extent);
      if (!inner_ext_val.has_value()) {
        std::ostringstream oss;
        oss << "inner loop extent must be a compile-time constant, got "
            << inner_extent;
        Fail("loop range", oss.str());
      } else if (*inner_ext_val <= 0) {
        std::ostringstream oss;
        oss << "inner loop extent must be a positive compile-time constant, "
               "got "
            << inner_extent;
        Fail("loop range", oss.str());
      }
      if (inner_probe->var.ty() != PrimType::Int(32) &&
          inner_probe->var.ty() != PrimType::Int(64)) {
        std::ostringstream oss;
        oss << "inner loop variable must be int32 or int64, got "
            << inner_probe->var.ty();
        Fail("loop range", oss.str());
      }
    }

    pto_analysis::PtoInverseMapping mapping = [&] {
      try {
        return pto_analysis::InvertPtoLaneLayout(unit);
      } catch (const pto_analysis::PtoAnalysisError &err) {
        Fail("layout", err.what());
        return pto_analysis::PtoInverseMapping{};
      }
    }();
    if (mapping.lanes != lanes) {
      std::ostringstream oss;
      oss << "layout lanes (" << mapping.lanes
          << ") disagree with tl.simdvf_lanes (" << lanes << ")";
      Fail("lanes", oss.str());
    }

    const ForObj *inner = nullptr;
    if (auto body_for = tl::UnwrapSingleFor(unit->body)) {
      if (body_for.value()->kind == ForKind::kParallel) {
        inner = body_for.value().get();
      }
    }

    const PrimVar vector_var =
        mapping.is_2d
            ? (mapping.select_inner ? mapping.inner_var : mapping.outer_var)
            : unit->var;
    const Stmt &body_to_verify = inner != nullptr ? inner->body : unit->body;
    auto unit_visitor =
        ffi::make_object<UnitVisitor>(this, vector_var, mapping, defs_);
    unit_visitor->Visit(body_to_verify);
  }

  void CheckRegionExprDefined(const Expr &expr, const char *what) {
    class DefChecker : public StmtExprVisitor {
     public:
      using StmtExprVisitor::Visit;
      using StmtExprVisitor::Visit_;

      DefChecker(VerifyParallelToPTOImpl *parent, const char *what)
          : parent_(parent), what_(what) {}

      Optional<VisitInterrupt> Visit_(const VarObj *v) final {
        if (parent_->defs_.count(v) == 0) {
          std::ostringstream oss;
          oss << what_ << " references variable `" << v->name
              << "` which is not defined in the lexical scope of this "
                 "SIMD_VF region";
          parent_->Fail("expression", oss.str());
        }
        return std::nullopt;
      }

     private:
      VerifyParallelToPTOImpl *parent_;
      const char *what_;
    };
    auto checker = ffi::make_object<DefChecker>(this, what);
    checker->Visit(expr);
  }

  void WalkRegion(const Stmt &stmt, const std::vector<For> &units,
                  int64_t lanes, size_t *next_unit) {
    if (const auto *for_node = stmt.as<ForObj>()) {
      if (for_node->kind == ForKind::kParallel &&
          !pto_analysis::UsesExplicitSIMD(for_node->body)) {
        ICHECK(*next_unit < units.size() && units[*next_unit].get() == for_node)
            << "[VerifyParallelToPTO] internal error: region walk and "
               "unit scan disagree on unit order";
        VerifyUnit(units[*next_unit], lanes, *next_unit);
        ++*next_unit;
        return;
      }
      SetRegionContext();
      CheckRegionExprDefined(for_node->begin, "serial loop begin");
      CheckRegionExprDefined(for_node->end, "serial loop end");
      CheckRegionExprDefined(for_node->step, "serial loop step");
      std::set<const VarObj *> saved = defs_;
      defs_.insert(for_node->var.get());
      WalkRegion(for_node->body, units, lanes, next_unit);
      defs_ = std::move(saved);
      return;
    }
    if (const auto *assertion = stmt.as<AssertStmtObj>()) {
      SetRegionContext();
      CheckRegionExprDefined(assertion->condition,
                             "region-level assert condition");
      return;
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const auto &s : seq->seq) {
        WalkRegion(s, units, lanes, next_unit);
      }
      return;
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      SetRegionContext();
      for (const Expr &arg : region->args) {
        CheckRegionExprDefined(arg, "region-level RegionStmt metadata");
      }
      if (region->attrs.defined()) {
        VisitCallAttrsWith(
            region->attrs,
            [this](const Expr &e) {
              CheckRegionExprDefined(e, "region-level RegionStmt metadata");
            },
            [this](const Var &v) {
              CheckRegionExprDefined(v, "region-level RegionStmt metadata");
            });
      }
      std::set<const VarObj *> saved = defs_;
      for (const Var &p : region->body_params) {
        defs_.insert(p.get());
      }
      WalkRegion(region->body, units, lanes, next_unit);
      defs_ = std::move(saved);
      for (const Var &r : region->result_vars) {
        defs_.insert(r.get());
      }
      return;
    }
    if (const auto *bind = stmt.as<BindObj>()) {
      SetRegionContext();
      CheckRegionExprDefined(bind->value, "region-level bind");
      defs_.insert(bind->var.get());
      return;
    }
    if (const auto *store = stmt.as<TensorStoreObj>()) {
      SetRegionContext();
      CheckRegionExprDefined(store->dest, "region-level store dest");
      CheckRegionExprDefined(store->value, "region-level store value");
      for (const auto &idx : store->indices) {
        CheckRegionExprDefined(idx, "region-level store index");
      }
      return;
    }
    if (const auto *eval = stmt.as<EvaluateObj>()) {
      SetRegionContext();
      CheckRegionExprDefined(eval->value, "region-level evaluate value");
      return;
    }
    if (const auto *ite = stmt.as<IfObj>()) {
      SetRegionContext();
      CheckRegionExprDefined(ite->condition, "region-level branch condition");
      {
        std::set<const VarObj *> saved = defs_;
        WalkRegion(ite->then_case, units, lanes, next_unit);
        defs_ = std::move(saved);
      }
      if (ite->else_case.has_value()) {
        std::set<const VarObj *> saved = defs_;
        WalkRegion(ite->else_case.value(), units, lanes, next_unit);
        defs_ = std::move(saved);
      }
      return;
    }
    if (const auto *while_node = stmt.as<WhileObj>()) {
      SetRegionContext();
      CheckRegionExprDefined(while_node->condition,
                             "region-level while condition");
      std::set<const VarObj *> saved = defs_;
      WalkRegion(while_node->body, units, lanes, next_unit);
      defs_ = std::move(saved);
      return;
    }
  }

  AnalyzerContext analyzer_;
  std::set<const VarObj *> defs_;
  std::set<const VarObj *> volatile_allocs_;
  int region_seq_ = 0;
  int current_region_ = -1;
  std::string unit_context_;
  int64_t current_lanes_ = 0;
};

} // namespace

namespace transform {

tvm::transform::Pass VerifyParallelToPTO() {
  auto pass_func = [](tirx::Function f, const IRModule &,
                      const tvm::transform::PassContext &) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value() || !TargetIsPTO(target.value())) {
      return f;
    }
    auto verifier = ffi::make_object<VerifyParallelToPTOImpl>();
    verifier->Verify(f);
    return f;
  };
  return tvm::tirx::transform::CreateFunctionPass(pass_func, 0,
                                                  "tl.VerifyParallelToPTO");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.VerifyParallelToPTO",
                        VerifyParallelToPTO);
}

} // namespace transform

} // namespace tl

} // namespace tvm
