/*!
 * \file inject_assumes.cc
 * \brief Inject assumes on buffer's shape boundary check. Also convert
 * user-authored assumes to optimizer and runtime-check AttrNodes.
 */

#include "common/assume.h"
#include "common/attr.h"
#include "support/check.h"
#include "tvm/arith/analyzer.h"
#include "tvm/ir/expr.h"
#include "tvm/ir/transform.h"
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tvm::tl {
using namespace tirx;

class AssumeInjector : public tvm::tirx::StmtExprMutator {
  using Base = tvm::tirx::StmtExprMutator;

public:
  AssumeInjector(PrimFunc f) : f(f) {}
  static PrimFunc Substitute(PrimFunc f) {
    auto injector = AssumeInjector(f);
    f.CopyOnWrite()->body = injector(f->body);
    if (!injector.entry_checks_.empty()) {
      f = WithAttr(std::move(f), tl::attr::kAssumeEntryRuntimeChecks,
                   ffi::Array<ffi::Array<PrimExpr>>(injector.entry_checks_));
    }
    return f;
  }

private:
  struct AssumeCreator {
    struct Item {
      PrimExpr expr;
      std::vector<Buffer> buffers;
    };

    ffi::StructuralHash sh;
    ffi::StructuralEqual se;
    // grouped by expr, since the amount of variadic shape symbols is usually
    // much smaller than buffer
    std::vector<Item> items;
    // hash => index in items
    std::unordered_map<size_t, std::vector<size_t>> buckets;
    void addExpr(PrimExpr e, Buffer buffer) {
      size_t h = sh(e);
      auto &bucket = buckets[h];
      auto it = std::find_if(bucket.begin(), bucket.end(),
                             [&](size_t y) { return se(e, items[y].expr); });
      if (it == bucket.end()) {
        auto index = items.size();
        items.push_back({e, {buffer}});
        bucket.push_back(index);
      } else {
        items[*it].buffers.push_back(buffer);
      }
    }

    void addBuffer(Buffer buf) {
      for (auto shape : buf->shape) {
        if (shape->IsInstance<IntImmNode>())
          continue;
        addExpr(shape, buf);
      }
    }

    // --- Stride divisibility for sub-byte dtypes ---
    struct StrideDivisibilityItem {
      PrimExpr stride;
      int pack_factor;
      std::vector<Buffer> buffers;
    };
    std::vector<StrideDivisibilityItem> stride_div_items;
    std::unordered_map<size_t, std::vector<size_t>> stride_div_buckets;

    void addStrideExpr(PrimExpr stride, int pack_factor, Buffer buffer) {
      size_t h = sh(stride);
      auto &bucket = stride_div_buckets[h];
      auto it = std::find_if(bucket.begin(), bucket.end(), [&](size_t y) {
        return se(stride, stride_div_items[y].stride);
      });
      if (it == bucket.end()) {
        auto index = stride_div_items.size();
        stride_div_items.push_back({stride, pack_factor, {buffer}});
        bucket.push_back(index);
      } else {
        auto &item = stride_div_items[*it];
        item.buffers.push_back(buffer);
        // Use the largest pack_factor (strongest constraint)
        item.pack_factor = std::max(item.pack_factor, pack_factor);
      }
    }

    void addBufferStrides(Buffer buf) {
      int element_bits = buf->dtype.bits() * buf->dtype.lanes();
      if (element_bits >= 8 || buf->strides.empty())
        return;
      int pack_factor = 8 / element_bits;
      for (size_t k = 0; k + 1 < buf->strides.size(); ++k) {
        auto stride = buf->strides[k];
        if (stride->IsInstance<IntImmNode>())
          continue;
        addStrideExpr(stride, pack_factor, buf);
      }
    }

    Stmt build(Stmt body) {
      auto analyzer = arith::Analyzer{};
      for (const auto &e : items) {
        auto simplified =
            analyzer.Simplify(GE(e.expr, make_zero(e.expr->dtype)));
        std::stringstream ss;
        ss << "Buffer shape should be greater than or equal to 0: shape `"
           << e.expr << "` from buffer ";
        for (size_t i = 0; i < e.buffers.size(); i++) {
          if (i)
            ss << ", ";
          ss << "`" << e.buffers[i]->name << "`";
        }
        body = AttrStmt(simplified, tirx::attr::tilelang_assume,
                        StringImm(ss.str()), body);
      }
      // Inject stride divisibility assumes for sub-byte dtypes.
      // E.g. for fp4 (pack_factor=2), non-last-dim strides must be even.
      for (const auto &e : stride_div_items) {
        auto cond =
            EQ(floormod(e.stride, make_const(e.stride.dtype(), e.pack_factor)),
               make_zero(e.stride.dtype()));
        std::stringstream ss;
        ss << "Sub-byte buffer stride must be divisible by " << e.pack_factor
           << ": stride `" << e.stride << "` from buffer ";
        for (size_t i = 0; i < e.buffers.size(); i++) {
          if (i)
            ss << ", ";
          ss << "`" << e.buffers[i]->name << "`";
        }
        body = AttrStmt(cond, tirx::attr::tilelang_assume, StringImm(ss.str()),
                        body);
      }
      return body;
    }
  };

  Stmt VisitStmt_(const DeclBufferNode *op) final {
    AssumeCreator c;
    c.addBuffer(op->buffer);
    c.addBufferStrides(op->buffer);
    return SeqStmt({DeclBuffer(op->buffer, op->span), c.build(Evaluate(0))});
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    struct AssumeGroup {
      std::optional<PrimExpr> e;
      StringImm message;
      // Whether the runtime check was recorded with AddEntryCheck.
      bool checked_at_entry{false};
      std::vector<Stmt> stmts;
    };
    std::vector<AssumeGroup> groups = {AssumeGroup{}};
    for (size_t i = 0; i < op->seq.size(); i++) {
      // Check before visiting: the EvaluateNode visitor below rewrites a
      // T.assume(...) to Evaluate(0).
      const Stmt &stmt = op->seq[i];
      // Convert assume in evaluate form to assume attribute.
      // By default, we have the following IR:
      //    T.assume(cond1)
      //    Stmt1
      //    Stmt2
      //    T.assume(cond2)
      // Each user-authored assume scopes a tilelang_assume attribute over the
      // statements that follow it, as a fact for optimization passes. Its
      // runtime check is recorded on the PrimFunc where MakePackedAPI can
      // emit it at the kernel entry (see AddEntryCheck), and otherwise is an
      // outer runtime-check marker, consumed by SplitHostDevice and
      // MakePackedAPI. Buffer shape/stride assumptions created by
      // AssumeCreator intentionally get no runtime check because nullable
      // buffers bind missing symbolic shapes to zero.
      if (auto e = GetAssumeExprInEvaluateForm(stmt)) {
        std::stringstream ss;
        ss << "Assume: " << *e;
        StringImm message(ss.str());
        bool checked_at_entry = AddEntryCheck(*e, message);
        groups.push_back(AssumeGroup{*e, message, checked_at_entry, {}});
      } else {
        groups.back().stmts.push_back(VisitStmt(stmt));
      }
    }
    // Markers of assumes that end the sequence (see below).
    std::vector<std::pair<PrimExpr, StringImm>> trailing_markers;
    for (size_t i = groups.size(); i--;) {
      auto &g = groups[i];
      if (g.e) {
        if (g.stmts.empty()) {
          // A T.assume(...) at the end of the sequence has no statements to
          // scope, so it gives the optimizer no fact. A marker on a no-op
          // body would be removed by RemoveNoOp; its position inside this
          // sequence does not change where the check runs, so mark the whole
          // sequence instead.
          if (!g.checked_at_entry) {
            trailing_markers.emplace_back(*g.e, g.message);
          }
          continue;
        }
        Stmt body = g.stmts.size() == 1 ? g.stmts[0] : SeqStmt(g.stmts);
        body = AttrStmt(*g.e, tirx::attr::tilelang_assume, g.message,
                        std::move(body));
        if (!g.checked_at_entry) {
          body = AttrStmt(*g.e, tl::attr::kAssumeRequiresRuntimeCheck,
                          g.message, std::move(body));
        }
        groups[i - 1].stmts.push_back(std::move(body));
      } else {
        ICHECK(i == 0) << "only the first group can have no assume";
      }
    }
    if (groups[0].stmts.empty()) {
      // Every statement of the sequence is a T.assume(...). Checks that could
      // not be recorded for the entry are conditional or not host-evaluable,
      // so their markers would not have been lifted either.
      return Evaluate(0);
    }
    Stmt result = groups[0].stmts.size() == 1 ? groups[0].stmts[0]
                                              : SeqStmt(groups[0].stmts);
    for (auto &[cond, message] : trailing_markers) {
      result = AttrStmt(cond, tl::attr::kAssumeRequiresRuntimeCheck, message,
                        std::move(result));
    }
    return result;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    // A T.assume(...) that is the only statement of a body (T.Kernel, if, for)
    // is not part of a SeqStmt, and has no statement to scope. Handle it like
    // an assume-only sequence: keep its runtime check on the PrimFunc, and
    // drop the call, which no later pass expects.
    if (auto e = GetAssumeExprInEvaluateForm(ffi::GetRef<Stmt>(op))) {
      std::stringstream ss;
      ss << "Assume: " << *e;
      AddEntryCheck(*e, StringImm(ss.str()));
      return Evaluate(0);
    }
    return Base::VisitStmt_(op);
  }

  // Records the runtime check of an assume on the PrimFunc, so that
  // MakePackedAPI adds it at the kernel entry. A marker in the body would only
  // survive while the statements it scopes do: RemoveNoOp drops it with them
  // when they become no-ops, e.g. a kernel whose body is a lone T.assume(...).
  // Only does this where a marker would have been lifted: outside conditional
  // scopes, and for conditions the host can evaluate at entry. Returns whether
  // the check was recorded.
  bool AddEntryCheck(const PrimExpr &cond, const StringImm &message) {
    if (conditional_scope_depth_ == 0 && IsEntryEvaluable(cond)) {
      entry_checks_.push_back({cond, message});
      return true;
    }
    return false;
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    ++conditional_scope_depth_;
    Stmt result = Base::VisitStmt_(op);
    --conditional_scope_depth_;
    return result;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    // T.Kernel binds threads with thread-binding loops at this stage; they
    // become launch attributes later and do not make a scope conditional.
    if (op->kind == ForKind::kThreadBinding) {
      return Base::VisitStmt_(op);
    }
    ++conditional_scope_depth_;
    Stmt result = Base::VisitStmt_(op);
    --conditional_scope_depth_;
    return result;
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    ++conditional_scope_depth_;
    Stmt result = Base::VisitStmt_(op);
    --conditional_scope_depth_;
    return result;
  }

  // Whether `cond` only reads values bound at the packed-function entry:
  // scalar parameters and the shape, stride and offset variables of the
  // parameter buffers. Thread/block indices, local bindings, buffer loads and
  // calls are not available there.
  bool IsEntryEvaluable(const PrimExpr &cond) const {
    if (!cond->dtype.is_bool() || cond->dtype.lanes() != 1) {
      return false;
    }
    std::unordered_set<const VarNode *> entry_vars;
    auto add_vars = [&](const PrimExpr &e) {
      PostOrderVisit(e, [&](const ffi::ObjectRef &node) {
        if (const auto *v = node.as<VarNode>()) {
          entry_vars.insert(v);
        }
      });
    };
    for (const Var &param : f->params) {
      if (!param->dtype.is_handle()) {
        entry_vars.insert(param.get());
      }
    }
    for (const auto &kv : f->buffer_map) {
      const Buffer &buf = kv.second;
      for (const PrimExpr &e : buf->shape)
        add_vars(e);
      for (const PrimExpr &e : buf->strides)
        add_vars(e);
      add_vars(buf->elem_offset);
    }
    bool ok = true;
    PostOrderVisit(cond, [&](const ffi::ObjectRef &node) {
      if (const auto *v = node.as<VarNode>()) {
        ok = ok && entry_vars.count(v);
      } else if (node.as<BufferLoadNode>() || node.as<CallNode>()) {
        ok = false;
      }
    });
    return ok;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    auto body = VisitStmt(op->body);
    AssumeCreator c;

    // NOTE(chaofan): We only inject assumes from function arguments in the
    // root block.
    if (IsHostMainBlock(op)) {
      for (auto item : f->buffer_map) {
        c.addBuffer(item.second);
        c.addBufferStrides(item.second);
      }
    }
    for (auto item : op->alloc_buffers) {
      c.addBuffer(item);
      c.addBufferStrides(item);
    }
    for (auto item : op->match_buffers) {
      c.addBuffer(item->buffer);
      c.addBufferStrides(item->buffer);
    }

    return SBlock(op->iter_vars, op->reads, op->writes, op->name_hint,
                  c.build(body), op->init, op->alloc_buffers, op->match_buffers,
                  op->annotations, op->span);
  }

  PrimFunc f;
  // [condition, message] of runtime checks run at the kernel entry (see
  // AddEntryCheck); stored on the PrimFunc as
  // kAssumeEntryRuntimeChecks.
  std::vector<ffi::Array<PrimExpr>> entry_checks_;
  int conditional_scope_depth_{0};
};

using namespace tirx::transform;

tvm::transform::Pass InjectAssumes() {
  auto pass_func = [=](PrimFunc f, IRModule m, PassContext ctx) {
    return AssumeInjector::Substitute(f);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.InjectAssumes", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.InjectAssumes", InjectAssumes);
}

} // namespace tvm::tl
