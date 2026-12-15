/*
 * Hoist tl.non_restrict_params region annotation(s) to tirx::Function
 * attribute.
 *
 * Recursively scans all RegionStmt nodes, unions any tl.non_restrict_params
 * entries it finds, merges with any existing Function-level attribute, then
 * writes the deduplicated result back to the Function attrs.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace ffi;
using namespace tvm::tirx;

namespace {

class NonRestrictCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static Array<Var> Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<NonRestrictCollector>();
    collector->Visit(stmt);
    return collector->Result();
  }

private:
  Array<Var> Result() const {
    Array<Var> out;
    out.reserve(collected_.size());
    for (const Var &v : collected_) {
      out.push_back(v);
    }
    return out;
  }

  void MaybeInsert(const Var &v) {
    if (!v.defined()) {
      return;
    }
    const VarObj *p = v.get();
    if (seen_ptr_.count(p)) {
      return;
    }
    // Exact-name dedup handles recreated Vars without conflating a user
    // tensor named "A_handle" with a distinct tensor named "A".
    std::string name(v->name);
    if (seen_name_.count(name)) {
      return;
    }
    seen_ptr_.insert(p);
    seen_name_.insert(std::move(name));
    collected_.push_back(v);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->attrs.defined()) {
      auto it = op->attrs->dict.find(attr::kNonRestrictParams);
      if (it != op->attrs->dict.end()) {
        if (auto vars = (*it).second.try_cast<Array<Var>>()) {
          for (const Var &v : vars.value()) {
            MaybeInsert(v);
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  std::vector<Var> collected_;
  std::unordered_set<const VarObj *> seen_ptr_;
  std::unordered_set<std::string> seen_name_;
};

tirx::Function HoistNonRestrictParams(tirx::Function f) {
  if (!f.defined()) {
    return f;
  }

  Array<Var> from_blocks = NonRestrictCollector::Collect(f->body);

  // Merge with any existing Function-level attribute if present.
  if (auto opt_existing = f->GetAttr<Array<Var>>(attr::kNonRestrictParams)) {
    for (const Var &v : opt_existing.value()) {
      bool exists = false;
      for (const Var &cur : from_blocks) {
        if (cur.get() == v.get() || cur->name == v->name) {
          exists = true;
          break;
        }
      }
      if (!exists) {
        from_blocks.push_back(v);
      }
    }
  }

  if (from_blocks.empty()) {
    return f;
  }

  return WithAttr(std::move(f), attr::kNonRestrictParams,
                  std::move(from_blocks));
}

} // namespace

namespace transform {

tvm::transform::Pass HoistNonRestrictParams() {
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    (void)ctx;
    return tvm::tl::HoistNonRestrictParams(std::move(f));
  };
  return tvm::tirx::transform::CreateFunctionPass(pass_func, 0,
                                                  "tl.HoistNonRestrictParams");
}

} // namespace transform

} // namespace tl
} // namespace tvm

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.HoistNonRestrictParams",
                        tvm::tl::transform::HoistNonRestrictParams);
}
