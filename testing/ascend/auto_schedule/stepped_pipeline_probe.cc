// Host-only regression probe. Compile with assertions enabled and link
// libtilelang, libtvm_compiler, libtvm_runtime and libtvm_ffi.
#ifdef NDEBUG
#error Enable assertions for this probe
#endif
#include <algorithm>
#include <stdexcept>
#include <tvm/arith/analyzer.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <vector>

#include <cassert>
#include <iostream>
using namespace tvm;
using namespace tvm::tirx;
using ffi::Any;
using ffi::Array;
using ffi::Map;
using ffi::String;

const auto i32 = DataType::Int(32);

int64_t value(PrimExpr e, Map<Var, PrimExpr> m = {}) {
  auto v = arith::Analyzer().Simplify(Substitute(e, m));
  assert(v.as<IntImmNode>());
  return v.as<IntImmNode>()->value;
}

template <class F> void rejects(F f, std::string why) {
  try {
    f();
  } catch (const ffi::Error &e) {
    if (e.kind() == "ValueError" &&
        std::string(e.what()).find(why) != std::string::npos)
      return;
    throw;
  }
  throw std::runtime_error("expected ValueError: " + why);
}

Stmt unit(Stmt s, int stage) {
  return AttrStmt(
      Map<String, Any>{{"stage", Integer(stage)}}, "tl.schedule_unit", 1,
      AttrStmt(Map<String, Any>{{"core_mask", IntImm(DataType::Int(64), 5)}},
               "tl.ascend_task", 1, s));
}

void pipeline() {
  Var i("i", i32), n("n", i32);
  auto lower = [&](int start, PrimExpr span, PrimExpr step, int depth = 3) {
    Array<Stmt> body;
    for (int k = 0; k <= depth; k++) {
      Var x("x" + std::to_string(k), i32);
      body.push_back(unit(Bind(x, i), k + 2));
      body.push_back(unit(Evaluate(x + i), k + 2));
    }
    Stmt loop = For(i, start, span, ForKind::kSerial, SeqStmt(body),
                    std::nullopt, {}, step);
    Stmt marker = AttrStmt(Map<String, Any>{{"stage", Integer(0)}},
                           "tl.schedule_unit", 1, loop);
    SBlock root({}, {}, {}, "tilelang_root", marker);
    PrimFunc f({n}, SBlockRealize({}, const_true(), root));
    GlobalVar g("main");
    IRModule mod(Map<GlobalVar, BaseFunc>{{g, f}});
    auto pass =
        ffi::Function::GetGlobalRequired("tl.transform.LowerScheduledTIR")()
            .cast<tvm::transform::Pass>();
    auto out = pass(mod);
    auto block =
        out->Lookup(g).as<PrimFuncNode>()->body.as<SBlockRealizeNode>()->block;
    return block->body.as<SBlockNode>()->body;
  };
  // Pin the original tail failure before testing empty-loop handling.
  auto tail = lower(0, 5, 2);
  auto loop = tail.as<ForNode>();
  auto bind = loop->body.as<SeqStmtNode>()->seq[0].as<BindNode>();
  int last = value(bind->value, {{loop->loop_var, 4}});
  std::cout << "range(0,5,2): Bind at i=4 is " << last << std::endl;
  assert(last == 4);
  int cases = 0, probes = 0;
  // Compare all four stages with direct iteration, including drain cycles.
  for (int start : {0, 3, -7})
    for (int step = 1; step <= 9; step++) {
      auto dynamic = lower(start, n, step);
      auto guard = dynamic.as<IfThenElseNode>();
      assert(guard && !guard->else_case.defined());
      for (int span = -2; span <= 33; span++) {
        auto constant = lower(start, span, step);
        assert(value(guard->condition, {{n, span}}) == (span > 0));
        if (span <= 0) {
          assert(constant.as<EvaluateNode>() &&
                 value(constant.as<EvaluateNode>()->value) == 0);
          continue;
        }
        std::vector<int> ref;
        for (int x = start; x < start + span; x += step)
          ref.push_back(x);
        for (auto stmt : {constant, guard->then_case}) {
          auto loop = stmt.as<ForNode>();
          assert(loop && value(loop->min) == start &&
                 value(loop->step.value()) == step);
          int end = start + value(loop->extent, {{n, span}});
          assert(end == start + span + 3 * step);
          auto body = loop->body.as<SeqStmtNode>();
          assert(body && body->seq.size() == 8);
          for (int k = 0; k <= 3; k++) {
            auto bind = body->seq[2 * k].as<BindNode>();
            auto cond = body->seq[2 * k + 1].as<IfThenElseNode>();
            assert(bind && cond);
            auto sum = cond->then_case.as<EvaluateNode>()->value.as<AddNode>();
            assert(sum && sum->a.same_as(bind->var));
            std::vector<int> observed;
            for (int x = start; x < end; x += step) {
              Map<Var, PrimExpr> env{{n, span}, {loop->loop_var, x}};
              int v = value(bind->value, env);
              int want = std::clamp(x - step * k, ref.front(), ref.back());
              if (v != want)
                throw std::runtime_error("wrong Bind: got " +
                                         std::to_string(v) + " expected " +
                                         std::to_string(want));
              if (value(cond->condition, env)) {
                assert(value(sum->b, env) == v);
                observed.push_back(v);
              }
              probes++;
            }
            assert(observed == ref);
          }
        }
        cases++;
      }
    }
  for (int s : {0, -1})
    rejects([&] { lower(0, 5, s); }, "positive");
  rejects([&] { lower(0, 5, n); }, "positive");
  auto single = lower(0, 5, 2, 0);
  assert(value(single.as<ForNode>()->extent) == 5);
  std::cout << "#5271 PASS static + dynamic cases=" << cases
            << " Bind/guard probes=" << probes
            << " empty=81 invalid steps=3 single-stage=1\n";
}

int main() { pipeline(); }
