"""Lowering preserves each AIV's program with a single subcore selection."""

import pytest
import tilelang
import tilelang.ascend.language as T
import tvm_tirx as tvm
from tilelang.ascend import transform
from tvm_tirx import ir, prim, tirx

from testing.ascend._ir import calls, kernel, nodes, seq
from testing.ascend.auto_schedule._scheduled_ir import unit


@pytest.mark.parametrize("active", [(0, 1), (0,), (1,)])
def test_subcore_selection_preserves_bindings_and_order(active):
    sid = tirx.Var("sid", "int32")
    route = tirx.Var("route", "int32")
    i = tirx.Var("i", "int32")
    # The shared binding keeps both AIV streams, including a stream with no
    # external calls when only one subcore is active.
    tasks = [unit(ir.Bind(route, sid + 10), core=5)]
    for subcore in active:
        for label in ("before", "after"):
            tasks.append(
                unit(
                    ir.Evaluate(tirx.call_extern(f"{label}_{subcore}", i, route, sid, ty="int32")),
                    core=1 if subcore == 0 else 4,
                )
            )
    loop = ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, seq(*tasks))
    before = kernel(unit(loop, core=None))
    func = before["main"]
    launched = ir.RegionStmt(ir.Op.get("tirx.launch_thread"), [ir.StringImm("cthread"), 2], [sid], ir.DictAttrs({}), func.body, [])
    before = tvm.IRModule({"main": func.with_body(launched)})
    after = transform.LowerScheduledTIR()(before)
    assert tirx.analysis.check_well_formed(after["main"])
    (vector,) = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "VECTOR"]
    (selection,) = [
        node for node in nodes(vector.body, ir.If) if any(var.same_as(sid) for var in nodes(node.condition, ir.Var))
    ]
    assert isinstance(selection.condition, prim.EQ) and int(selection.condition.b) == 0
    analyzer = tvm.sym.Analyzer()
    for subcore, branch in enumerate((selection.then_case, selection.else_case)):
        assert branch is not None
        (loop,) = nodes(branch, ir.For)
        # The selector encloses the whole loop. No per-task sid predicates or
        # references to another AIV's scalar binding survive inside it.
        assert not any(var.same_as(sid) for var in nodes(loop, ir.Var))
        records = calls(loop, "tirx.call_extern")
        assert [call.args[0].value for call in records] == ([f"before_{subcore}", f"after_{subcore}"] if subcore in active else [])
        bindings = [b for b in nodes(loop, ir.Bind) if not tirx.is_tensor_var(b.var)]
        assert len(bindings) == 1
        assert int(analyzer.simplify(bindings[0].value)) == subcore + 10
        for call in records:
            assert call.args[2].same_as(bindings[0].var)
            assert int(call.args[3]) == subcore


def test_shared_simd_body_keeps_distinct_local_definitions():
    @T.prim_func
    def main(A: T.Tensor((2, 128), "float32"), B: T.Tensor((2, 128), "float32")):
        with T.MixedKernel(1) as (_, sid):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((128,), "float32")
            T.copy(A[sid, :], a)
            with T.SimdVF():
                mask = T.simd.pset(32)
                for i in range(2):
                    value = T.simd.vld(a[i * 64])
                    doubled = T.simd.vadd(value, value, mask)
                    T.simd.vsts(b[i * 64], doubled, mask)
            T.copy(b, B[sid, :])

    snapshots = {}

    @ir.transform.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.InsertSync", "tl.LowerScheduledTIR"):
                snapshots[info.name] = mod

    # VF-local bindings and loops live inside one atomic scheduling task, so
    # projecting only the outer schedule units must also freshen these locals.
    with tvm.transform.PassContext(instruments=[Capture()]):
        artifact = tilelang.lower(main, target="ascend")
    for mod in snapshots.values():
        assert tirx.analysis.check_well_formed(mod["main"])
    after = snapshots["tl.LowerScheduledTIR"]
    (vector,) = [block for block in nodes(after, ir.RegionStmt) if block.attrs.get("tl.block_name") == "VECTOR"]
    (selection,) = nodes(vector.body, ir.If)
    for branch in (selection.then_case, selection.else_case):
        assert len(calls(branch, "tl.simd.vadd")) == 1
        assert len(nodes(branch, ir.For)) == 1
    assert "__simd_vf__" in artifact.kernel_source
