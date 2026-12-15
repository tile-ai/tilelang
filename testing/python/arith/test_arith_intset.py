# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import tvm_tirx
import tilelang.testing
from tvm_tirx import tirx
from tvm_tirx.sym.analyzer import Analyzer


class IntSetChecker:
    def __init__(self):
        self.analyzer = tvm_tirx.sym.Analyzer()
        self.constraints = tvm_tirx.sym.ConstraintContext()

    def verify(self, data, dmap, expected):
        res = self.analyzer.int_set(data, dmap)

        def err_msg():
            return f"\ndata={data}\ndmap={dmap}\nres={res}\nexpected={expected}"

        assert self.analyzer.can_prove_equal(res.min_value, expected[0]), err_msg()
        assert self.analyzer.can_prove_equal(res.max_value, expected[1]), err_msg()


def test_basic():
    s = tvm_tirx.sym.IntervalSet(2, 3)
    assert s.min_value.value == 2
    assert s.max_value.value == 3

    s = tvm_tirx.sym.IntSet.single_point(2)
    assert s.min_value.value == 2
    assert s.max_value.value == 2


def test_vector():
    base = 10
    stride = 3
    lanes = 2
    s = tvm_tirx.sym.IntSet.vector(tvm_tirx.ir.prim.vector_expr.Ramp(base, stride, lanes))
    assert s.min_value.value == base
    assert s.max_value.value == base + stride * (lanes - 1)


def test_scalable_vector():
    base = 5
    s = tvm_tirx.sym.IntSet.vector(tvm_tirx.ir.prim.vector_expr.Ramp(base, 2, tvm_tirx.tirx.vscale() * 4))

    assert s.min_value.same_as(tvm_tirx.sym.int_set.neg_inf())
    assert s.max_value.same_as(tvm_tirx.sym.int_set.pos_inf())


def test_add_sub():
    ck = IntSetChecker()
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")
    ck.verify(x + y, {x: tvm_tirx.sym.IntervalSet(0, 10)}, (y, 10 + y))
    ck.verify(x + y, {x: tvm_tirx.sym.IntervalSet(0, 10), y: tvm_tirx.sym.IntervalSet(1, 11)}, (1, 21))
    ck.verify(x - y, {x: tvm_tirx.sym.IntervalSet(0, 10), y: tvm_tirx.sym.IntervalSet(1, 11)}, (-11, 9))


def test_mul_div():
    ck = IntSetChecker()
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")

    tdiv = tvm_tirx.tirx.truncdiv
    ck.constraints.append(tvm_tirx.sym.PredicateConstraint(y >= 1))
    ck.constraints.append(tvm_tirx.sym.PredicateConstraint(y <= 100))
    ck.analyzer.sync_constraint_context(ck.constraints)
    ck.verify(x * y, {x: tvm_tirx.sym.IntervalSet(0, 10)}, (0, 10 * y))
    ck.verify(x * 2, {x: tvm_tirx.sym.IntervalSet(1, 10)}, (2, 20))
    ck.verify(x * -2, {x: tvm_tirx.sym.IntervalSet(1, 10)}, (-20, -2))

    ck.verify(tdiv(x, y), {x: tvm_tirx.sym.IntervalSet(0, 10)}, (0, tdiv(10, y)))
    ck.verify(tdiv(x, 2), {x: tvm_tirx.sym.IntervalSet(1, 10)}, (0, 5))

    fld = tvm_tirx.tirx.floordiv
    ck.verify(fld(x, y), {x: tvm_tirx.sym.IntervalSet(0, 10)}, (0, fld(10, y)))
    ck.verify(fld(x, 2), {x: tvm_tirx.sym.IntervalSet(-1, 10)}, (-1, 5))


def test_mod():
    ck = IntSetChecker()
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")
    tmod = tvm_tirx.tirx.truncmod
    ck.constraints.append(tvm_tirx.sym.PredicateConstraint(y >= 1))
    ck.constraints.append(tvm_tirx.sym.PredicateConstraint(y <= 100))
    ck.analyzer.sync_constraint_context(ck.constraints)
    ck.verify(tmod(x, y), {x: tvm_tirx.sym.IntervalSet(0, 10)}, (0, y - 1))
    ck.verify(tmod(x, 10), {x: tvm_tirx.sym.IntervalSet(1, 10)}, (0, 9))

    flm = tvm_tirx.tirx.floormod
    ck.verify(flm(x, 10), {x: tvm_tirx.sym.IntervalSet(-10, 10)}, (0, 9))
    ck.verify(flm(x, 10), {x: tvm_tirx.sym.IntervalSet(3, 5)}, (3, 5))
    ck.verify(flm(x, 10), {x: tvm_tirx.sym.IntervalSet(13, 15)}, (3, 5))
    ck.verify(flm(x, 10), {x: tvm_tirx.sym.IntervalSet(3, 15)}, (0, 9))
    ck.verify(flm(x, 10), {x: tvm_tirx.sym.IntervalSet(3, 11)}, (0, 9))
    ck.verify(flm(x, 10), {x: tvm_tirx.sym.IntervalSet(1, 21)}, (0, 9))

    fld = tvm_tirx.tirx.floordiv
    z = tvm_tirx.tirx.Var("z", "int32")
    ck.constraints.append(tvm_tirx.sym.RangeConstraint(x, tvm_tirx.ir.Range.from_min_extent(0, 3)))
    ck.analyzer.sync_constraint_context(ck.constraints)
    ck.verify(
        flm(y, 8),
        {y: tvm_tirx.sym.IntervalSet(z * 8 + x * 4, z * 8 + x * 4 + 3)},
        (
            z * 8 + x * 4 - 8 * fld(z * 8 + x * 4, 8),
            z * 8 + x * 4 + 3 - 8 * fld(z * 8 + x * 4, 8),
        ),
    )
    ck1 = IntSetChecker()
    ck1.constraints.append(tvm_tirx.sym.RangeConstraint(x, tvm_tirx.ir.Range.from_min_extent(0, 2)))
    ck1.analyzer.sync_constraint_context(ck1.constraints)
    ck1.verify(
        flm(y, 8),
        {y: tvm_tirx.sym.IntervalSet(z * 8 + x * 4, z * 8 + x * 4 + 3)},
        (x * 4, x * 4 + 3),
    )


def test_max_min():
    ck = IntSetChecker()
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")
    ck.verify(tvm_tirx.tirx.max(x, x + 1), {x: tvm_tirx.sym.IntervalSet(0, 10)}, (1, 11))
    ck.verify(tvm_tirx.tirx.min(x - 1, x + 1), {x: tvm_tirx.sym.IntervalSet(0, 10)}, (-1, 9))
    ck.verify(tvm_tirx.tirx.min(x, y), {}, (tvm_tirx.tirx.min(x, y), tvm_tirx.tirx.min(x, y)))
    ck.verify(tvm_tirx.tirx.max(x, y), {}, (tvm_tirx.tirx.max(x, y), tvm_tirx.tirx.max(x, y)))


def test_select():
    ck = IntSetChecker()
    x = tvm_tirx.tirx.Var("x", "int32")
    ck.verify(tvm_tirx.tirx.Select(x > 0, x - 1, x + 1), {x: tvm_tirx.sym.IntervalSet(0, 10)}, (-1, 11))


def test_float_subexpressions():
    analyzer = Analyzer()
    i = tirx.Var("i", "int32")
    scale = tirx.Var("scale", "float32")
    coordinate = tirx.Cast("float32", i) * scale
    domain = {i: tvm_tirx.sym.IntervalSet(0, 4)}
    for expr in [
        tvm_tirx.ir.FloatImm("float32", 3.5),
        scale,
        tirx.Cast("float32", i),
        coordinate,
        tirx.call_pure_extern("returns_float", ty="float32"),
    ]:
        assert analyzer.int_set(expr, domain).is_everything()
        assert analyzer.int_set(tirx.Cast("int64", expr), domain).is_everything()

    context = tvm_tirx.sym.ConstraintContext()
    context.append(tvm_tirx.sym.RangeConstraint(i, tvm_tirx.ir.Range(0, 5)))
    value = tirx.Var("coordinate", "float32")
    context.append(tvm_tirx.sym.BindingConstraint(value, coordinate))
    analyzer.sync_constraint_context(context)
    assert analyzer.int_set(value).is_everything()


def check_region_bound(expect_region, var_dom, mode, predicate=None):
    """Helper to check region bound estimation.

    Parameters
    ----------
    expect_region: dict
        The keys are of form (begin, end) or Expr as a single point. The values are
        expected estimated region or region dict on different bindings.

    var_dom: dict
        Map var to iteration domain range.

    mode: str
        Specify "lowerbound", "upperbound" or else use strict bound estimation.

    predicate: Expr
        Extra predicate, defaults to True.
    """
    if predicate is None:
        predicate = tvm_tirx.ir.IntImm("bool", 1)
    region = []
    expect = []
    for k, v in expect_region.items():
        if not isinstance(k, tuple | list):
            k = (k, k + 1)
        region.append(tvm_tirx.ir.Range.from_min_extent(k[0], Analyzer().simplify(k[1] - k[0])))
        expect.append(v)
    if mode == "lowerbound":
        result = tvm_tirx.sym.estimate_region_lower_bound(region=region, var_dom=var_dom, predicate=predicate)
    elif mode == "upperbound":
        result = tvm_tirx.sym.estimate_region_upper_bound(region=region, var_dom=var_dom, predicate=predicate)
    else:
        result = tvm_tirx.sym.estimate_region_strict_bound(region=region, var_dom=var_dom, predicate=predicate)
    if result is None:
        assert all([_ is None for _ in expect])
        return
    assert len(result) == len(expect)
    for intset, expect_desc in zip(result, expect):
        if isinstance(expect_desc, dict):
            # check range on different free var bindings
            for binding in expect_desc:
                analyzer = Analyzer()
                analyzer_context = tvm_tirx.sym.ConstraintContext()
                for k, v in binding:
                    analyzer_context.append(tvm_tirx.sym.BindingConstraint(k, v))
                    analyzer.sync_constraint_context(analyzer_context)
                expect_begin, expect_end = expect_desc[binding]
                result_begin = analyzer.simplify(intset.min_value, 3)
                result_end = analyzer.simplify(intset.max_value + 1, 3)
                assert analyzer.can_prove_equal(result_begin - expect_begin, 0), f"{result_begin} vs {expect_begin}"
                assert analyzer.can_prove_equal(result_end - expect_end, 0), f"{result_end} vs {expect_end}"
        else:
            # check range
            expect_begin, expect_end = expect_desc
            analyzer = Analyzer()
            analyzer_context = tvm_tirx.sym.ConstraintContext()
            assert analyzer.can_prove_equal(intset.min_value - expect_begin, 0), f"{intset.min_value} vs {expect_begin}"
            assert analyzer.can_prove_equal(intset.max_value - expect_end + 1, 0), f"{intset.max_value} vs {expect_end - 1}"


def test_region_bound_not_independent():
    # (i, i+2) and (i+2, i+4) are dependent, this the lowerbound is not available
    i = tvm_tirx.tirx.Var("i", "int32")
    var_dom = {
        i: tvm_tirx.ir.Range(begin=0, end=64),
    }
    check_region_bound({(i, i + 2): None, (i + 2, i + 4): None}, var_dom, mode="lowerbound")
    check_region_bound({(i, i + 2): (0, 65), (i + 2, i + 4): (2, 67)}, var_dom, mode="upperbound")

    # when only a subset of access indices are affine
    i, j, k = (
        tvm_tirx.tirx.Var("i", "int32"),
        tvm_tirx.tirx.Var("j", "int32"),
        tvm_tirx.tirx.Var("k", "int32"),
    )
    var_dom = {
        i: tvm_tirx.ir.Range(begin=0, end=16),
        j: tvm_tirx.ir.Range(begin=0, end=16),
        k: tvm_tirx.ir.Range(begin=0, end=16),
    }
    check_region_bound(
        {i // 4: None, j * 4 + i % 4: None, tirx.truncdiv(k, 2): None},
        var_dom,
        predicate=j * 4 + i % 4 > 3,
        mode="lowerbound",
    )
    check_region_bound(
        {i // 4: (0, 4), j * 4 + i % 4: (4, 64), tirx.truncdiv(k, 2): (0, 8)},
        var_dom,
        predicate=j * 4 + i % 4 > 3,
        mode="upperbound",
    )


def test_region_bound_stride_too_wide():
    i = tvm_tirx.tirx.Var("i", "int32")
    var_dom = {i: tvm_tirx.ir.Range(begin=0, end=64)}
    check_region_bound({(i * 4, i * 4 + 2): None}, var_dom, mode="lowerbound")
    check_region_bound({(i * 4, i * 4 + 2): (0, 254)}, var_dom, mode="upperbound")


def test_region_bound_small_stride():
    i = tvm_tirx.tirx.Var("i", "int32")
    var_dom = {
        i: tvm_tirx.ir.Range(begin=0, end=64),
    }
    check_region_bound({(i * 4, i * 4 + 8): (0, 260)}, var_dom, mode="lowerbound")


def test_region_lower_bound_split_predicate():
    x_o = tvm_tirx.tirx.Var("xo", "int32")
    x_i = tvm_tirx.tirx.Var("xi", "int32")
    x = x_o * 4 + x_i
    var_dom = {
        x_o: tvm_tirx.ir.Range(begin=0, end=16),
        x_i: tvm_tirx.ir.Range(begin=0, end=4),
    }
    check_region_bound({(x * 4, x * 4 + 8): (0, 256)}, var_dom, predicate=x < 63, mode="lowerbound")

    check_region_bound(
        {(x * 4, x * 4 + 8): (0, 256), (x * 3, x * 3 + 5): (0, 191)},
        var_dom,
        predicate=x < 63,
        mode="upperbound",
    )


def test_region_lower_bound_multiple_variables():
    div = tvm_tirx.tirx.floordiv
    mod = tvm_tirx.tirx.floormod
    x = tvm_tirx.tirx.Var("x", "int32")
    wid = tvm_tirx.tirx.Var("wid", "int32")
    i = div(x, 16)
    j = div(mod(x, 16), 4) * 8 + mod(x, 4) + div(wid, 32) * 4
    k = wid % 32
    var_dom = {
        x: tvm_tirx.ir.Range(begin=0, end=32),
        wid: tvm_tirx.ir.Range(begin=0, end=64),
    }
    check_region_bound({i: (0, 2), j: (0, 32), k: (0, 32)}, var_dom, mode="lowerbound")


def test_region_lower_bound_negative_scale():
    i = tvm_tirx.tirx.Var("i", "int32")
    j = tvm_tirx.tirx.Var("j", "int32")
    var_dom = {
        i: tvm_tirx.ir.Range(begin=0, end=4),
        j: tvm_tirx.ir.Range(begin=0, end=4),
    }
    check_region_bound({(1 - i, 5 - i): (-2, 5), (20 - j * 4, 36 - j * 4): (8, 36)}, var_dom, mode="lowerbound")


def test_region_lower_bound_for_non_perfect_tile():
    h1 = tvm_tirx.tirx.Var("h1", "int32")
    h2 = tvm_tirx.tirx.Var("h2", "int32")
    h3 = tvm_tirx.tirx.Var("h3", "int32")

    # non-uniform tiling, single inner variable
    var_dom = {
        h2: tvm_tirx.ir.Range(begin=0, end=10),
    }
    check_region_bound(
        {
            h3 * 8 + h2: {
                (): (
                    tvm_tirx.tirx.max(h3 * 8, 1),
                    tvm_tirx.tirx.min(0, h3 * 8 - 214) + 224,
                ),
                ((h3, 0),): (1, 10),  # h3 == 0: region is [1, 10)
                ((h3, 10),): (h3 * 8, h3 * 8 + 10),  # 0 < h3 <= 26: region is [h3 * 8, h3 * 8 + 10)
                ((h3, 27),): (h3 * 8, 224),  # h3 > 26: region is [h3 * 8, 224)
            }
        },
        var_dom,
        predicate=tvm_tirx.tirx.all(h3 * 8 + h2 >= 1, h3 * 8 + h2 < 224),
        mode="lowerbound",
    )

    # non-uniform tiling, two inner variables
    var_dom = {
        h1: tvm_tirx.ir.Range(begin=0, end=5),
        h2: tvm_tirx.ir.Range(begin=0, end=2),
    }
    check_region_bound(
        {
            h3 * 8 + h2 * 5 + h1: {
                (): (
                    tvm_tirx.tirx.max(h3 * 8, 1),
                    tvm_tirx.tirx.min(0, h3 * 8 - 214) + 224,
                ),
                ((h3, 0),): (1, 10),
                ((h3, 10),): (h3 * 8, h3 * 8 + 10),
                ((h3, 27),): (h3 * 8, 224),
            }
        },
        var_dom,
        predicate=tvm_tirx.tirx.all(h3 * 8 + h2 * 5 + h1 >= 1, h3 * 8 + h2 * 5 + h1 < 224),
        mode="lowerbound",
    )

    # lowerbound should fail on incompatible predicates
    check_region_bound(
        {h3 * 8 + h2 * 5 + h1: None},
        var_dom,
        predicate=tvm_tirx.tirx.all(h3 * 8 + h2 * 5 + h1 >= 1, h3 * 8 + h1 * 2 + h2 < 224),
        mode="lowerbound",
    )
    check_region_bound(
        {h3 * 8 + h2 * 5 + h1: (h3 * 8, h3 * 8 + 10)},
        var_dom,
        predicate=tvm_tirx.tirx.all(h3 * 8 + h2 * 5 + h1 >= 1, h3 * 8 + h1 * 2 + h2 < 224),
        mode="upperbound",
    )


def test_region_lower_bound_unfusable():
    var_dom = {
        tvm_tirx.tirx.Var("i", "int32"): tvm_tirx.ir.Range(8),
        tvm_tirx.tirx.Var("j", "int32"): tvm_tirx.ir.Range(4),
    }
    i, j = var_dom
    check_region_bound({(i + j) // 2: (0, 6)}, var_dom, mode="lowerbound")


def test_union_lower_bound():
    neg_inf = tvm_tirx.sym.int_set.neg_inf()
    pos_inf = tvm_tirx.sym.int_set.pos_inf()
    set_0 = tvm_tirx.sym.IntervalSet(min_value=neg_inf, max_value=0)
    set_1 = tvm_tirx.sym.IntervalSet(min_value=1, max_value=pos_inf)
    result = tvm_tirx.sym.int_set.union_lower_bound([set_0, set_1])
    assert result.min_value.same_as(neg_inf)
    assert result.max_value.same_as(pos_inf)
    set_2 = tvm_tirx.sym.IntervalSet(min_value=pos_inf, max_value=neg_inf)
    result = tvm_tirx.sym.int_set.union_lower_bound([set_0, set_1, set_2])
    assert result.min_value.same_as(neg_inf)
    assert result.max_value.same_as(pos_inf)


def test_modular_set():
    ck = IntSetChecker()
    x = tvm_tirx.tirx.Var("x", "int32")
    y = tvm_tirx.tirx.Var("y", "int32")
    expr = (x * 2048 + y * 16) % 7168
    ck.verify(expr, {x: tvm_tirx.sym.IntervalSet(0, 128), y: tvm_tirx.sym.IntervalSet(0, 3584)}, (0, 7152))


def test_relax_deep_variable_dependency_chain():
    """Regression test for exponential variable-relaxation blowup.

    When a variable's interval bound references another variable that is also in
    the domain map, the evaluator relaxes it transitively. A diamond-shaped
    chain -- where each variable's bound references the next one in *both* its
    min and its max -- used to be re-expanded along every path, costing
    O(2^depth) and hanging indefinitely. The relaxation is now memoized per
    variable, so this completes in linear time.
    """
    ck = IntSetChecker()
    n = 64  # 2^64 expansions without memoization; trivially fast with it.
    xs = [tvm_tirx.tirx.Var(f"x{i}", "int32") for i in range(n + 1)]
    dmap = {xs[i]: tvm_tirx.sym.IntervalSet(xs[i + 1] - 1, xs[i + 1] + 1) for i in range(n)}
    dmap[xs[n]] = tvm_tirx.sym.IntervalSet(0, 100)
    # x0 relaxes through the whole chain: [0 - n, 100 + n].
    ck.verify(xs[0], dmap, (-n, 100 + n))


def test_relax_cyclic_variable_dependency():
    """A cyclic variable dependency must terminate (and stay symbolic)."""
    ana = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", "int32")
    y = tvm_tirx.tirx.Var("y", "int32")
    # x depends on y and y depends on x: relaxation must not loop forever.
    dmap = {x: tvm_tirx.sym.IntervalSet(y, y), y: tvm_tirx.sym.IntervalSet(x, x)}
    res = ana.int_set(x, dmap)
    assert res is not None


def test_estimate_region_accepts_external_analyzer():
    i = tvm_tirx.tirx.Var("i", "int32")
    tile = tvm_tirx.tirx.Var("tile", "int32")
    region = [tvm_tirx.ir.Range.from_min_extent(i % tile, 1)]
    dom = {i: tvm_tirx.ir.Range(0, 16)}

    # Without knowing `tile`, the affine detection fails for exact bounds.
    assert tvm_tirx.sym.estimate_region_lower_bound(region, dom, True) is None
    assert tvm_tirx.sym.estimate_region_strict_bound(region, dom, True) is None
    upper_without_analyzer = tvm_tirx.sym.estimate_region_upper_bound(region, dom, True)

    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()
    analyzer_context.append(tvm_tirx.sym.BindingConstraint(tile, tvm_tirx.tirx.const(4, "int32")))
    analyzer.sync_constraint_context(analyzer_context)
    # The external binding lets the affine detection succeed.
    for estimate_region in [
        tvm_tirx.sym.estimate_region_lower_bound,
        tvm_tirx.sym.estimate_region_strict_bound,
        tvm_tirx.sym.estimate_region_upper_bound,
    ]:
        result = estimate_region(region, dom, True, analyzer=analyzer)
        assert result is not None
        assert analyzer.can_prove_equal(result[0].min_value, 0)
        assert analyzer.can_prove_equal(result[0].max_value, 3)

    # The upper-bound fallback without analyzer is safe but much wider.
    assert not analyzer.can_prove_equal(upper_without_analyzer[0].min_value, 0)


def test_if_then_else():
    ck = IntSetChecker()
    x = tvm_tirx.tirx.Var("x", "int32")
    n = tvm_tirx.tirx.Var("n", "int32")
    ck.verify(
        tvm_tirx.tirx.if_then_else(x > 0, x - 1, x + 1),
        {x: tvm_tirx.sym.IntervalSet(0, 10)},
        (0, 9),
    )
    # Unreachable branch must not widen or fail.
    ck.verify(
        tvm_tirx.tirx.if_then_else(x > 20, 100, x),
        {x: tvm_tirx.sym.IntervalSet(0, 10)},
        (0, 10),
    )
    ext = tvm_tirx.tirx.if_then_else(n > 0, tvm_tirx.tirx.floordiv(tvm_tirx.tirx.min(n, 24) - 1, 16) * 16 + 16, 0)
    res = ck.analyzer.int_set(ext, {})
    assert not res.min_value.same_as(tvm_tirx.sym.int_set.neg_inf())
    assert not res.max_value.same_as(tvm_tirx.sym.int_set.pos_inf())
    assert ck.analyzer.can_prove(res.max_value <= 32)
    ck.verify(ext, {n: tvm_tirx.sym.IntervalSet(0, 100)}, (0, 32))

    fa = tvm_tirx.tirx.Var("fa", "float32")
    fb = tvm_tirx.tirx.Var("fb", "float32")
    assert ck.analyzer.int_set(tvm_tirx.tirx.if_then_else(x > 0, fa, fb), {x: tvm_tirx.sym.IntervalSet(0, 10)}).is_everything()

    # Unreachable false branches (via dom_map, ConstraintContext, RangeConstraint) and
    # folded multi-variable conditions must prune without widening.
    ck.verify(
        tvm_tirx.tirx.if_then_else(n > 0, n, 1000),
        {n: tvm_tirx.sym.IntervalSet(1, 16)},
        (1, 16),
    )
    x2 = tvm_tirx.tirx.Var("x2", "int32")
    y2 = tvm_tirx.tirx.Var("y2", "int32")
    ck.verify(
        tvm_tirx.tirx.if_then_else(x2 + y2 > 20, 999, x2),
        {x2: tvm_tirx.sym.IntervalSet(0, 5), y2: tvm_tirx.sym.IntervalSet(0, 5)},
        (0, 5),
    )

    ana_ctx = tvm_tirx.sym.Analyzer()
    ctx = tvm_tirx.sym.ConstraintContext()
    ctx.append(tvm_tirx.sym.PredicateConstraint(n >= 1))
    ctx.append(tvm_tirx.sym.PredicateConstraint(n <= 16))
    ana_ctx.sync_constraint_context(ctx)
    res_n = ana_ctx.int_set(tvm_tirx.tirx.if_then_else(n > 0, n, 1000), {n: tvm_tirx.sym.IntervalSet(1, 16)})
    assert ana_ctx.can_prove_equal(res_n.min_value, 1)
    assert ana_ctx.can_prove_equal(res_n.max_value, 16)
    res_n_nodom = ana_ctx.int_set(tvm_tirx.tirx.if_then_else(n > 0, n, 1000))
    assert ana_ctx.can_prove_equal(res_n_nodom.min_value, n)
    assert ana_ctx.can_prove_equal(res_n_nodom.max_value, n)

    i = tvm_tirx.tirx.Var("i", "int32")
    ctx_range = tvm_tirx.sym.ConstraintContext()
    ctx_range.append(tvm_tirx.sym.RangeConstraint(i, tvm_tirx.ir.Range(1, 17)))
    ana_ctx.sync_constraint_context(ctx_range)
    res_i = ana_ctx.int_set(tvm_tirx.tirx.if_then_else(i > 0, i, 1000), {i: tvm_tirx.sym.IntervalSet(1, 16)})
    assert ana_ctx.can_prove_equal(res_i.min_value, 1)
    assert ana_ctx.can_prove_equal(res_i.max_value, 16)

    ctx_multi = tvm_tirx.sym.ConstraintContext()
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(x2 >= 0))
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(x2 <= 5))
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(y2 >= 0))
    ctx_multi.append(tvm_tirx.sym.PredicateConstraint(y2 <= 5))
    ana_ctx.sync_constraint_context(ctx_multi)
    res_le = ana_ctx.int_set(
        tvm_tirx.tirx.if_then_else(x2 <= 10, x2 * 2, -999),
        {x2: tvm_tirx.sym.IntervalSet(0, 5)},
    )
    assert ana_ctx.can_prove_equal(res_le.min_value, 0)
    assert ana_ctx.can_prove_equal(res_le.max_value, 10)
    res_sum = ana_ctx.int_set(
        tvm_tirx.tirx.if_then_else(x2 + y2 > 20, 999, x2),
        {x2: tvm_tirx.sym.IntervalSet(0, 5), y2: tvm_tirx.sym.IntervalSet(0, 5)},
    )
    assert ana_ctx.can_prove_equal(res_sum.min_value, 0)
    assert ana_ctx.can_prove_equal(res_sum.max_value, 5)


def test_if_then_else_soundness_and_pruning():
    ck = IntSetChecker()
    u32 = tvm_tirx.tirx.Var("u32", "uint32")
    u8 = tvm_tirx.tirx.Var("u8", "uint8")
    x = tvm_tirx.tirx.Var("x", "int32")
    n = tvm_tirx.tirx.Var("n", "int32")
    m = tvm_tirx.tirx.Var("m", "int32")

    # 1. Unsigned addition wraparound must not falsely prune reachable true branch.
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            u32 + tvm_tirx.ir.IntImm("uint32", 50) < tvm_tirx.ir.IntImm("uint32", 100),
            100,
            -100,
        ),
        {
            u32: tvm_tirx.sym.IntervalSet(
                tvm_tirx.ir.IntImm("uint32", 4294967196),
                tvm_tirx.ir.IntImm("uint32", 4294967295),
            )
        },
        (-100, 100),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            u8 + tvm_tirx.ir.IntImm("uint8", 100) < tvm_tirx.ir.IntImm("uint8", 150),
            100,
            -100,
        ),
        {
            u8: tvm_tirx.sym.IntervalSet(
                tvm_tirx.ir.IntImm("uint8", 150),
                tvm_tirx.ir.IntImm("uint8", 220),
            )
        },
        (-100, 100),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Cast("int64", u32 + tvm_tirx.ir.IntImm("uint32", 50)) < tvm_tirx.ir.IntImm("int64", 100),
            100,
            -100,
        ),
        {
            u32: tvm_tirx.sym.IntervalSet(
                tvm_tirx.ir.IntImm("uint32", 4294967196),
                tvm_tirx.ir.IntImm("uint32", 4294967295),
            )
        },
        (-100, 100),
    )

    # 2. Unsigned subtraction wraparound must not falsely prune reachable true branch.
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            u32 - tvm_tirx.ir.IntImm("uint32", 4294967250) > tvm_tirx.ir.IntImm("uint32", 100),
            100,
            -100,
        ),
        {
            u32: tvm_tirx.sym.IntervalSet(
                tvm_tirx.ir.IntImm("uint32", 4294967200),
                tvm_tirx.ir.IntImm("uint32", 4294967280),
            )
        },
        (-100, 100),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            u8 - tvm_tirx.ir.IntImm("uint8", 200) > tvm_tirx.ir.IntImm("uint8", 100),
            100,
            -100,
        ),
        {
            u8: tvm_tirx.sym.IntervalSet(
                tvm_tirx.ir.IntImm("uint8", 150),
                tvm_tirx.ir.IntImm("uint8", 220),
            )
        },
        (-100, 100),
    )

    # 3. Sign-changing and narrowing casts must not falsely prune reachable branches.
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Cast("uint8", x) >= tvm_tirx.ir.IntImm("uint8", 200),
            100,
            -100,
        ),
        {x: tvm_tirx.sym.IntervalSet(-5, 5)},
        (-100, 100),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Cast("int32", tvm_tirx.tirx.Cast("uint8", x)) >= 200,
            100,
            -100,
        ),
        {x: tvm_tirx.sym.IntervalSet(-5, 5)},
        (-100, 100),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Cast("int8", x) < tvm_tirx.ir.IntImm("int8", 0),
            100,
            -100,
        ),
        {x: tvm_tirx.sym.IntervalSet(0, 200)},
        (-100, 100),
    )

    # 4. Negative-dividend truncmod must not falsely prune reachable branch.
    ck.verify(
        tvm_tirx.tirx.if_then_else(tvm_tirx.tirx.truncmod(x, 4) < 0, 100, -100),
        {x: tvm_tirx.sym.IntervalSet(-5, 5)},
        (-100, 100),
    )

    # 5. dom_map-only pruning still works for sound integer comparisons.
    x2 = tvm_tirx.tirx.Var("x2", "int32")
    y2 = tvm_tirx.tirx.Var("y2", "int32")
    ck.verify(
        tvm_tirx.tirx.if_then_else(x2 + y2 > 20, 999, x2),
        {x2: tvm_tirx.sym.IntervalSet(0, 5), y2: tvm_tirx.sym.IntervalSet(0, 5)},
        (0, 5),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(n > 0, n, 1000),
        {n: tvm_tirx.sym.IntervalSet(1, 16)},
        (1, 16),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(n * m < 0, 999, n),
        {n: tvm_tirx.sym.IntervalSet(1, 16), m: tvm_tirx.sym.IntervalSet(1, 16)},
        (1, 16),
    )
    ck.verify(
        tvm_tirx.tirx.if_then_else(n == m, 999, n),
        {n: tvm_tirx.sym.IntervalSet(0, 5), m: tvm_tirx.sym.IntervalSet(10, 15)},
        (0, 5),
    )

    # 6. uint64 bounds above INT64_MAX must not treat pos_inf sentinel as < uint64 bound.
    u64 = tvm_tirx.tirx.Var("u64", "uint64")
    res_u64 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(u64 > tvm_tirx.ir.IntImm("uint64", (1 << 63) + 5), 100, -100),
        {
            u64: tvm_tirx.sym.IntervalSet(
                tvm_tirx.ir.IntImm("uint64", (1 << 63) + 10),
                tvm_tirx.ir.IntImm("uint64", (1 << 63) + 20),
            )
        },
    )
    assert int(ck.analyzer.simplify(res_u64.max_value)) == 100

    # 7. Reviewer r3 Probes (1b, 3, 4b, 7) and Challenger r3 Fuzzer Hits
    # (REPRO 1, REPRO 4, #484, #300, #301, #603, #1602, #542, #846, #435, #511, #529, #1641).
    xu = tvm_tirx.tirx.Var("xu", "uint32")
    # Probe 1b: bounded u32 wraparound in DetectIntSetBoundInfo must not prune true branch.
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            xu > u32 + tvm_tirx.ir.IntImm("uint32", 50),
            tvm_tirx.ir.IntImm("uint32", 100),
            tvm_tirx.ir.IntImm("uint32", 0),
        ),
        {
            xu: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 10), tvm_tirx.ir.IntImm("uint32", 20)),
            u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 4294967196), tvm_tirx.ir.IntImm("uint32", 4294967295)),
        },
        (0, 100),
    )
    # Probe 7: unbound u32 wraparound in DetectIntSetBoundInfo must not prune true branch.
    ck.verify(
        tvm_tirx.tirx.if_then_else(
            xu > u32 + tvm_tirx.ir.IntImm("uint32", 50),
            tvm_tirx.ir.IntImm("uint32", 100),
            tvm_tirx.ir.IntImm("uint32", 0),
        ),
        {xu: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 10), tvm_tirx.ir.IntImm("uint32", 20))},
        (0, 100),
    )

    # Probe 3: ConstraintContext + Cast("int32", Cast("uint8", x)) >= 200
    an_p3 = tvm_tirx.sym.Analyzer()
    ctx_p3 = tvm_tirx.sym.ConstraintContext()
    ctx_p3.append(tvm_tirx.sym.PredicateConstraint(x >= -5))
    ctx_p3.append(tvm_tirx.sym.PredicateConstraint(x <= 5))
    an_p3.sync_constraint_context(ctx_p3)
    res_p3 = an_p3.int_set(
        tvm_tirx.tirx.if_then_else(tvm_tirx.tirx.Cast("int32", tvm_tirx.tirx.Cast("uint8", x)) >= 200, 100, -100),
        {x: tvm_tirx.sym.IntervalSet(-5, 5)},
    )
    assert int(res_p3.min_value) == -100 and int(res_p3.max_value) == 100

    # Probe 4b: ConstraintContext + Cast("int64", u32 + 50) < 100
    an_p4 = tvm_tirx.sym.Analyzer()
    ctx_p4 = tvm_tirx.sym.ConstraintContext()
    ctx_p4.append(tvm_tirx.sym.PredicateConstraint(u32 >= tvm_tirx.ir.IntImm("uint32", 4294967196)))
    ctx_p4.append(tvm_tirx.sym.PredicateConstraint(u32 <= tvm_tirx.ir.IntImm("uint32", 4294967295)))
    an_p4.sync_constraint_context(ctx_p4)
    res_p4 = an_p4.int_set(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Cast("int64", u32 + tvm_tirx.ir.IntImm("uint32", 50)) < tvm_tirx.ir.IntImm("int64", 100),
            100,
            -100,
        ),
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 4294967196), tvm_tirx.ir.IntImm("uint32", 4294967295))},
    )
    assert int(res_p4.min_value) == -100 and int(res_p4.max_value) == 100

    # REPRO 1 & REPRO 4: Cast("int32", uint32(0xFFFFFFFF)) < 0
    repro1 = tvm_tirx.tirx.if_then_else(tvm_tirx.tirx.Cast("int32", u32) < 0, 100, -100)
    res_r1 = ck.analyzer.int_set(
        repro1,
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 0xFFFFFFFF), tvm_tirx.ir.IntImm("uint32", 0xFFFFFFFF))},
    )
    assert int(ck.analyzer.simplify(res_r1.max_value)) == 100
    res_r4 = ck.analyzer.int_set(repro1, {x: tvm_tirx.sym.IntervalSet(0, 5)})
    assert int(ck.analyzer.simplify(res_r4.max_value)) == 100

    # Hit #484: int8 <= Cast("int8", uint32)
    v2_i8 = tvm_tirx.tirx.Var("v2_int8", "int8")
    ck.verify(
        tvm_tirx.tirx.if_then_else(v2_i8 <= tvm_tirx.tirx.Cast("int8", u32), 100, -100),
        {
            u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 4294967196), tvm_tirx.ir.IntImm("uint32", 4294967268)),
            v2_i8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("int8", -128), tvm_tirx.ir.IntImm("int8", -97)),
        },
        (-100, 100),
    )

    # Hit #300: u32 >= Cast("uint32", floordiv(Cast("int64", u32), -1))
    res_300 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(
            u32
            >= tvm_tirx.tirx.Cast(
                "uint32",
                tvm_tirx.tirx.floordiv(tvm_tirx.tirx.Cast("int64", u32), tvm_tirx.ir.IntImm("int64", -1)),
            ),
            100,
            -100,
        ),
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 1), tvm_tirx.ir.IntImm("uint32", 70))},
    )
    assert int(res_300.min_value) == -100

    # Hit #301: -1 <= (truncdiv(Cast("int32", u32), 2) & -1)
    res_301 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else((tvm_tirx.tirx.truncdiv(tvm_tirx.tirx.Cast("int32", u32), 2) & -1) >= -1, 100, -100),
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 4294967286), tvm_tirx.ir.IntImm("uint32", 4294967291))},
    )
    assert int(res_301.min_value) == -100

    # Hit #603: must NOT return Empty() on non-empty domain
    v0_u8 = tvm_tirx.tirx.Var("v0_u8", "uint8")
    v2_u8 = tvm_tirx.tirx.Var("v2_u8", "uint8")
    res_603 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Not(tvm_tirx.tirx.Not((tvm_tirx.tirx.truncdiv(v2_u8, v2_u8) | tvm_tirx.ir.IntImm("uint8", 250)) < v0_u8)),
            100,
            -100,
        ),
        {
            v0_u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 150), tvm_tirx.ir.IntImm("uint8", 180)),
            v2_u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 240), tvm_tirx.ir.IntImm("uint8", 247)),
        },
    )
    assert not res_603.is_nothing() and int(res_603.min_value) == -100

    # Hits #1602, #542, #846, #435, #511, #529, #1641
    res_1602 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(u8 > (u8 | tvm_tirx.ir.IntImm("uint8", 150)), 100, -100),
        {u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 1), tvm_tirx.ir.IntImm("uint8", 247))},
    )
    assert int(res_1602.min_value) == -100

    res_542 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(u8 > (tvm_tirx.ir.IntImm("uint8", 2) - tvm_tirx.ir.IntImm("uint8", 50)), 100, -100),
        {u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 1), tvm_tirx.ir.IntImm("uint8", 2))},
    )
    assert int(res_542.min_value) == -100

    res_846 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else((tvm_tirx.ir.IntImm("uint32", 0) - u32) >= u32, 100, -100),
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 1), tvm_tirx.ir.IntImm("uint32", 54))},
    )
    assert int(res_846.max_value) == 100

    ck.verify(
        tvm_tirx.tirx.if_then_else(
            (u32 | (tvm_tirx.ir.IntImm("uint32", 100) ^ tvm_tirx.ir.IntImm("uint32", 0))) != u32,
            100,
            -100,
        ),
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 4294967286), tvm_tirx.ir.IntImm("uint32", 4294967290))},
        (-100, 100),
    )

    res_511 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Not(
                (tvm_tirx.ir.IntImm("uint8", 2) & tvm_tirx.ir.IntImm("uint8", 50)) - tvm_tirx.ir.IntImm("uint8", 200) < v0_u8
            ),
            100,
            -100,
        ),
        {v0_u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 1), tvm_tirx.ir.IntImm("uint8", 177))},
    )
    assert int(res_511.max_value) == 100

    res_529 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(
            ((tvm_tirx.ir.IntImm("uint8", 2) * tvm_tirx.ir.IntImm("uint8", 200)) | (v0_u8 >> tvm_tirx.ir.IntImm("uint8", 0))) == v0_u8,
            100,
            -100,
        ),
        {v0_u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 240), tvm_tirx.ir.IntImm("uint8", 249))},
    )
    assert int(res_529.max_value) == 100

    res_1641 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(
            v2_u8 <= ((u8 | v2_u8) | tvm_tirx.tirx.truncdiv(v2_u8, tvm_tirx.ir.IntImm("uint8", 150))),
            100,
            -100,
        ),
        {
            u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 150), tvm_tirx.ir.IntImm("uint8", 167)),
            v2_u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 240), tvm_tirx.ir.IntImm("uint8", 254)),
        },
    )
    assert int(res_1641.max_value) == 100

    # Negative-dividend truncmod comparison must not falsely prune via Combine<Mod>.
    y = tvm_tirx.tirx.Var("y", "int32")
    ck.verify(
        tvm_tirx.tirx.if_then_else(x > tvm_tirx.tirx.truncmod(y, 4), 100, -100),
        {x: tvm_tirx.sym.IntervalSet(-2, -1), y: tvm_tirx.sym.IntervalSet(-5, 5)},
        (-100, 100),
    )

    # Intersect inside Dispatch_(VarObj*) respects z3_default_fallback=False.
    an_noz3 = tvm_tirx.sym.Analyzer()
    an_noz3.set_z3_default_fallback(False)
    res_noz3 = an_noz3.int_set(
        tvm_tirx.tirx.if_then_else(u8 > (u8 | tvm_tirx.ir.IntImm("uint8", 150)), 100, -100),
        {u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 1), tvm_tirx.ir.IntImm("uint8", 247))},
    )
    assert int(res_noz3.min_value) == -100

    # BindingConstraint with Cast must not bypass HasPotentiallyNonMonotoneOp in eval_branch.
    an_bc = tvm_tirx.sym.Analyzer()
    ctx_bc = tvm_tirx.sym.ConstraintContext()
    ctx_bc.append(tvm_tirx.sym.BindingConstraint(x, tvm_tirx.tirx.Cast("int32", u32)))
    an_bc.sync_constraint_context(ctx_bc)
    res_bc = an_bc.int_set(
        tvm_tirx.tirx.if_then_else(x < 0, 100, -100),
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 0xFFFFFFFF), tvm_tirx.ir.IntImm("uint32", 0xFFFFFFFF))},
    )
    assert int(an_bc.simplify(res_bc.max_value)) == 100

    # Non-monotone Cast over an interval must not produce an inverted IntervalSet.
    cast_set = ck.analyzer.int_set(
        tvm_tirx.tirx.Cast("int32", u32),
        {u32: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint32", 0), tvm_tirx.ir.IntImm("uint32", (1 << 32) - 1))},
    )
    assert cast_set.is_everything()

    # #3266: eval_branch InfAwareAdd(kNegInf, kPosInf) ICHECK regression on int64 truncdiv.
    v0_i64 = tvm_tirx.tirx.Var("v0_i64", "int64")
    res_3266 = ck.analyzer.int_set(
        tvm_tirx.tirx.if_then_else(
            tvm_tirx.tirx.Select(tvm_tirx.tirx.NE(v0_i64, v0_i64), tvm_tirx.ir.IntImm("int64", 100), v0_i64)
            > tvm_tirx.tirx.truncdiv(v0_i64, tvm_tirx.ir.IntImm("int64", 2)),
            100,
            -100,
        ),
        {
            v0_i64: tvm_tirx.sym.IntervalSet(
                tvm_tirx.ir.IntImm("int64", -9223372036854775675),
                tvm_tirx.ir.IntImm("int64", -9223372036854775636),
            )
        },
    )
    assert int(res_3266.min_value) == -100 and int(res_3266.max_value) == -100

    # Combine<Mod> must preserve negative range when dividend can be negative.
    i = tvm_tirx.tirx.Var("i", "int32")
    ck.verify(
        tirx.truncmod(i - 5, 3),
        {i: tvm_tirx.sym.IntervalSet(0, 15)},
        (-2, 2),
    )
    v0 = tvm_tirx.tirx.Var("v0", "int32")
    s_neg_mod = ck.analyzer.int_set(
        v0 - tirx.truncmod(tirx.min(-2147483648, v0), 12),
        {v0: tvm_tirx.sym.IntervalSet(-99, -86)},
    )
    assert int(ck.analyzer.simplify(s_neg_mod.min_value)) <= -99
    assert int(ck.analyzer.simplify(s_neg_mod.max_value)) >= -78
    v0_64 = tvm_tirx.tirx.Var("v0_64", "int64")
    s_cast_mod = ck.analyzer.int_set(
        tirx.Cast("uint8", tirx.truncmod(v0_64, tvm_tirx.ir.IntImm("int64", 13))),
        {v0_64: tvm_tirx.sym.IntervalSet(-10, 10)},
    )
    assert s_cast_mod.is_everything()

    # Combine<{Add,Sub,Mul}> must guard kDLUInt wraparound and never emit inverted intervals.
    s_u8_sub = ck.analyzer.int_set(
        tirx.Cast("int32", u8 - tvm_tirx.ir.IntImm("uint8", 245)),
        {u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 191), tvm_tirx.ir.IntImm("uint8", 250))},
    )
    assert s_u8_sub.is_everything() or int(ck.analyzer.simplify(s_u8_sub.max_value)) >= 202
    s_u8_add = ck.analyzer.int_set(
        u8 + tvm_tirx.ir.IntImm("uint8", 100),
        {u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 150), tvm_tirx.ir.IntImm("uint8", 200))},
    )
    assert s_u8_add.is_everything()
    s_u8_mul = ck.analyzer.int_set(
        u8 * tvm_tirx.ir.IntImm("uint8", 3),
        {u8: tvm_tirx.sym.IntervalSet(tvm_tirx.ir.IntImm("uint8", 80), tvm_tirx.ir.IntImm("uint8", 100))},
    )
    assert s_u8_mul.is_everything()


if __name__ == "__main__":
    tilelang.testing.main()
