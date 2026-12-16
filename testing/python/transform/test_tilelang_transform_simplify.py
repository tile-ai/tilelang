# ruff: noqa
import tvm_tirx
import tilelang as tl
import tilelang.language as T
import tilelang.testing
from tilelang.transform import PassConfigKey

from tvm_tirx import ir, prim, tirx
from tvm_tirx.tirx.layout import Axis, Iter, TileLayout
import pytest


def bind_then(var, value, body):
    return ir.SeqStmt([ir.Bind(var, value), body])


def buffer_pair(shape=(16,)):
    return (
        tirx.Var("A", tirx.TensorType(shape, "float32")),
        tirx.Var("C", tirx.TensorType(shape, "float32")),
    )


def simplify_and_compare(before, expected, config=None):
    """Helper function to run simplify pass and compare results."""
    if config is None:
        config = {}

    full_config = {PassConfigKey.TL_SIMPLIFY.value: config}

    with tvm_tirx.transform.PassContext(config=full_config):
        after = tl.transform.Simplify()(before)

    # Compare bodies only, ignoring function name differences
    # Use map_free_vars=True to allow mapping of free variables (function parameters)
    after_func = after["main"]
    expected_func = expected["main"]
    tvm_tirx.ir.assert_structural_equal(after_func.body, expected_func.body, map_free_vars=True)
    return after


def test_stmt_simplify():
    A, C = buffer_pair()
    n = tirx.Var("n", "int32")
    i = tirx.Var("i", "int32")

    store = ir.TensorStore(A, [i], ir.TensorLoad(C, [i]))
    loop = ir.For(i, 0, n, 1, ir.ForKind.DEFAULT, ir.SeqStmt([ir.If(i < 12, ir.SeqStmt([store]), None)]))
    mod = tvm_tirx.IRModule.from_expr(tirx.Function([A, C], bind_then(n, 10, loop)))
    body = tl.transform.Simplify()(mod)["main"].body
    loop_after = next(s for s in body.seq if isinstance(s, ir.For))
    assert isinstance(loop_after.body.seq[0], ir.TensorStore)


def test_thread_extent_simplify():
    A, C = buffer_pair()
    n = tirx.Var("n", "int32")
    tx_outer = tirx.Var("tx_outer", "int32")
    tx = tirx.Var("tx", "int32")
    ty = tirx.Var("ty", "int32")
    launch_op = ir.Op.get("tirx.launch_thread")

    store = ir.TensorStore(A, [tx], ir.TensorLoad(C, [tx + ty]))
    stmt = ir.SeqStmt([ir.If(tx + ty < 12, ir.SeqStmt([store]), None)])
    stmt = ir.SeqStmt([ir.RegionStmt(launch_op, [ir.StringImm("threadIdx.y"), 1], [ty], None, stmt)])
    stmt = ir.SeqStmt([ir.RegionStmt(launch_op, [ir.StringImm("threadIdx.x"), n], [tx], None, stmt)])
    stmt = ir.SeqStmt([ir.RegionStmt(launch_op, [ir.StringImm("threadIdx.x"), n], [tx_outer], None, stmt)])
    mod = tvm_tirx.IRModule.from_expr(tirx.Function([A, C], bind_then(n, 10, stmt)))
    body = tl.transform.Simplify()(mod)["main"].body
    outer = next(s for s in body.seq if isinstance(s, ir.RegionStmt))
    assert isinstance(outer.body.seq[0].body.seq[0].body.seq[0], ir.TensorStore)


def test_dynamic_reduction_tail_guard():
    batch = tirx.Var("batch", "int32")
    i = tirx.Var("i", "int32")
    tx = tirx.Var("tx", "int32")
    source = tirx.Var("A", tirx.TensorType((batch, 192), "float32"))
    output = tirx.Var("C", tirx.TensorType((128,), "float32"))
    offset = i * 128 + tx
    store = ir.TensorStore(output, [tx], ir.TensorLoad(source, [offset // 192, offset % 192]))
    guard = ir.If(offset < batch * 192, ir.SeqStmt([store]), None)
    loop = ir.For(i, 0, (batch * 192 - 1) // 128 + 1, 1, ir.ForKind.DEFAULT, ir.SeqStmt([guard]))
    body = ir.SeqStmt([ir.RegionStmt(ir.Op.get("tirx.launch_thread"), [ir.StringImm("threadIdx.x"), 128], [tx], None, ir.SeqStmt([loop]))])
    mod = tvm_tirx.IRModule.from_expr(tirx.Function([source, output, batch], body))

    # For batch=1, i=1 and tx=64, the offset is 192 and the guard is false.
    # Incorrect modular bounds used to prove it true without a batch > 0 assume.
    simplify_and_compare(mod, mod)


def test_context_singleton_floordiv_index():
    A, C = buffer_pair((128,))
    tx = tirx.Var("tx", "int32")
    i = tirx.Var("i", "int32")
    vec = tirx.Var("vec", "int32")

    before_index = tx // 128 * 64 + i * 4 + vec - 64
    expected_index = i * 4 + vec
    before_accum_index = (tx - 128) // 128 * 64 + i
    expected_accum_index = i
    before_store = ir.TensorStore(A, [before_index], ir.const(0, "float32"))
    expected_store = ir.TensorStore(A, [expected_index], ir.const(0, "float32"))
    before_accum_store = ir.TensorStore(C, [before_accum_index], ir.const(0, "float32"))
    expected_accum_store = ir.TensorStore(C, [expected_accum_index], ir.const(0, "float32"))

    before_body = ir.For(
        i,
        0,
        32,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.For(
                    vec,
                    0,
                    4,
                    1,
                    ir.ForKind.DEFAULT,
                    ir.SeqStmt([before_store, before_accum_store]),
                )
            ]
        ),
    )
    expected_body = ir.For(
        i,
        0,
        32,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt(
            [
                ir.For(
                    vec,
                    0,
                    4,
                    1,
                    ir.ForKind.DEFAULT,
                    ir.SeqStmt([expected_store, expected_accum_store]),
                )
            ]
        ),
    )
    launch_op = ir.Op.get("tirx.launch_thread")
    before_stmt = ir.SeqStmt(
        [
            ir.RegionStmt(
                launch_op,
                [ir.StringImm("threadIdx.x"), 256],
                [tx],
                None,
                ir.SeqStmt([ir.If(tx < 128, ir.SeqStmt([ir.Evaluate(0)]), ir.SeqStmt([before_body]))]),
            )
        ]
    )
    expected_stmt = ir.SeqStmt(
        [
            ir.RegionStmt(
                launch_op,
                [ir.StringImm("threadIdx.x"), 256],
                [tx],
                None,
                ir.SeqStmt([ir.If(tx < 128, ir.SeqStmt([ir.Evaluate(0)]), ir.SeqStmt([expected_body]))]),
            )
        ]
    )

    mod_before = tvm_tirx.IRModule.from_expr(tirx.Function([A, C], before_stmt))
    mod_expected = tvm_tirx.IRModule.from_expr(tirx.Function([A, C], expected_stmt))
    simplify_and_compare(mod_before, mod_expected)


def test_if_likely():
    A, C = buffer_pair((1024,))
    n = tirx.Var("n", "int32")
    tx = tirx.Var("tx", "int32")
    ty = tirx.Var("ty", "int32")
    launch_op = ir.Op.get("tirx.launch_thread")

    idx = tx * 32 + ty
    store = ir.TensorStore(A, [tx], ir.TensorLoad(C, [idx]))
    cond = tirx.likely(idx < n)
    stmt = ir.SeqStmt([ir.If(cond, ir.SeqStmt([ir.If(cond, ir.SeqStmt([store]), None)]), None)])
    stmt = ir.SeqStmt([ir.RegionStmt(launch_op, [ir.StringImm("threadIdx.y"), 32], [ty], None, stmt)])
    stmt = ir.SeqStmt([ir.RegionStmt(launch_op, [ir.StringImm("threadIdx.x"), 32], [tx], None, stmt)])
    mod = tvm_tirx.IRModule.from_expr(tirx.Function([A, C, n], stmt))
    body = tl.transform.Simplify()(mod)["main"].body
    inner_if = body.seq[0].body.seq[0].body.seq[0]
    assert isinstance(inner_if, ir.If)
    assert not isinstance(inner_if.then_case.seq[0], ir.If)


def test_load_store_noop():
    """Store of a value that was just read from the same location is a no-op."""

    @T.prim_func
    def before(A: T.Tensor((1,), "float32")):
        A[0] = A[0]

    @T.prim_func
    def expected(A: T.Tensor((1,), "float32")):
        T.evaluate(0)

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_load_store_noop_after_simplify():
    """As test_load_store_noop, but requiring simplification to identify."""

    @T.prim_func
    def before(A: T.Tensor((1,), "float32")):
        # x * 1.0 is an identity for every x; x + 0.0 is not (-0.0 + 0.0 == +0.0).
        A[0] = A[0] * (5.0 - 4.0)

    @T.prim_func
    def expected(A: T.Tensor((1,), "float32")):
        T.evaluate(0)

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_nested_condition():
    """Nested IfThenElse with the same condition can be simplified."""

    @T.prim_func
    def before(A: T.Tensor((16,), "float32")):
        for i in T.serial(16):
            if i == 5:
                if i == 5:
                    A[i] = 0.0

    @T.prim_func
    def expected(A: T.Tensor((16,), "float32")):
        for i in T.serial(16):
            if i == 5:
                A[i] = 0.0

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_nested_provable_condition():
    """Simplify inner conditional using constraint from outer."""

    @T.prim_func
    def before(A: T.Tensor((16,), "float32")):
        for i in T.serial(16):
            if i == 5:
                if i < 7:
                    A[i] = 0.0

    @T.prim_func
    def expected(A: T.Tensor((16,), "float32")):
        for i in T.serial(16):
            if i == 5:
                A[i] = 0.0

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_nested_var_condition():
    """Simplify inner conditional using constraint from outer."""

    @T.prim_func
    def before(A: T.Tensor((16,), "float32"), n: T.int32):
        for i in T.serial(16):
            if i == n:
                if i == n:
                    A[i] = 0.0

    @T.prim_func
    def expected(A: T.Tensor((16,), "float32"), n: T.int32):
        for i in T.serial(16):
            if i == n:
                A[i] = 0.0

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_altered_buffer_contents():
    """No simplification of data-dependent conditionals."""

    @T.prim_func
    def before(A: T.Tensor((1,), "int32"), n: T.int32):
        if A[0] == n:
            A[0] = A[0] + 1
            if A[0] == n:
                A[0] = 0

    mod_before = tvm_tirx.IRModule({"main": before})
    # Expected is the same as before
    simplify_and_compare(mod_before, mod_before)


def test_negation_of_condition():
    """Use negation of outer condition to simplify inner."""

    @T.prim_func
    def before(A: T.Tensor((16,), "int32")):
        for i in T.serial(16):
            if i == 5:
                if i != 5:
                    A[i] = 0
                else:
                    A[i] = 1

    @T.prim_func
    def expected(A: T.Tensor((16,), "int32")):
        for i in T.serial(16):
            if i == 5:
                A[i] = 1

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_negation_of_not_equal():
    """Test negation with != outer condition."""

    @T.prim_func
    def before(A: T.Tensor((16,), "int32")):
        for i in T.serial(16):
            if i != 5:
                if i == 5:
                    A[i] = 0
                else:
                    A[i] = 1

    @T.prim_func
    def expected(A: T.Tensor((16,), "int32")):
        for i in T.serial(16):
            if i != 5:
                A[i] = 1

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_negation_of_var_condition():
    """Test negation with dynamic condition."""

    @T.prim_func
    def before(A: T.Tensor((16,), "int32"), n: T.int32):
        for i in T.serial(16):
            if i == n:
                if i != n:
                    A[i] = 0
                else:
                    A[i] = 1

    @T.prim_func
    def expected(A: T.Tensor((16,), "int32"), n: T.int32):
        for i in T.serial(16):
            if i == n:
                A[i] = 1

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_literal_constraint_split_boolean_and():
    """Split a boolean AND into independent constraints."""

    @T.prim_func
    def before(A: T.Tensor((16, 16), "int32"), n: T.int32):
        for i, j in T.grid(16, 16):
            if i == n and j == n:
                if i == n:
                    A[i, j] = 0

    @T.prim_func
    def expected(A: T.Tensor((16, 16), "int32"), n: T.int32):
        for i, j in T.grid(16, 16):
            if i == n and j == n:
                A[i, j] = 0

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_literal_constraint_split_boolean_or():
    """Split a boolean OR into independent constraints."""

    @T.prim_func
    def before(A: T.Tensor((16, 16), "int32"), n: T.int32):
        for i, j in T.grid(16, 16):
            if i == n or j == n:
                A[i, j] = 0
            else:
                if i == n:
                    A[i, j] = 1
                else:
                    A[i, j] = 2

    @T.prim_func
    def expected(A: T.Tensor((16, 16), "int32"), n: T.int32):
        for i, j in T.grid(16, 16):
            if i == n or j == n:
                A[i, j] = 0
            else:
                A[i, j] = 2

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_if_then_else_expr():
    @T.prim_func
    def before(A: T.Tensor(16, "float32")):
        for i in T.serial(16):
            if i < 12:
                A[i] = T.if_then_else(i < 12, 1.0, 2.0)

    @T.prim_func
    def expected(A: T.Tensor(16, "float32")):
        for i in T.serial(16):
            if i < 12:
                A[i] = 1.0

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_ceil_log2_int():
    """Simplify expressions resulting from topi.math.ceil_log2"""

    @T.prim_func
    def before(A: T.Tensor(1, "int32")):
        A[0] = T.cast(T.ceil(T.log2(T.cast(14, "float64"))), dtype="int32")

    @T.prim_func
    def expected(A: T.Tensor(1, "int32")):
        A[0] = 4

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_left_shift_lower_bound():
    """Integer bounds are propagated through left shift."""

    @T.prim_func
    def before(A: T.Tensor(16, "float32")):
        for i in T.serial(16):
            if T.shift_left(1, i) >= 1:
                A[i] = 0.0

    @T.prim_func
    def expected(A: T.Tensor(16, "float32")):
        for i in T.serial(16):
            A[i] = 0.0

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_left_shift_upper_bound():
    """Integer bounds are propagated through left shift."""

    @T.prim_func
    def before(A: T.Tensor(16, "float32")):
        for i in T.serial(16):
            if T.shift_left(31, i) <= 1015808:
                A[i] = 0.0

    @T.prim_func
    def expected(A: T.Tensor(16, "float32")):
        for i in T.serial(16):
            A[i] = 0.0

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_conditional_floor_mod():
    """A regression test for negative floormod denominator."""

    @T.prim_func
    def before(A: T.Tensor(1, "bool"), i: T.int32):
        if T.floormod(0 - i, 2) == 0:
            A[0] = T.floormod(i, 2) == 0

    @T.prim_func
    def expected(A: T.Tensor(1, "bool"), i: T.int32):
        if T.floormod(i, -2) == 0:
            A[0] = True

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_simplify_rhs_of_boolean_and_using_lhs():
    """Boolean expressions can introduce contexts."""

    @T.prim_func
    def before(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 5 and n < 10

    @T.prim_func
    def expected(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 5

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_APPLY_CONSTRAINTS_TO_BOOLEAN_BRANCHES.value: True})


def test_simplify_lhs_of_boolean_and_using_rhs():
    """Boolean expressions can introduce contexts for their arguments."""

    @T.prim_func
    def before(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 10 and n < 5

    @T.prim_func
    def expected(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 5

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_APPLY_CONSTRAINTS_TO_BOOLEAN_BRANCHES.value: True})


def test_simplify_rhs_of_boolean_or_using_lhs():
    """Boolean expressions can introduce contexts."""

    @T.prim_func
    def before(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 10 or n < 5

    @T.prim_func
    def expected(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 10

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_APPLY_CONSTRAINTS_TO_BOOLEAN_BRANCHES.value: True})


def test_simplify_lhs_of_boolean_or_using_rhs():
    """Boolean expressions can introduce contexts for their arguments."""

    @T.prim_func
    def before(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 5 or n < 10

    @T.prim_func
    def expected(A: T.Tensor(1, "bool"), n: T.int32):
        A[0] = n < 10

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_APPLY_CONSTRAINTS_TO_BOOLEAN_BRANCHES.value: True})


def test_simplify_conditional_using_buffer_value():
    """Simplify a conditional using the known value in the buffer."""

    @T.prim_func
    def before(A: T.Tensor(1, "int32")):
        A[0] = 0
        if A[0] == 0:
            A[0] = 42

    @T.prim_func
    def expected(A: T.Tensor(1, "int32")):
        A[0] = 0
        A[0] = 42

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_PROPAGATE_KNOWNS_TO_PROVE_CONDITIONAL.value: True})


def test_simplify_non_conditional():
    """Propagate a known value to later expressions."""

    @T.prim_func
    def before(A: T.Tensor(1, "int32")):
        A[0] = 0
        A[0] = A[0] + 1

    @T.prim_func
    def expected(A: T.Tensor(1, "int32")):
        A[0] = 0
        A[0] = 1

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_PROPAGATE_KNOWNS_TO_SIMPLIFY_EXPRESSIONS.value: True})


def test_suppress_simplify_non_conditional():
    """Propagate a known value to later expressions - disabled."""

    @T.prim_func
    def before(A: T.Tensor(1, "int32")):
        A[0] = 0
        A[0] = A[0] + 1

    mod_before = tvm_tirx.IRModule({"main": before})
    simplify_and_compare(mod_before, mod_before, {PassConfigKey.TL_SIMPLIFY_PROPAGATE_KNOWNS_TO_SIMPLIFY_EXPRESSIONS.value: False})


def test_simplify_buffer_store():
    """Simplification using prior known."""

    @T.prim_func
    def before(A: T.Tensor(1, "int32")):
        A[0] = 5
        A[0] = A[0] + 7

    @T.prim_func
    def expected(A: T.Tensor(1, "int32")):
        A[0] = 5
        A[0] = 12

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_PROPAGATE_KNOWNS_TO_SIMPLIFY_EXPRESSIONS.value: True})


def test_rewrite_as_and_of_ors():
    """If enabled, rewrite boolean expressions into AND of OR."""

    @T.prim_func
    def before(A: T.Tensor(3, "bool")):
        T.evaluate(A[0] or (A[1] and A[2]))

    @T.prim_func
    def expected(A: T.Tensor(3, "bool")):
        T.evaluate((A[0] or A[1]) and (A[0] or A[2]))

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_CONVERT_BOOLEAN_TO_AND_OF_ORS.value: True})


def test_suppress_rewrite_as_and_of_ors():
    """Only rewrite into AND of OR when allowed."""

    @T.prim_func
    def before(A: T.Tensor(3, "bool")):
        T.evaluate(A[0] or (A[1] and A[2]))

    mod_before = tvm_tirx.IRModule({"main": before})
    simplify_and_compare(mod_before, mod_before, {PassConfigKey.TL_SIMPLIFY_CONVERT_BOOLEAN_TO_AND_OF_ORS.value: False})


def test_buffer_shape_constraint():
    n = T.dynamic("n", "int64")

    @T.prim_func
    def before(A: T.Tensor((n * 32,), "float32")):
        A[T.min(T.int64(0), n)] = T.float32(0)

    @T.prim_func
    def expected(A: T.Tensor((n * 32,), "float32")):
        A[T.int64(0)] = T.float32(0)

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    simplify_and_compare(mod_before, mod_expected)


def test_tilelang_enable_simplify_let_inline_true():
    """Test that let statements are inlined when tilelang_enable_simplify_let_inline=True (default)."""

    @T.prim_func
    def before(A: T.Tensor((16,), "int32")):
        for i in T.serial(16):
            x = i + 1
            A[i] = x

    @T.prim_func
    def expected(A: T.Tensor((16,), "int32")):
        for i in T.serial(16):
            A[i] = i + 1

    mod_before = tvm_tirx.IRModule({"main": before})
    mod_expected = tvm_tirx.IRModule({"main": expected})
    # Default behavior: let statements are inlined
    simplify_and_compare(mod_before, mod_expected, {PassConfigKey.TL_SIMPLIFY_ENABLE_LET_INLINE.value: True})


def test_tilelang_enable_simplify_let_inline_false():
    """Test that let statements are NOT inlined when tilelang_enable_simplify_let_inline=False."""

    @T.prim_func
    def before(A: T.Tensor((16,), "int32")):
        for i in T.serial(16):
            x = i + 1
            A[i] = x

    mod_before = tvm_tirx.IRModule({"main": before})
    # When disabled, let statements should be preserved (before == after)
    simplify_and_compare(mod_before, mod_before, {PassConfigKey.TL_SIMPLIFY_ENABLE_LET_INLINE.value: False})


def test_simplify_removes_unused_macro_argument(capfd):
    """An ignored macro argument must not leave an uninitialized buffer read."""

    @T.macro
    def ignore_argument(value):
        return 7.0

    @T.prim_func
    def before(B: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            x = T.alloc_var("float32")
            B[0] = ignore_argument(x)

    @T.prim_func
    def expected(B: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            x = T.alloc_var("float32")
            B[0] = 7.0

    mod_before = tvm_tirx.IRModule({"main": before})
    tl.transform.VerifyBufferInit()(mod_before)
    assert "Buffer read before initialization" in capfd.readouterr().err

    after = simplify_and_compare(mod_before, tvm_tirx.IRModule({"main": expected}))
    tl.transform.VerifyBufferInit()(after)
    assert "Buffer read before initialization" not in capfd.readouterr().err


def test_simplify_removes_unused_macro_bind_chain():
    """Removing the last unused binding must also remove its producers."""

    @T.macro
    def ignore_rebound_argument(value):
        value = value + 1.0
        value = value + 2.0
        return 7.0

    @T.prim_func
    def before(B: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            x = T.alloc_var("float32")
            B[0] = ignore_rebound_argument(x)

    @T.prim_func
    def expected(B: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            x = T.alloc_var("float32")
            B[0] = 7.0

    simplify_and_compare(tvm_tirx.IRModule({"main": before}), tvm_tirx.IRModule({"main": expected}))


def test_simplify_keeps_used_macro_argument(capfd):
    """A macro that uses its argument must still report the uninitialized read."""

    @T.macro
    def increment(value):
        value = value + 1.0
        return value

    @T.prim_func
    def before(B: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            x = T.alloc_var("float32")
            B[0] = increment(x)

    mod_before = tvm_tirx.IRModule({"main": before})
    after = simplify_and_compare(mod_before, mod_before)
    tl.transform.VerifyBufferInit()(after)
    assert "Buffer read before initialization" in capfd.readouterr().err


def test_simplify_keeps_bind_read_before_write():
    """The stored value is the old A[0]; the read must stay before the write."""

    @T.prim_func
    def before(A: T.Tensor((1,), "float32"), C: T.Tensor((1,), "float32")):
        value = A[0]
        A[0] = 2.0
        C[0] = value

    mod_before = tvm_tirx.IRModule({"main": before})
    simplify_and_compare(mod_before, mod_before)


@pytest.mark.parametrize(
    "make_value",
    [
        pytest.param(
            lambda A: tirx.call_extern(
                "update_state", ir.Call(ir.Op.get("tirx.tensor_data_ptr"), [A], ty=ir.PtrType(ir.PrimType("float32"))), ty="float32"
            ),
            id="extern_call",
        ),
        pytest.param(lambda A: T.atomic_add(A[0], 1.0, return_prev=True), id="atomic_add"),
        pytest.param(
            lambda A: ir.Call(ir.Op.get("tirx.gpu_storage_sync"), [ir.StringImm("shared")], ty=ir.PrimType("int32")),
            id="storage_sync",
        ),
        pytest.param(
            lambda A: ir.Call(
                ir.Op.get("tirx.masked_load"), [A, 0, tirx.call_extern("predicate_effect", ty="bool")], ty=ir.PrimType("float32")
            ),
            id="buffer_load_predicate",
        ),
    ],
)
def test_simplify_keeps_bind_with_side_effects(make_value):
    """Delete the unused consumer, but keep the operation with side effects."""
    A, _ = buffer_pair()
    value = make_value(A)
    result = tirx.Var("result", value.ty)
    effectful_bind = ir.Bind(result, value)
    unused_consumer = ir.Bind(tirx.Var("unused", value.ty), result + 1)

    before_body = ir.SeqStmt([effectful_bind, unused_consumer])
    mod_before = tvm_tirx.IRModule.from_expr(tirx.Function([A], before_body))
    mod_expected = tvm_tirx.IRModule.from_expr(tirx.Function([A], ir.SeqStmt([effectful_bind])))
    simplify_and_compare(mod_before, mod_expected)


def test_simplify_keeps_bind_reading_volatile_buffer():
    """A read through an alias still observes the original buffer's volatility."""
    local_scope = tvm_tirx.runtime.MemoryScope("local")
    a_ty = tirx.TensorType((1,), "float32", local_scope)
    A = tirx.Var("A", a_ty)
    alias = tirx.Var("alias", a_ty)
    data_ptr = ir.Call(ir.Op.get("tirx.tensor_data_ptr"), [A], ty=ir.PtrType(ir.PrimType("float32"), local_scope))
    alias_bind = ir.Bind(alias, ir.Call(ir.Op.get("tirx.decl_tensor"), [data_ptr], ty_args=[a_ty]))
    value = tirx.Var("value", "float32")

    def wrap_volatile(body):
        wrapped = ir.SeqStmt(
            [
                ir.Bind(A, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ir.DictAttrs({"tirx.volatile": True}), ty_args=[a_ty])),
                alias_bind,
                body,
            ]
        )
        return tvm_tirx.IRModule.from_expr(tirx.Function([], wrapped))

    volatile_read = ir.Bind(value, ir.TensorLoad(alias, [0]))
    unused_consumer = ir.Bind(tirx.Var("unused", "float32"), value + 1.0)
    mod_before = wrap_volatile(ir.SeqStmt([volatile_read, unused_consumer]))
    mod_expected = wrap_volatile(ir.SeqStmt([volatile_read]))
    simplify_and_compare(mod_before, mod_expected)


def test_simplify_keeps_binds_used_in_buffer_metadata():
    """Buffer shape, strides, offset and data pointer all count as variable uses."""
    source = tirx.Var("source", tirx.TensorType((3,), "int32"))
    size = tirx.Var("size", "int32")
    stride = tirx.Var("stride", "int32")
    offset = tirx.Var("offset", "int32")
    data = tirx.Var("data", ir.PtrType(ir.PrimType("float32")))
    layout = TileLayout.from_iters([Iter(size, stride, Axis.m)], [], {Axis.m: offset})
    view_ty = tirx.TensorType((size,), "float32", layout=layout)
    view = tirx.Var("view", view_ty)

    body = ir.SeqStmt(
        [
            ir.Bind(size, ir.TensorLoad(source, [0])),
            ir.Bind(stride, ir.TensorLoad(source, [1])),
            ir.Bind(offset, ir.TensorLoad(source, [2])),
            ir.Bind(data, tirx.call_pure_extern("get_pointer", ty=ir.PtrType(ir.PrimType("float32")))),
            ir.Bind(view, ir.Call(ir.Op.get("tirx.decl_tensor"), [data], ty_args=[view_ty])),
            ir.TensorStore(view, [0], 1.0),
        ]
    )
    mod_before = tvm_tirx.IRModule.from_expr(tirx.Function([source], body))
    simplify_and_compare(mod_before, mod_before)


def test_simplify_keeps_bind_used_in_nested_annotation():
    """A variable referenced only through annotation maps/arrays is still live."""
    source = tirx.Var("source", tirx.TensorType((1,), "int32"))
    output = tirx.Var("output", tirx.TensorType((2,), "float32"))
    tag = tirx.Var("tag", "int32")
    i = tirx.Var("i", "int32")
    loop = ir.For(
        i,
        0,
        2,
        1,
        ir.ForKind.DEFAULT,
        ir.SeqStmt([ir.TensorStore(output, [i], 1.0)]),
        annotations={"test.metadata": {"nested": [tag]}},
    )
    body = bind_then(tag, ir.TensorLoad(source, [0]), loop)
    mod_before = tvm_tirx.IRModule.from_expr(tirx.Function([source, output], body))
    simplify_and_compare(mod_before, mod_before)


def test_simplify_inlines_constant_but_keeps_annotation_binding():
    """Inline ordinary uses, but keep the definition still used by an annotation."""
    output = tirx.Var("output", tirx.TensorType((2,), "int32"))
    tag = tirx.Var("tag", "int32")
    i = tirx.Var("i", "int32")
    annotations = {"test.metadata": {"nested": [tag]}}

    # tag = 4; for (..., annotation=[tag]): output[i] = tag + 1
    before_loop = ir.For(i, 0, 2, 1, ir.ForKind.DEFAULT, ir.SeqStmt([ir.TensorStore(output, [i], tag + 1)]), annotations=annotations)
    # The store simplifies to 5, while the annotation still requires tag = 4.
    expected_loop = ir.For(i, 0, 2, 1, ir.ForKind.DEFAULT, ir.SeqStmt([ir.TensorStore(output, [i], 5)]), annotations=annotations)
    mod_before = tvm_tirx.IRModule.from_expr(tirx.Function([output], bind_then(tag, 4, before_loop)))
    mod_expected = tvm_tirx.IRModule.from_expr(tirx.Function([output], bind_then(tag, 4, expected_loop)))
    simplify_and_compare(mod_before, mod_expected)


@pytest.mark.parametrize("site", ["function", "block", "allocation", "call", "cast"])
def test_simplify_keeps_bind_used_in_metadata_objects(site):
    """References outside ordinary expression children must keep bindings live."""
    source = tirx.Var("source", tirx.TensorType((2,), "int32"))
    output = tirx.Var("output", tirx.TensorType((1,), "float32"))
    tag = tirx.Var("tag", "int32")
    metadata = {"test.metadata": {"nested": [tag]}}
    body = ir.TensorStore(output, [0], 1.0)

    if site == "block":
        body = ir.RegionStmt(ir.Op.get("tl.code_block"), [], [], ir.DictAttrs(metadata), ir.SeqStmt([body]))
    elif site == "allocation":
        scratch_ty = tirx.TensorType((1,), "float32", "local")
        scratch = tirx.Var("scratch", scratch_ty)
        body = ir.SeqStmt(
            [ir.Bind(scratch, ir.Call(ir.Op.get("tirx.alloc_tensor"), [], ir.DictAttrs(metadata), ty_args=[scratch_ty])), body]
        )
    elif site == "call":
        call = ir.Call(ir.Op.get("tirx.call_extern"), [ir.StringImm("observe")], ir.DictAttrs(metadata), ty=ir.PrimType("float32"))
        body = ir.TensorStore(output, [0], call)
    elif site == "cast":
        value = ir.Call(ir.Op.get("tl.cast"), [ir.TensorLoad(source, [1])], ir.DictAttrs(metadata), ty=ir.PrimType("float32"))
        body = ir.TensorStore(output, [0], value)

    func = tirx.Function([source, output], bind_then(tag, ir.TensorLoad(source, [0]), body))
    if site == "function":
        func = func.with_attr("test.metadata", metadata["test.metadata"])
    mod_before = tvm_tirx.IRModule.from_expr(func)
    simplify_and_compare(mod_before, mod_before)


@pytest.mark.parametrize("access", ["load", "store"])
def test_simplify_keeps_bind_used_only_in_buffer_predicate(access):
    """Both load and store predicates are uses even when the index is constant."""
    source = tirx.Var("source", tirx.TensorType((1,), "int32"))
    A, C = buffer_pair()
    predicate = tirx.Var("predicate", "bool")
    if access == "load":
        val = ir.Call(ir.Op.get("tirx.masked_load"), [A, 0, predicate], ty=ir.PrimType("float32"))
        body = ir.TensorStore(C, [0], val)
    else:
        body = ir.Evaluate(ir.Call(ir.Op.get("tirx.masked_store"), [C, ir.FloatImm("float32", 1.0), 0, predicate], ty=ir.PrimType("void")))
    body = bind_then(predicate, prim.LT(0, ir.TensorLoad(source, [0])), body)
    mod_before = tvm_tirx.IRModule.from_expr(tirx.Function([source, A, C], body))
    simplify_and_compare(mod_before, mod_before)


@pytest.mark.parametrize(
    "store_uses_shared_value",
    [pytest.param(False, id="all_uses_dead"), pytest.param(True, id="live_store")],
)
def test_simplify_dead_bind_with_shared_nodes(store_uses_shared_value):
    """Shared nodes must neither keep dead producers alive nor hide live uses."""
    A, C = buffer_pair()
    cond = tirx.Var("cond", "bool")
    value = tirx.Var("value", "float32")
    shared = value + 1.0
    dead = ir.Bind(tirx.Var("dead", "float32"), shared)
    store = ir.TensorStore(C, [0], shared if store_uses_shared_value else 0.0)

    # Reuse the exact same Bind in both branches, and the same expression in the live store.
    before_body = bind_then(value, ir.TensorLoad(A, [0]), ir.SeqStmt([ir.If(cond, ir.SeqStmt([dead]), ir.SeqStmt([dead])), store]))
    # Bind cleanup currently leaves the empty branches in place.
    expected_body = ir.SeqStmt([ir.If(cond, ir.SeqStmt([ir.Evaluate(0)]), ir.SeqStmt([ir.Evaluate(0)])), store])
    if store_uses_shared_value:
        expected_body = bind_then(value, ir.TensorLoad(A, [0]), expected_body)

    mod_before = tvm_tirx.IRModule.from_expr(tirx.Function([A, C, cond], before_body))
    mod_expected = tvm_tirx.IRModule.from_expr(tirx.Function([A, C, cond], expected_body))
    simplify_and_compare(mod_before, mod_expected)


def test_simplify_inlines_bind_inside_nested_call_attrs():
    """tl.Simplify simplifies CallObj::attrs even when Call is nested inside compound PrimExprs."""
    out_buf = ir.Var("out", tirx.TensorType([ir.IntImm("int32", 4)], ir.PrimType("int32"), tvm_tirx.runtime.MemoryScope("global")))
    dummy_op = ir.Op.get("tirx.call_extern")
    xb = ir.Var("xb", "int32")

    inner_call = ir.Call(
        dummy_op,
        [ir.StringImm("inner")],
        ir.DictAttrs({"k": tirx.Select(xb == ir.IntImm("int32", 3), ir.IntImm("int32", 5), ir.IntImm("int32", 9))}),
        ty=ir.PrimType("int32"),
    )
    outer_call = ir.Call(
        dummy_op,
        [ir.StringImm("outer")],
        ir.DictAttrs({"nested_expr": inner_call + ir.IntImm("int32", 2)}),
        ty=ir.PrimType("int32"),
    )
    loop_var = ir.Var("i", "int32")
    loop = ir.For(
        loop_var,
        ir.IntImm("int32", 0),
        ir.IntImm("int32", 2),
        ir.IntImm("int32", 1),
        ir.ForKind.DEFAULT,
        ir.Evaluate(outer_call + ir.IntImm("int32", 3)),
        {"loop_attr": inner_call + ir.IntImm("int32", 4)},
    )
    func = tirx.Function(
        [out_buf],
        ir.SeqStmt(
            [ir.Bind(xb, ir.IntImm("int32", 3)), ir.TensorStore(out_buf, [ir.IntImm("int32", 0)], inner_call + ir.IntImm("int32", 1)), loop]
        ),
        ir.PrimType("void"),
        ir.DictAttrs({"global_symbol": "f_nest"}),
    )
    simplified = str(tl.transform.Simplify(True)(tvm_tirx.IRModule({"f_nest": func})))
    assert "xb" not in simplified
    assert "T.int32(5)" in simplified


if __name__ == "__main__":
    tilelang.testing.main()
