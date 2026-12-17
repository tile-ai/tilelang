import tvm_tirx
import tilelang
import tilelang.testing
from tvm_tirx.script import tirx as T


def _run_if_stmt_binding(func, config=None):
    mod = tvm_tirx.IRModule({"main": func})
    with tvm_tirx.transform.PassContext(config=config or {}):
        return tilelang.transform.IfStmtBinding()(mod)["main"]


def test_if_stmt_binding_splits_plain_seq_stmt():
    @T.function
    def before(A: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            A[0] = T.float32(1)
            A[1] = T.float32(2)

    @T.function
    def expected(A: T.Tensor((4,), "float32")):
        condition: T.let[T.bool] = A[0] >= T.float32(0)
        if condition:
            A[0] = T.float32(1)
        if condition:
            A[1] = T.float32(2)

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)

    config_key = tilelang.PassConfigKey.TL_IF_STMT_BINDING_INLINE_REPLAYABLE_BINDS.value
    legacy_after = _run_if_stmt_binding(before, config={config_key: False})
    tvm_tirx.ir.assert_structural_equal(legacy_after.body, expected.body, True)


def test_if_stmt_binding_does_not_snapshot_pure_condition():
    @T.function
    def before(flag: T.int32, A: T.Tensor((2,), "float32")):
        if flag > 0:
            A[0] = T.float32(1)
            A[1] = T.float32(2)

    @T.function
    def expected(flag: T.int32, A: T.Tensor((2,), "float32")):
        if flag > 0:
            A[0] = T.float32(1)
        if flag > 0:
            A[1] = T.float32(2)

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


def test_if_stmt_binding_replays_condition_disjoint_from_body_writes():
    @T.function
    def before(A: T.Tensor((1,), "float32"), B: T.Tensor((2,), "float32")):
        if A[0] >= T.float32(0):
            B[0] = T.float32(1)
            B[1] = T.float32(2)

    @T.function
    def expected(A: T.Tensor((1,), "float32"), B: T.Tensor((2,), "float32")):
        if A[0] >= T.float32(0):
            B[0] = T.float32(1)
        if A[0] >= T.float32(0):
            B[1] = T.float32(2)

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


def test_if_stmt_binding_keeps_direct_bind_scope():
    @T.function
    def before(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            A[0] = T.float32(1)
            bound: T.let[T.float32] = A[1] + T.float32(2)
            B[0] = bound
            B[1] = bound + T.float32(1)

    @T.function
    def expected(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        condition: T.let[T.bool] = A[0] >= T.float32(0)
        if condition:
            A[0] = T.float32(1)
        if condition:
            bound: T.let[T.float32] = A[1] + T.float32(2)
            B[0] = bound
            B[1] = bound + T.float32(1)

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


def test_if_stmt_binding_inlines_replayable_bind_by_default():
    @T.function
    def before(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            bound: T.let[T.float32] = A[1] + T.float32(2)
            B[0] = bound
            B[1] = bound + T.float32(1)

    @T.function
    def expected(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            B[0] = A[1] + T.float32(2)
        if A[0] >= T.float32(0):
            B[1] = A[1] + T.float32(2) + T.float32(1)

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


def test_if_stmt_binding_does_not_inline_pointer_bind():
    @T.function(check_well_formed=False)
    def before(A: T.Tensor((4,), "float32"), C: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            idx: T.let[T.int32] = T.int32(1)
            ptr: T.let[T.Ptr(T.float32)] = A.data
            B = T.decl_tensor(ptr, ty_args=[T.Tensor((4,), "float32", data=ptr)])
            C[0] = B[idx]

    @T.function(check_well_formed=False)
    def expected(A: T.Tensor((4,), "float32"), C: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            ptr: T.let[T.Ptr(T.float32)] = A.data
            B = T.decl_tensor(ptr, ty_args=[T.Tensor((4,), "float32", data=ptr)])
            C[0] = B[T.int32(1)]

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


def test_if_stmt_binding_can_disable_replayable_bind_inline():
    @T.function
    def before(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            bound: T.let[T.float32] = A[1] + T.float32(2)
            B[0] = bound
            B[1] = bound + T.float32(1)

    @T.function
    def expected(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            bound: T.let[T.float32] = A[1] + T.float32(2)
            B[0] = bound
            B[1] = bound + T.float32(1)

    config_key = tilelang.PassConfigKey.TL_IF_STMT_BINDING_INLINE_REPLAYABLE_BINDS.value
    after = _run_if_stmt_binding(before, config={config_key: False})
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


def test_if_stmt_binding_keeps_side_effecting_bind():
    """Regression test: a bind whose value carries a side effect (an atomic
    RMW returning the previous value) must be materialized exactly once.

    Replaying such a bind at every use site re-executes the atomic, which
    silently corrupts results (e.g. compaction/histogram kernels where the
    returned slot index is used both in a bound check and as a store index).
    """

    @T.function
    def before(A: T.Tensor((4,), "float32"), counter: T.Tensor((1,), "int32"), out: T.Tensor((4,), "int32")):
        if A[0] >= T.float32(0):
            pos: T.let[T.int32] = T.call_intrin(
                "tl.atomic_add_ret_elem_op",
                T.call_intrin("tl.access_ptr", counter[0], 1, 3, ty=T.Ptr(T.void)),
                1,
                ty="int32",
            )
            if pos < 4:
                out[pos] = 1

    @T.function
    def expected(A: T.Tensor((4,), "float32"), counter: T.Tensor((1,), "int32"), out: T.Tensor((4,), "int32")):
        if A[0] >= T.float32(0):
            pos: T.let[T.int32] = T.call_intrin(
                "tl.atomic_add_ret_elem_op",
                T.call_intrin("tl.access_ptr", counter[0], 1, 3, ty=T.Ptr(T.void)),
                1,
                ty="int32",
            )
            if pos < 4:
                out[pos] = 1

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


def test_if_stmt_binding_keeps_bind_that_reads_atomic_target():
    @T.function
    def before(
        flag: T.Tensor((2,), "int32"),
        counter_form2: T.Tensor((1,), "int32"),
        counter_tl: T.Tensor((1,), "int32"),
        out: T.Tensor((4,), "int32"),
    ):
        if flag[0] != 0:
            snapshot_form2: T.let[T.int32] = counter_form2[0]
            pos_form2: T.let[T.int32] = T.call_intrin(
                "tl.atomic_add_ret_elem_op",
                T.call_intrin(
                    "tl.access_ptr",
                    T.ptr_byte_offset(counter_form2.data, 0, ty=T.Ptr(T.int32)),
                    1,
                    3,
                    ty=T.Ptr(T.void),
                ),
                1,
                ty="int32",
            )
            out[0] = snapshot_form2
            out[1] = pos_form2
        if flag[1] != 0:
            snapshot_tl: T.let[T.int32] = counter_tl[0]
            pos_tl: T.let[T.int32] = T.call_intrin(
                "tl.atomic_add_ret_elem_op",
                T.call_intrin(
                    "tl.access_ptr",
                    counter_tl[0],
                    1,
                    3,
                    ty=T.Ptr(T.void),
                ),
                1,
                ty="int32",
            )
            out[2] = snapshot_tl
            out[3] = pos_tl

    @T.function
    def expected(
        flag: T.Tensor((2,), "int32"),
        counter_form2: T.Tensor((1,), "int32"),
        counter_tl: T.Tensor((1,), "int32"),
        out: T.Tensor((4,), "int32"),
    ):
        if flag[0] != 0:
            snapshot_form2: T.let[T.int32] = counter_form2[0]
            pos_form2: T.let[T.int32] = T.call_intrin(
                "tl.atomic_add_ret_elem_op",
                T.call_intrin(
                    "tl.access_ptr",
                    T.ptr_byte_offset(counter_form2.data, 0, ty=T.Ptr(T.int32)),
                    1,
                    3,
                    ty=T.Ptr(T.void),
                ),
                1,
                ty="int32",
            )
            out[0] = snapshot_form2
            out[1] = pos_form2
        if flag[1] != 0:
            snapshot_tl: T.let[T.int32] = counter_tl[0]
            pos_tl: T.let[T.int32] = T.call_intrin(
                "tl.atomic_add_ret_elem_op",
                T.call_intrin(
                    "tl.access_ptr",
                    counter_tl[0],
                    1,
                    3,
                    ty=T.Ptr(T.void),
                ),
                1,
                ty="int32",
            )
            out[2] = snapshot_tl
            out[3] = pos_tl

    after = _run_if_stmt_binding(before)
    tvm_tirx.ir.assert_structural_equal(after.body, expected.body, True)


if __name__ == "__main__":
    tilelang.testing.main()
