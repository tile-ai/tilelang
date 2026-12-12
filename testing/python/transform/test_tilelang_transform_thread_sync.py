# ruff: noqa

import pytest

from tilelang import tvm as tvm
import tilelang.testing
from tilelang.testing.ir import collect_calls, collect_nodes
from tvm import tirx
from tvm.script import tirx as T


def run_passes(func: tvm.tirx.PrimFunc):
    mod = tvm.IRModule.from_expr(func)

    cuda_target = tvm.target.Target("cuda", host="llvm")

    mod = tvm.tirx.transform.Apply(lambda f: f.with_attr({"global_symbol": "test", "target": cuda_target}))(mod)

    mod = tvm.tirx.transform.AnnotateDeviceRegions()(mod)
    mod = tvm.tirx.transform.SplitHostDevice()(mod)
    return tilelang.transform.ThreadSync("shared")(mod)


def _device_func(mod):
    functions = [
        func
        for func in mod.functions.values()
        if isinstance(func, tirx.PrimFunc) and func.attrs and func.attrs.get("tirx.is_global_func", False)
    ]
    assert len(functions) == 1, f"Expected one device function, got {len(functions)}"
    return functions[0]


def _storage_syncs(root, scope="shared", *, arg_count=1):
    """Query full or named barriers by exact Op, scope and argument count."""
    return [
        call
        for call in collect_calls(root, op="tirx.tvm_storage_sync")
        if len(call.args) == arg_count and isinstance(call.args[0], tirx.StringImm) and call.args[0].value == scope
    ]


def _thread_var(func, tag="threadIdx.x"):
    variables = [
        attr.node.var for attr in collect_nodes(func, tirx.AttrStmt) if attr.attr_key == "thread_extent" and attr.node.thread_tag == tag
    ]
    assert len(variables) == 1, f"Expected one binding for {tag}, got {len(variables)}"
    return variables[0]


def _guard(root, condition):
    guards = [node for node in collect_nodes(root, tirx.IfThenElse) if tvm.ir.structural_equal(node.condition, condition)]
    assert len(guards) == 1, f"Expected one guard for {condition}, got {len(guards)}"
    return guards[0]


def _sync_stmt(root, call):
    statements = [node for node in collect_nodes(root, tirx.Evaluate) if node.value.same_as(call)]
    assert len(statements) == 1, "Expected the barrier to be one Evaluate statement"
    return statements[0]


def _assert_stmt_order(root, *statements):
    """Require direct siblings of one SeqStmt in the specified order.

    A post-order visitor or printed position cannot establish this contract:
    nodes in different branches or nested loops are not sequential siblings.
    """
    for sequence in collect_nodes(root, tirx.SeqStmt):
        positions = []
        for statement in statements:
            matches = [index for index, child in enumerate(sequence.seq) if child.same_as(statement)]
            if len(matches) != 1:
                break
            positions.append(matches[0])
        else:
            if all(first < second for first, second in zip(positions, positions[1:])):
                return
    raise AssertionError("Expected statements to be siblings in one SeqStmt in the specified order")


def _assert_syncs_inside(root, branch, *, scope="shared", arg_count=1):
    syncs = _storage_syncs(root, scope, arg_count=arg_count)
    assert syncs, f"Expected a {scope} barrier"
    guarded = _storage_syncs(branch, scope, arg_count=arg_count)
    assert all(any(call.same_as(candidate) for candidate in guarded) for call in syncs), "Barrier is outside the expected branch"
    return syncs


def _assert_partial_sync_params(syncs, thread_count):
    assert syncs, "Expected a partial barrier"
    for call in syncs:
        assert len(call.args) == 3
        assert all(isinstance(arg, tirx.IntImm) and arg.dtype == "int32" for arg in call.args[1:])
        assert 0 < int(call.args[1]) < 16, "Named barrier ID must be in the CUDA hardware range"
        assert int(call.args[2]) == thread_count, "Wrong partial-barrier participant count"


def _assert_shared_write_sync_read(branch, call):
    """Check the shared producer/barrier/consumer sequence of these kernels."""
    writes = [store for store in collect_nodes(branch, tirx.BufferStore) if store.buffer.scope() == "shared"]
    assert len(writes) == 1, "Expected one shared-memory producer"
    reads = [
        store
        for store in collect_nodes(branch, tirx.BufferStore)
        if store.buffer.scope() == "local"
        and any(load.buffer.data.same_as(writes[0].buffer.data) for load in collect_nodes(store.value, tirx.BufferLoad))
    ]
    assert len(reads) == 1, "Expected one consumer of the producer's shared buffer"
    _assert_stmt_order(branch, writes[0], _sync_stmt(branch, call), reads[0])


@tilelang.testing.requires_cuda
def test_no_sync_between_atomic_adds_to_shared():
    """Atomic WAW (and RMW) should not trigger thread-level sync insertion.

    This is a regression test for the case where ThreadSync conservatively
    treated atomic pointer accesses as conflicting and inserted syncthreads
    between atomics, degrading atomics into serialized updates.
    """

    @T.prim_func(private=True)
    def func():
        A_shared = T.alloc_buffer((16, 128), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        for i in range(16):
            T.evaluate(
                T.call_intrin(
                    "float32",
                    tvm.tirx.op.Op.get("tl.atomic_add_elem_op"),
                    T.tvm_access_ptr(
                        T.type_annotation("float32"),
                        A_shared.data,
                        i * 128 + tx,
                        1,
                        3,
                    ),
                    T.float32(1),
                    T.int32(0),
                )
            )

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    assert not _storage_syncs(mod["main"])


@tilelang.testing.requires_cuda
def test_thread_sync_shared_dyn_alias_different_element_sizes():
    """Reused shared.dyn aliases with different dtypes need byte-based checks."""

    @T.prim_func(private=True)
    def func():
        buf_dyn_shmem = T.alloc_buffer((2048,), "uint8", scope="shared.dyn")
        x_ub: T.handle("float32", "shared.dyn") = T.handle_add_byte_offset(buf_dyn_shmem.data, 0)
        y_ub: T.handle("float8_e4m3fn", "shared.dyn") = T.handle_add_byte_offset(buf_dyn_shmem.data, 0)
        x_local = T.alloc_buffer((4,), "float32", scope="local")
        y_local = T.alloc_buffer((4,), "float8_e4m3fn", scope="local")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        x_ub_1 = T.decl_buffer((512,), "float32", data=x_ub, scope="shared.dyn")
        y_ub_1 = T.decl_buffer((512,), "float8_e4m3fn", data=y_ub, scope="shared.dyn")
        x_local_1 = T.decl_buffer((4,), "float32", data=x_local.data, scope="local")
        y_local_1 = T.decl_buffer((4,), "float8_e4m3fn", data=y_local.data, scope="local")
        x_local_1[T.Ramp(0, 1, 4)] = x_ub_1[T.Ramp(tx * 4, 1, 4)]
        y_local_1[T.Ramp(0, 1, 4)] = T.Cast("float8_e4m3fnx4", x_local_1[T.Ramp(0, 1, 4)])
        y_ub_1[T.Ramp(tx * 4, 1, 4)] = y_local_1[T.Ramp(0, 1, 4)]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    lowered = mod["main"]
    syncs = _storage_syncs(lowered, "shared.dyn")
    assert syncs
    fp8_writes = [
        store
        for store in collect_nodes(lowered, tirx.BufferStore)
        if store.buffer.scope() == "shared.dyn" and store.buffer.dtype == "float8_e4m3fn"
    ]
    assert len(fp8_writes) == 1
    for call in syncs:
        _assert_stmt_order(lowered, _sync_stmt(lowered, call), fp8_writes[0])


@tilelang.testing.requires_cuda
def test_thread_sync_handles_int64_tvm_access_ptr_offset():
    """Regression: shared/shared.dyn pointer offsets may be int64.

    ThreadSync used to reconstruct multidimensional indices with hardcoded
    int32 temporaries, which crashed on expressions like FloorDiv(int64, int32)
    while analyzing tvm_access_ptr from lowered atomic ops.
    """

    @T.prim_func(private=True)
    def func():
        A_shared = T.alloc_buffer((128,), dtype="float32", scope="shared.dyn")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        T.evaluate(
            T.call_intrin(
                "float32",
                tvm.tirx.op.Op.get("tl.atomic_add_elem_op"),
                T.tvm_access_ptr(
                    T.type_annotation("float32"),
                    A_shared.data,
                    T.Cast("int64", tx),
                    1,
                    3,
                ),
                T.float32(1),
                T.int32(0),
            )
        )

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    assert not _storage_syncs(mod["main"], "shared.dyn")


@tilelang.testing.requires_cuda
def test_sync_if_with_same_index():
    @T.prim_func(check_well_formed=False)
    def func(p0_arg: T.Buffer((1, 2, 1, 1), "float32"), p1: T.Buffer(2, "float32")) -> None:
        threadIdx_x = T.env_thread("threadIdx.x")
        threadIdx_y = T.env_thread("threadIdx.y")
        blockIdx_x = T.env_thread("blockIdx.x")
        p0 = T.decl_buffer([2], dtype="float32", data=p0_arg.data)
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        temp_shared = T.alloc_buffer([1], dtype="float32", scope="shared")
        T.launch_thread(blockIdx_x, 8)
        T.launch_thread(threadIdx_x, 4)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        if threadIdx_y < 8:
            temp_shared[threadIdx_x] = p0[0]
            temp_shared[threadIdx_x] = temp_shared[threadIdx_x]
        result_local[0] = result_local[0] + temp_shared[0]

    mod = run_passes(func)
    assert _storage_syncs(_device_func(mod))


def test_no_sync_if_with_same_index_with_modulo_if():
    """A thread-private update needs no barrier even under a divergent guard.

    Every thread accesses ``temp_shared[threadIdx_x]`` and nothing else, so the
    index is injective and no two threads ever reach the same address; the
    threads that skip the guarded write simply read an uninitialised slot, which
    is not a cross-thread hazard. Unequal participation alone (only
    ``tx % 4 == 0`` writes, everybody reads) is one of the two conditions a
    same-index hazard needs -- the other being a non-injective index -- so it
    must not by itself trigger a barrier.
    """

    @T.prim_func(check_well_formed=False)
    def func() -> None:
        threadIdx_x = T.env_thread("threadIdx.x")
        blockIdx_x = T.env_thread("blockIdx.x")
        p0 = T.alloc_buffer([1], dtype="float32", scope="local")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        temp_shared = T.alloc_buffer([32], dtype="float32", scope="shared")
        T.launch_thread(blockIdx_x, 1)
        T.launch_thread(threadIdx_x, 32)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        if threadIdx_x % 4 == 0:
            temp_shared[threadIdx_x] = p0[0]
        result_local[0] = temp_shared[threadIdx_x]

    mod = run_passes(func)
    assert not _storage_syncs(_device_func(mod))


@tilelang.testing.requires_cuda
def test_sync_read_thread_id_independent_location():
    @T.prim_func
    def func(p0_arg: T.Buffer((1, 2, 1, 1), "float32"), p1: T.Buffer(2, "float32")) -> None:
        threadIdx_x = T.env_thread("threadIdx.x")
        blockIdx_x = T.env_thread("blockIdx.x")
        p0 = T.decl_buffer([2], dtype="float32", data=p0_arg.data)
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        temp_shared = T.alloc_buffer([1], dtype="float32", scope="shared")
        T.launch_thread(blockIdx_x, 8)
        T.launch_thread(threadIdx_x, 4)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        if threadIdx_x < 1:
            temp_shared[0] = p0[0]
        result_local[0] = result_local[0] + temp_shared[0] * p1[0]
        if threadIdx_x < 1:
            temp_shared[0] = p0[1]
        result_local[0] = result_local[0] + temp_shared[0] * p1[1]

    mod = run_passes(func)
    assert _storage_syncs(_device_func(mod))


@tilelang.testing.requires_cuda
def test_sync_shared():
    @T.prim_func(private=True)
    def func(A: T.Buffer((4, 4), "float32"), E: T.Buffer((4, 4), "float32")):
        blockIdx_x = T.launch_thread("blockIdx.x", 1)
        B = T.alloc_buffer((24,), "float32", scope="shared")
        C = T.alloc_buffer((1,), "float32", scope="local")
        D = T.alloc_buffer((16,), "float32", scope="shared")
        threadIdx_x = T.launch_thread("threadIdx.x", 16)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        B_1 = T.decl_buffer((24,), data=B.data, scope="shared")
        A_1 = T.decl_buffer((16,), data=A.data)
        B_1[threadIdx_x // 4 * 6 + threadIdx_x % 4] = A_1[threadIdx_x]
        C_1 = T.decl_buffer((1,), data=C.data, scope="local")
        C_1[0] = B_1[threadIdx_x // 4 * 6 + threadIdx_x % 4]
        D_1 = T.decl_buffer((16,), data=D.data, scope="shared")
        D_1[threadIdx_x] = C_1[0]
        E_1 = T.decl_buffer((16,), data=E.data)
        E_1[threadIdx_x] = D_1[threadIdx_x]

    @T.prim_func(private=True)
    def expected(A: T.Buffer((4, 4), "float32"), E: T.Buffer((4, 4), "float32")):
        blockIdx_x = T.launch_thread("blockIdx.x", 1)
        B_1 = T.alloc_buffer((24,), "float32", scope="shared")
        C_1 = T.alloc_buffer((1,), "float32", scope="local")
        D_1 = T.alloc_buffer((16,), "float32", scope="shared")
        threadIdx_x = T.launch_thread("threadIdx.x", 16)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        B_1_1 = T.decl_buffer((24,), data=B_1.data, scope="shared")
        A_1 = T.decl_buffer((16,), data=A.data)
        B_1_1[threadIdx_x // 4 * 6 + threadIdx_x % 4] = A_1[threadIdx_x]
        C_1_1 = T.decl_buffer((1,), data=C_1.data, scope="local")
        C_1_1[0] = B_1_1[threadIdx_x // 4 * 6 + threadIdx_x % 4]
        D_1_1 = T.decl_buffer((16,), data=D_1.data, scope="shared")
        D_1_1[threadIdx_x] = C_1_1[0]
        E_1 = T.decl_buffer((16,), data=E.data)
        E_1[threadIdx_x] = D_1_1[threadIdx_x]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    tvm.ir.assert_structural_equal(mod["main"], expected)


@tvm.testing.requires_cuda
def test_sync_let_stmt():
    @T.prim_func(private=True)
    def func(A: T.Buffer((16 * 512), "float32")):
        blockIdx_x = T.launch_thread("blockIdx.x", 16)
        A_shared = T.alloc_buffer((512,), "float32", scope="shared")
        in_thread_A_temp = T.alloc_buffer((1,), "float32", scope="local")
        cross_thread_A_temp = T.alloc_buffer((1,), "float32", scope="local")
        threadIdx_x = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        A_shared_1 = T.decl_buffer((512,), data=A_shared.data, scope="shared")
        for ax0 in range(512):
            A_shared_1[ax0] = A[blockIdx_x * 512 + ax0]
        in_thread_A_temp_1 = T.decl_buffer((1,), data=in_thread_A_temp.data, scope="local")
        in_thread_A_temp_1[0] = T.float32(0)
        A_temp_0 = T.bind(in_thread_A_temp_1[0] + A_shared_1[threadIdx_x])
        in_thread_A_temp_1[0] = A_temp_0
        A_temp_1 = T.bind(in_thread_A_temp_1[0] + A_shared_1[threadIdx_x + 128])
        in_thread_A_temp_1[0] = A_temp_1
        A_temp_2 = T.bind(in_thread_A_temp_1[0] + A_shared_1[threadIdx_x + 256])
        in_thread_A_temp_1[0] = A_temp_2
        A_temp_3 = T.bind(in_thread_A_temp_1[0] + A_shared_1[threadIdx_x + 384])
        in_thread_A_temp_1[0] = A_temp_3
        cross_thread_A_temp_1 = T.decl_buffer((1,), data=cross_thread_A_temp.data, scope="local")
        with T.attr(
            T.comm_reducer(lambda x0, y0: x0 + y0, [T.float32(0)]),
            "reduce_scope",
            T.reinterpret(T.uint64(0), dtype="handle"),
        ):
            T.tvm_thread_allreduce(
                T.uint32(1),
                in_thread_A_temp_1[0],
                T.bool(True),
                cross_thread_A_temp_1[0],
                threadIdx_x,
            )

    @T.prim_func(private=True)
    def expected(A: T.Buffer((8192,), "float32")):
        blockIdx_x = T.launch_thread("blockIdx.x", 16)
        A_shared_1 = T.alloc_buffer((512,), "float32", scope="shared")
        in_thread_A_temp_1 = T.alloc_buffer((1,), "float32", scope="local")
        cross_thread_A_temp_1 = T.alloc_buffer((1,), "float32", scope="local")
        threadIdx_x = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        A_shared_1_1 = T.decl_buffer((512,), data=A_shared_1.data, scope="shared")
        for ax0 in range(512):
            A_shared_1_1[ax0] = A[blockIdx_x * 512 + ax0]
        in_thread_A_temp_1_1 = T.decl_buffer((1,), data=in_thread_A_temp_1.data, scope="local")
        in_thread_A_temp_1_1[0] = T.float32(0)
        T.tvm_storage_sync("shared")
        A_temp_0 = T.bind(in_thread_A_temp_1_1[0] + A_shared_1_1[threadIdx_x])
        in_thread_A_temp_1_1[0] = A_temp_0
        A_temp_1 = T.bind(in_thread_A_temp_1_1[0] + A_shared_1_1[threadIdx_x + 128])
        in_thread_A_temp_1_1[0] = A_temp_1
        A_temp_2 = T.bind(in_thread_A_temp_1_1[0] + A_shared_1_1[threadIdx_x + 256])
        in_thread_A_temp_1_1[0] = A_temp_2
        A_temp_3 = T.bind(in_thread_A_temp_1_1[0] + A_shared_1_1[threadIdx_x + 384])
        in_thread_A_temp_1_1[0] = A_temp_3
        cross_thread_A_temp_1_1 = T.decl_buffer((1,), data=cross_thread_A_temp_1.data, scope="local")
        T.attr(
            T.comm_reducer(lambda x0, y0: x0 + y0, [T.float32(0)]),
            "reduce_scope",
            T.reinterpret(T.uint64(0), dtype="handle"),
        )
        T.tvm_thread_allreduce(
            T.uint32(1),
            in_thread_A_temp_1_1[0],
            T.bool(True),
            cross_thread_A_temp_1_1[0],
            threadIdx_x,
        )

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    tvm.ir.assert_structural_equal(mod["main"], expected)


@tilelang.testing.requires_cuda
def test_sync_shared_dyn_stmatrix_loop_hoist():
    @T.prim_func
    def func():
        buf_dyn_shmem = T.alloc_buffer((98304,), "uint8", scope="shared.dyn")
        tx = T.launch_thread("threadIdx.x", 384)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        for i in T.unroll(8):
            off = (
                i // 4 * 8192
                + tx // 32 * 1024
                + tx % 16 * 64
                + (tx % 8 // 4 + i % 4 // 2) % 2 * 32
                + (tx % 4 // 2 + i % 2) % 2 * 16
                + (tx % 32 // 16 + tx % 2) % 2 * 8
            )
            T.evaluate(
                T.call_intrin(
                    "handle",
                    tvm.tirx.op.Op.get("tl.ptx_stmatrix"),
                    T.int32(0),
                    T.int32(4),
                    T.tvm_access_ptr(
                        T.type_annotation("uint8"),
                        buf_dyn_shmem.data,
                        off,
                        98304 - off,
                        2,
                    ),
                    T.int32(2),
                )
            )

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    lowered = mod["main"]
    syncs = _storage_syncs(lowered, "shared.dyn")
    assert syncs
    loops = collect_nodes(lowered, tirx.For)
    assert len(loops) == 1 and loops[0].kind == tirx.ForKind.UNROLLED
    assert int(loops[0].extent) == 8
    assert not _storage_syncs(loops[0], "shared.dyn")
    for call in syncs:
        _assert_stmt_order(lowered, _sync_stmt(lowered, call), loops[0])


@tilelang.testing.requires_cuda
def test_loop_carry_no_dependency_same_index():
    """Test that A[i] write followed by A[i] read in a loop does NOT need barrier.

    After iteration shift analysis:
    - Iteration i writes A[i]
    - Iteration i+1 reads A[i+1] (shifted from A[i])
    - A[i] vs A[i+1] are disjoint, so no loop-carried dependency
    """

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        for i in range(10):
            # Each iteration writes to A[tx], then reads from A[tx]
            # No loop-carried dependency because different iterations
            # access different locations
            temp_shared[tx] = T.float32(i)
            result_local[0] = result_local[0] + temp_shared[tx]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    # Should NOT have sync inside the loop since A[tx] in iteration i
    # does not conflict with A[tx] in iteration i+1 (they're different threads' data)
    # The key insight: same thread writes and reads its own location
    assert not _storage_syncs(lowered)


@tilelang.testing.requires_cuda
def test_loop_carry_with_cross_thread_dependency():
    """Test loop-carried dependency where different threads access overlapping locations.

    In this test:
    - Thread tx writes to A[tx]
    - Then reads from A[(tx + 127) % 128] (neighbor's data from previous iteration)

    After iteration shift analysis, we compare:
    - Iteration i: thread tx writes A[tx]
    - Iteration i+1: thread tx reads A[(tx + 127) % 128]

    This creates a cross-thread dependency where thread tx+1's write conflicts
    with thread tx's read in the next iteration, requiring a barrier.
    """

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        for i in range(10):
            # Each thread writes to its own location
            temp_shared[tx] = T.float32(i)
            # Then reads from neighbor (creates cross-thread dependency)
            result_local[0] = result_local[0] + temp_shared[(tx + 127) % 128]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    # Should have sync because thread tx reads from thread (tx+127)%128's location
    # This is a WAR hazard across threads
    assert _storage_syncs(lowered)


@pytest.mark.parametrize(
    "start, stop, step, expected_syncs",
    [
        pytest.param(0, 2, None, 0, id="default_step"),
        pytest.param(0, 2, 1, 0, id="unit_step"),
        pytest.param(0, 6, 2, 1, id="non_unit_step"),
        pytest.param(3, 9, 2, 1, id="nonzero_start"),
        pytest.param(3, 8, 2, 1, id="nondivisible_extent"),
        pytest.param(3, 5, 2, 0, id="single_iteration"),
        pytest.param(3, 4, 2, 0, id="extent_smaller_than_step"),
    ],
)
@pytest.mark.parametrize("canonicalize", [False, True])
@tilelang.testing.requires_cuda
def test_loop_carry_respects_loop_step(start, stop, step, expected_syncs, canonicalize):
    """Raw and canonicalized steps must agree on adjacent-iteration hazards."""

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer((4, 32), dtype="float32", scope="shared")
        result_local = T.alloc_buffer((1,), dtype="float32", scope="local")
        tx = T.launch_thread("threadIdx.x", 32)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        temp_shared[0, tx] = T.float32(0)
        temp_shared[1, tx] = T.float32(0)
        temp_shared[2, tx] = T.float32(0)
        temp_shared[3, tx] = T.float32(0)
        T.tvm_storage_sync("shared")
        # Use TVM's serial builder to retain For.step; TileLang normalizes it.
        for i in T.serial(start, stop, step=step):
            temp_shared[i % 4, tx] = T.Cast("float32", i)
            result_local[0] = result_local[0] + temp_shared[(i + 2) % 4, (tx + 1) % 32]

    mod = tvm.IRModule({"main": func})
    if canonicalize:
        mod = tvm.s_tir.transform.CanonicalizeLoop()(mod)
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    loops = collect_nodes(lowered, tirx.For)
    assert len(loops) == 1
    loop = loops[0]
    syncs = _storage_syncs(loop)
    assert len(syncs) == expected_syncs
    if expected_syncs:
        # The read must finish before the next iteration overwrites its row.
        writes = [store for store in collect_nodes(loop, tirx.BufferStore) if store.buffer.scope() == "shared"]
        assert len(writes) == 1
        _assert_stmt_order(loop.body, _sync_stmt(loop, syncs[0]), writes[0])


@pytest.mark.parametrize("canonicalize", [False, True])
@tilelang.testing.requires_cuda
def test_loop_carry_non_unit_step_last_pair(canonicalize):
    """The final valid pair must remain in the loop-carried dependency domain."""

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer((24, 32), dtype="float32", scope="shared")
        result_local = T.alloc_buffer((1,), dtype="float32", scope="local")
        tx = T.launch_thread("threadIdx.x", 32)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        for j in range(24):
            temp_shared[j, tx] = T.float32(0)
        T.tvm_storage_sync("shared")
        for i in range(3, 13, 3):
            temp_shared[i, tx] = T.Cast("float32", i)
            # Only i=9 -> i=12 aliases across neighboring threads.
            result_local[0] = result_local[0] + temp_shared[21 - i, (tx + 1) % 32]

    mod = tvm.IRModule({"main": func})
    if canonicalize:
        mod = tvm.s_tir.transform.CanonicalizeLoop()(mod)
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    # The initialization loop must not count as a loop-carried barrier.
    loops = [
        loop
        for loop in collect_nodes(lowered, tirx.For)
        if any(load.buffer.scope() == "shared" for load in collect_nodes(loop, tirx.BufferLoad))
    ]
    assert len(loops) == 1
    loop = loops[0]
    syncs = _storage_syncs(loop)
    assert len(syncs) == 1
    writes = [store for store in collect_nodes(loop, tirx.BufferStore) if store.buffer.scope() == "shared"]
    assert len(writes) == 1
    _assert_stmt_order(loop.body, _sync_stmt(loop, syncs[0]), writes[0])


@tilelang.testing.requires_cuda
def test_loop_carry_modulo_buffering():
    """Test that A[i%2] write followed by A[i%2] read does NOT need barrier (double buffering).

    After iteration shift analysis:
    - Iteration i writes A[i%2]
    - Iteration i+1 reads A[(i+1)%2] (shifted from A[i%2])
    - A[i%2] vs A[(i+1)%2] are disjoint (0 vs 1 or 1 vs 0), so no dependency
    """

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer([2, 64], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        for i in range(10):
            # Double buffering pattern: write to buffer[i%2], read from buffer[i%2]
            # After shift: write buffer[i%2], read buffer[(i+1)%2]
            # These are different buffers, so no conflict
            temp_shared[i % 2, tx] = T.float32(i)
            result_local[0] = result_local[0] + temp_shared[i % 2, tx]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    # Each thread owns both slots, including across iterations.
    assert not _storage_syncs(lowered)


@tilelang.testing.requires_cuda
def test_loop_carry_different_indices():
    """Test that A[i] write followed by A[i+1] read does NOT need barrier.

    After iteration shift analysis:
    - Iteration i writes A[i]
    - Iteration i+1 reads A[i+2] (shifted from A[i+1], becomes A[(i+1)+1] = A[i+2])
    - A[i] vs A[i+2] are disjoint, so no loop-carried dependency
    """

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 1)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        for i in range(10):
            # Write to A[i], read from A[i+1]
            # After shift: comparing A[i] (write) vs A[i+2] (read from i+1 shifted)
            # No overlap, no dependency
            temp_shared[i] = T.float32(i)
            result_local[0] = result_local[0] + temp_shared[i + 1]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    assert not _storage_syncs(lowered)


# =============================================================================
# Tests for non-uniform if condition sync hoisting
# =============================================================================


@tilelang.testing.requires_cuda
def test_sync_hoist_non_uniform_if_with_threadidx():
    """Test that sync is hoisted when if condition directly depends on threadIdx.

    When the if condition uses threadIdx, different threads may take different
    branches. If a sync is needed inside the if, it must be hoisted to before
    the if statement to avoid deadlock.
    """

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        # First, all threads write to shared memory
        temp_shared[tx] = T.float32(tx)
        # Non-uniform condition: only some threads enter the if
        if tx < 64:
            # Inside the if, we read from shared memory
            # This needs a sync, but since condition is non-uniform,
            # the sync must be hoisted to before the if
            result_local[0] = temp_shared[tx + 64]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    guard = _guard(lowered, _thread_var(lowered) < 64)
    syncs = _storage_syncs(lowered)
    assert syncs and not _storage_syncs(guard)
    writes = [store for store in collect_nodes(lowered, tirx.BufferStore) if store.buffer.scope() == "shared"]
    assert len(writes) == 1
    for call in syncs:
        _assert_stmt_order(lowered, writes[0], _sync_stmt(lowered, call), guard)


def test_no_sync_for_thread_private_read_inside_non_uniform_if():
    """A thread-private read guarded by a non-uniform condition needs no barrier.

    This is the shape that caused the original deadlock report: the condition
    reads shared memory at a threadIdx-dependent index, so a barrier inside the
    branch would hang. The guarded access is ``data_shared[tx]`` though -- the
    slot this very thread wrote just above -- so no two threads reach the same
    address and there is nothing to order.
    """

    @T.prim_func(private=True)
    def func():
        token_ids = T.alloc_buffer([128], dtype="int32", scope="shared")
        data_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        # First phase: all threads write to data_shared
        data_shared[tx] = T.float32(tx)
        # Non-uniform condition: reads shared memory with threadIdx-dependent index
        # token_ids[tx] can be different for each thread (e.g., some are -1, some are valid)
        if token_ids[tx] != -1:
            # Inside the if, we read from data_shared
            result_local[0] = data_shared[tx]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    assert not _storage_syncs(lowered)


@tilelang.testing.requires_cuda
def test_sync_inside_uniform_if_blockidx():
    """Test that sync can stay inside if when condition is uniform (blockIdx).

    When the if condition only depends on blockIdx (same for all threads in a block),
    all threads take the same branch, so sync inside the if is safe.
    """

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 4)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        # First, all threads write to shared memory
        temp_shared[tx] = T.float32(tx)
        # Uniform condition: blockIdx is same for all threads in a block
        if bx < 2:
            # Sync inside uniform if is safe - all threads in this block
            # will either all enter or all skip this branch
            result_local[0] = temp_shared[(tx + 64) % 128]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    # Should have sync (either inside or outside the if is fine for uniform condition)
    assert _storage_syncs(lowered)


@tilelang.testing.requires_cuda
def test_sync_inside_uniform_if_runtime_block_uniform_condition():
    """Runtime-loaded but block-uniform conditions should keep syncs in the if."""

    @T.prim_func(private=True)
    def func(flags: T.Buffer((4,), "int32")):
        temp_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 4)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        if flags[bx] > 0:
            temp_shared[tx] = T.float32(tx)
            result_local[0] = temp_shared[(tx + 64) % 128]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    flags = lowered.buffer_map[lowered.params[0]]
    guard = _guard(lowered, tirx.BufferLoad(flags, [_thread_var(lowered, "blockIdx.x")]) > 0)
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    assert len(syncs) == 1
    _assert_shared_write_sync_read(guard.then_case, syncs[0])


def test_sync_inside_uniform_local_guard_at_max_block_size():
    @T.prim_func(private=True)
    def func(flag: T.int32):
        shared = T.alloc_buffer((1024,), dtype="int32", scope="shared")
        gate = T.alloc_buffer((1,), dtype="int32", scope="local")
        result = T.alloc_buffer((1,), dtype="int32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 1024)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        gate[0] = flag
        if gate[0] > 0:
            shared[tx] = tx
            result[0] = shared[(tx + 1) % 1024]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    (guard,) = collect_nodes(lowered, tirx.IfThenElse)
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    assert len(syncs) == 1
    _assert_shared_write_sync_read(guard.then_case, syncs[0])


@pytest.mark.parametrize("thread_dependent", [False, True])
def test_sync_inside_any_of_access_ptr_guard(thread_dependent, capfd):
    """Special call-arg annotations (tvm_access_ptr, type_annotation) must not make uniform calls appear stateful."""

    @T.prim_func(private=True)
    def func(mask: T.Buffer((128,), "int32"), out: T.Buffer((128,), "int32")):
        shared = T.alloc_buffer((128,), dtype="int32", scope="shared")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        offset = tx if thread_dependent else T.int32(0)
        if T.call_intrin(
            "bool",
            tvm.tirx.op.Op.get("tl.any_of"),
            T.tvm_access_ptr(T.type_annotation("int32"), mask.data, offset, 1, 1),
        ):
            shared[tx] = tx
            out[tx] = shared[tx ^ 64]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    (guard,) = collect_nodes(lowered, tirx.IfThenElse)
    if thread_dependent:
        assert "Hoisting sync out of an if" in capfd.readouterr().err
        assert not _storage_syncs(guard.then_case)
    else:
        syncs = _assert_syncs_inside(lowered, guard.then_case)
        assert len(syncs) == 1


@tilelang.testing.requires_cuda
def test_sync_hoist_nested_non_uniform_if():
    """Test sync hoisting with nested if statements where outer is non-uniform."""

    @T.prim_func(private=True)
    def func():
        temp_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        # Write to shared memory
        temp_shared[tx] = T.float32(tx)
        # Outer non-uniform condition
        if tx < 64:
            # Inner condition (also non-uniform)
            if tx < 32:
                # Sync needed here must be hoisted all the way out
                result_local[0] = temp_shared[tx + 64]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    guard = _guard(lowered, _thread_var(lowered) < 64)
    syncs = _storage_syncs(lowered)
    assert syncs and not _storage_syncs(guard)
    writes = [store for store in collect_nodes(lowered, tirx.BufferStore) if store.buffer.scope() == "shared"]
    assert len(writes) == 1
    for call in syncs:
        _assert_stmt_order(lowered, writes[0], _sync_stmt(lowered, call), guard)


def test_no_sync_for_thread_private_read_inside_non_uniform_if_in_loop():
    """Same shape as above inside a loop, and still thread private.

    Iteration ``k`` writes ``data_shared[tx]`` and the guarded read of iteration
    ``k`` or ``k + 1`` targets the same slot, always from the same thread, so
    program order already orders them.
    """

    @T.prim_func(private=True)
    def func():
        token_ids = T.alloc_buffer([128], dtype="int32", scope="shared")
        data_shared = T.alloc_buffer([128], dtype="float32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        for k in range(2):
            # Write to shared memory
            data_shared[tx] = T.float32(tx + k)
            # Non-uniform if inside loop
            if token_ids[tx] != -1:
                result_local[0] = result_local[0] + data_shared[tx]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    assert not _storage_syncs(lowered)


@tilelang.testing.requires_cuda
def test_no_sync_needed_uniform_accesses():
    """Test that no extra sync is added when accesses are already safe.

    When each thread only accesses its own data (no cross-thread dependency),
    no sync is needed even inside an if statement.
    """

    @T.prim_func(private=True)
    def func():
        temp_local = T.alloc_buffer([1], dtype="float32", scope="local")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        temp_local[0] = T.float32(tx)
        # Non-uniform condition but no shared memory access
        if tx < 64:
            result_local[0] = temp_local[0]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    # No sync needed - only local memory is accessed
    assert not _storage_syncs(lowered)


def test_no_sync_for_thread_private_write_read_by_if_condition_in_loop():
    """A non-uniform condition reading the slot the same thread just wrote.

    The write and the condition's read are both ``token_ids[tx]``, so the pair is
    thread private even though the condition is divergent and sits in a loop.
    """

    @T.prim_func(private=True)
    def func():
        token_ids = T.alloc_buffer([128], dtype="int32", scope="shared")
        result_local = T.alloc_buffer([1], dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        result_local[0] = T.float32(0)
        for k in range(2):
            # Write to shared memory
            token_ids[tx] = T.int32(k - 2)
            # Non-uniform if inside loop
            if token_ids[tx] >= 0:
                result_local[0] = T.float32(1)

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    assert not _storage_syncs(lowered)


@tilelang.testing.requires_cuda
def test_cross_thread_waw_with_shifted_partition_requires_sync():
    """A later writer can target a slot owned by another thread."""

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        s[tx] = T.cast(tx, "float32")
        if tx < 6:
            s[tx + 10] = T.float32(99)

    lowered = _device_func(run_passes(func))
    syncs = _storage_syncs(lowered)
    assert len(syncs) == 1
    first_write = collect_nodes(lowered, tirx.BufferStore)[0]
    guard = _guard(lowered, _thread_var(lowered) < 6)
    _assert_stmt_order(lowered, first_write, _sync_stmt(lowered, syncs[0]), guard)


@tilelang.testing.requires_cuda
def test_provably_disjoint_waw_partitions_need_no_sync():
    """Disjoint write partitions should not acquire a conservative barrier."""

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        s[tx] = T.cast(tx, "float32")
        s[tx + 64] = T.float32(99)

    lowered = _device_func(run_passes(func))
    assert not _storage_syncs(lowered), "Disjoint partitions need no barrier"


@pytest.mark.parametrize("active_threads", [6, 64])
@tilelang.testing.requires_cuda
def test_thread_private_waw_needs_no_sync(active_threads):
    """Thread-private writes remain ordered even when participation differs."""

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((64,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        s[tx] = T.cast(tx, "float32")
        if tx < active_threads:
            s[tx] = T.float32(99)

    lowered = _device_func(run_passes(func))
    assert not _storage_syncs(lowered), "Thread-private writes need no barrier"


@tilelang.testing.requires_cuda
def test_waw_bind_definition_uses_per_thread_instances():
    """Bind definitions must not collapse the two WAW thread instances."""

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        idx: T.int32 = tx + 10
        s[idx - 10] = T.cast(tx, "float32")
        if tx < 6:
            s[idx] = T.float32(99)

    lowered = _device_func(run_passes(func))
    assert _storage_syncs(lowered), "Bind sharing hid a cross-thread WAW hazard"


@tilelang.testing.requires_cuda
def test_partial_sync_non_warp_multiple_rejected():
    """Regression test for issue #2556: a required barrier inside a divergent
    region that splits a warp must be a compile-time error, not silently
    dropped or lowered to an invalid partial barrier."""
    import pytest

    @T.prim_func(private=True)
    def func():
        S = T.alloc_buffer((64,), dtype="float32", scope="shared")
        acc = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        # 48 participating threads: not a warp multiple.
        if tx < 48:
            acc[0] = T.float32(0)
            for i in range(2):
                S[tx] = T.float32(1)
                # Cross-thread read: planner must insert a sync here.
                acc[0] += S[47 - tx]

    mod = tvm.IRModule({"main": func})
    with pytest.raises(Exception, match="not warp-uniform"):
        tilelang.transform.ThreadSync("shared")(mod)


@tilelang.testing.requires_cuda
def test_partial_sync_warp_multiple_still_lowered():
    """Control for issue #2556: the same pattern with a warp-multiple
    participating thread count must still lower to a partial barrier."""

    @T.prim_func(private=True)
    def func():
        S = T.alloc_buffer((64,), dtype="float32", scope="shared")
        acc = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        # 32 participating threads: exactly one warp.
        if tx < 32:
            acc[0] = T.float32(0)
            for i in range(2):
                S[tx] = T.float32(1)
                acc[0] += S[31 - tx]

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    guard = _guard(lowered, _thread_var(lowered) < 32)
    syncs = _assert_syncs_inside(lowered, guard.then_case, arg_count=3)
    _assert_partial_sync_params(syncs, 32)
    assert not _storage_syncs(guard)


@pytest.mark.parametrize(
    ("guard_kind", "participant_count"),
    [("combined", 64), ("bitwise", 96), ("uint32_bitwise", 96), ("uint64_bitwise_not", 96)],
)
def test_partial_sync_preserves_static_warps_inside_guard(guard_kind, participant_count):
    def condition(flag, tx):
        if guard_kind == "combined":
            return tirx.And(flag > 0, tx < 64)
        if guard_kind == "bitwise":
            return ((tx & 63) >> 5) == 0
        if guard_kind == "uint32_bitwise":
            u32 = tirx.Cast("uint32", tx)
            return tirx.EQ(
                tirx.Call(
                    "uint32",
                    tvm.ir.Op.get("tirx.shift_right"),
                    [tirx.bitwise_and(u32, tirx.IntImm("uint32", 63)), tirx.IntImm("uint32", 5)],
                ),
                tirx.IntImm("uint32", 0),
            )
        u64 = tirx.Cast("uint64", tx)
        return tirx.NE(tirx.bitwise_and(tirx.bitwise_not(u64), tirx.IntImm("uint64", 32)), tirx.IntImm("uint64", 0))

    @T.prim_func(private=True)
    def func(flag: T.int32):
        shared = T.alloc_buffer((192,), dtype="int32", scope="shared")
        local = T.alloc_buffer((1,), dtype="int32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 192)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if condition(flag, tx):
            shared[tx] = tx
            local[0] = shared[tx ^ 1]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    guard = _guard(lowered, condition(lowered.params[0], _thread_var(lowered)))
    syncs = _assert_syncs_inside(lowered, guard.then_case, arg_count=3)
    _assert_partial_sync_params(syncs, participant_count)
    assert len(syncs) == 1
    _assert_shared_write_sync_read(guard.then_case, syncs[0])
    assert not _storage_syncs(lowered)


def test_partial_sync_preserves_cross_group_order():
    @T.prim_func(private=True)
    def func(data: T.Buffer((192,), "int32"), out: T.Buffer((128,), "int32"), flag: T.int32):
        a = T.alloc_buffer((128,), "int32", scope="shared")
        b = T.alloc_buffer((64,), "int32", scope="shared")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        a[tx] = data[tx]
        if flag > 0 and tx < 64:
            b[tx] = data[128 + tx]
            out[tx] = b[tx ^ 32] + a[tx + 64]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    guard = _guard(lowered, tirx.And(lowered.params[2] > 0, _thread_var(lowered) < 64))
    full_syncs = _storage_syncs(lowered)
    assert len(full_syncs) == 1
    a_write = next(store for store in collect_nodes(lowered, tirx.BufferStore) if store.buffer.name == "a")
    _assert_stmt_order(lowered, a_write, _sync_stmt(lowered, full_syncs[0]), guard)
    partial_syncs = _storage_syncs(guard.then_case, arg_count=3)
    assert len(partial_syncs) == 1
    _assert_partial_sync_params(partial_syncs, 64)
    b_write, out_write = [store for store in collect_nodes(guard.then_case, tirx.BufferStore)]
    _assert_stmt_order(guard.then_case, b_write, _sync_stmt(guard.then_case, partial_syncs[0]), out_write)


@pytest.mark.parametrize("atomic", [False, True])
def test_partial_sync_does_not_assume_atomic_result_is_uniform(atomic, capfd):
    from tilelang import language as TL

    def get_flag(counter, flag):
        return TL.atomic_add(counter[0], 1, return_prev=True) if atomic else flag

    @T.prim_func(private=True)
    def func(flag: T.int32, counter: T.Buffer((1,), "int32"), out: T.Buffer((128,), "int32")):
        shared = T.alloc_buffer((64,), dtype="int32", scope="shared")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        ticket: T.int32 = get_flag(counter, flag)
        if ticket < 17 and tx < 64:
            shared[tx] = tx
            out[tx] = shared[tx ^ 1]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    syncs = _storage_syncs(lowered, arg_count=3)
    if atomic:
        assert "Hoisting sync out of an if" in capfd.readouterr().err
        assert not syncs
    else:
        _assert_partial_sync_params(syncs, 64)
        assert len(syncs) == 1


def test_uniform_read_in_pure_call_keeps_full_sync_inside_guard():
    @T.prim_func(private=True)
    def func(flag: T.Buffer((1,), "float32"), out: T.Buffer((128,), "int32")):
        shared = T.alloc_buffer((128,), "int32", scope="shared")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if T.exp(flag[0]) > 2:
            shared[tx] = tx
            out[tx] = shared[tx ^ 64]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    (guard,) = collect_nodes(lowered, tirx.IfThenElse)
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    assert len(syncs) == 1


def test_partial_sync_does_not_assume_private_load_is_uniform(capfd):
    @T.prim_func(private=True)
    def func(out: T.Buffer((128,), "int32")):
        gate = T.alloc_buffer((1,), "int32", scope="local")
        shared = T.alloc_buffer((64,), "int32", scope="shared")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        gate[0] = tx + 1
        if gate[0] < 32 and tx < 64:
            shared[tx] = tx
            out[tx] = shared[(tx + 1) % 31]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    assert "Hoisting sync out of an if" in capfd.readouterr().err
    assert not _storage_syncs(lowered, arg_count=3)


@pytest.mark.parametrize(
    ("inner_kind", "expected_count"),
    [
        ("dense", 64),
        ("sparse_bitwise", 96),
        ("unaligned_split", None),
        ("even_lanes_split", None),
        ("combined_explicit_split", None),
    ],
)
def test_partial_sync_nested_inside_uniform_private_guard(inner_kind, expected_count):
    """Uniform or combined local guards must not bypass static evaluation or split-warp checks."""

    def inner_cond(tx):
        if inner_kind == "dense":
            return tx < 64
        if inner_kind == "sparse_bitwise":
            return ((tx & 63) >> 5) == 0
        if inner_kind == "unaligned_split":
            return tirx.And(tx > 0, tx < 33)
        return tx % 2 == 0

    @T.prim_func(private=True)
    def func(flag: T.Buffer((1,), "int32"), out: T.Buffer((192,), "int32")):
        gate = T.alloc_buffer((1,), "int32", scope="local")
        shared = T.alloc_buffer((192,), "int32", scope="shared")
        tx = T.launch_thread("threadIdx.x", 192)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        gate[0] = flag[0]
        if inner_kind == "combined_explicit_split":
            if gate[0] > 0 and tx > 0 and tx < 33:
                T.tvm_storage_sync("shared")
        elif gate[0] > 0:
            if inner_cond(tx):
                shared[tx] = tx
                out[tx] = shared[(tx + 2) % 192 if inner_kind == "even_lanes_split" else (tx ^ 1)]

    mod = tvm.IRModule({"main": func})
    if expected_count is None:
        with pytest.raises(Exception, match="not warp-uniform"):
            tilelang.transform.ThreadSync("shared")(mod)
    else:
        lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
        guard = _guard(lowered, inner_cond(_thread_var(lowered)))
        syncs = _assert_syncs_inside(lowered, guard.then_case, arg_count=3)
        _assert_partial_sync_params(syncs, expected_count)
        assert len(syncs) == 1
        assert not _storage_syncs(lowered)


@pytest.mark.parametrize("case", ["aligned_bounded", "aligned_unconstrained", "split"])
def test_partial_sync_symbolic_extent_checks_warp_uniformity(case):
    @T.prim_func(private=True)
    def func(N: T.int32):
        shared = T.alloc_buffer((64,), "int32", scope="shared")
        out = T.alloc_buffer((1,), "int32", scope="local")
        tx = T.launch_thread("threadIdx.x", N)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if case != "aligned_unconstrained":
            T.assume(N >= 64)
        if tx < 64 if case != "split" else (tx > 0 and tx < 33):
            shared[tx] = tx
            out[0] = shared[tx ^ 1]

    mod = tvm.IRModule({"main": func})
    if case != "aligned_unconstrained":
        mod = tilelang.transform.InjectAssumes()(mod)
    if case == "aligned_bounded":
        lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
        syncs = _storage_syncs(lowered, arg_count=3)
        _assert_partial_sync_params(syncs, 64)
        assert len(syncs) == 1
    elif case == "aligned_unconstrained":
        with pytest.raises(Exception, match="Cannot determine the number of participating threads"):
            tilelang.transform.ThreadSync("shared")(mod)
    else:
        with pytest.raises(Exception, match="not warp-uniform"):
            tilelang.transform.ThreadSync("shared")(mod)


@pytest.mark.parametrize("mode", ["static_even_warps", "dynamic_unconstrained", "dynamic_with_premise", "unused_runtime_let"])
def test_partial_sync_let_expression_guard(mode, capfd):
    """Let-bound variables in guard expressions must be tracked and alpha-renamed across threads."""

    @T.prim_func(private=True)
    def func(n: T.int32):
        shared = T.alloc_buffer((128,), "int32", scope="shared")
        out = T.alloc_buffer((1,), "int32", scope="local")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 64:
            shared[tx] = tx
            out[0] = shared[tx ^ 1]

    tx = _thread_var(func)
    n_param = func.params[0]
    w = tirx.Var("w", "int32")
    if mode == "static_even_warps":
        let_cond = tirx.Let(w, tirx.floordiv(tx, 32), tirx.EQ(tirx.floormod(w, 2), 0))
    elif mode == "unused_runtime_let":
        let_cond = tirx.Let(w, tx + n_param, tirx.EQ(tirx.IntImm("int32", 1), tirx.IntImm("int32", 1)))
    else:
        let_cond = tirx.Let(w, tx + 1, tirx.LE(w, n_param))

    def rewrite_if(node):
        new_if = tirx.IfThenElse(let_cond, node.then_case, node.else_case)
        if mode == "dynamic_with_premise":
            return tirx.SeqStmt([tirx.AssertStmt(tirx.EQ(tirx.floormod(n_param, 128), 0), tirx.StringImm("aligned")), new_if])
        return new_if

    func = func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite_if, ["tirx.IfThenElse"]))
    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    (guard,) = collect_nodes(lowered, tirx.IfThenElse)
    if mode == "static_even_warps":
        syncs = _assert_syncs_inside(lowered, guard.then_case, arg_count=3)
        _assert_partial_sync_params(syncs, 64)
        assert len(syncs) == 1
        assert not _storage_syncs(lowered)
    elif mode == "dynamic_unconstrained":
        assert "Hoisting sync out of an if" in capfd.readouterr().err
        assert not _storage_syncs(guard.then_case)
    else:
        syncs = _assert_syncs_inside(lowered, guard.then_case)
        assert len(syncs) == 1


@pytest.mark.parametrize(
    "case", ["bind_dynamic", "bind_symbolic_split", "outer_constr", "outer_runtime_constr", "outer_runtime_warp_constr"]
)
def test_partial_sync_let_in_enclosing_context(case, capfd):
    """Let bindings inside enclosing binds/constraints must be alpha-renamed across threads."""

    @T.prim_func(private=True)
    def func(n: T.int32):
        shared = T.alloc_buffer((128,), "int32", scope="shared")
        out = T.alloc_buffer((1,), "int32", scope="local")
        tx = T.launch_thread("threadIdx.x", n if case == "bind_symbolic_split" else 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 64:
            if case == "bind_dynamic":
                shared[tx] = tx
                out[0] = shared[tx ^ 1]
            elif case in ("outer_constr", "outer_runtime_constr", "outer_runtime_warp_constr"):
                T.tvm_storage_sync("shared")
                T.tvm_storage_sync("shared.dyn")
            else:
                T.tvm_storage_sync("shared")

    tx = _thread_var(func)
    n_param = func.params[0]
    w = tirx.Var("w", "int32")
    k = tirx.Var("k", "int32")

    def rewrite(node):
        if case == "bind_dynamic":
            return tirx.SeqStmt([tirx.Bind(k, tirx.Let(w, tx + 1, w * 2)), tirx.IfThenElse(k <= n_param, node.then_case, None)])
        if case == "bind_symbolic_split":
            cond = tirx.And(tirx.And(tx < 64, k > 1), k <= 33)
            return tirx.SeqStmt([tirx.Bind(k, tirx.Let(w, tx + 1, w)), tirx.IfThenElse(cond, node.then_case, None)])
        if case == "outer_runtime_constr":
            gate = tx < n_param
        elif case == "outer_runtime_warp_constr":
            gate = tx // 32 < n_param
        else:
            gate = n_param > 0
        return tirx.IfThenElse(
            tirx.Let(w, tx + 1, tirx.EQ(w, tx + 1)),
            tirx.IfThenElse(tirx.And(tx < 64, gate), node.then_case, None),
            None,
        )

    func = func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.IfThenElse"]))
    mod = tvm.IRModule({"main": func})
    if case in ("outer_runtime_constr", "outer_runtime_warp_constr"):
        # n=32 or n=1 respectively admits only 32 lanes; a count of 64 is unsafe.
        with pytest.raises(Exception, match="runtime-divergent guard"):
            tilelang.transform.ThreadSync(["shared", "shared.dyn"])(mod)
    elif case == "bind_symbolic_split":
        with pytest.raises(Exception, match="not warp-uniform"):
            tilelang.transform.ThreadSync("shared")(mod)
    elif case == "bind_dynamic":
        lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
        (guard,) = collect_nodes(lowered, tirx.IfThenElse)
        assert "Hoisting sync out of an if" in capfd.readouterr().err
        assert not _storage_syncs(guard.then_case)
    else:
        lowered = tilelang.transform.ThreadSync(["shared", "shared.dyn"])(mod)["main"]
        shared_syncs = _storage_syncs(lowered, "shared", arg_count=3)
        dyn_syncs = _storage_syncs(lowered, "shared.dyn", arg_count=3)
        assert len(shared_syncs) == 1 and len(dyn_syncs) == 1
        _assert_partial_sync_params(shared_syncs + dyn_syncs, 64)
        # Both barriers have the same fixed participants under the same uniform gate.
        assert int(shared_syncs[0].args[1]) == int(dyn_syncs[0].args[1])
        assert not _storage_syncs(lowered, "shared") and not _storage_syncs(lowered, "shared.dyn")


@pytest.mark.parametrize("case", ["assume", "assert", "shifted_loop", "local_and_sparse"])
def test_partial_sync_sparse_group_preserved_under_assumes_asserts_and_shifted_loops(case):
    """Assumes, asserts, shifted constant-trip loops, and combined local guards must not degrade a partial sync to full-block."""

    @T.prim_func(private=True)
    def func(A: T.Buffer((128,), "int32"), N: T.int32):
        shared = T.alloc_buffer((128,), "int32", scope="shared")
        gate = T.alloc_buffer((1,), "int32", scope="local")
        out = T.alloc_buffer((1,), "int32", scope="local")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        gate[0] = A[0]
        if case == "assume":
            T.assume(A[tx] >= 0)
            if tx < 32 or tx >= 96:
                shared[tx] = A[tx]
                out[0] = shared[tx ^ 1]
        elif case == "assert":
            T.Assert(tx < N, "tx < N")
            if tx < 32 or tx >= 96:
                shared[tx] = A[tx]
                out[0] = shared[tx ^ 1]
        elif case == "shifted_loop":
            if tx < 32 or tx >= 96:
                for k in T.serial(tx, tx + 2):
                    shared[tx] = k
                    out[0] = shared[tx ^ 1]
        else:
            if gate[0] > 0 and (tx < 32 or tx >= 96):
                T.tvm_storage_sync("shared")

    mod = tvm.IRModule({"main": func})
    if case == "assume":
        mod = tilelang.transform.InjectAssumes()(mod)
    lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
    syncs = _storage_syncs(lowered, arg_count=3)
    assert len(syncs) >= 1
    _assert_partial_sync_params(syncs, 64)
    assert not _storage_syncs(lowered)


@pytest.mark.parametrize("case", ["loop_var_dynamic", "loop_var_const", "outer_singleton_loop"])
def test_partial_sync_hoists_under_thread_dependent_loop_range(case, capfd):
    """Thread-dependent loop ranges must not be treated as block-uniform or shared across threads."""

    @T.prim_func(private=True)
    def func(n: T.int32):
        shared = T.alloc_buffer((128,), "int32", scope="shared")
        out = T.alloc_buffer((1,), "int32", scope="local")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if case == "loop_var_dynamic":
            for i in T.serial(tx, tx + 4):
                if i < n:
                    shared[tx] = i
                    out[0] = shared[tx ^ 1]
        elif case == "loop_var_const":
            for i in T.serial(tx, tx + 4):
                if i < 64:
                    shared[tx] = i
                    out[0] = shared[tx ^ 1]
        else:
            for i in T.serial(tx // 32, tx // 32 + 1):
                if tx // 32 < n:
                    shared[tx] = tx
                    out[0] = shared[tx ^ 1]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    (guard,) = collect_nodes(lowered, tirx.IfThenElse)
    assert "Hoisting sync out of an if" in capfd.readouterr().err
    assert not _storage_syncs(guard.then_case)


@pytest.mark.parametrize("bound", [64, 65, 128])
@pytest.mark.parametrize("bind_count", [0, 1, 64])
def test_partial_sync_float_thread_guard(bound, bind_count):
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 64:
            T.tvm_storage_sync("shared")

    tx = _thread_var(func)
    value = tirx.Cast("float32", tx)
    binds = []
    for i in range(bind_count):
        var = tirx.Var(f"float_tx_{i}", "float32")
        binds.append(tirx.Bind(var, value))
        value = var
    condition = value < tirx.FloatImm("float32", float(bound))

    def rewrite(node):
        guarded = tirx.IfThenElse(condition, node.then_case, None)
        return tirx.SeqStmt([*binds, guarded]) if binds else guarded

    func = func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.IfThenElse"]))
    mod = tvm.IRModule({"main": func})
    if bound == 65:
        with pytest.raises(Exception, match="not warp-uniform"):
            tilelang.transform.ThreadSync("shared")(mod)
    else:
        lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
        if bound == 128:
            assert len(_storage_syncs(lowered)) == 1
            assert not _storage_syncs(lowered, arg_count=3)
        else:
            (sync,) = _storage_syncs(lowered, arg_count=3)
            _assert_partial_sync_params([sync], 64)
            assert not _storage_syncs(lowered)


@pytest.mark.parametrize("case", ["bfloat16", "float32_cast"])
def test_uniform_constant_non_int_guard_keeps_full_sync(case):
    @T.prim_func(private=True)
    def func():
        shared = T.alloc_buffer((128,), "int32", scope="shared")
        out = T.alloc_buffer((1,), "int32", scope="local")
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 64:
            shared[tx] = tx
            out[0] = shared[tx ^ 1]

    cond = (
        tirx.GT(tirx.FloatImm("bfloat16", 1.0), tirx.FloatImm("bfloat16", 0.0))
        if case == "bfloat16"
        else tirx.GT(tirx.Cast("float32", tirx.IntImm("int32", 1)), tirx.FloatImm("float32", 0.5))
    )
    func = func.with_body(
        tirx.stmt_functor.ir_transform(func.body, None, lambda node: tirx.IfThenElse(cond, node.then_case, None), ["tirx.IfThenElse"])
    )
    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    (guard,) = collect_nodes(lowered, tirx.IfThenElse)
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    assert len(syncs) == 1
    assert not _storage_syncs(lowered, arg_count=3)


@pytest.mark.parametrize(
    "case",
    [
        "symbolic_sparse",
        "symbolic_box_exceeds_extent",
        "symbolic_lower_bound_int16",
        "symbolic_lower_bound_int32_near_max",
        "symbolic_lower_bound_int32",
        "oversized_sparse",
        "oversized_coupled_2d",
    ],
)
def test_partial_sync_rejects_uncountable_symbolic_or_oversized_sparse_guard(case):
    @T.prim_func(private=True)
    def func(N: T.int32, N16: T.int16):
        tx = T.launch_thread(
            "threadIdx.x",
            N if case in ("symbolic_sparse", "symbolic_box_exceeds_extent") else (2080 if case == "oversized_sparse" else 32),
        )
        ty = T.launch_thread(
            "threadIdx.y",
            N16
            if case == "symbolic_lower_bound_int16"
            else (N if case.startswith("symbolic_lower_bound_") else (65 if case == "oversized_coupled_2d" else 1)),
        )
        tz = T.launch_thread("threadIdx.z", 1)
        if case == "symbolic_box_exceeds_extent":
            T.assume(N == 96)
            if tx >= 32 and tx < 128:
                T.tvm_storage_sync("shared")
        elif case == "symbolic_sparse":
            if tx < 128 and (tx // 32) % 2 == 0:
                T.tvm_storage_sync("shared")
        elif case == "symbolic_lower_bound_int16":
            if ty >= T.int16(1):
                T.tvm_storage_sync("shared")
        elif case == "symbolic_lower_bound_int32_near_max":
            if ty >= 2147483645:
                T.tvm_storage_sync("shared")
        elif case == "symbolic_lower_bound_int32":
            if ty >= 1:
                T.tvm_storage_sync("shared")
        elif case == "oversized_sparse":
            if tx < 32 or tx >= 2048:
                T.tvm_storage_sync("shared")
        else:
            if tx + ty * 32 < 64:
                T.tvm_storage_sync("shared")

    mod = tvm.IRModule({"main": func})
    if case == "symbolic_box_exceeds_extent":
        mod = tilelang.transform.InjectAssumes()(mod)
    with pytest.raises(Exception, match="Cannot determine the number of participating threads"):
        tilelang.transform.ThreadSync("shared")(mod)


@pytest.mark.parametrize("case", ["assume_full", "if_sparse_full"])
def test_partial_sync_symbolic_extent_full_by_premise_emits_full_sync(case):
    @T.prim_func(private=True)
    def func(N: T.int32):
        tx = T.launch_thread("threadIdx.x", N)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if case == "assume_full":
            T.assume(N == 64)
            if tx < 128:
                T.tvm_storage_sync("shared")
        elif N == 64:
            if tx < 128 and (tx < 64 or tx >= 96):
                T.tvm_storage_sync("shared")

    mod = tvm.IRModule({"main": func})
    if case == "assume_full":
        mod = tilelang.transform.InjectAssumes()(mod)
    lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
    assert len(_storage_syncs(lowered)) == 1
    assert not _storage_syncs(lowered, arg_count=3)


def test_partial_sync_runtime_divergent_with_statically_full_uint64_guard():
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if T.call_intrin("int32", tirx.op.Op.get("tl.get_warp_idx")) == 0:
            if tirx.bitwise_not(tirx.Cast("uint64", tx)) > tirx.IntImm("uint64", 0):
                T.tvm_storage_sync("shared")

    # The inner predicate is true for every thread, but only warp zero reaches it.
    with pytest.raises(Exception, match="runtime-divergent guard"):
        tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))


@pytest.mark.parametrize("form", ["full_and", "full_or", "partial_and", "or", "xor", "not"])
def test_boolean_bitwise_guard(form):
    def condition(tx):
        if form == "full_and":
            return tirx.bitwise_and(tx < 128, tx < 256)
        if form == "full_or":
            return tirx.bitwise_or(tx < 64, tx >= 64)
        if form == "partial_and":
            return tirx.bitwise_and(tx < 64, tx < 96)
        if form == "or":
            return tirx.bitwise_or(tx < 32, tx >= 96)
        if form == "xor":
            return tirx.bitwise_xor(tx < 96, tx < 32)
        return tirx.bitwise_not(tx >= 64)

    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if condition(tx):
            T.tvm_storage_sync("shared")

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    (guard,) = collect_nodes(lowered, tirx.IfThenElse)
    if form in ("full_and", "full_or"):
        assert len(_assert_syncs_inside(lowered, guard.then_case)) == 1
    else:
        syncs = _assert_syncs_inside(lowered, guard.then_case, arg_count=3)
        _assert_partial_sync_params(syncs, 64)
        assert len(syncs) == 1


def test_partial_sync_rejects_overshift():
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 64:
            T.tvm_storage_sync("shared")

    tx = _thread_var(func)
    cond = tirx.EQ(
        tirx.Call("int32", tvm.ir.Op.get("tirx.shift_left"), [tx, tirx.IntImm("int32", 32)]),
        tirx.IntImm("int32", 0),
    )
    func = func.with_body(
        tirx.stmt_functor.ir_transform(
            func.body, None, lambda node: tirx.IfThenElse(cond, node.then_case, node.else_case), ["tirx.IfThenElse"]
        )
    )
    mod = tvm.IRModule({"main": func})
    with pytest.raises(Exception, match="Shift amount must be non-negative and less than 32"):
        tilelang.transform.ThreadSync("shared")(mod)


def test_partial_sync_visits_each_use_of_a_shared_statement():
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 192)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if ((tx & 63) >> 5) == 0:
            T.tvm_storage_sync("shared")
        if tx < 64:
            T.tvm_storage_sync("shared")

    first, second = collect_nodes(func, tirx.Evaluate)
    body = tirx.stmt_functor.ir_transform(func.body, None, lambda node: first if node.same_as(second) else None, ["tirx.Evaluate"])
    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func.with_body(body)}))["main"]
    tx = _thread_var(lowered)
    sparse_calls = _storage_syncs(_guard(lowered, ((tx & 63) >> 5) == 0).then_case, arg_count=3)
    dense_calls = _storage_syncs(_guard(lowered, tx < 64).then_case, arg_count=3)
    _assert_partial_sync_params(sparse_calls, 96)
    _assert_partial_sync_params(dense_calls, 64)
    assert len(sparse_calls) == len(dense_calls) == 1
    assert int(sparse_calls[0].args[1]) != int(dense_calls[0].args[1])
    assert not _storage_syncs(lowered)


def test_partial_sync_preserves_explicit_count_under_implicit_warp_index():
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 16)
        ty = T.launch_thread("threadIdx.y", 4)
        tz = T.launch_thread("threadIdx.z", 1)
        if T.call_intrin("int32", tirx.op.Op.get("tl.get_warp_idx")) == 0:
            T.evaluate(T.call_intrin("int32", "tirx.tvm_storage_sync", "shared", 1, 32))

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_90", "keys": ["cuda", "cutedsl"]})
    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func.with_attr("target", target)}))["main"]
    (sync,) = _storage_syncs(lowered, arg_count=3)
    assert int(sync.args[1]) == 1 and int(sync.args[2]) == 32
    assert not _storage_syncs(lowered)


@pytest.mark.parametrize("combined_scopes, same_threads", [(False, False), (True, False), (True, True)])
def test_partial_sync_ids_across_storage_scopes(combined_scopes, same_threads):
    """Disjoint groups stay isolated, while joint planning reuses IDs for one group."""
    dynamic_begin = 0 if same_threads else 64
    dynamic_end = dynamic_begin + 64

    @T.prim_func(private=True)
    def func():
        S = T.alloc_buffer((64,), dtype="float32", scope="shared")
        D = T.alloc_buffer((64,), dtype="float32", scope="shared.dyn")
        acc = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 64:
            for i in range(2):
                S[tx] = T.float32(1)
                acc[0] += S[63 - tx]
        if dynamic_begin <= tx and tx < dynamic_end:
            for i in range(2):
                D[tx - dynamic_begin] = T.float32(1)
                acc[0] += D[dynamic_end - 1 - tx]

    mod = tvm.IRModule({"main": func})
    if combined_scopes:
        mod = tilelang.transform.ThreadSync(["shared", "shared.dyn"])(mod)
    else:
        mod = tilelang.transform.ThreadSync("shared")(mod)
        mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    lowered = mod["main"]
    static_syncs = _storage_syncs(lowered, "shared", arg_count=3)
    dynamic_syncs = _storage_syncs(lowered, "shared.dyn", arg_count=3)
    _assert_partial_sync_params(static_syncs, 64)
    _assert_partial_sync_params(dynamic_syncs, 64)
    static_ids = {int(call.args[1]) for call in static_syncs}
    dynamic_ids = {int(call.args[1]) for call in dynamic_syncs}
    if same_threads:
        assert len(static_ids | dynamic_ids) == 1, "the same thread group needs only one named barrier"
    else:
        assert not static_ids & dynamic_ids, f"disjoint thread ranges share named barriers {static_ids & dynamic_ids}"


@pytest.mark.parametrize(
    ("target", "sparse_under_assume"),
    [
        ("cuda", False),
        ("rocm", False),
        ("metal", False),
        ("webgpu", False),
        ({"kind": "rocm", "thread_warp_size": 64}, True),
    ],
)
def test_partial_sync_checks_target_support(target, sparse_under_assume):
    @T.prim_func(private=True)
    def func(A: T.Buffer((256,), "int32")):
        tx = T.launch_thread("threadIdx.x", 256 if sparse_under_assume else 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if sparse_under_assume:
            T.assume(A[tx] >= 0)
            if tx < 64 or tx >= 192:
                T.tvm_storage_sync("shared")
        elif tx < 64:
            T.tvm_storage_sync("shared")

    mod = tvm.IRModule({"main": func.with_attr("target", tvm.target.Target(target))})
    if sparse_under_assume:
        mod = tilelang.transform.InjectAssumes()(mod)
    if target == "cuda":
        syncs = _storage_syncs(tilelang.transform.ThreadSync("shared")(mod)["main"], arg_count=3)
        _assert_partial_sync_params(syncs, 64)
    else:
        with pytest.raises(Exception, match="partial shared-memory sync is not supported"):
            tilelang.transform.ThreadSync("shared")(mod)


@pytest.mark.parametrize("target_name", ["rocm", "metal", "webgpu"])
def test_full_sync_remains_supported_on_other_targets(target_name):
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 128)
        T.tvm_storage_sync("shared")

    target = tvm.target.Target(target_name)
    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func.with_attr("target", target)}))["main"]
    assert len(_storage_syncs(lowered)) == 1


@pytest.mark.parametrize("reserved_count", [12, 13])
def test_partial_sync_respects_named_barrier_limit(reserved_count):
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 32:
            T.tvm_storage_sync("shared")

    def reserve_ids(node):
        explicit = [
            tirx.Evaluate(tirx.call_intrin("int32", "tirx.tvm_storage_sync", "shared", barrier_id, 32))
            for barrier_id in range(3, 3 + reserved_count)
        ]
        return tirx.SeqStmt([*explicit, node])

    body = tirx.stmt_functor.ir_transform(func.body, None, reserve_ids, ["tirx.Evaluate"])
    mod = tvm.IRModule({"main": func.with_body(body)})
    if reserved_count == 13:
        with pytest.raises(Exception, match="named barrier IDs exhausted"):
            tilelang.transform.ThreadSync("shared")(mod)
    else:
        lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
        syncs = _storage_syncs(lowered, arg_count=3)
        assert {int(call.args[1]) for call in syncs} == set(range(3, 16))


@pytest.mark.parametrize("primitive", ["sync2", "sync3", "arrive"])
@pytest.mark.parametrize("generated", [False, True])
def test_partial_sync_runtime_explicit_id_only_blocks_new_allocation(primitive, generated):
    @T.prim_func(private=True)
    def func(barrier_id: T.int32):
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < 64:
            T.evaluate(T.call_intrin("int32", "tirx.tvm_storage_sync", "shared", barrier_id, 64))
        else:
            T.tvm_storage_sync("shared")

    def rewrite_call(node):
        if node.op.same_as(tvm.ir.Op.get("tirx.tvm_storage_sync")) and len(node.args) == 3:
            if primitive == "sync2":
                return tirx.Call(node.dtype, node.op, node.args[:2])
            if primitive == "arrive":
                return tirx.call_intrin("handle", tvm.ir.Op.get("tl.named_barrier_arrive"), node.args[1], node.args[2])
        return node

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite_call, ["tirx.Call"])
    if primitive == "sync2":
        # A sync without an explicit count is reached by the whole CTA.
        (explicit,) = _storage_syncs(func.with_body(body), arg_count=2)

        def move_full_sync(node):
            statements = [tirx.Evaluate(explicit)]
            if generated:
                statements.append(tirx.IfThenElse(node.condition, node.else_case, None))
            return tirx.SeqStmt(statements) if generated else statements[0]

        body = tirx.stmt_functor.ir_transform(body, None, move_full_sync, ["tirx.IfThenElse"])
    elif not generated:
        body = tirx.stmt_functor.ir_transform(
            body, None, lambda node: tirx.IfThenElse(node.condition, node.then_case, None), ["tirx.IfThenElse"]
        )
    mod = tvm.IRModule({"main": func.with_body(body)})
    if generated:
        with pytest.raises(Exception, match="collision with an explicit runtime barrier ID"):
            tilelang.transform.ThreadSync("shared")(mod)
    else:
        lowered = tilelang.transform.ThreadSync("shared")(mod)["main"]
        op = "tl.named_barrier_arrive" if primitive == "arrive" else "tirx.tvm_storage_sync"
        (call,) = collect_calls(lowered, op=op)
        assert call.args[0 if primitive == "arrive" else 1].same_as(lowered.params[0])


@pytest.mark.parametrize("primitive", ["sync2", "arrive"])
def test_partial_sync_reserves_other_explicit_named_barrier_forms(primitive):
    @T.prim_func(private=True)
    def func():
        tx = T.launch_thread("threadIdx.x", 64)
        if tx < 32:
            T.tvm_storage_sync("shared")

    def add_explicit(node):
        if primitive == "sync2":
            explicit = tirx.call_intrin("int32", "tirx.tvm_storage_sync", "shared", 3)
        else:
            explicit = tirx.call_intrin("handle", tvm.ir.Op.get("tl.named_barrier_arrive"), 3, 64)
        return tirx.SeqStmt([tirx.Evaluate(explicit), node])

    body = tirx.stmt_functor.ir_transform(func.body, None, add_explicit, ["tirx.IfThenElse"])
    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func.with_body(body)}))["main"]
    (generated,) = _storage_syncs(lowered, arg_count=3)
    assert int(generated.args[1]) == 4
    assert int(generated.args[2]) == 32


def test_partial_sync_combined_scopes_reserve_explicit_ids():
    """An explicit ID stays reserved even when it has the same participants."""

    @T.prim_func(private=True)
    def func():
        S = T.alloc_buffer((64,), dtype="float32", scope="shared")
        D = T.alloc_buffer((64,), dtype="float32", scope="shared.dyn")
        acc = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 96)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx >= 32:
            T.evaluate(T.call_intrin("int32", "tirx.tvm_storage_sync", "shared", 3, 64))
            S[tx - 32] = T.float32(1)
            acc[0] = S[95 - tx]
            D[tx - 32] = acc[0]
            acc[0] = D[95 - tx]

    mod = tilelang.transform.ThreadSync(("shared", "shared.dyn"))(tvm.IRModule({"main": func}))
    static_syncs = _storage_syncs(mod["main"], "shared", arg_count=3)
    dynamic_syncs = _storage_syncs(mod["main"], "shared.dyn", arg_count=3)
    _assert_partial_sync_params(static_syncs + dynamic_syncs, 64)
    assert sum(int(call.args[1]) == 3 for call in static_syncs) == 1
    generated_ids = {int(call.args[1]) for call in static_syncs if int(call.args[1]) != 3}
    assert len(generated_ids) == 1
    assert {int(call.args[1]) for call in dynamic_syncs} == generated_ids


@pytest.mark.parametrize(
    ("predicate_form", "other_scope", "under_local_guard"),
    [
        ("direct", "shared.dyn", False),
        ("else", "shared.dyn", False),
        ("bind", "shared.dyn", False),
        ("direct", "shared", False),
        ("direct", "shared", True),
    ],
)
def test_partial_sync_distinct_sparse_groups_not_merged(predicate_form, other_scope, under_local_guard):
    """Equal bounds and counts do not identify groups with different middle warps."""

    @T.prim_func(private=True)
    def func(flag: T.int32):
        S = T.alloc_buffer((160,), dtype="float32", scope="shared")
        D = T.alloc_buffer((160,), dtype="float32", scope=other_scope)
        gate = T.alloc_buffer((1,), dtype="int32", scope="local")
        acc = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 192)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        gate[0] = flag
        # Warps {0, 2, 4} and {0, 3, 4} have the same bounding range and size.
        if tx < 160 and tx // 32 % 2 == 0:
            for i in range(2):
                S[tx] = T.float32(1)
                acc[0] = S[tx ^ 1]
        if tx < 160 and (tx < 32 or tx >= 96):
            for i in range(2):
                D[tx] = T.float32(1)
                acc[0] = D[tx ^ 1]

    tx = _thread_var(func)

    def rewrite_guard(node):
        if not isinstance(node, tirx.IfThenElse):
            return None
        if predicate_form == "else":
            return tirx.IfThenElse(tirx.Not(node.condition), tirx.Evaluate(0), node.then_case)
        if predicate_form == "bind":
            condition = tirx.Var("condition", "bool")
            alias = tirx.Var("alias", "bool")
            body = tirx.SeqStmt(
                [tirx.Bind(condition, node.condition), tirx.Bind(alias, condition), tirx.IfThenElse(alias, node.then_case, None)]
            )
            # Keep the bounding range explicit: this case checks whether the
            # density proof follows aliases for the holes inside that range.
            return tirx.IfThenElse(tx < 160, body, None)
        return None

    func = func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite_guard, ["tirx.IfThenElse"]))
    if under_local_guard:
        gate_buf = next(store.buffer for store in collect_nodes(func, tirx.BufferStore) if store.buffer.name == "gate")

        def wrap_local(seq):
            if len(seq.seq) == 3 and isinstance(seq.seq[1], tirx.IfThenElse) and isinstance(seq.seq[2], tirx.IfThenElse):
                return tirx.SeqStmt([seq.seq[0], tirx.IfThenElse(tirx.BufferLoad(gate_buf, [0]) > 0, tirx.SeqStmt(seq.seq[1:]), None)])
            return None

        func = func.with_body(tirx.stmt_functor.ir_transform(func.body, None, wrap_local, ["tirx.SeqStmt"]))

    scopes = ["shared"] if other_scope == "shared" else ["shared", other_scope]
    lowered = tilelang.transform.ThreadSync(scopes)(tvm.IRModule({"main": func}))["main"]
    search_root = lowered
    if under_local_guard:
        lowered_gate = next(store.buffer for store in collect_nodes(lowered, tirx.BufferStore) if store.buffer.name == "gate")
        search_root = _guard(lowered, tirx.BufferLoad(lowered_gate, [0]) > 0).then_case
    if other_scope == "shared":
        tx = _thread_var(lowered)
        first = _guard(search_root, tirx.And(tx < 160, tx // 32 % 2 == 0)).then_case
        second = _guard(search_root, tirx.And(tx < 160, tirx.Or(tx < 32, tx >= 96))).then_case
    else:
        first = second = search_root
    first_syncs = _storage_syncs(first, "shared", arg_count=3)
    second_syncs = _storage_syncs(second, other_scope, arg_count=3)
    _assert_partial_sync_params(first_syncs, 96)
    _assert_partial_sync_params(second_syncs, 96)
    first_ids = {int(call.args[1]) for call in first_syncs}
    second_ids = {int(call.args[1]) for call in second_syncs}
    assert len(first_ids) == len(second_ids) == 1
    assert first_ids.isdisjoint(second_ids)


@pytest.mark.parametrize(
    "condition_source",
    ["parameter", "load", pytest.param("warp_idx", marks=tilelang.testing.requires_cuda.marks())],
)
def test_partial_sync_dense_proof_requires_uniform_bind(condition_source):
    """Neither memory reads nor pure thread intrinsics imply uniform values."""

    def bind_value(flag, gate):
        if condition_source == "load":
            return gate[0]
        if condition_source == "warp_idx":
            return tirx.call_intrin("int32", tirx.op.Op.get("tl.get_warp_idx"))
        return flag

    @T.prim_func(private=True)
    def func(flag: T.int32, gate: T.Buffer((1,), "int32")):
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 96)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        value = bind_value(flag, gate)
        condition: T.bool = value > 0
        if condition:
            if tx < 32:
                T.evaluate(0)
            else:
                T.tvm_storage_sync("shared")
                T.tvm_storage_sync("shared.dyn")

    if condition_source == "warp_idx":
        with pytest.raises(Exception, match="runtime-divergent guard"):
            tilelang.transform.ThreadSync(["shared", "shared.dyn"])(tvm.IRModule({"main": func}))
        return
    mod = tilelang.transform.ThreadSync(["shared", "shared.dyn"])(tvm.IRModule({"main": func}))
    syncs = _storage_syncs(mod["main"], "shared", arg_count=3)
    syncs += _storage_syncs(mod["main"], "shared.dyn", arg_count=3)
    _assert_partial_sync_params(syncs, 64)
    assert len(syncs) == 2
    assert len({int(call.args[1]) for call in syncs}) == (1 if condition_source == "parameter" else 2)


def test_partial_sync_unproven_groups_with_different_counts_stay_isolated():
    """An unknown dense group and a sparse group can have identical bounds."""

    @T.prim_func(private=True)
    def func(gate: T.Buffer((1,), "int32")):
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        for i in range(2):
            if gate[0] > 0:
                if tx < 96:
                    T.tvm_storage_sync("shared")
            if tx < 96 and tx // 32 != 1:
                T.tvm_storage_sync("shared")

    mod = tilelang.transform.ThreadSync(["shared", "shared.dyn"])(tvm.IRModule({"main": func}))
    syncs = _storage_syncs(mod["main"], "shared", arg_count=3)
    assert {int(call.args[2]) for call in syncs} == {64, 96}
    assert len({int(call.args[1]) for call in syncs}) == 2, "different participant counts share a barrier"


@tilelang.testing.requires_cuda
def test_partial_sync_pipeline_reuses_id_after_async_wait():
    """Async waits and buffer-reuse hazards in one thread group share a barrier."""
    from tilelang import language as TL

    @TL.prim_func
    def kernel(A: TL.Tensor((4, 128), "float32"), B: TL.Tensor((4, 128), "float32")):
        with TL.Kernel(1, threads=96):
            tx = TL.get_thread_binding()
            if tx >= 32:
                shared = TL.alloc_shared((128,), "float32")
                for i in TL.Pipelined(4, num_stages=2):
                    TL.copy(A[i, 0], shared, disable_tma=True)
                    for j in TL.Parallel(128):
                        B[i, j] = shared[(j + 64) % 128]

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    with target:
        lowered = tilelang.lower(kernel, target=target)
    syncs = _storage_syncs(lowered.device_mod, "shared", arg_count=3)
    syncs += _storage_syncs(lowered.device_mod, "shared.dyn", arg_count=3)
    _assert_partial_sync_params(syncs, 64)
    assert collect_calls(lowered.device_mod, op="tirx.ptx_wait_group"), "expected a cp.async pipeline"
    assert len(syncs) > 1
    assert len({int(call.args[1]) for call in syncs}) == 1, "the pipeline unnecessarily splits one thread group's barriers"


# =============================================================================
# Tests for flat Bind definitions inside the recorded constraint sets
#
# ``AccessEntry.cset`` snapshots the constraint stack that is live when an access
# is recorded, so it also carries the definitions of the flat ``Bind`` statements
# that precede the access. A definition is not a participation constraint -- it
# never restricts which threads execute an access -- and feeding it to the prover
# as a proposition ``var == value`` distorts both queries in ``FindConflict``:
#
# * the same-index path compares the two constraint sets for logical equivalence.
#   A write sitting behind extra definitions can never be proven equivalent to
#   the matching read, so a thread-private read-modify-write is reported as a
#   hazard -- a spurious barrier, which is undefined behaviour once the access
#   sits under a thread-divergent guard.
# * the cross-thread path instantiates the same code twice, once per thread. A
#   definition shared between the two instances forces the two thread variables
#   to agree, which shrinks -- or empties -- the domain the disjointness proof
#   runs on, so a real hazard can be "proven" away.
# =============================================================================


def test_no_sync_for_thread_private_read_modify_write():
    """``v = s[tx]; s[tx] = f(v)`` is thread private and needs no barrier.

    Every thread reads and writes the one element it owns, so no two threads
    touch the same address. The read is recorded while evaluating the bind's
    value, making the write's constraint set the read's plus ``v == s[tx]``.
    """

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        v: T.float32 = s[tx]
        s[tx] = v * T.float32(2)

    lowered = _device_func(run_passes(func))
    assert not _storage_syncs(lowered)


def test_no_sync_for_thread_private_pair_read_modify_write():
    """A butterfly-looking update where each thread owns both slots it touches.

    Thread ``t`` reads and writes exactly ``{2t, 2t+1}``; those sets are pairwise
    disjoint, so there is no cross-thread dependency to order.
    """

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 64)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        x1: T.float32 = s[tx * 2]
        x2: T.float32 = s[tx * 2 + 1]
        s[tx * 2] = x1 + x2
        s[tx * 2 + 1] = x1 - x2

    lowered = _device_func(run_passes(func))
    assert not _storage_syncs(lowered)


def test_no_plain_sync_inside_divergent_symbolic_guard():
    """A barrier must never be emitted inside a thread-divergent guard.

    ``bx * 4 + tx // 32 < n`` mixes a thread variable with a runtime parameter,
    so for a tail block only some warps enter. A block-wide barrier inside the
    branch is then waited on by a subset of the block, which hangs. Whether or
    not the pass considers the guarded update a hazard, any barrier it emits has
    to sit outside the guard.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 32)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if bx * 4 + tx // 32 < n:
            v: T.float32 = s[tx]
            s[tx] = v * T.float32(2)

    lowered = _device_func(run_passes(func))
    guards = collect_nodes(lowered, tirx.IfThenElse)
    assert len(guards) == 1
    assert not _storage_syncs(guards[0])
    for call in _storage_syncs(lowered):
        _assert_stmt_order(lowered, _sync_stmt(lowered, call), guards[0])


def test_unorderable_hazard_in_divergent_guard_is_reported(capfd):
    """A hazard confined to a divergent branch has no correct barrier placement.

    ``bx * 4 + tx // 32 < n`` mixes a thread variable with a runtime parameter, so
    for a tail block only some warps enter, and both ends of the hazard are inside
    that branch. A barrier inside it hangs on the threads that skip the branch,
    while one in front of it is reached by everyone but no longer separates the
    accesses. Ordering this needs the branch split around the barrier, which the
    pass cannot express, so reporting the program is the only thing it can get
    right. Where the barrier ends up is deliberately not asserted.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 32)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if bx * 4 + tx // 32 < n:
            s[tx] = T.cast(tx, "float32")
            l[0] = s[(tx + 64) % 128]

    run_passes(func)
    warnings = capfd.readouterr().err
    assert "no longer separates" in warnings, f"Expected the pass to report the hazard:\n{warnings}"


def test_unorderable_hazard_in_divergent_else_branch_is_reported(capfd):
    """The else branch needs the same treatment as the then branch.

    Syncs found in either arm are tracked separately, so a hazard placed only in
    the else arm exercises the second of the two paths. It is as unorderable as
    the one above, so again only the report is asserted.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx < n:
            l[0] = 0.0
        else:
            s[tx] = T.cast(tx, "float32")
            l[0] = s[(tx + 64) % 128]

    run_passes(func)
    warnings = capfd.readouterr().err
    assert "no longer separates" in warnings, f"Expected the pass to report the hazard:\n{warnings}"


def test_aligned_else_partial_sync_is_preserved():
    """An unsafe 16-thread then arm must not remove a valid else warp barrier."""

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((64,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 48)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx >= 32:
            l[0] = T.float32(0)
        else:
            s[tx] = T.cast(tx, "float32")
            l[0] = s[31 - tx]

    lowered = _device_func(run_passes(func))
    guard = _guard(lowered, _thread_var(lowered) >= 32)
    assert guard.else_case is not None
    syncs = _assert_syncs_inside(lowered, guard.else_case, arg_count=3)
    _assert_partial_sync_params(syncs, 32)
    assert not _storage_syncs(guard.then_case, arg_count=3)
    assert not _storage_syncs(lowered)


def test_misaligned_else_partial_sync_is_rejected():
    """Consecutive threads spanning two partial warps cannot use bar.sync."""
    import pytest

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((64,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if tx == 0 or tx >= 33:
            l[0] = T.float32(0)
        else:
            s[tx] = T.cast(tx, "float32")
            l[0] = s[33 - tx]

    with pytest.raises(Exception, match="not warp-uniform"):
        run_passes(func)


def test_sync_stays_inside_guard_proven_uniform_by_premise(capfd):
    """A premise can make a threadIdx-dependent guard provably block uniform.

    ``tx < n`` mentions a thread variable, so no inspection of the condition can
    call it uniform. But given ``n % 128 == 0`` and a block of 128 threads, either
    all of them enter or none do. This is the one shape here that does have a
    correct answer, so the placement is asserted: the barrier stays inside the
    branch, where it still separates the two accesses, and nothing is reported.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        with T.Assert(n % 128 == 0, "n must be a multiple of the block size"):
            if tx < n:
                s[tx] = T.cast(tx, "float32")
                l[0] = s[(tx + 64) % 128]

    lowered = _device_func(run_passes(func))
    warnings = capfd.readouterr().err
    parameters = [param for param in lowered.params if param.dtype == "int32"]
    assert len(parameters) == 1
    guard = _guard(lowered, _thread_var(lowered) < parameters[0])
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    for call in syncs:
        _assert_shared_write_sync_read(guard.then_case, call)
    assert "no longer separates" not in warnings, f"A provably uniform guard should not be reported:\n{warnings}"


def test_premise_weaker_than_the_block_is_not_taken_as_uniform(capfd):
    """The premise has to rule divergence out for the block size actually used.

    ``n % 64 == 0`` with a block of 128 threads still admits ``n == 64``, where
    half the block enters. This pins down the boundary of the check above: it must
    accept a premise only when the premise really excludes divergence. The guard
    is therefore treated as divergent, which for this shape means reported.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        with T.Assert(n % 64 == 0, "n must be a multiple of half the block"):
            if tx < n:
                s[tx] = T.cast(tx, "float32")
                l[0] = s[(tx + 64) % 128]

    run_passes(func)
    warnings = capfd.readouterr().err
    assert "no longer separates" in warnings, f"A premise that still allows divergence must not be accepted:\n{warnings}"


def test_premise_holds_across_an_enclosing_guard():
    """A premise stated outside an enclosing branch still reaches the inner guard.

    The constraint set accumulates down the nesting, so ``n % 128 == 0`` is
    available where ``tx < n`` is judged even though an ``if n > 0`` sits in
    between.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        with T.Assert(n % 128 == 0, "n must be a multiple of the block size"):
            if n > 0:
                if tx < n:
                    s[tx] = T.cast(tx, "float32")
                    l[0] = s[(tx + 64) % 128]

    lowered = _device_func(run_passes(func))
    parameters = [param for param in lowered.params if param.dtype == "int32"]
    assert len(parameters) == 1
    guard = _guard(lowered, _thread_var(lowered) < parameters[0])
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    for call in syncs:
        _assert_shared_write_sync_read(guard.then_case, call)


def test_premise_covers_every_thread_dimension():
    """Uniformity has to hold over all of threadIdx.x/y/z, not just x.

    With ``threadIdx.y`` extended, two threads compared for divergence may differ
    in ``y`` as well as ``x``; the guard is still uniform, and the barrier stays.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((256,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 2)
        tz = T.launch_thread("threadIdx.z", 1)
        with T.Assert(n % 128 == 0, "n must be a multiple of the x extent"):
            if tx < n:
                s[ty * 128 + tx] = T.cast(tx, "float32")
                l[0] = s[ty * 128 + (tx + 64) % 128]

    lowered = _device_func(run_passes(func))
    parameters = [param for param in lowered.params if param.dtype == "int32"]
    assert len(parameters) == 1
    guard = _guard(lowered, _thread_var(lowered) < parameters[0])
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    for call in syncs:
        _assert_shared_write_sync_read(guard.then_case, call)


def test_assume_serves_as_a_premise_like_an_assert():
    """``T.assume`` reaches the check the same way an assert does.

    An assume is what a caller-facing constraint looks like in practice, and it
    arrives as a scoped attribute rather than a flat statement, so it exercises
    the other of the two shapes a premise can take.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        T.assume(n % 128 == 0)
        if tx < n:
            s[tx] = T.cast(tx, "float32")
            l[0] = s[(tx + 64) % 128]

    mod = tvm.IRModule.from_expr(func)
    cuda_target = tvm.target.Target("cuda", host="llvm")
    mod = tvm.tirx.transform.Apply(lambda f: f.with_attr({"global_symbol": "test", "target": cuda_target}))(mod)
    mod = tvm.tirx.transform.AnnotateDeviceRegions()(mod)
    mod = tvm.tirx.transform.SplitHostDevice()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    lowered = _device_func(tilelang.transform.ThreadSync("shared")(mod))

    parameters = [param for param in lowered.params if param.dtype == "int32"]
    assert len(parameters) == 1
    guard = _guard(lowered, _thread_var(lowered) < parameters[0])
    syncs = _assert_syncs_inside(lowered, guard.then_case)
    for call in syncs:
        _assert_shared_write_sync_read(guard.then_case, call)


def test_hazard_across_split_divergent_symbolic_guard_is_ordered():
    """The accepted shape for the program above: split the guard by hand.

    With the branch split around the synchronization point, the two accesses no
    longer sit in one branch: the conflict spans the guard, so the barrier is
    anchored in the enclosing sequence and is reached by every thread.
    """

    @T.prim_func(private=True)
    def func(n: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 32)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if bx * 4 + tx // 32 < n:
            s[tx] = T.cast(tx, "float32")
        if bx * 4 + tx // 32 < n:
            l[0] = s[(tx + 64) % 128]

    lowered = _device_func(run_passes(func))
    guards = collect_nodes(lowered, tirx.IfThenElse)
    assert len(guards) == 2
    writers = [
        guard for guard in guards if any(store.buffer.scope() == "shared" for store in collect_nodes(guard.then_case, tirx.BufferStore))
    ]
    assert len(writers) == 1
    readers = [guard for guard in guards if not guard.same_as(writers[0])]
    assert tvm.ir.structural_equal(writers[0].condition, readers[0].condition)
    syncs = _storage_syncs(lowered)
    assert syncs
    assert all(not _storage_syncs(guard) for guard in guards)
    for call in syncs:
        _assert_stmt_order(lowered, writers[0], _sync_stmt(lowered, call), readers[0])


def test_bind_definition_does_not_hide_cross_thread_hazard():
    """A bind that is live across both accesses must not weaken the analysis.

    ``idx`` is defined before both the write and the read, so both constraint
    sets carry its definition. Sharing it would state ``idx == tx1 + 7`` and
    ``idx == tx2 + 7``, forcing ``tx1 == tx2`` against the proof's ``tx1 != tx2``:
    every query would hold vacuously and the real hazard -- thread ``t`` reads the
    slot owned by ``t + 7`` -- would be "proven" absent.
    """

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        idx: T.int32 = tx + 7
        s[tx] = T.cast(tx, "float32")
        l[0] = s[idx % 128]

    lowered = _device_func(run_passes(func))
    assert _storage_syncs(lowered)


def test_bool_bind_does_not_hide_cross_thread_hazard():
    """Same defect, reached through a boolean bind.

    Boolean binds matter in the full pipeline because let-inlining only folds
    integer values away, so a predicate such as ``tx < 64`` reaches ThreadSync
    intact. Sharing it between the two instances asserts
    ``(tx1 < 64) == (tx2 < 64)``, confining both threads to the same half of the
    block and letting the disjointness proof succeed where it must not.
    """

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        c: T.bool = tx < 64
        s[tx] = T.cast(tx, "float32")
        l[0] = s[(tx + 64) % 128] + T.cast(c, "float32")

    lowered = _device_func(run_passes(func))
    assert _storage_syncs(lowered)


def test_opaque_bind_index_does_not_hide_cross_thread_hazard():
    """A bind whose definition is dropped still needs a per-side instance.

    ``a`` is loaded from a buffer, so its definition is dropped from the
    constraint set rather than substituted away. The variable survives in the two
    indices, so each side still needs its own copy: sharing one ``a`` would let
    the prover assume both threads loaded the same value and discharge
    ``4*a != 4*a + 4``, hiding the hazard between the thread writing ``s[a]`` and
    the thread whose ``a`` is one lower. Spelling the load out at both indices
    instead of binding it must give the same answer.
    """

    @T.prim_func(private=True)
    def func(idx_buf: T.Buffer((128,), "int32")):
        s = T.alloc_buffer((256,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        a: T.int32 = idx_buf[tx]
        s[a] = T.cast(tx, "float32")
        l[0] = s[a + 1]

    @T.prim_func(private=True)
    def without_bind(idx_buf: T.Buffer((128,), "int32")):
        s = T.alloc_buffer((256,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        s[idx_buf[tx]] = T.cast(tx, "float32")
        l[0] = s[idx_buf[tx] + 1]

    lowered = _device_func(run_passes(func))
    assert _storage_syncs(lowered)
    assert _storage_syncs(_device_func(run_passes(without_bind))), "Control case lost its barrier"


def test_cross_thread_hazard_still_requires_sync():
    """Reading another thread's slot is a genuine hazard and must be ordered."""

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        s[tx] = T.cast(tx, "float32")
        l[0] = s[(tx + 64) % 128]

    lowered = _device_func(run_passes(func))
    assert _storage_syncs(lowered)


def test_sync_may_stay_inside_block_uniform_guard():
    """A guard that does not mention a thread variable is block uniform.

    All threads agree on it, so a barrier inside the branch is reached by the
    whole block and does not need hoisting.
    """

    @T.prim_func(private=True)
    def func(flag: T.int32):
        s = T.alloc_buffer((128,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        if flag < 0:
            s[tx] = T.cast(tx, "float32")
            x1: T.float32 = s[(tx + 64) % 128]
            s[tx] = x1 * T.float32(2)

    lowered = _device_func(run_passes(func))
    guard = _guard(lowered, lowered.params[-1] < 0)
    _assert_syncs_inside(lowered, guard.then_case)


@tilelang.testing.requires_cuda
def test_unbounded_atomic_touched_range_stays_conservative():
    """Regression: an atomic whose address is data-dependent relaxes its
    touched interval to (-inf, +inf), and those symbolic infinity sentinels
    are handle-typed. Comparing them against a bounded pointer access inside
    PointerAccessIsDisjoint threw `Cannot match type int32 vs handle`; the
    planner must instead answer "not disjoint" and keep the sync."""

    @T.prim_func(private=True)
    def func():
        A_shared = T.alloc_buffer((256,), dtype="float32", scope="shared")
        idx = T.alloc_buffer((16,), dtype="int32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        # Bounded pointer access covering the whole buffer (fill-style).
        T.evaluate(
            T.call_extern(
                "handle",
                "fake_fill",
                T.tvm_access_ptr(T.type_annotation("float32"), A_shared.data, 0, 256, 2),
            )
        )
        # Data-dependent atomic destination: the touched interval relaxes to
        # everything once the enclosing loop is summarized.
        for i in range(16):
            T.evaluate(
                T.call_intrin(
                    "float32",
                    tvm.tirx.op.Op.get("tl.atomic_add_elem_op"),
                    T.address_of(A_shared[idx[i]]),
                    T.float32(1),
                    T.int32(0),
                )
            )

    mod = tvm.IRModule({"main": func})
    # Must not throw; the unprovable pair keeps its conservative barrier.
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    assert _storage_syncs(lowered)


@tilelang.testing.requires_cuda
def test_sync_grid_acts_as_shared_barrier():
    """grid.sync() synchronizes every thread of every block, so the planner
    must treat it as a block-level barrier too: accesses on the two sides of
    a sync_grid need no extra __syncthreads(), and (regression) the
    unprovable fill-vs-data-dependent-atomic pair is never even compared."""

    @T.prim_func(private=True)
    def func():
        A_shared = T.alloc_buffer((256,), dtype="float32", scope="shared")
        idx = T.alloc_buffer((16,), dtype="int32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 128)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        T.evaluate(
            T.call_extern(
                "handle",
                "fake_fill",
                T.tvm_access_ptr(T.type_annotation("float32"), A_shared.data, 0, 256, 2),
            )
        )
        T.evaluate(T.call_intrin("handle", tvm.tirx.op.Op.get("tl.sync_grid")))
        for i in range(16):
            T.evaluate(
                T.call_intrin(
                    "float32",
                    tvm.tirx.op.Op.get("tl.atomic_add_elem_op"),
                    T.address_of(A_shared[idx[i]]),
                    T.float32(1),
                    T.int32(0),
                )
            )

    mod = tvm.IRModule({"main": func})
    mod = tilelang.transform.ThreadSync("shared")(mod)
    lowered = mod["main"]
    assert not _storage_syncs(lowered)


@pytest.mark.parametrize(
    "args",
    [
        [tirx.StringImm("shared.dyn")],
        [tirx.StringImm("shared"), tirx.IntImm("int32", 1), tirx.IntImm("int32", 32)],
    ],
    ids=["wrong_scope", "partial_barrier"],
)
def test_full_sync_assertion_rejects_wrong_scope_or_partial_barrier(args):
    call = tirx.Call("int32", tvm.ir.Op.get("tirx.tvm_storage_sync"), args)
    with pytest.raises(AssertionError):
        assert _storage_syncs(tirx.Evaluate(call)), "Expected a full shared-memory barrier"


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (0, 2, 1)])
def test_shared_write_sync_read_assertion_checks_statement_order(order):
    shared = tirx.decl_buffer((1,), "float32", scope="shared")
    local = tirx.decl_buffer((1,), "float32", scope="local")
    write = tirx.BufferStore(shared, tirx.FloatImm("float32", 1), [0])
    call = tirx.call_intrin("int32", "tirx.tvm_storage_sync", "shared")
    sync = tirx.Evaluate(call)
    read = tirx.BufferStore(local, tirx.BufferLoad(shared, [0]), [0])
    statements = (write, sync, read)
    body = tirx.SeqStmt([statements[index] for index in order])
    if order == (0, 1, 2):
        _assert_shared_write_sync_read(body, call)
    else:
        with pytest.raises(AssertionError, match="siblings in one SeqStmt"):
            _assert_shared_write_sync_read(body, call)


@pytest.mark.parametrize("location", ["expected", "outside", "other_guard", "else"])
def test_sync_branch_assertion_checks_the_actual_guard_subtree(location):
    condition = tirx.Var("condition", "bool")
    call = tirx.call_intrin("int32", "tirx.tvm_storage_sync", "shared")
    sync = tirx.Evaluate(call)
    expected_branch = sync if location == "expected" else tirx.Evaluate(0)
    guard = tirx.IfThenElse(condition, expected_branch, sync if location == "else" else None)
    if location == "outside":
        root = tirx.SeqStmt([guard, sync])
    elif location == "other_guard":
        root = tirx.SeqStmt([guard, tirx.IfThenElse(tirx.Var("other", "bool"), sync, None)])
    else:
        root = guard
    selected = _guard(root, condition)
    if location == "expected":
        _assert_syncs_inside(root, selected.then_case)
    else:
        with pytest.raises(AssertionError, match="outside the expected branch"):
            _assert_syncs_inside(root, selected.then_case)


@pytest.mark.parametrize("region", ["branch", "loop"])
def test_statement_order_assertion_rejects_nested_regions(region):
    first, second = tirx.Evaluate(1), tirx.Evaluate(2)
    if region == "branch":
        nested = tirx.IfThenElse(tirx.Var("guard", "bool"), second, None)
    else:
        nested = tirx.For(tirx.Var("i", "int32"), 0, 2, tirx.ForKind.SERIAL, second)
    root = tirx.SeqStmt([first, nested])
    with pytest.raises(AssertionError, match="siblings in one SeqStmt"):
        _assert_stmt_order(root, first, second)


@pytest.mark.parametrize("barrier_id, thread_count", [(1, 32), (0, 32), (16, 32), (1, 64)])
def test_partial_sync_assertion_checks_id_and_participant_count(barrier_id, thread_count):
    call = tirx.call_intrin("int32", "tirx.tvm_storage_sync", "shared", barrier_id, thread_count)
    if (barrier_id, thread_count) == (1, 32):
        _assert_partial_sync_params([call], 32)
    else:
        with pytest.raises(AssertionError):
            _assert_partial_sync_params([call], 32)


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("axis", ["y", "z"])
@pytest.mark.parametrize("shift", [0, 1])
def test_waw_uses_all_thread_axes(axis, shift):
    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((64,), dtype="float32", scope="shared")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 4)
        ty = T.launch_thread("threadIdx.y", 4)
        tz = T.launch_thread("threadIdx.z", 4)
        s[tx + 4 * ty + 16 * tz] = T.float32(1)
        if axis == "y":
            s[tx + 4 * ((ty + shift) % 4) + 16 * tz] = T.float32(2)
        else:
            s[tx + 4 * ty + 16 * ((tz + shift) % 4)] = T.float32(2)

    lowered = _device_func(run_passes(func))
    assert len(_storage_syncs(lowered)) == shift


def _masked_extern_write_kernel(use_access_ptr):
    """Thread 0 zeroes a shared buffer through an opaque extern, then everyone reads it.

    Written with the tilelang frontend, so it uses its own ``TL`` alias: this
    module's ``T`` is the raw TVMScript parser.
    """
    from tilelang import language as TL

    N = 8192

    @TL.prim_func
    def kern(Y: TL.Tensor((N,), "float32")):
        with TL.Kernel(1, threads=256):
            B = TL.alloc_shared((N,), "float32")
            tx = TL.get_thread_binding()
            for i in TL.Parallel(N):
                B[i] = 1.0
            # Discharge this phase's conflicts so the barrier under test is only the
            # one that has to separate the extern from the read below.
            TL.sync_threads()
            if tx == 0:
                if use_access_ptr:
                    TL.call_extern("handle", "memset", TL.access_ptr(B, "w"), 0, N * 4)
                else:
                    TL.call_extern("handle", "memset", TL.address_of(B[0]), 0, N * 4)
            TL.copy(B, Y)

    return kern


def _barrier_follows_extern(use_access_ptr):
    import tilelang

    with tvm.target.Target("cuda"):
        source = tilelang.lower(_masked_extern_write_kernel(use_access_ptr), target="cuda").kernel_source
    assert "memset" in source, source
    return "__syncthreads" in source.split("memset", 1)[1]


@tilelang.testing.requires_cuda
def test_address_of_extern_write_is_fenced_before_block_reads():
    """`address_of` says nothing about how its consumer uses the pointer, so the
    access has to be treated as a write. Classified as a read, the extern write
    never conflicted with the block-wide reads that follow and no barrier was
    planned between them."""
    assert _barrier_follows_extern(use_access_ptr=False), "no barrier after the extern write"


@tilelang.testing.requires_cuda
def test_access_ptr_write_is_fenced_before_block_reads():
    """Control: the same kernel using `access_ptr(..., "w")`, which names the
    access type, already got its barrier."""
    assert _barrier_follows_extern(use_access_ptr=True), "no barrier after the extern write"


def test_full_sync_after_possibly_empty_thread_loop():
    @T.prim_func(private=True)
    def func(A: T.Buffer((64,), "int32"), Out: T.Buffer((64, 256), "int32")):
        bx = T.launch_thread("blockIdx.x", 64)
        local = T.alloc_buffer((1,), "int32", scope="local")
        shared = T.alloc_buffer((256,), "int32", scope="shared")
        start = T.launch_thread("threadIdx.x", 256)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        local[0] = 0
        for token in T.serial(start, 1):
            local[0] = local[0] + A[bx + token]
        shared[start] = local[0]
        T.evaluate(T.tvm_storage_sync("shared"))
        Out[bx, start] = shared[(start + 1) % 256]

    lowered = tilelang.transform.ThreadSync("shared")(tvm.IRModule({"main": func}))["main"]
    syncs = _storage_syncs(lowered)
    assert len(syncs) == 1
    stores = collect_nodes(lowered, tirx.BufferStore)
    shared_write = next(store for store in stores if store.buffer.scope() == "shared")
    output_write = next(store for store in stores if store.buffer.name == "Out")
    _assert_stmt_order(lowered, shared_write, _sync_stmt(lowered, syncs[0]), output_write)


def test_warp_group_partial_sync_does_not_order_other_group():
    """A warp group's partial barrier orders only that group's threads.

    All 256 threads write ``s``; each 128-thread group then syncs on its own
    named barrier (for its scratch buffer) and reads ``s`` entries the other
    group wrote, the shape of a ``T.ws`` GEMM sharing one shared operand. Only a
    full barrier after the shared write orders those reads.
    """

    @T.prim_func(private=True)
    def func():
        s = T.alloc_buffer((256,), dtype="float32", scope="shared")
        t = T.alloc_buffer((256,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 256)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        s[tx] = T.cast(tx, "float32")
        if tx >= 128:
            t[tx] = T.float32(1)
            l[0] = t[128 + (tx + 1) % 128] + s[(tx + 128) % 256]
        else:
            t[tx] = T.float32(2)
            l[0] = t[(tx + 1) % 128] + s[(tx + 128) % 256]

    lowered = _device_func(run_passes(func))
    syncs = _storage_syncs(lowered)
    assert len(syncs) == 1, "expected one full barrier between the shared write and the guarded reads"
    guard = _guard(lowered, _thread_var(lowered) >= 128)
    shared_write = next(store for store in collect_nodes(lowered, tirx.BufferStore) if store.buffer.name == "s")
    _assert_stmt_order(lowered, shared_write, _sync_stmt(lowered, syncs[0]), guard)
    _assert_partial_sync_params(_storage_syncs(guard.then_case, arg_count=3), 128)
    _assert_partial_sync_params(_storage_syncs(guard.else_case, arg_count=3), 128)


def test_warp_group_partial_sync_in_loop_keeps_both_barriers():
    """In a K loop, the shared write needs a barrier on both sides.

    One after it, before either group reads it, and one before it, so the next
    iteration's write waits for both groups' reads of the previous tile.
    """

    @T.prim_func(private=True)
    def func(Out: T.Buffer((256,), "float32")):
        s = T.alloc_buffer((256,), dtype="float32", scope="shared")
        t = T.alloc_buffer((256,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 256)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        l[0] = T.float32(0)
        for k in T.serial(4):
            s[tx] = T.cast(tx + k, "float32")
            if tx >= 128:
                t[tx] = T.cast(k, "float32")
                l[0] = l[0] + t[128 + (tx + 1) % 128] + s[(tx + 128) % 256]
            else:
                t[tx] = T.cast(k, "float32")
                l[0] = l[0] + t[(tx + 1) % 128] + s[(tx + 128) % 256]
        Out[tx] = l[0]

    lowered = _device_func(run_passes(func))
    loop = next(node for node in collect_nodes(lowered, tirx.For))
    shared_write = next(store for store in collect_nodes(loop.body, tirx.BufferStore) if store.buffer.name == "s")
    guard = _guard(loop.body, _thread_var(lowered) >= 128)
    full_syncs = [_sync_stmt(loop.body, call) for call in _storage_syncs(loop.body)]
    assert any(_precedes(loop.body, sync, shared_write) for sync in full_syncs), "no loop-back barrier before the shared write"
    assert any(_precedes(loop.body, shared_write, sync) and _precedes(loop.body, sync, guard) for sync in full_syncs), (
        "no barrier between the shared write and the guarded reads"
    )


def test_warp_group_read_before_partial_sync_keeps_loop_back_barrier():
    """A group's partial barrier does not order its earlier reads against other threads.

    Each group reads ``s`` before the partial barrier for its scratch buffer,
    as a Hopper ``T.ws`` GEMM sets up its WGMMA descriptors before syncing.
    The next iteration's all-thread write of ``s`` still has to wait for both
    groups' reads.
    """

    @T.prim_func(private=True)
    def func(Out: T.Buffer((256,), "float32")):
        s = T.alloc_buffer((256,), dtype="float32", scope="shared")
        t = T.alloc_buffer((256,), dtype="float32", scope="shared")
        l = T.alloc_buffer((1,), dtype="float32", scope="local")
        bx = T.launch_thread("blockIdx.x", 1)
        tx = T.launch_thread("threadIdx.x", 256)
        ty = T.launch_thread("threadIdx.y", 1)
        tz = T.launch_thread("threadIdx.z", 1)
        l[0] = T.float32(0)
        for k in T.serial(4):
            s[tx] = T.cast(tx + k, "float32")
            if tx >= 128:
                l[0] = l[0] + s[(tx + 128) % 256]
                t[tx] = T.cast(k, "float32")
                l[0] = l[0] + t[128 + (tx + 1) % 128]
            else:
                l[0] = l[0] + s[(tx + 128) % 256]
                t[tx] = T.cast(k, "float32")
                l[0] = l[0] + t[(tx + 1) % 128]
        Out[tx] = l[0]

    lowered = _device_func(run_passes(func))
    loop = next(node for node in collect_nodes(lowered, tirx.For))
    shared_write = next(store for store in collect_nodes(loop.body, tirx.BufferStore) if store.buffer.name == "s")
    guard = _guard(loop.body, _thread_var(lowered) >= 128)
    _assert_partial_sync_params(_storage_syncs(guard.then_case, arg_count=3), 128)
    full_syncs = [_sync_stmt(loop.body, call) for call in _storage_syncs(loop.body)]
    assert any(_precedes(loop.body, sync, shared_write) for sync in full_syncs), "no loop-back barrier before the shared write"
    assert any(_precedes(loop.body, shared_write, sync) and _precedes(loop.body, sync, guard) for sync in full_syncs), (
        "no barrier between the shared write and the guarded reads"
    )


def _precedes(root, first, second):
    try:
        _assert_stmt_order(root, first, second)
    except AssertionError:
        return False
    return True


if __name__ == "__main__":
    tilelang.testing.main()
