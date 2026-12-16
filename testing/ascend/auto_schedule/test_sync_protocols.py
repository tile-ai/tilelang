"""Clock/flag/slot integration on explicitly scheduled DMA programs.

These tests compose Prepare, ResolveCore, InsertSync and Materialize: a legal
flag protocol must protect the physical slot selected by the prepared clock.
The model explores all pipe interleavings, checking values, balance and deadlock.
It treats copies as atomic tiles; partial writes and real overlap need the
numerical tests in test_schedule_integration.py.
"""

from collections import defaultdict

import pytest
import tvm_ffi
import tvm_tirx
from tilelang.ascend import transform
from tvm_tirx import ir, tirx

from testing.ascend._ir import calls, copy, kernel, nodes, seq, statements
from testing.ascend.auto_schedule._scheduled_ir import unit


def _tensor(shape, dtype, name, scope="global"):
    return tirx.Var(name, tirx.TensorType(shape, dtype, scope=scope))


def _program(*, versions=2, period=3, trips=7, reads=True, second_write=False, mixed=None, nested=False):
    a = _tensor((2 * max(trips, 1), 64), "float32", "A")
    c = _tensor((2 * max(trips, 1), 64), "float32", "C")
    cached = _tensor((64,), "float32", "cached", scope="shared.dyn")
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    tasks = [unit(copy(a, cached, src_indices=[i, 0], src_shape=[1, 64]), guard=i % period == 0)]
    if second_write:
        tasks.append(unit(copy(a, cached, src_indices=[trips + i, 0], src_shape=[1, 64]), guard=i % 2 == 0))
    read_guard = None if reads is True else i % 2 == 1 if reads else i < 0
    read = unit(copy(cached, c, dst_indices=[i, 0], dst_shape=[1, 64]), guard=read_guard)
    if nested:
        # Includes empty consumer loops, without suppressing the generation.
        read = unit(ir.For(j, 0, i % 3, 1, ir.ForKind.DEFAULT, ir.SeqStmt([read])), core=None)
    tasks.append(read)
    buffers = [cached]
    counts = {cached: versions}
    modes = {cached: "write_counter"}
    if mixed:
        ordinary = _tensor((64,), "float32", "ordinary", scope="shared.dyn")
        buffers.append(ordinary)
        counts[ordinary] = 2
        modes[ordinary] = mixed
        tasks.insert(0, unit(copy(a, ordinary, src_indices=[i, 0], src_shape=[1, 64])))
        tasks.append(unit(copy(ordinary, c, dst_indices=[trips + i, 0], dst_shape=[1, 64])))
    owner = ir.For(i, 0, trips, 1, ir.ForKind.DEFAULT, seq(*tasks), annotations={"multi_buffer_eligible": list(counts)})
    return kernel(
        unit(owner, core=None),
        buffers=buffers,
        params=[a, c],
        annotations={"tl.buffer_versions_map": counts, "tl.buffer_version_mode": modes},
    )


def _physical(before):
    """Return physical IR and write-clock storage identities for the model."""
    mod = transform.PrepareMultiBuffer()(before)
    counters = {
        loop.annotations["tl.multi_buffer_counter_map"][storage]
        for loop in nodes(mod, ir.For)
        for storage in loop.annotations.get("tl.write_counter_update_guard_map", {})
    }
    mod = transform.ResolveCore()(mod)
    mod = transform.InsertSync()(mod)
    return transform.MaterializeMultiBuffer()(mod), counters


def _streams(mod, counters=(), *, coalesce_allocations=False, counter_updates=None):
    scalar, variables, reference = {}, {}, {}
    streams = defaultdict(list)
    fence = 0
    versioned = {
        b.var.name
        for b in nodes(mod, ir.Bind)
        if isinstance(b.value, ir.Call)
        and isinstance(b.value.op, ir.Op)
        and b.value.op.name == "tirx.alloc_tensor"
        and b.var.ty.scope.name == "shared.dyn"
        and len(b.var.shape) == 2
    }

    def emit(pipe, command):
        nonlocal fence
        if pipe != "S" and fence:
            streams[pipe].append(("fence", fence))
        streams[pipe].append(command)
        if pipe == "S":
            fence = len(streams[pipe])

    def value(expr):
        if isinstance(expr, ir.IntImm):
            return int(expr)
        if isinstance(expr, ir.Var):
            return variables[expr]
        if isinstance(expr, ir.TensorLoad):
            return scalar[expr.source]
        if isinstance(expr, tirx.Cast):
            return value(expr.value)
        if isinstance(expr, tirx.Not):
            return not value(expr.a)
        if isinstance(expr, tirx.Select):
            return value(expr.true_value if value(expr.condition) else expr.false_value)
        if isinstance(expr, tirx.And):
            return value(expr.a) and value(expr.b)
        if isinstance(expr, tirx.Or):
            return value(expr.a) or value(expr.b)
        operations = {
            tirx.Add: lambda a, b: a + b,
            tirx.Sub: lambda a, b: a - b,
            tirx.Mul: lambda a, b: a * b,
            tirx.FloorDiv: lambda a, b: a // b,
            tirx.FloorMod: lambda a, b: a % b,
            tirx.EQ: lambda a, b: a == b,
            tirx.NE: lambda a, b: a != b,
            tirx.LT: lambda a, b: a < b,
            tirx.LE: lambda a, b: a <= b,
            tirx.GT: lambda a, b: a > b,
            tirx.GE: lambda a, b: a >= b,
        }
        return operations[type(expr)](value(expr.a), value(expr.b))

    def address(region):
        load = region.args[0]
        return (load.source.name, tuple(value(index) for index in load.indices))

    def visit(stmt):
        if isinstance(stmt, ir.SeqStmt):
            for child in stmt.seq:
                visit(child)
        elif isinstance(stmt, ir.RegionStmt):
            visit(stmt.body)
        elif isinstance(stmt, ir.For):
            start, end = value(stmt.begin), value(stmt.end)
            for index in range(start, end, 1 if stmt.step is None else value(stmt.step)):
                variables[stmt.var] = index
                visit(stmt.body)
        elif isinstance(stmt, ir.If):
            branch = stmt.then_case if value(stmt.condition) else stmt.else_case
            if branch is not None:
                visit(branch)
        elif isinstance(stmt, ir.TensorStore):
            scalar[stmt.dest] = value(stmt.value)
            if counter_updates is not None and stmt.dest in counters and scalar[stmt.dest] >= 0:
                counter_updates.append((stmt.dest.name, scalar[stmt.dest]))
        elif isinstance(stmt, ir.Bind):
            if (
                isinstance(stmt.value, ir.Call)
                and isinstance(stmt.value.op, ir.Op)
                and stmt.value.op.name in ("tirx.alloc_tensor", "tirx.decl_tensor")
            ):
                return
            variables[stmt.var] = value(stmt.value)
        elif isinstance(stmt, ir.Evaluate) and isinstance(stmt.value, ir.Call):
            call = stmt.value
            name = call.op.name
            if name in ("tl.ascend_set_flag", "tl.ascend_wait_flag"):
                source, destination = str(call.args[0].value).split("_")
                operation = "set" if name == "tl.ascend_set_flag" else "wait"
                emit(source if operation == "set" else destination, (operation, (source, destination, value(call.args[1]))))
            elif name == "tl.tileop.ascend_copy":
                src, dst = map(address, call.args[:2])

                def logical(address):
                    name, indices = address
                    return (name, indices[1:]) if name in versioned else address

                expected = src if src[0] == "A" else reference[logical(src)]
                reference[logical(dst)] = expected
                emit("MTE2" if src[0] == "A" else "MTE3" if dst[0] == "C" else "V", ("copy", src, dst, expected))
            elif name == "tl.ascend_pipe_barrier":
                # This model uses ordered, atomic DMA completions. Same-pipe
                # overlap hazards need separate hardware/footprint coverage.
                pass
            else:
                raise AssertionError(f"unmodeled call {name}")

    visit(mod["main"].body)
    if coalesce_allocations:
        root = next(r for r in nodes(mod, ir.RegionStmt) if r.op.name == "tl.kernel_root")
        aliases = root.attrs["tl.buffer_alias_map"]
        buffers = {
            b.var.name: b.var
            for b in nodes(root, ir.Bind)
            if isinstance(b.value, ir.Call)
            and isinstance(b.value.op, ir.Op)
            and b.value.op.name == "tirx.alloc_tensor"
            and b.var.ty.scope.name == "shared.dyn"
        }
        groups = []
        for buffer in buffers.values():
            for group in groups:
                if all(any(var.same_as(other) for var in aliases[buffer]) for other in group):
                    group.append(buffer)
                    break
            else:
                groups.append([buffer])
        allocation = {buf.name: f"allocation{index}" for index, group in enumerate(groups) for buf in group}

        def physical(address):
            name, indices = address
            if name not in allocation:
                return address
            offset = 0
            for index, extent in zip(indices, buffers[name].shape):
                offset = offset * int(extent) + index
            return allocation[name], (offset,)

        for pipe, commands in streams.items():
            streams[pipe] = [
                ("copy", physical(command[1]), physical(command[2]), command[3]) if command[0] == "copy" else command
                for command in commands
            ]
    return streams


def _check_all_interleavings(streams):
    scalar_lane = list(streams).index("S") if "S" in streams else None
    streams = list(streams.values())
    initial = ((0,) * len(streams), frozenset(), ())
    pending, visited = [initial], {initial}
    complete = 0
    while pending:
        positions, flags, items = pending.pop()
        memory = dict(items)
        if all(position == len(stream) for position, stream in zip(positions, streams)):
            assert not flags, "undrained flag tokens"
            complete += 1
            continue
        successors = 0
        for lane, (position, stream) in enumerate(zip(positions, streams)):
            if position == len(stream):
                continue
            command = stream[position]
            new_flags, new_memory = set(flags), dict(memory)
            if command[0] == "fence":
                if positions[scalar_lane] < command[1]:
                    continue
            elif command[0] == "wait":
                if command[1] not in flags:
                    continue
                new_flags.remove(command[1])
            elif command[0] == "set":
                assert command[1] not in flags, "double publication of one flag"
                new_flags.add(command[1])
            else:
                _, src, dst, expected = command
                observed = src if src[0] == "A" else memory.get(src)
                assert observed == expected, f"wrong generation at {src}: {observed} != {expected}"
                new_memory[dst] = observed
            successors += 1
            advanced = list(positions)
            advanced[lane] += 1
            state = (tuple(advanced), frozenset(new_flags), tuple(sorted(new_memory.items())))
            if state not in visited:
                visited.add(state)
                pending.append(state)
        assert successors, "generated protocol deadlocks"
    assert complete


@pytest.mark.parametrize(
    "versions, options",
    [
        pytest.param(1, {}, id="single-slot"),
        pytest.param(2, {}, id="ring-wrap"),
        pytest.param(3, {}, id="three-slots"),
        pytest.param(2, {"reads": False}, id="unused-generations"),
        pytest.param(2, {"reads": "conditional"}, id="conditional-consumer"),
        pytest.param(2, {"nested": True}, id="empty-consumer-loop"),
        pytest.param(2, {"trips": 0}, id="empty-owner"),
        pytest.param(2, {"mixed": "iteration"}, id="mixed-iteration"),
        pytest.param(2, {"mixed": "counter"}, id="mixed-counter"),
        pytest.param(2, {"mixed": "auto", "second_write": True}, id="mixed-auto"),
    ],
)
def test_write_generations_and_mixed_clocks(versions, options):
    _check_all_interleavings(_streams(*_physical(_program(versions=versions, **options))))


def test_retained_reads_do_not_repeat_handshakes():
    streams = _streams(*_physical(_program(trips=7, period=3)))
    commands = [command for stream in streams.values() for command in stream]
    # Three writes: READY + FREE, each set/wait once. Two FREE slots are
    # initialized and drained. Reads between writes add no hardware events.
    assert sum(command[0] in ("set", "wait") for command in commands) == 3 * 4 + 2 * 2


@pytest.mark.parametrize(
    "case, bind_guards",
    [
        ("invariant", False),
        ("invariant-snapshot", True),
        ("delayed", True),
        ("periodic", False),
        ("interval", False),
        ("gaps", True),
        ("disjoint", False),
        ("step", False),
        ("multiple-writes", True),
    ],
)
def test_guarded_read_history_and_sync_placement(case, bind_guards):
    trips = 8
    a, c = [_tensor((2 * trips, 64), "float32", name) for name in ("A", "C")]
    x = _tensor((64,), "float32", "x", scope="shared.dyn")
    i, start = tirx.Var("i", "int32"), tirx.Var("start", "int32")
    parameters, prelude = [a, c, start], []
    if case == "invariant-snapshot":
        predicate = _tensor((1,), "int32", "predicate")
        parameters, prelude = [a, c, predicate], [unit(ir.Bind(start, predicate[0]))]
    common, refresh = i >= start, (i - start) % 2 == 0
    if case in ("invariant", "invariant-snapshot"):
        common, refresh = start > 0, i % 2 == 0
    elif case == "periodic":
        common, refresh = tirx.all(i >= start, (i - start) % 2 == 0), i == start
    elif case == "interval":
        common = tirx.all(i >= start, i < start + 3)
    elif case == "gaps":
        common, refresh = tirx.all(i >= start, (i - start) % 3 != 2), (i - start) % 6 == 0
    elif case == "disjoint":
        common, refresh = tirx.any(i == start, i >= start + 5), i == start
    elif case == "step":
        common, refresh = i >= 2 * start, (i - 2 * start) % 4 == 0
    bindings = []
    if bind_guards:
        enabled, renew = tirx.Var("enabled", "bool"), tirx.Var("renew", "bool")
        bindings = [unit(ir.Bind(enabled, common)), unit(ir.Bind(renew, refresh), guard=enabled)]
        common, refresh = enabled, renew
    tasks = [
        unit(copy(a, x, src_indices=[i, 0], src_shape=[1, 64]), guard=tirx.And(common, refresh)),
        unit(copy(x, c, dst_indices=[i, 0], dst_shape=[1, 64]), guard=common),
    ]
    if case == "multiple-writes":
        tasks += [
            unit(copy(a, x, src_indices=[trips + i, 0], src_shape=[1, 64]), guard=tirx.And(common, i % 3 == 0)),
            unit(copy(x, c, dst_indices=[trips + i, 0], dst_shape=[1, 64]), guard=common),
        ]
    owner = ir.For(
        i,
        0,
        trips,
        2 if case == "step" else 1,
        ir.ForKind.DEFAULT,
        seq(*bindings, *tasks),
        annotations={"multi_buffer_eligible": [x]},
    )
    before = kernel(
        seq(*prelude, unit(owner, core=None, guard=start >= 0)),
        buffers=[x],
        params=parameters,
        annotations={"tl.buffer_versions_map": {x: 2}, "tl.buffer_version_mode": {x: "write_counter"}},
    )
    after, counters = _physical(before)
    in_loop = [(stmt, parents) for stmt, parents in statements(after) if any(isinstance(p, ir.For) for p in parents)]
    reader_guards = [
        next(p.condition for p in reversed(parents) if isinstance(p, ir.If))
        for stmt, parents in in_loop
        if isinstance(stmt, ir.Evaluate)
        and isinstance(stmt.value, ir.Call)
        and isinstance(stmt.value.op, ir.Op)
        and stmt.value.op.name == "tl.tileop.ascend_copy"
        and stmt.value.args[1].args[0].source.name == "C"
    ]
    analyzer = tvm_tirx.sym.Analyzer()
    assert reader_guards
    guarded_syncs = 0
    for stmt, parents in in_loop:
        if (
            isinstance(stmt, ir.Evaluate)
            and isinstance(stmt.value, ir.Call)
            and isinstance(stmt.value.op, ir.Op)
            and stmt.value.op.name
            in (
                "tl.ascend_set_flag",
                "tl.ascend_wait_flag",
                "tl.ascend_pipe_barrier",
            )
        ):
            guarded_syncs += 1
            active = tirx.all(*(p.condition for p in parents if isinstance(p, ir.If)))
            assert analyzer.can_prove(tirx.Or(tirx.Not(active), reader_guards[0])), "sync escaped the common guard"
    assert guarded_syncs
    for first in (0, 1, 3, trips):
        func = after["main"]
        value = ir.const(first, "int32")
        if case == "invariant-snapshot":
            body = tvm_ffi.structural_map(
                func.body,
                (ir.TensorLoad, lambda node, value=value: value if node.source.name == "predicate" else node),
            )
        else:
            body = tvm_ffi.structural_map(
                func.body,
                with_def_region_kind=(
                    ir.Var,
                    lambda v, k, target=func.params[-1], value=value: value if k == tvm_ffi.DefRegionKind.NONE and v.same_as(target) else v,
                ),
            )
        streams = _streams(tvm_tirx.IRModule({"main": func.with_body(body)}), counters)
        _check_all_interleavings(streams)
        commands = [command for stream in streams.values() for command in stream]
        writes = sum(command[0] == "copy" and command[1][0] == "A" for command in commands)
        if case != "multiple-writes":
            assert sum(command[0] in ("set", "wait") for command in commands) == writes * 4 + 2 * 2


def test_write_only_dma_ring_fences_slot_reuse_and_completion():
    before = _program()

    def remove_reader(node):
        return ir.For(
            node.var,
            node.begin,
            node.end,
            node.step,
            node.kind,
            ir.SeqStmt([node.body.seq[0]]),
            annotations=node.annotations,
        )

    before = tvm_tirx.IRModule({"main": before["main"].with_body(tvm_ffi.structural_map(before["main"].body, (ir.For, remove_reader)))})
    after, counters = _physical(before)
    assert not calls(after, "tl.ascend_set_flag")
    # One guarded barrier before ring wrap, plus a final completion barrier.
    assert len(calls(after, "tl.ascend_pipe_barrier")) == 2
    _check_all_interleavings(_streams(after, counters))


def test_irregular_refresh_is_not_interpreted_as_an_iteration_distance():
    before = _program()
    i = nodes(before, ir.For)[0].var

    def mutate(node):
        return ir.If(tirx.any(i == 0, i == 1, i == 5), node.then_case, None)

    before = tvm_tirx.IRModule({"main": before["main"].with_body(tvm_ffi.structural_map(before["main"].body, (ir.If, mutate)))})
    _check_all_interleavings(_streams(*_physical(before)))


def test_independent_write_clocks_in_the_same_owner():
    a = _tensor((8, 64), "float32", "A")
    c = _tensor((8, 64), "float32", "C")
    x, y = [_tensor((64,), "float32", name, scope="shared.dyn") for name in ("x", "y")]
    i = tirx.Var("i", "int32")
    body = seq(
        unit(copy(a, x, src_indices=[i, 0], src_shape=[1, 64]), guard=i % 2 == 0),
        unit(copy(a, y, src_indices=[4 + i, 0], src_shape=[1, 64]), guard=i % 3 == 0),
        unit(copy(x, c, dst_indices=[i, 0], dst_shape=[1, 64])),
        unit(copy(y, c, dst_indices=[4 + i, 0], dst_shape=[1, 64])),
    )
    before = kernel(
        unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [x, y]}), core=None),
        buffers=[x, y],
        params=[a, c],
        annotations={
            "tl.buffer_versions_map": {x: 2, y: 2},
            "tl.buffer_version_mode": {x: "write_counter", y: "write_counter"},
        },
    )
    counters = nodes(transform.PrepareMultiBuffer()(before), ir.For)[0].annotations["tl.multi_buffer_counter_map"]
    assert not counters[x].same_as(counters[y])
    _check_all_interleavings(_streams(*_physical(before)))


@pytest.mark.parametrize("second_writes", [False, True], ids=["read-only", "read-then-update"])
def test_disjoint_owners_share_the_last_written_generation(second_writes):
    before = _program(trips=3, period=2)
    func = before["main"]
    root = next(r for r in nodes(func, ir.RegionStmt) if r.op.name == "tl.kernel_root")
    allocs = [
        b.var
        for b in root.body.seq
        if isinstance(b, ir.Bind)
        and isinstance(b.value, ir.Call)
        and isinstance(b.value.op, ir.Op)
        and b.value.op.name == "tirx.alloc_tensor"
    ]
    stmts = [s for s in root.body.seq if not (isinstance(s, ir.Bind) and s.var in allocs)]
    cached = allocs[0]
    out = next(p for p in func.params if p.name == "C")
    source = next(p for p in func.params if p.name == "A")
    j = tirx.Var("reader_owner", "int32")
    read = unit(copy(cached, out, dst_indices=[3 + j, 0], dst_shape=[1, 64]))
    body = read
    if second_writes:
        body = seq(read, unit(copy(source, cached, src_indices=[3 + j, 0], src_shape=[1, 64]), guard=j == 1), read)
    reader = unit(
        ir.For(
            j,
            0,
            2,
            1,
            ir.ForKind.DEFAULT,
            body if isinstance(body, ir.SeqStmt) else ir.SeqStmt([body]),
            annotations={"multi_buffer_eligible": [cached]},
        ),
        core=None,
    )
    before = kernel(seq(*stmts, reader), buffers=allocs, params=list(func.params), annotations=dict(root.attrs))
    owners = [loop for loop in nodes(before, ir.For) if any(v.same_as(cached) for v in loop.annotations.get("multi_buffer_eligible", []))]
    assert len(owners) == 2
    updates = []
    streams = _streams(*_physical(before), counter_updates=updates)
    count = 2 + int(second_writes)
    assert [generation for _, generation in updates] == list(range(count))
    _check_all_interleavings(streams)


@pytest.mark.parametrize("y_versions", [2, 3])
def test_same_write_event_shares_clock_and_compatible_consumer_channel(y_versions):
    a, c = _tensor((64,), "float32", "A"), _tensor((64,), "float32", "C")
    x, y = [_tensor((64,), "float32", name, scope="shared.dyn") for name in ("x", "y")]
    i = tirx.Var("i", "int32")
    tasks = seq(unit(seq(copy(a, x), copy(a, y)), guard=i % 3 == 0), unit(copy(x, c)), unit(copy(y, c)))
    owner = ir.For(i, 0, 7, 1, ir.ForKind.DEFAULT, tasks, annotations={"multi_buffer_eligible": [x, y]})
    before = kernel(
        unit(owner, core=None),
        buffers=[x, y],
        params=[a, c],
        annotations={
            "tl.buffer_versions_map": {x: 2, y: y_versions},
            "tl.buffer_version_mode": {x: "write_counter", y: "write_counter"},
        },
    )
    prepared = transform.PrepareMultiBuffer()(before)
    counters = nodes(prepared, ir.For)[0].annotations["tl.multi_buffer_counter_map"]
    assert counters[x].same_as(counters[y])
    after, clocks = _physical(before)
    # Different ring sizes share a clock but need separate READY channels.
    ready = [call for call in calls(after, "tl.ascend_set_flag") if call.args[0].value == "MTE2_MTE3"]
    assert len(ready) == (1 if y_versions == 2 else 2)
    _check_all_interleavings(_streams(after, clocks))


@pytest.mark.parametrize(
    "middle_reads, y_versions",
    [(("x",), 2), (("y",), 2), (("x", "y"), 2), (("x", "y"), 3)],
    ids=["representative", "other-member", "sibling-owners", "unequal-rings"],
)
def test_shared_write_clock_preserves_every_members_intermediate_reads(middle_reads, y_versions):
    a, c = [_tensor((24, 64), "float32", name) for name in ("A", "C")]
    x, y = [_tensor((64,), "float32", name, scope="shared.dyn") for name in ("x", "y")]
    loops = []
    for index, name in enumerate(middle_reads):
        i = tirx.Var(f"i{index}", "int32")
        middle = x if name == "x" else y
        body = seq(
            unit(
                seq(*(copy(a, buf, src_indices=[12 * index + i, 0], src_shape=[1, 64]) for buf in (x, y))),
                guard=i % 2 == 0,
            ),
            unit(copy(middle, c, dst_indices=[12 * index + i, 0], dst_shape=[1, 64])),
            unit(seq(*(copy(a, buf, src_indices=[12 * index + 4 + i, 0], src_shape=[1, 64]) for buf in (x, y)))),
            unit(copy(x, c, dst_indices=[12 * index + 8 + i, 0], dst_shape=[1, 64])),
            unit(copy(y, c, dst_indices=[12 * index + 8 + i, 0], dst_shape=[1, 64])),
        )
        loops.append(unit(ir.For(i, 0, 3, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [x, y]}), core=None))
    before = kernel(
        seq(*loops),
        buffers=[x, y],
        params=[a, c],
        annotations={
            "tl.buffer_versions_map": {x: 2, y: y_versions},
            "tl.buffer_version_mode": {x: "write_counter", y: "write_counter"},
        },
    )
    prepared = transform.PrepareMultiBuffer()(before)
    counters = [loop.annotations["tl.multi_buffer_counter_map"] for loop in nodes(prepared, ir.For)]
    assert all(mapping[x].same_as(counters[0][x]) and mapping[x].same_as(mapping[y]) for mapping in counters)
    updates = []
    streams = _streams(*_physical(before), counter_updates=updates)
    assert [generation for _, generation in updates] == list(range(3 * len(middle_reads)))
    _check_all_interleavings(streams)


@pytest.mark.parametrize("ordinary_mode", ["iteration", "counter", "auto"])
def test_write_completion_eliminates_mixed_mode_raw(ordinary_mode):
    """One real acquire discharges both operands of the same producer Task."""
    a, c = [_tensor((8, 64), "float32", name) for name in ("A", "C")]
    x, y = [_tensor((64,), "float32", name, scope="shared.dyn") for name in ("x", "y")]
    i = tirx.Var("i", "int32")
    body = seq(
        unit(seq(copy(a, x, src_indices=[i, 0], src_shape=[1, 64]), copy(a, y, src_indices=[4 + i, 0], src_shape=[1, 64]))),
        unit(seq(copy(x, c, dst_indices=[i, 0], dst_shape=[1, 64]), copy(y, c, dst_indices=[4 + i, 0], dst_shape=[1, 64]))),
    )
    before = kernel(
        unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [x, y]}), core=None),
        buffers=[x, y],
        params=[a, c],
        annotations={
            "tl.buffer_versions_map": {x: 2, y: 2},
            "tl.buffer_version_mode": {x: "write_counter", y: ordinary_mode},
        },
    )
    after, counters = _physical(before)
    _check_all_interleavings(_streams(after, counters))
    ready = [call for call in calls(after, "tl.ascend_set_flag") if call.args[0].value == "MTE2_MTE3"]
    assert len(ready) == 1, "the ordinary RAW must use the write clock's completion certificate"


@pytest.mark.parametrize("conditional, versions", [(False, 1), (False, 2), (True, 3)])
def test_two_consumer_pipes_with_mixed_mode(conditional, versions):
    a, c = [_tensor((8, 64), "float32", name) for name in ("A", "C")]
    x, y = [_tensor((64,), "float32", name, scope="shared.dyn") for name in ("x", "y")]
    i = tirx.Var("i", "int32")
    guard = i % 2 == 0 if conditional else None
    body = seq(
        unit(copy(a, x, src_indices=[i, 0], src_shape=[1, 64]), guard=i % 2 == 0),
        unit(copy(x, c, dst_indices=[i, 0], dst_shape=[1, 64])),
        unit(copy(x, y), guard=guard),
        unit(copy(y, c, dst_indices=[4 + i, 0], dst_shape=[1, 64]), guard=guard),
    )
    before = kernel(
        unit(ir.For(i, 0, 3, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [x, y]}), core=None),
        buffers=[x, y],
        params=[a, c],
        annotations={
            "tl.buffer_versions_map": {x: versions, y: 2},
            "tl.buffer_version_mode": {x: "write_counter", y: "counter" if conditional else "iteration"},
        },
    )
    _check_all_interleavings(_streams(*_physical(before)))


def _disjoint_protocols(modes, versions, *, guarded=False):
    a, c = [_tensor((16, 64), "float32", name) for name in ("A", "C")]
    buffers, loops = [], []
    for index, mode in enumerate(modes):
        buffer = _tensor((64,), "float32", f"buffer{index}", scope="shared.dyn")
        buffers.append(buffer)
        i = tirx.Var(f"i{index}", "int32")
        body = seq(
            unit(
                copy(a, buffer, src_indices=[index * 4 + i, 0], src_shape=[1, 64]),
                guard=i % 2 == 0 if guarded and mode == "write_counter" else None,
            ),
            unit(copy(buffer, c, dst_indices=[index * 4 + i, 0], dst_shape=[1, 64])),
        )
        loops.append(unit(ir.For(i, 0, 4, 1, ir.ForKind.DEFAULT, body, annotations={"multi_buffer_eligible": [buffer]}), core=None))
    before = kernel(
        seq(*loops),
        buffers=buffers,
        params=[a, c],
        annotations={
            "tl.buffer_versions_map": {buf: versions for buf in buffers},
            "tl.buffer_version_mode": {buf: mode for buf, mode in zip(buffers, modes)},
        },
    )
    return before, buffers


@pytest.mark.parametrize(
    "modes, versions",
    [
        pytest.param(("write_counter",) * 3, 2, id="write-only"),
        pytest.param(("iteration", "write_counter"), 2, id="iteration-before-write"),
        pytest.param(("write_counter", "iteration"), 2, id="write-before-iteration"),
        pytest.param(("counter", "write_counter"), 2, id="counter-before-write"),
        pytest.param(("write_counter", "counter"), 2, id="write-before-counter"),
    ],
)
def test_disjoint_protocols_reuse_flags_and_allocations(modes, versions):
    before, buffers = _disjoint_protocols(modes, versions)
    after, counters = _physical(before)
    _check_all_interleavings(_streams(after, counters, coalesce_allocations=True))
    ready = {
        command[1][2]
        for commands in _streams(after, counters).values()
        for command in commands
        if command[0] == "set" and command[1][:2] == ("MTE2", "MTE3")
    }
    assert len(ready) == versions
    root = next(r for r in nodes(after, ir.RegionStmt) if r.op.name == "tl.kernel_root")
    aliases = root.attrs["tl.buffer_alias_map"]
    stored = {
        b.var.name: b.var
        for b in root.body.seq
        if isinstance(b, ir.Bind)
        and isinstance(b.value, ir.Call)
        and isinstance(b.value.op, ir.Op)
        and b.value.op.name == "tirx.alloc_tensor"
    }
    assert all(
        any(var.same_as(stored[other.name]) for var in aliases[stored[buffer.name]])
        for buffer in buffers
        for other in buffers
        if not buffer.same_as(other)
    )


@pytest.mark.parametrize(
    "case, versions",
    [("guards", 2), ("interleaved", 1), ("late-guard", 2), ("nested", 3), ("two-pipes", 2), ("read-modify-write", 2)],
)
def test_one_update_per_owner_iteration(versions, case):
    trips = 4
    a, c = [_tensor((3 * trips, 64), "float32", name) for name in ("A", "C")]
    x, y = [_tensor((64,), "float32", name, scope="shared.dyn") for name in ("x", "y")]
    i, j, late = tirx.Var("i", "int32"), tirx.Var("j", "int32"), tirx.Var("late", "bool")
    first = unit(copy(a, x, src_indices=[i, 0], src_shape=[1, 64]), guard=i % 2 == 0)
    second_guard = i % 3 == 0
    tasks = [first]
    if case in ("interleaved", "late-guard"):
        tasks += [unit(copy(x, c, dst_indices=[i, 0], dst_shape=[1, 64]))]
    if case == "late-guard":
        tasks += [unit(ir.Bind(late, second_guard))]
        second_guard = late
    second = unit(copy(a, x, src_indices=[trips + i, 0], src_shape=[1, 64]), guard=second_guard)
    if case == "nested":
        # Zero-trip, skipped and repeated inner writes still form one update.
        nested_write = unit(copy(a, x, src_indices=[trips + i, 0], src_shape=[1, 64]), guard=j % 2 == 0)
        nested_read = unit(copy(x, c, dst_indices=[i, 0], dst_shape=[1, 64]))
        second = unit(ir.For(j, 0, i % 3, 1, ir.ForKind.DEFAULT, seq(nested_write, nested_read)), core=None)
    elif case == "two-pipes":
        second = unit(copy(y, x), guard=second_guard)
    elif case == "read-modify-write":
        second = unit(copy(x, x), guard=i % 2 == 0)
    tasks += [second, unit(copy(x, c, dst_indices=[2 * trips + i, 0], dst_shape=[1, 64]))]
    before = kernel(
        seq(
            unit(copy(a, y, src_indices=[2 * trips, 0], src_shape=[1, 64])),
            unit(ir.For(i, 0, trips, 1, ir.ForKind.DEFAULT, seq(*tasks), annotations={"multi_buffer_eligible": [x]}), core=None),
        ),
        buffers=[x, y],
        params=[a, c],
        annotations={"tl.buffer_versions_map": {x: versions}, "tl.buffer_version_mode": {x: "write_counter"}},
    )
    updates = []
    streams = _streams(*_physical(before), counter_updates=updates)
    _check_all_interleavings(streams)
    expected = 2 if case == "read-modify-write" else 3
    assert [generation for _, generation in updates] == list(range(expected))


@pytest.mark.parametrize("ordinary_mode, versions", [("iteration", 1), ("counter", 2), ("auto", 3)])
def test_interleaved_update_with_an_ordinary_ring(ordinary_mode, versions):
    before = _program(versions=versions, trips=4, second_write=True, mixed=ordinary_mode)

    def interleave(node):
        if "multi_buffer_eligible" not in node.annotations:
            return node
        body = list(node.body.seq)
        # Original order: old W, new W1, new W2, new R, old R. Read both
        # storages between the two writes, as well as after publication.
        return ir.For(
            node.var, node.begin, node.end, node.step, node.kind, seq(*body[:2], *body[3:], *body[2:]), annotations=node.annotations
        )

    before = tvm_tirx.IRModule({"main": before["main"].with_body(tvm_ffi.structural_map(before["main"].body, (ir.For, interleave)))})
    _check_all_interleavings(_streams(*_physical(before), coalesce_allocations=True))


def test_guarded_protocols_drain_before_allocation_reuse_and_flag_spill():
    before, _ = _disjoint_protocols(("iteration", "write_counter", "counter", "write_counter"), 3, guarded=True)
    after, counters = _physical(before)
    _check_all_interleavings(_streams(after, counters, coalesce_allocations=True))
    spilled = transform.RewriteFlagToBuf()(after)
    assert calls(spilled, "tl.ascend_get_buf") and calls(spilled, "tl.ascend_rls_buf")
