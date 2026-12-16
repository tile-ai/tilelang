import itertools

import pytest

import tilelang.language as language
import tilelang.testing
import tvm_ffi
import tvm_tirx
from tvm_tirx.script.ir_builder import IRBuilder


def _make_persistent(domain, wave_size, **options):
    worker = tvm_tirx.ir.Var("worker", "int32")
    with IRBuilder() as builder, language.Persistent(domain, wave_size, worker, **options) as coordinates:
        if len(domain) == 1:
            coordinates = [coordinates]
        for coordinate in coordinates:
            language.evaluate(coordinate)

    bindings = {}
    loops = []

    def collect_bind(statement):
        bindings[statement.var] = statement.value

    def collect_for(statement):
        loops.append(statement)

    tvm_ffi.structural_walk(builder.get(), [(tvm_tirx.ir.Bind, collect_bind), (tvm_tirx.ir.For, collect_for)])
    assert len(loops) == 1
    loop = loops[0]
    substituted = tvm_ffi.structural_map(
        loop.body,
        with_def_region_kind=(
            tvm_tirx.ir.Var,
            lambda v, kind: bindings.get(v, v) if kind == tvm_ffi.DefRegionKind.NONE else v,
        ),
    )
    return loop, worker, substituted


def _trace_persistent(loop, worker, body, wave_size, parameters):
    analyzer = tvm_tirx.sym.Analyzer()

    def evaluate(expression, values):
        mapped = tvm_ffi.structural_map(
            expression,
            (tvm_tirx.ir.Var, lambda v: tvm_tirx.ir.const(values[v], v.ty) if v in values else v),
        )
        result = analyzer.simplify(mapped)
        assert isinstance(result, tvm_tirx.ir.IntImm)
        return int(result)

    def execute(statement, values, coordinates):
        if isinstance(statement, tvm_tirx.ir.SeqStmt):
            return any(execute(child, values, coordinates) for child in statement.seq)
        if isinstance(statement, tvm_tirx.ir.If):
            branch = statement.then_case if evaluate(statement.condition, values) else statement.else_case
            return execute(branch, values, coordinates) if branch is not None else False
        if isinstance(statement, tvm_tirx.ir.Bind):
            return False
        if isinstance(statement, tvm_tirx.ir.Break):
            return True
        assert isinstance(statement, tvm_tirx.ir.Evaluate)
        coordinates.append(evaluate(statement.value, values))
        return False

    events = []
    for worker_index in range(wave_size):
        for wave_index in range(evaluate(loop.begin, parameters), evaluate(loop.end, parameters)):
            values = {**parameters, worker: worker_index, loop.var: wave_index}
            coordinates = []
            if execute(body, values, coordinates):
                assert not coordinates
                break
            if coordinates:
                events.append((wave_index * wave_size + worker_index, tuple(coordinates)))
    return sorted(events)


@pytest.mark.parametrize("domain", [(11,), (2, 4), (3, 10), (2, 3, 10)])
@pytest.mark.parametrize("wave_size", [1, 3, 16, 128])
@pytest.mark.parametrize("group_size", [None, 0, 1, 3, 32])
@pytest.mark.parametrize("symbolic", [False, True])
def test_persistent_group_order_and_tail_coverage(domain, wave_size, group_size, symbolic):
    options = {} if group_size is None else {"group_size": group_size}
    parameters = {}
    if symbolic:
        extents = [tvm_tirx.ir.Var(f"extent_{axis}", "int32") for axis in range(len(domain))]
        workers = tvm_tirx.ir.Var("workers", "int32")
        parameters = dict(zip(extents, domain))
        parameters[workers] = wave_size
        if group_size is not None:
            group = tvm_tirx.ir.Var("group", "int32")
            parameters[group] = group_size
            options["group_size"] = group
    else:
        extents, workers = list(domain), wave_size

    loop, worker, body = _make_persistent(extents, workers, **options)
    events = _trace_persistent(loop, worker, body, wave_size, parameters)

    effective_group = max(1, min(8 if group_size is None else group_size, domain[-1]))
    expected = []
    linear_index = 0
    for group_start in range(0, domain[-1], effective_group):
        for outer in itertools.product(*(range(extent) for extent in domain[:-1])):
            for offset in range(effective_group):
                if group_start + offset < domain[-1]:
                    expected.append((linear_index, (*outer, group_start + offset)))
                linear_index += 1

    assert events == expected
    assert sorted(coordinates for _, coordinates in events) == list(itertools.product(*(range(extent) for extent in domain)))


@pytest.mark.parametrize("wave_size", [1, 5, 128, None])
def test_persistent_guards_body_without_loop_break(wave_size):
    workers = tvm_tirx.ir.Var("workers", "int32") if wave_size is None else wave_size
    _, _, body = _make_persistent([2, 3, 10], workers, group_size=3, num_stages=2)

    def check_no_loop_break(node):
        raise AssertionError(f"Unexpected Break in persistent loop body: {node}")

    tvm_ffi.structural_walk(body, (tvm_tirx.ir.Break, check_no_loop_break))
    guard = body.seq[0] if isinstance(body, tvm_tirx.ir.SeqStmt) and len(body.seq) == 1 else body
    assert isinstance(guard, tvm_tirx.ir.If)
    assert guard.else_case is None


@pytest.mark.parametrize("domain", [(2, 4), (3, 10), (2, 3, 10)])
def test_persistent_full_last_dimension_group_preserves_row_major_order(domain):
    loop, worker, body = _make_persistent(list(domain), 3, group_size=domain[-1])
    events = _trace_persistent(loop, worker, body, 3, {})
    assert [coordinates for _, coordinates in events] == list(itertools.product(*(range(extent) for extent in domain)))


@pytest.mark.parametrize("num_stages", [0, 2, 6])
@pytest.mark.parametrize("annotated_stages", [None, 4])
def test_persistent_preserves_pipeline_annotations(num_stages, annotated_stages):
    annotations = {"persistent_test": 7}
    if annotated_stages is not None:
        annotations["num_stages"] = annotated_stages
    original = annotations.copy()
    loop, _, _ = _make_persistent([2, 9], 3, num_stages=num_stages, annotations=annotations)
    assert int(loop.annotations["persistent_test"]) == 7
    expected_stages = num_stages or annotated_stages
    if expected_stages is None:
        assert "num_stages" not in loop.annotations
    else:
        assert int(loop.annotations["num_stages"]) == expected_stages
    assert annotations == original


if __name__ == "__main__":
    tilelang.testing.main()
