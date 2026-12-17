import tilelang as tl
import tilelang.testing
from tilelang import ir as tl_ir
import tvm_tirx
from tvm_tirx import ir, tirx


def _make_parallel_store(*, injective_indices: bool, varying_value: bool = True):
    output = tirx.Var("output", tirx.TensorType((32, 128), "int32"))
    ti = tirx.Var("ti", "int32")
    tj = tirx.Var("tj", "int32")
    i = tirx.Var("i", "int32")
    j = tirx.Var("j", "int32")

    indices = [i, j] if injective_indices else [0, 0]
    value = ti * 128 + tj if varying_value else 1
    store = ir.TensorStore(output, indices, value)
    body = ir.SeqStmt([ir.Bind(i, ti), ir.Bind(j, tj), store])
    body = ir.For(tj, 0, 128, 1, ir.ForKind.PARALLEL, body)
    body = ir.For(ti, 0, 32, 1, ir.ForKind.PARALLEL, body)
    return tvm_tirx.IRModule.from_expr(tirx.Function([output], body))


def _verify(mod, capfd):
    tl.transform.VerifyParallelLoop()(mod)
    return capfd.readouterr().err


def test_flat_bind_indices_are_proven_race_free(capfd):
    mod = _make_parallel_store(injective_indices=True)

    assert "Data race detected" not in _verify(mod, capfd)


def test_irrelevant_flat_binds_do_not_hide_race(capfd):
    mod = _make_parallel_store(injective_indices=False)

    assert "Data race detected" in _verify(mod, capfd)


def test_same_value_parallel_store_is_allowed(capfd):
    mod = _make_parallel_store(injective_indices=False, varying_value=False)

    assert "Data race detected" not in _verify(mod, capfd)


def _make_two_racy_stores():
    out_a = tirx.Var("out_a", tirx.TensorType((32,), "int32"))
    out_b = tirx.Var("out_b", tirx.TensorType((32,), "int32"))
    ti = tirx.Var("ti", "int32")
    store_a = ir.TensorStore(out_a, [0], ti)
    store_b = ir.TensorStore(out_b, [0], ti)
    body = ir.SeqStmt([store_a, store_b])
    body = ir.For(ti, 0, 32, 1, ir.ForKind.PARALLEL, body)
    mod = tvm_tirx.IRModule.from_expr(tirx.Function([out_a, out_b], body))
    return mod, store_a, store_b


def test_data_race_diagnostic_includes_span(capfd):
    mod, store_a, store_b = _make_two_racy_stores()
    tl_ir.set_stmt_span(store_a, tl_ir.make_span("kernel.py", 21))
    tl_ir.set_stmt_span(store_b, tl_ir.make_span("kernel.py", 22))

    err = _verify(mod, capfd)
    assert err.count("Data race detected") == 1
    assert "[1]" in err
    assert "--> kernel.py:21:1" in err
    assert "[2]" in err
    assert "--> kernel.py:22:1" in err


def test_race_check_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TILELANG_ENABLE_DATA_RACE_CHECK", raising=False)
    from tilelang.backend.pass_pipeline import pipeline_utils

    assert pipeline_utils.should_enable_race_check() is False


def test_race_check_enabled_via_env_var(monkeypatch):
    monkeypatch.setenv("TILELANG_ENABLE_DATA_RACE_CHECK", "1")
    from tilelang.backend.pass_pipeline import pipeline_utils

    assert pipeline_utils.should_enable_race_check() is True


def test_race_check_pass_config_overrides_env_var(monkeypatch):
    monkeypatch.setenv("TILELANG_ENABLE_DATA_RACE_CHECK", "1")
    from tilelang.backend.pass_pipeline import pipeline_utils
    from tilelang.transform import PassContext

    with PassContext(config={"tl.disable_data_race_check": True}):
        assert pipeline_utils.should_enable_race_check() is False


if __name__ == "__main__":
    tilelang.testing.main()
