import math
import subprocess
import sys
from pathlib import Path

import pytest

from tilelang.testing import perf_regression


@pytest.mark.parametrize("invalid", [math.nan, math.inf])
def test_retry_nonfinite_latency(monkeypatch, invalid):
    monkeypatch.setattr(perf_regression, "_RESULTS", [])
    samples = iter([invalid, 1.25])

    perf_regression.process_func(lambda: next(samples), "case")

    assert perf_regression._results_to_jsonable() == [{"name": "case", "latency": 1.25}]


def test_skip_persistently_nonfinite_latency(monkeypatch):
    monkeypatch.setattr(perf_regression, "_RESULTS", [])

    with pytest.warns(RuntimeWarning, match="case"):
        perf_regression.process_func(lambda: math.nan, "case")

    assert not perf_regression._results_to_jsonable()


def test_empty_refresh_drops_cached_latency(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "maint" / "scripts"))
    import run_current_regression as runner

    driver = tmp_path / "regression_demo.py"
    driver.write_text(f"def regression_demo(): pass\nprint('{runner._RESULTS_JSON_PREFIX}[]')\n")
    case_id = f"{driver.name}::demo"
    cache = {"cases": {case_id: ["demo"]}, "results": {"demo": {"latency": 1.25}}}

    collector = root / "maint" / "scripts" / "regression_all.py"
    output = subprocess.check_output([sys.executable, collector, "--examples-root", tmp_path, "--format", "rich-json", case_id], text=True)
    runner._merge_run_into_cache(cache, runner._parse_rich_json(output))

    assert not runner._case_is_cached(cache, case_id)
    assert not runner._cached_results_for_cases(cache, [case_id])
