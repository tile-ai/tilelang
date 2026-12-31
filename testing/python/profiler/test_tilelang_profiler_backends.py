from functools import partial
from inspect import Parameter, signature
import runpy
import struct
import sys
from unittest.mock import MagicMock

import pytest
import torch

from tilelang import profiler
from tilelang.profiler import bench, torch_bench, wall


@pytest.mark.parametrize(
    "original_name, implementation_name",
    [
        ("_CACHE_FLUSH_ID", "_CACHE_FLUSH_ID"),
        ("_bench_with_cuda_events", "bench_with_cuda_events"),
        ("_bench_with_cudagraph", "bench_with_cudagraph"),
        ("_bench_with_cupti", "bench_with_cupti"),
        ("_cuda_synchronize", "_cuda_synchronize"),
        ("suppress_stdout_stderr", "suppress_stdout_stderr"),
    ],
)
def test_legacy_benchmark_helpers(original_name, implementation_name):
    assert getattr(bench, original_name) is getattr(torch_bench, implementation_name)


@pytest.mark.parametrize("module", [torch_bench, wall])
def test_timing_modules_do_not_duplicate_entry_point(module):
    assert not hasattr(module, "do_bench")
    assert not hasattr(module, "_do_bench_impl")


def test_msprof_module_only_contains_timing_implementation():
    from tilelang.profiler import msprof

    assert callable(msprof.bench_with_msprof)
    assert not hasattr(msprof, "do_bench")
    assert not hasattr(msprof, "_do_bench_impl")


def _bench_msprof(tmp_path, monkeypatch, *, detailed):
    from tilelang.profiler import msprof

    npu = MagicMock()
    npu.profiler.profile.return_value.__enter__.return_value.prof_if.prof_path = tmp_path
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setitem(sys.modules, "torch_npu.profiler", npu.profiler)
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    monkeypatch.setattr(msprof, "_flush_cache", lambda cache: None)
    return msprof.bench_with_msprof(lambda: None, torch.empty(0), n_repeat=2, detailed=detailed)


@pytest.mark.parametrize("detailed", [False, True])
def test_msprof_times_each_launch_once(tmp_path, monkeypatch, detailed):
    def record(task, aiv, start, end):
        return struct.pack("<16Q", task << 32, end - start, int(aiv) << 32, *([0] * 11), start, end)

    # Task 1 replays at [10, 50] and [90, 120]. Task 65537 shares its low 16 bits.
    (tmp_path / "ffts_profile.data.0.slice_0").write_bytes(
        record(1, False, 10, 20) + record(65537, False, 20, 30) + record(1, False, 109, 120)
    )
    (tmp_path / "ffts_profile.data.0.slice_1").write_bytes(record(1, True, 90, 115) + record(65537, True, 5, 15) + record(1, True, 14, 50))
    # Two replays of the same vector task with overlapping subcores.
    (tmp_path / "task_track.slice_0").write_bytes(struct.pack("<8Q", 0, 0, 0, 3 << 32, 0, 42, 0, 0))
    (tmp_path / "hash_dic.slice_0").write_text("42:vector_only\n")
    (tmp_path / "ffts_profile.data.0.slice_2").write_bytes(
        record(3, True, 200, 220) + record(3, True, 205, 225) + record(3, True, 300, 320) + record(3, True, 305, 325)
    )

    result = _bench_msprof(tmp_path, monkeypatch, detailed=detailed)
    expected_ns = (40 + 30 + 25 + 2 * 25) / 2
    if detailed:
        assert result.dur_ns == expected_ns
        assert result.aic_total_cycles == (10 + 11 + 10) // 2
        assert result.aiv_total_cycles == (36 + 25 + 10 + 4 * 20) // 2
    else:
        assert result == expected_ns / 1e6


def test_msprof_averages_cycles_after_summing_kernels(tmp_path, monkeypatch):
    def launch(task, start, aic, aiv):
        # Only the first kernel uses the MAD and vector pipes.
        mad, vec = (aic, aiv) if task == 1 else (0, 0)
        aic_record = struct.pack("<16Q", task << 32, aic, 0, 0, 0, mad, *([0] * 8), start, start + 10)
        aiv_record = struct.pack("<16Q", task << 32, aiv, 1 << 32, 0, vec, *([0] * 9), start, start + 10)
        return aic_record + aiv_record

    (tmp_path / "hash_dic.slice_0").write_text("1:first\n2:second\n")
    (tmp_path / "task_track.slice_0").write_bytes(b"".join(struct.pack("<8Q", 0, 0, 0, task << 32, 0, task, 0, 0) for task in (1, 2)))
    (tmp_path / "ffts_profile.data.0.slice_0").write_bytes(
        launch(1, 0, 10, 20) + launch(2, 20, 20, 30) + launch(1, 100, 11, 21) + launch(2, 120, 21, 31)
    )

    result = _bench_msprof(tmp_path, monkeypatch, detailed=True)
    assert result.aic_total_cycles == 31
    assert result.aiv_total_cycles == 51
    assert result.aic_mad == pytest.approx(21 / 62)
    assert result.aiv_vec == pytest.approx(41 / 102)


def test_common_entry_does_not_import_msprof(monkeypatch):
    monkeypatch.delattr(profiler, "msprof", raising=False)
    monkeypatch.setitem(sys.modules, "tilelang.profiler.msprof", None)
    namespace = runpy.run_path(bench.__file__, run_name="tilelang.profiler._entry_import_probe")

    assert callable(namespace["do_bench"])
    assert namespace["_bench_with_cuda_events"] is torch_bench.bench_with_cuda_events


def test_public_benchmark_api():
    assert profiler.do_bench is bench.do_bench
    current = signature(bench.do_bench).parameters
    original_defaults = {
        "fn": Parameter.empty,
        "warmup": 25,
        "rep": 100,
        "_n_warmup": 0,
        "_n_repeat": 0,
        "quantiles": None,
        "backend": "event",
        "return_mode": "mean",
        "device": None,
        "cache_size": 256,
        "early_stop_baseline": None,
    }
    assert tuple(current) == tuple(original_defaults)
    assert {name: parameter.default for name, parameter in current.items()} == original_defaults
    assert tuple(signature(profiler.Profiler).parameters) == ("params", "result_idx", "supply_type", "adapter")
    assert signature(profiler.Profiler.do_bench).parameters["backend"].default == "event"


def test_wall_benchmark_forwarding(monkeypatch):
    calls = []
    function_calls = []
    result = [1.0, 2.0]

    def benchmark(*args, **kwargs):
        calls.append((args, kwargs))
        return 1.0 if len(calls) == 1 else result

    def function():
        function_calls.append(None)

    def unexpected(*args, **kwargs):
        raise AssertionError("Wall timing must not call the GPU benchmark")

    monkeypatch.setattr(bench, "bench_with_wall", benchmark)
    monkeypatch.setattr(bench, "_do_bench_impl", unexpected)
    monkeypatch.setattr(bench, "_normalize_cuda_device", unexpected)
    options = {
        "warmup": 0,
        "rep": 30,
        "_n_warmup": 2,
        "_n_repeat": 3,
        "quantiles": [0.5, 0.95],
        "return_mode": "median",
        "device": torch.device("cpu"),
        "early_stop_baseline": 1.0,
    }

    assert profiler.do_bench(function, backend="wall", cache_size=128, **options) is result
    assert calls == [
        ((function,), {"n_repeat": 5, "synchronize": None}),
        ((function,), {"n_repeat": 3, "quantiles": [0.5, 0.95], "return_mode": "median", "synchronize": None}),
    ]
    assert len(function_calls) == 3


@pytest.mark.parametrize("device", [pytest.param(torch.device("cpu"), id="cpu"), pytest.param(torch.device("mps"), id="metal")])
def test_profiler_wall_non_cuda_device(monkeypatch, device):
    calls = []

    def synchronize():
        pass

    def benchmark(fn, **kwargs):
        fn()
        calls.append(kwargs)
        return 1.0

    def unexpected(*args, **kwargs):
        raise AssertionError("Non-CUDA wall timing must not enter a CUDA context")

    monkeypatch.setattr(bench, "bench_with_wall", benchmark)
    monkeypatch.setattr(torch.cuda, "device", unexpected)
    monkeypatch.setattr(torch.mps, "synchronize", synchronize)
    instance = profiler.Profiler([], [], profiler.TensorSupplyType.Auto, lambda: None)

    assert instance.do_bench(backend="wall", device=device, input_tensors=[], n_warmup=1, n_repeat=2) == 1.0
    expected_sync = calls[0]["synchronize"] if device.type == "mps" else None
    if expected_sync is not None:
        assert isinstance(expected_sync, partial)
        assert expected_sync.func is bench.device_synchronize
        assert expected_sync.args == (device,)
    assert calls == [
        {"n_repeat": 5, "synchronize": expected_sync},
        {"n_repeat": 2, "quantiles": None, "return_mode": "mean", "synchronize": expected_sync},
    ]


def test_profiler_event_metal_device(monkeypatch):
    calls = []

    def benchmark(fn, **kwargs):
        fn()
        calls.append(kwargs)
        return 1.0

    def unexpected(*args, **kwargs):
        raise AssertionError("MPS event timing must not enter a CUDA context")

    monkeypatch.setattr(bench, "_do_bench_impl", benchmark)
    monkeypatch.setattr(torch.cuda, "device", unexpected)
    instance = profiler.Profiler([], [], profiler.TensorSupplyType.Auto, lambda: None)

    assert instance.do_bench(backend="event", device=torch.device("mps"), input_tensors=[]) == 1.0
    assert calls[0]["backend"] == "event"
    assert calls[0]["device_idx"] == torch.device("mps")
