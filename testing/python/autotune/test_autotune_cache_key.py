"""Tests for auto-tuner cache-key identity."""

import inspect
import threading
from dataclasses import replace

from tilelang.autotuner import AutoTuner
from tilelang.autotuner.param import CompileArgs, ProfileArgs


def _kernel(block_size=128):
    return block_size


def _cache_key(compile_args=None, profile_args=None):
    tuner = AutoTuner(_kernel, configs=[{"block_size": 128}])
    tuner.compile_args = compile_args or CompileArgs()
    tuner.profile_args = profile_args or ProfileArgs()
    return tuner.generate_cache_key(inspect.signature(_kernel).parameters, {})


def test_cache_key_includes_output_indices():
    base_args = CompileArgs(out_idx=[0])

    assert _cache_key(compile_args=base_args) != _cache_key(compile_args=replace(base_args, out_idx=[1]))


def test_cache_key_includes_profile_validation_and_input_behavior():
    base_args = ProfileArgs(skip_check=False, cache_input_tensors=False)

    variants = (
        replace(base_args, skip_check=True),
        replace(base_args, cache_input_tensors=True),
    )

    base_key = _cache_key(profile_args=base_args)
    assert all(base_key != _cache_key(profile_args=variant) for variant in variants)


def test_cache_key_is_disabled_for_profile_callbacks():
    lock = threading.Lock()

    def callback(value):
        with lock:
            return value

    for callback_field in ("ref_prog", "supply_prog", "manual_check_prog"):
        assert _cache_key(profile_args=ProfileArgs(**{callback_field: callback})) is None


def _matmul_kernel(M, N, K, threads=128):
    return (M, N, K, threads)


def _posonly_m(M, /, threads=128):
    return (M, threads)


def _posonly_tunable(threads=128, /, **extras):
    return (threads, extras)


def _make_key(fn, configs, k_params, raw_params=inspect.Parameter.empty):
    params = inspect.signature(fn).parameters
    tuner = AutoTuner(fn, configs=configs)
    if raw_params is inspect.Parameter.empty:
        tuner.set_kernel_parameters(k_params, params)
    else:
        tuner.set_kernel_parameters(k_params, params, raw_parameters=raw_params)
    return tuner.generate_cache_key(params, {})


def test_cache_key_filtered_params_and_explicit_tunable_overrides():
    cfgs = [{"threads": 64}, {"threads": 256}]
    filtered = ((), (("M", 512),))

    k_untuned = _make_key(_matmul_kernel, cfgs, filtered, ((512, 256, 256), {}))
    assert k_untuned == _make_key(_matmul_kernel, cfgs, filtered, ((512, 1024, 512), {}))
    assert k_untuned != _make_key(_matmul_kernel, cfgs, ((), (("M", 1024),)), ((1024, 256, 256), {}))

    k_kw_64 = _make_key(_matmul_kernel, cfgs, filtered, ((512, 256, 256), {"threads": 64}))
    assert k_kw_64 == _make_key(_matmul_kernel, cfgs, filtered, ((512, 512, 512, 64), {}))
    assert k_untuned != k_kw_64
    assert k_kw_64 != _make_key(_matmul_kernel, cfgs, filtered, ((512, 256, 256), {"threads": 256}))

    # Positional-only tunable is not overwritten by a same-name **extras kwarg.
    assert _make_key(_posonly_tunable, cfgs, ((), ()), ((64,), {"threads": 7})) != _make_key(
        _posonly_tunable, cfgs, ((), ()), ((256,), {"threads": 7})
    )


def test_cache_key_extra_t_const_kwargs_and_legacy_override_parity():
    # Extra T.const kwargs outside signature do not fail binding and stay distinct.
    k_m1 = _make_key(_kernel, [{"block_size": 64}], ((), (("M", 512), ("block_size", 128))), ((), {"M": 512, "block_size": 128}))
    k_m2 = _make_key(_kernel, [{"block_size": 64}], ((), (("M", 1024), ("block_size", 128))), ((), {"M": 1024, "block_size": 128}))
    assert k_m1 != k_m2

    # Legacy 2-arg set_kernel_parameters matches raw override parity and handles pos-only params.
    cfgs = [{"threads": 64}, {"threads": 256}]
    norm_key = ((), (("M", 512), ("threads", 128)))
    k_legacy = _make_key(_matmul_kernel, cfgs, norm_key)
    assert k_legacy != _make_key(_matmul_kernel, cfgs, norm_key, ((), {}))
    assert k_legacy == _make_key(_matmul_kernel, cfgs, norm_key, ((512, 256, 256), {"threads": 128}))

    assert _make_key(_posonly_m, cfgs, ((), (("M", 512), ("threads", 64)))) != _make_key(_posonly_m, cfgs, ((), (("M", 512),)))
