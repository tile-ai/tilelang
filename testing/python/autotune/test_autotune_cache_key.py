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


def test_cache_key_uses_filtered_kernel_parameters_not_raw_caller_parameters():
    params = inspect.signature(_matmul_kernel).parameters
    filtered_key = ((), (("M", 512),))

    tuner_a = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 128}])
    tuner_a.set_kernel_parameters(filtered_key, params, raw_parameters=((512, 256, 256), {}))

    tuner_b = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 128}])
    tuner_b.set_kernel_parameters(filtered_key, params, raw_parameters=((512, 1024, 512), {}))

    tuner_different_m = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 128}])
    tuner_different_m.set_kernel_parameters(((), (("M", 1024),)), params, raw_parameters=((1024, 256, 256), {}))

    tuner_explicit_default = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 128}])
    tuner_explicit_default.set_kernel_parameters(
        ((), (("M", 512), ("threads", 128))),
        params,
        raw_parameters=((512, 256, 256), {"threads": 128}),
    )

    key_a = tuner_a.generate_cache_key(params, {})
    key_b = tuner_b.generate_cache_key(params, {})
    key_different_m = tuner_different_m.generate_cache_key(params, {})
    key_explicit_default = tuner_explicit_default.generate_cache_key(params, {})

    assert key_a == key_b
    assert key_a != key_different_m
    assert key_a != key_explicit_default


def test_set_kernel_parameters_two_arg_backward_compatibility():
    params = inspect.signature(_matmul_kernel).parameters
    legacy_key = ((512, 256), (("K", 128),))

    tuner = AutoTuner(_matmul_kernel, configs=[{"threads": 64}])
    tuner.set_kernel_parameters(legacy_key, params)

    assert tuner._kernel_parameters == legacy_key
    assert tuner._get_caller_parameters() == ((512, 256), {"K": 128})

    tuner_other = AutoTuner(_matmul_kernel, configs=[{"threads": 64}])
    tuner_other.set_kernel_parameters(((512, 256), (("K", 256),)), params)

    assert tuner.generate_cache_key(params, {}) != tuner_other.generate_cache_key(params, {})


def test_cache_key_distinguishes_explicit_tunable_overrides_even_when_filtered():
    params = inspect.signature(_matmul_kernel).parameters
    filtered_key = ((), (("M", 512),))

    tuner_untuned = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 256}])
    tuner_untuned.set_kernel_parameters(filtered_key, params, raw_parameters=((512, 256, 256), {}))

    tuner_kw_64 = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 256}])
    tuner_kw_64.set_kernel_parameters(filtered_key, params, raw_parameters=((512, 256, 256), {"threads": 64}))

    tuner_pos_64 = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 256}])
    tuner_pos_64.set_kernel_parameters(filtered_key, params, raw_parameters=((512, 512, 512, 64), {}))

    tuner_kw_256 = AutoTuner(_matmul_kernel, configs=[{"threads": 64}, {"threads": 256}])
    tuner_kw_256.set_kernel_parameters(filtered_key, params, raw_parameters=((512, 256, 256), {"threads": 256}))

    key_untuned = tuner_untuned.generate_cache_key(params, {})
    key_kw_64 = tuner_kw_64.generate_cache_key(params, {})
    key_pos_64 = tuner_pos_64.generate_cache_key(params, {})
    key_kw_256 = tuner_kw_256.generate_cache_key(params, {})

    assert key_kw_64 == key_pos_64
    assert key_untuned != key_kw_64
    assert key_untuned != key_kw_256
    assert key_kw_64 != key_kw_256


def _eager_matmul_kernel(A=None, B=None, thread_num=128):
    return (A, B, thread_num)


def test_cache_key_handles_extra_t_const_kwargs_and_preserves_them():
    params = inspect.signature(_eager_matmul_kernel).parameters
    configs = [{"thread_num": 64}, {"thread_num": 128}]

    tuner_m1024_direct = AutoTuner(_eager_matmul_kernel, configs=configs)
    tuner_m1024_direct.set_kernel_parameters(
        ((), (("K", 1024), ("M", 1024), ("N", 1024), ("thread_num", 128))),
        params,
        raw_parameters=((), {"M": 1024, "N": 1024, "K": 1024, "thread_num": 128}),
    )

    tuner_m2048_direct = AutoTuner(_eager_matmul_kernel, configs=configs)
    tuner_m2048_direct.set_kernel_parameters(
        ((), (("K", 1024), ("M", 2048), ("N", 1024), ("thread_num", 128))),
        params,
        raw_parameters=((), {"M": 2048, "N": 1024, "K": 1024, "thread_num": 128}),
    )

    tuner_m1024_untuned = AutoTuner(_eager_matmul_kernel, configs=configs)
    tuner_m1024_untuned.set_kernel_parameters(
        ((), (("K", 1024), ("M", 1024), ("N", 1024))),
        params,
        raw_parameters=((), {"M": 1024, "N": 1024, "K": 1024}),
    )

    key_m1024_direct = tuner_m1024_direct.generate_cache_key(params, {})
    key_m2048_direct = tuner_m2048_direct.generate_cache_key(params, {})
    key_m1024_untuned = tuner_m1024_untuned.generate_cache_key(params, {})

    assert key_m1024_direct != key_m2048_direct
    assert key_m1024_direct != key_m1024_untuned


def _posonly_tunable_with_extras(threads=128, /, **extras):
    return (threads, extras)


def test_cache_key_positional_only_tunable_not_overwritten_by_extra_kwarg():
    params = inspect.signature(_posonly_tunable_with_extras).parameters
    configs = [{"threads": 64}, {"threads": 256}]
    filtered_key = ((), ())

    tuner_64 = AutoTuner(_posonly_tunable_with_extras, configs=configs)
    tuner_64.set_kernel_parameters(filtered_key, params, raw_parameters=((64,), {"threads": 7}))

    tuner_256 = AutoTuner(_posonly_tunable_with_extras, configs=configs)
    tuner_256.set_kernel_parameters(filtered_key, params, raw_parameters=((256,), {"threads": 7}))

    assert tuner_64._get_explicit_tunable_overrides(params) == {"threads": 64}
    assert tuner_256._get_explicit_tunable_overrides(params) == {"threads": 256}
    assert tuner_64.generate_cache_key(params, {}) != tuner_256.generate_cache_key(params, {})
