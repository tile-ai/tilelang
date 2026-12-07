"""Tests for the `do_not_specialize` parameter of @autotune decorator.

`do_not_specialize` allows users to specify parameters whose value changes
should NOT trigger re-autotuning.  The best config found on the first call
is reused regardless of the value of those parameters.
"""

import inspect
from types import SimpleNamespace

import pytest
import tilelang
import tilelang.testing
from tilelang.autotuner import AutoTuner, set_autotune_inputs
from tilelang.autotuner.tuner import AutoTuneImpl
import tilelang.language as T
import torch


def get_configs():
    return [
        {"threads": 64},
        {"threads": 128},
    ]


# ---------------------------------------------------------------------------
# Kernel under test
# ---------------------------------------------------------------------------


@tilelang.autotune(
    configs=get_configs(),
    do_not_specialize=["N", "K"],
    warmup=5,
    rep=10,
    timeout=30,
)
@tilelang.jit
def matmul_do_not_spec(M, N, K, threads=128):
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, 64), T.ceildiv(M, 64), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((64, 32), dtype)
            B_shared = T.alloc_shared((64, 32), dtype)
            C_local = T.alloc_fragment((64, 64), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, 32), num_stages=1):
                T.copy(A[by * 64, k * 32], A_shared)
                T.copy(B[bx * 64, k * 32], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C[by * 64, bx * 64])

    return main


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _call_and_count_new_entries(fn, M, N, K, threads=None):
    """Call fn and return how many *new* cache entries were added."""
    prev_size = len(fn._tuner_cache)
    a = torch.randn(M, K, dtype=torch.float16, device="cuda")
    b = torch.randn(N, K, dtype=torch.float16, device="cuda")
    call_kwargs = {"M": M, "N": N, "K": K}
    if threads is not None:
        call_kwargs["threads"] = threads
    with set_autotune_inputs([a, b]):
        fn(**call_kwargs)
    new_size = len(fn._tuner_cache)
    return new_size - prev_size


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_autotune_cache():
    """Clear the shared autotune cache before each test so tests are isolated."""
    matmul_do_not_spec._tuner_cache.clear()


@tilelang.testing.requires_cuda
def test_do_not_specialize_same_key_for_different_values():
    """Changing N and K (in do_not_specialize) should reuse the same cache entry."""
    new1 = _call_and_count_new_entries(matmul_do_not_spec, M=512, N=256, K=256, threads=64)
    new2 = _call_and_count_new_entries(matmul_do_not_spec, M=512, N=512, K=512, threads=64)

    assert new1 == 1, f"First call should create 1 new cache entry, got {new1}"
    assert new2 == 0, f"do_not_specialize failed: second call with different N/K should reuse cache (0 new entries), got {new2}"


@tilelang.testing.requires_cuda
def test_do_not_specialize_new_key_for_m_param():
    """Changing M (NOT in do_not_specialize) should trigger a new autotune run."""
    new1 = _call_and_count_new_entries(matmul_do_not_spec, M=512, N=256, K=256, threads=64)
    new2 = _call_and_count_new_entries(matmul_do_not_spec, M=1024, N=256, K=256, threads=64)

    assert new1 == 1, f"First call should create 1 new cache entry, got {new1}"
    assert new2 == 1, f"Expected 1 new cache entry because M is NOT in do_not_specialize, got {new2}"


@tilelang.testing.requires_cuda
def test_do_not_specialize_kwargs_and_args():
    """do_not_specialize should work whether params are passed as args or kwargs."""
    a = torch.randn(512, 256, dtype=torch.float16, device="cuda")
    b = torch.randn(256, 256, dtype=torch.float16, device="cuda")

    # First call: all kwargs
    with set_autotune_inputs([a, b]):
        matmul_do_not_spec(M=512, N=256, K=256, threads=64)
    prev = len(matmul_do_not_spec._tuner_cache)

    # Second call: positional args, N and K differ but are in do_not_specialize
    with set_autotune_inputs([a, b]):
        matmul_do_not_spec(512, 512, 512, threads=64)
    new = len(matmul_do_not_spec._tuner_cache)

    assert new == prev, f"do_not_specialize failed with positional args: cache grew from {prev} to {new} (expected no new entries)"


@tilelang.testing.requires_cuda
def test_do_not_specialize_threads_new_entry():
    """threads is NOT in do_not_specialize → different values = new cache entry."""
    new1 = _call_and_count_new_entries(matmul_do_not_spec, M=512, N=256, K=256, threads=64)
    new2 = _call_and_count_new_entries(matmul_do_not_spec, M=512, N=256, K=256, threads=128)

    assert new1 == 1
    assert new2 == 1, f"Changing threads (not in do_not_specialize) should create a new cache entry, got {new2}"


@tilelang.testing.requires_cuda
def test_do_not_specialize_all_specialized_params_same_cache():
    """When all params except do_not_specialize are the same, cache is shared."""
    new1 = _call_and_count_new_entries(matmul_do_not_spec, M=512, N=256, K=256, threads=64)
    new2 = _call_and_count_new_entries(matmul_do_not_spec, M=512, N=999, K=333, threads=64)

    assert new1 == 1
    assert new2 == 0, f"All non-specialized params (M, threads) are same → should reuse cache, got {new2} new entries"


# ---------------------------------------------------------------------------
# Pure-CPU unit tests for do_not_specialize, callable configs, and direct JIT
# ---------------------------------------------------------------------------


def _cpu_kernel_with_default(M, N, K, threads=128):
    return (M, N, K, threads)


def _cpu_kernel_with_none_default(M, N, K, block_M=None):
    return (M, N, K, block_M)


def _cpu_kernel_without_default(M, N, K, block_M):
    return (M, N, K, block_M)


def _cpu_kernel_two_tunables(M, N, K, block_M=64, threads=128):
    return (M, N, K, block_M, threads)


class _FakeProfiler:
    def __init__(self, latency: float):
        self._latency = latency

    def _get_params(self, with_output: bool = False):
        return []

    def _get_inputs(self, with_output: bool = False):
        return []

    def do_bench(self, *args, **kwargs) -> float:
        return self._latency


class _FakeCompiledKernel:
    def __init__(self, bound_args: dict, latency: float):
        self.bound_args = bound_args
        self.prim_func = SimpleNamespace(params=[], buffer_map={})
        self._latency = latency
        self.config = None
        self.latency = None
        self.ref_latency = None

    def get_kernel_source(self) -> str:
        return ""

    def get_profiler(self, tensor_supply_type=None):
        return _FakeProfiler(self._latency)

    def update_tuner_result(self, latency, config, ref_latency):
        self.latency = latency
        self.config = config
        self.ref_latency = ref_latency
        return self


class _FakeJITImpl:
    """Minimal CPU-only stand-in for JITImpl to exercise AutoTuneImpl end to end."""

    def __init__(self, fn, *, reject_none_params=(), latency_fn=None, const_params=(), mode="lazy"):
        self.func = fn
        self.func._parse_phase1_key = lambda *a, **kw: ((a, tuple(sorted(kw.items()))), (), {})
        self.signature = inspect.signature(fn)
        self.out_idx = None
        self.execution_backend = "auto"
        self.target = "c"
        self.target_host = None
        self.verbose = False
        self.pass_configs = None
        self.compile_flags = None
        self.reject_none_params = set(reject_none_params)
        self.const_params = set(const_params)
        self._mode = mode
        self.latency_fn = latency_fn or (lambda bound: 1.0)
        self.compile_calls = []

    def initialize_jit_mode(self, *args, **kwargs):
        return self._mode

    def get_tir(self, *args, **kwargs):
        return SimpleNamespace(params=[], buffer_map={})

    def _compile_record(self, args, kwargs, tune_params):
        merged = dict(kwargs)
        merged.update(tune_params)
        const_values = {k: merged.pop(k) for k in list(merged) if k in self.const_params}
        bound = self.signature.bind(*args, **merged)
        bound.apply_defaults()
        resolved = dict(bound.arguments)
        resolved.update(const_values)
        for name in self.reject_none_params:
            if resolved.get(name) is None:
                raise TypeError(f"{name} must not be None during compilation")
        self.compile_calls.append(
            {
                "args": args,
                "kwargs": dict(kwargs),
                "tune_params": dict(tune_params),
                "resolved": resolved,
            }
        )
        return _FakeCompiledKernel(resolved, latency=self.latency_fn(resolved))

    def __call__(self, *args, **kwargs):
        tune_params = kwargs.pop("__tune_params", None) or {}
        return self._compile_record(args, kwargs, tune_params)

    def compile(self, *args, **kwargs):
        return self._compile_record(args, kwargs, {})


@pytest.fixture
def _isolate_autotuner_caches(monkeypatch):
    import tilelang.autotuner.tuner as tuner_mod

    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tuner_mod.env, "is_autotune_cache_disabled", lambda: True)


def test_do_not_specialize_concrete_default_autotunes_and_reuses_cache(_isolate_autotuner_caches):
    """Omitting a tunable parameter with a concrete default must autotune instead of direct JIT."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["N", "K"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    kernel1 = impl(512, 256, 256)
    assert sorted(call["resolved"]["threads"] for call in jit_impl.compile_calls) == [64, 256]
    assert kernel1.config == {"threads": 256}
    assert len(impl._tuner_cache) == 1

    # Changing N/K (both in do_not_specialize) and switching to kwargs must hit the cache.
    kernel2 = impl(M=512, N=1024, K=512)
    assert kernel2 is kernel1
    assert len(jit_impl.compile_calls) == 2
    assert len(impl._tuner_cache) == 1


def test_do_not_specialize_none_default_autotunes_without_crashing(_isolate_autotuner_caches):
    """Tunable parameters defaulting to None must not trigger direct JIT under do_not_specialize."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_none_default,
        reject_none_params=("block_M",),
        latency_fn=lambda resolved: 0.3 if resolved["block_M"] == 128 else 0.9,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"block_M": 64}, {"block_M": 128}],
        do_not_specialize=["N", "K"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    kernel = impl(512, 256, 256)
    assert sorted(call["resolved"]["block_M"] for call in jit_impl.compile_calls) == [64, 128]
    assert kernel.config == {"block_M": 128}


def test_do_not_specialize_tunable_without_default_uses_bind_partial(_isolate_autotuner_caches):
    """Tunable parameters without defaults must not raise TypeError during do_not_specialize key binding."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_without_default,
        latency_fn=lambda resolved: 0.4 if resolved["block_M"] == 64 else 0.8,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"block_M": 64}, {"block_M": 128}],
        do_not_specialize=["N", "K"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    kernel = impl(512, 256, 256)
    assert sorted(call["resolved"]["block_M"] for call in jit_impl.compile_calls) == [64, 128]
    assert kernel.config == {"block_M": 64}


def test_do_not_specialize_callable_configs_receives_explicit_caller_args(_isolate_autotuner_caches):
    """Callable configs must receive raw explicit caller (args, kwargs) including do_not_specialize params."""
    seen_calls = []

    def get_configs(M, N, K):
        seen_calls.append((M, N, K))
        return [{"threads": 64}, {"threads": 256}]

    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.25 if resolved["threads"] == 64 else 0.75,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=get_configs,
        do_not_specialize=["N", "K"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    kernel_pos = impl(512, 256, 128)
    assert seen_calls == [(512, 256, 128)]
    assert kernel_pos.config == {"threads": 64}
    assert len(jit_impl.compile_calls) == 2

    # Same M with different N/K resolves callable configs to confirm N/K did not become
    # tunable, then reuses the cached kernel without re-autotuning or recompiling.
    assert impl(512, 999, 777) is kernel_pos
    assert seen_calls == [(512, 256, 128), (512, 999, 777)]
    assert len(jit_impl.compile_calls) == 2

    # Different M invokes configs with the explicit keyword arguments.
    kernel_kw = impl(M=1024, N=384, K=64)
    assert seen_calls == [(512, 256, 128), (512, 999, 777), (1024, 384, 64)]
    assert kernel_kw.config == {"threads": 64}


def test_do_not_specialize_direct_jit_respects_explicit_overrides_and_any_semantics(_isolate_autotuner_caches):
    """Explicitly passed tunable args (even matching defaults or in do_not_specialize) trigger direct JIT."""
    # 1. Explicit override matching default value (threads=128) must use direct JIT and
    #    occupy a distinct cache entry from omitting threads.
    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["N", "K"],
        warmup=1,
        rep=1,
        timeout=0,
    )
    tuned_kernel = impl(512, 256, 256)
    assert tuned_kernel.config == {"threads": 256}
    assert len(jit_impl.compile_calls) == 2

    direct_default_kernel = impl(512, 256, 256, threads=128)
    assert direct_default_kernel is not tuned_kernel
    assert direct_default_kernel.config is None
    assert direct_default_kernel.bound_args["threads"] == 128
    assert len(jit_impl.compile_calls) == 3
    assert len(impl._tuner_cache) == 2

    # 2. Explicit positional override also triggers direct JIT.
    direct_pos_kernel = impl(512, 512, 512, 64)
    assert direct_pos_kernel.config is None
    assert direct_pos_kernel.bound_args["threads"] == 64
    assert len(jit_impl.compile_calls) == 4

    # 3. Partial tunable override preserves `any(...)` direct-JIT semantics.
    jit_two = _FakeJITImpl(_cpu_kernel_two_tunables)
    impl_two = AutoTuneImpl(
        jit_impl=jit_two,
        configs=[{"block_M": 64, "threads": 64}, {"block_M": 128, "threads": 256}],
        do_not_specialize=["N", "K"],
        warmup=1,
        rep=1,
        timeout=0,
    )
    partial_kernel = impl_two(512, 256, 256, block_M=64)
    assert partial_kernel.config is None
    assert len(jit_two.compile_calls) == 1
    assert jit_two.compile_calls[0]["tune_params"] == {}

    # 4. Tunable param listed in do_not_specialize still triggers direct JIT when explicitly passed
    #    (both by keyword and positionally).
    jit_dns_tunable = _FakeJITImpl(_cpu_kernel_with_default)
    impl_dns_tunable = AutoTuneImpl(
        jit_impl=jit_dns_tunable,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["N", "K", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )
    direct_dns_kernel = impl_dns_tunable(512, 256, 256, threads=64)
    assert direct_dns_kernel.config is None
    assert direct_dns_kernel.bound_args["threads"] == 64
    assert len(jit_dns_tunable.compile_calls) == 1

    jit_dns_pos = _FakeJITImpl(_cpu_kernel_with_default)
    impl_dns_pos = AutoTuneImpl(
        jit_impl=jit_dns_pos,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["N", "K", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )
    direct_dns_pos_kernel = impl_dns_pos(512, 512, 512, 256)
    assert direct_dns_pos_kernel.config is None
    assert direct_dns_pos_kernel.bound_args["threads"] == 256
    assert len(jit_dns_pos.compile_calls) == 1


def test_autotuner_from_kernel_callable_configs_without_kernel_parameters(_isolate_autotuner_caches):
    """AutoTuner.from_kernel with callable configs should not crash when set_kernel_parameters was not called."""
    compiled = []

    def _compile_fn(**cfg):
        cfg.pop("__pass_configs__", None)
        compiled.append(dict(cfg))
        return _FakeCompiledKernel(cfg, latency=0.1 if cfg["threads"] == 128 else 0.5)

    tuner = AutoTuner.from_kernel(
        _cpu_kernel_with_default,
        configs=lambda: [{"threads": 64}, {"threads": 128}],
    )
    tuner.jit_compile = _compile_fn
    tuner.jit_elaborate = lambda **cfg: SimpleNamespace(params=[], buffer_map={})

    result = tuner.run(warmup=1, rep=1, timeout=0)
    assert sorted(c["threads"] for c in compiled) == [64, 128]
    assert result.config == {"threads": 128}


def test_autotuner_legacy_set_kernel_parameters_callable_configs_and_direct_jit(_isolate_autotuner_caches):
    """Legacy 2-arg set_kernel_parameters still feeds callable configs and direct-JIT checks."""
    seen_args = []

    def get_configs(M, N, K):
        seen_args.append((M, N, K))
        return [{"threads": 64}, {"threads": 128}]

    params = inspect.signature(_cpu_kernel_with_default).parameters

    # Callable configs path via legacy 2-arg set_kernel_parameters
    tuner = AutoTuner.from_kernel(_cpu_kernel_with_default, configs=get_configs)
    tuner.set_kernel_parameters(((512, 256), (("K", 128),)), params)
    tuner.jit_compile = lambda **cfg: _FakeCompiledKernel(cfg, latency=0.2 if cfg["threads"] == 64 else 0.5)
    tuner.jit_elaborate = lambda **cfg: SimpleNamespace(params=[], buffer_map={})

    res = tuner.run(warmup=1, rep=1, timeout=0)
    assert seen_args == [(512, 256, 128)]
    assert res.config == {"threads": 64}

    # Direct-JIT path via legacy 2-arg set_kernel_parameters
    direct_calls = []
    tuner_direct = AutoTuner.from_kernel(_cpu_kernel_with_default, configs=[{"threads": 64}, {"threads": 128}])
    tuner_direct.set_kernel_parameters(((512, 256, 128), (("threads", 64),)), params)

    def _direct_compile(**cfg):
        direct_calls.append(dict(cfg))
        return _FakeCompiledKernel({"threads": 64}, latency=0.1)

    tuner_direct.jit_compile = _direct_compile
    tuner_direct.jit_elaborate = lambda **cfg: SimpleNamespace(params=[], buffer_map={})

    direct_res = tuner_direct.run(warmup=1, rep=1, timeout=0)
    assert direct_res.config is None
    assert direct_calls == [{}]


def _cpu_kernel_m_threads(M, threads=128):
    return (M, threads)


def test_do_not_specialize_tunable_override_order1_direct_then_autotune(_isolate_autotuner_caches):
    """Order 1: direct-JIT override on a tunable in do_not_specialize must not poison subsequent autotuning or other overrides."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["N", "K", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k64 = impl(512, 256, 256, threads=64)
    assert k64.config is None
    assert k64.bound_args["threads"] == 64
    assert len(jit_impl.compile_calls) == 1

    # Omitting threads must autotune instead of returning the cached direct-JIT threads=64 kernel.
    k_tuned = impl(512, 256, 256)
    assert k_tuned is not k64
    assert k_tuned.config == {"threads": 256}
    assert k_tuned.bound_args["threads"] == 256
    assert len(jit_impl.compile_calls) == 3

    # A different explicit tunable override must direct-JIT threads=256 instead of hitting threads=64 or tuned.
    k256 = impl(512, 256, 256, threads=256)
    assert k256 is not k64
    assert k256 is not k_tuned
    assert k256.config is None
    assert k256.bound_args["threads"] == 256
    assert len(jit_impl.compile_calls) == 4
    assert len(impl._tuner_cache) == 3

    # Varying non-tunable do_not_specialize params (N, K) still hits the respective cache entries.
    assert impl(512, 999, 777) is k_tuned
    assert impl(512, 999, 777, threads=64) is k64
    assert len(jit_impl.compile_calls) == 4


def test_do_not_specialize_tunable_override_order2_autotune_then_direct(_isolate_autotuner_caches):
    """Order 2: cached autotuned result must not be returned for explicit overrides of a tunable in do_not_specialize."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["N", "K", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k_tuned = impl(512, 256, 256)
    assert k_tuned.config == {"threads": 256}
    assert len(jit_impl.compile_calls) == 2

    k64 = impl(512, 256, 256, threads=64)
    assert k64 is not k_tuned
    assert k64.config is None
    assert k64.bound_args["threads"] == 64
    assert len(jit_impl.compile_calls) == 3

    k256 = impl(512, 256, 256, threads=256)
    assert k256 is not k_tuned
    assert k256 is not k64
    assert k256.config is None
    assert k256.bound_args["threads"] == 256
    assert len(jit_impl.compile_calls) == 4

    # Subsequent untuned call still reuses the autotuned kernel.
    assert impl(512, 512, 512) is k_tuned
    assert len(jit_impl.compile_calls) == 4
    assert len(impl._tuner_cache) == 3


def test_do_not_specialize_non_tunable_param_reuses_same_cache_entry(_isolate_autotuner_caches):
    """Order 3: varying a non-tunable parameter in do_not_specialize (e.g. M) must still share one cache entry."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_m_threads,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["M"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k1 = impl(512)
    assert k1.config == {"threads": 256}
    assert len(jit_impl.compile_calls) == 2
    assert len(impl._tuner_cache) == 1

    k2 = impl(1024)
    assert k2 is k1
    assert len(jit_impl.compile_calls) == 2
    assert len(impl._tuner_cache) == 1


def test_do_not_specialize_positional_tunable_override_isolation(_isolate_autotuner_caches):
    """Order 4: positional explicit override of a tunable in do_not_specialize must stay isolated from untuned and other overrides."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_m_threads,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k64_pos = impl(512, 64)
    assert k64_pos.config is None
    assert k64_pos.bound_args["threads"] == 64
    assert len(jit_impl.compile_calls) == 1

    k_tuned = impl(512)
    assert k_tuned is not k64_pos
    assert k_tuned.config == {"threads": 256}
    assert len(jit_impl.compile_calls) == 3

    k256_pos = impl(512, 256)
    assert k256_pos is not k64_pos
    assert k256_pos is not k_tuned
    assert k256_pos.config is None
    assert k256_pos.bound_args["threads"] == 256
    assert len(jit_impl.compile_calls) == 4

    # Keyword form of the same override hits the positional override cache entry.
    assert impl(512, threads=64) is k64_pos
    assert len(jit_impl.compile_calls) == 4


def test_do_not_specialize_callable_configs_with_tunable_in_do_not_specialize(_isolate_autotuner_caches):
    """Order 5: callable configs with a tunable in do_not_specialize isolate direct-JIT vs autotune in both orders without extra compilations."""
    # Order 1: direct JIT -> autotune -> other direct JIT -> cache hits
    seen_order1 = []

    def get_configs_1(M, N, K, threads=128):
        seen_order1.append((M, N, K, threads))
        return [{"threads": 64}, {"threads": 256}]

    jit_1 = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl_1 = AutoTuneImpl(
        jit_impl=jit_1,
        configs=get_configs_1,
        do_not_specialize=["N", "K", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k64_1 = impl_1(512, 256, 128, threads=64)
    assert k64_1.config is None
    assert k64_1.bound_args["threads"] == 64
    assert seen_order1 == [(512, 256, 128, 64)]

    k_tuned_1 = impl_1(512, 256, 128)
    assert k_tuned_1 is not k64_1
    assert k_tuned_1.config == {"threads": 256}
    assert seen_order1 == [(512, 256, 128, 64), (512, 256, 128, 128)]

    k256_1 = impl_1(512, 256, 128, threads=256)
    assert k256_1 is not k64_1
    assert k256_1 is not k_tuned_1
    assert k256_1.config is None
    assert k256_1.bound_args["threads"] == 256
    assert len(seen_order1) == 3

    # Cache hits (varying non-tunable N/K) must NOT trigger recompilation or re-autotuning.
    compile_count_1 = len(jit_1.compile_calls)
    assert impl_1(512, 999, 777) is k_tuned_1
    assert impl_1(512, 999, 777, 64) is k64_1
    assert len(jit_1.compile_calls) == compile_count_1

    # Order 2: autotune -> direct JIT -> other direct JIT -> cache hit
    seen_order2 = []

    def get_configs_2(M, N, K, threads=128):
        seen_order2.append((M, N, K, threads))
        return [{"threads": 64}, {"threads": 256}]

    jit_2 = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl_2 = AutoTuneImpl(
        jit_impl=jit_2,
        configs=get_configs_2,
        do_not_specialize=["N", "K", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k_tuned_2 = impl_2(512, 256, 128)
    assert k_tuned_2.config == {"threads": 256}
    assert seen_order2 == [(512, 256, 128, 128)]

    k64_2 = impl_2(512, 256, 128, threads=64)
    assert k64_2 is not k_tuned_2
    assert k64_2.config is None
    assert k64_2.bound_args["threads"] == 64
    assert len(seen_order2) == 2

    k256_2 = impl_2(512, 256, 128, threads=256)
    assert k256_2 is not k_tuned_2
    assert k256_2 is not k64_2
    assert k256_2.config is None
    assert k256_2.bound_args["threads"] == 256
    assert len(seen_order2) == 3

    compile_count_2 = len(jit_2.compile_calls)
    assert impl_2(512, 999, 777) is k_tuned_2
    assert len(jit_2.compile_calls) == compile_count_2


def test_do_not_specialize_memory_cache_isolation_for_tunable_override(monkeypatch):
    """AutoTuner._memory_cache must not collide between direct-JIT overrides and untuned runs when tunable is in do_not_specialize."""
    import tilelang.autotuner.tuner as tuner_mod

    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tuner_mod.env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(tuner_mod.env, "is_autotune_cache_disabled", lambda: False)
    monkeypatch.setattr(AutoTuner, "_load_result_from_disk", lambda self, key: None)
    monkeypatch.setattr(AutoTuner, "_save_result_to_disk", lambda self, key, result: None)

    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_default,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["N", "K", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k64 = impl(512, 256, 256, threads=64)
    assert k64.config is None
    assert k64.bound_args["threads"] == 64

    # Clear per-instance cache to force AutoTuner._memory_cache lookup on the next call.
    impl._tuner_cache.clear()
    k_tuned = impl(512, 256, 256)
    assert k_tuned is not k64
    assert k_tuned.config == {"threads": 256}

    impl._tuner_cache.clear()
    k256 = impl(512, 256, 256, threads=256)
    assert k256 is not k64
    assert k256 is not k_tuned
    assert k256.config is None
    assert k256.bound_args["threads"] == 256


def _cpu_eager_matmul_const(A=None, B=None, thread_num=128):
    return (A, B, thread_num)


def _cpu_kernel_varargs_kwonly(M, *extra, threads=128):
    return (M, extra, threads)


def _cpu_standalone_default(threads=128):
    return SimpleNamespace(threads=threads, params=[], buffer_map={})


def _cpu_standalone_with_m(M, threads=128):
    return SimpleNamespace(M=M, threads=threads, params=[], buffer_map={})


def test_eager_t_const_extra_kwargs_without_autotune_inputs_and_with_do_not_specialize(monkeypatch):
    """Extra T.const kwargs outside the Python signature must not crash bind_partial or collapse cache keys."""
    import tilelang.autotuner.tuner as tuner_mod

    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tuner_mod.env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(tuner_mod.env, "is_autotune_cache_disabled", lambda: False)
    monkeypatch.setattr(AutoTuner, "_load_result_from_disk", lambda self, key: None)
    monkeypatch.setattr(AutoTuner, "_save_result_to_disk", lambda self, key, result: None)

    # 1. Without do_not_specialize and without set_autotune_inputs (cache key active):
    jit_plain = _FakeJITImpl(
        _cpu_eager_matmul_const,
        const_params=("M", "N", "K"),
        mode="eager",
        latency_fn=lambda resolved: 0.2 if resolved["thread_num"] == 64 else 1.0,
    )
    impl_plain = AutoTuneImpl(
        jit_impl=jit_plain,
        configs=[{"thread_num": 64}, {"thread_num": 128}],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k1024_direct = impl_plain.compile(M=1024, N=1024, K=1024, thread_num=128)
    assert k1024_direct.config is None
    assert k1024_direct.bound_args["M"] == 1024
    assert k1024_direct.bound_args["thread_num"] == 128

    # Different T.const value must NOT collide in _tuner_cache or AutoTuner._memory_cache.
    impl_plain._tuner_cache.clear()
    k2048_direct = impl_plain.compile(M=2048, N=1024, K=1024, thread_num=128)
    assert k2048_direct is not k1024_direct
    assert k2048_direct.bound_args["M"] == 2048

    # Omitting thread_num must autotune instead of hitting direct-JIT cache.
    impl_plain._tuner_cache.clear()
    k1024_tuned = impl_plain.compile(M=1024, N=1024, K=1024)
    assert k1024_tuned is not k1024_direct
    assert k1024_tuned.config == {"thread_num": 64}

    # 2. With do_not_specialize covering T.const kwargs (N, K) and a tunable (thread_num):
    jit_dns = _FakeJITImpl(
        _cpu_eager_matmul_const,
        const_params=("M", "N", "K"),
        mode="eager",
        latency_fn=lambda resolved: 0.2 if resolved["thread_num"] == 64 else 1.0,
    )
    impl_dns = AutoTuneImpl(
        jit_impl=jit_dns,
        configs=[{"thread_num": 64}, {"thread_num": 128}],
        do_not_specialize=["N", "K", "thread_num"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k_dns_tuned = impl_dns.compile(M=1024, N=256, K=256)
    assert k_dns_tuned.config == {"thread_num": 64}
    assert len(jit_dns.compile_calls) == 2

    # Varying do_not_specialize T.const kwargs reuses cache.
    assert impl_dns.compile(M=1024, N=512, K=512) is k_dns_tuned
    assert len(jit_dns.compile_calls) == 2

    # Varying specialized T.const kwarg M triggers a new autotune run.
    k_dns_m2048 = impl_dns.compile(M=2048, N=512, K=512)
    assert k_dns_m2048 is not k_dns_tuned
    assert k_dns_m2048.bound_args["M"] == 2048
    assert len(jit_dns.compile_calls) == 4

    # Explicit tunable override with T.const kwargs triggers direct JIT and stays isolated.
    k_dns_direct = impl_dns.compile(M=1024, N=512, K=512, thread_num=128)
    assert k_dns_direct is not k_dns_tuned
    assert k_dns_direct.config is None
    assert k_dns_direct.bound_args["thread_num"] == 128
    assert len(jit_dns.compile_calls) == 5


def test_heterogeneous_configs_direct_jit_detects_tunables_across_all_configs(_isolate_autotuner_caches):
    """Direct-JIT detection must inspect the union of tunable keys across all configs, not only configs[0]."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_two_tunables,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 64 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"block_M": 64}, {"threads": 64}],
        do_not_specialize=["N", "K"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    # `threads` only appears in configs[1]; passing threads=256 must direct-JIT instead of tuning.
    k_kw = impl(512, 256, 256, threads=256)
    assert k_kw.config is None
    assert k_kw.bound_args["threads"] == 256
    assert len(jit_impl.compile_calls) == 1

    # Positional override of `threads` (5th positional param) must also direct-JIT.
    k_pos = impl(512, 256, 256, 64, 512)
    assert k_pos.config is None
    assert k_pos.bound_args["threads"] == 512
    assert len(jit_impl.compile_calls) == 2


def test_varargs_with_kwonly_tunable_does_not_falsely_trigger_direct_jit(_isolate_autotuner_caches):
    """Extra *args must not make a keyword-only tunable parameter appear positionally supplied."""
    jit_impl = _FakeJITImpl(
        _cpu_kernel_varargs_kwonly,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        warmup=1,
        rep=1,
        timeout=0,
    )

    # 3 positional args bind M=512 and extra=(1, 2); threads is keyword-only and omitted -> must autotune.
    k_tuned = impl(512, 1, 2)
    assert k_tuned.config == {"threads": 256}
    assert sorted(call["resolved"]["threads"] for call in jit_impl.compile_calls) == [64, 256]

    # Explicitly passing threads=64 by keyword triggers direct JIT.
    k_direct = impl(512, 1, 2, threads=64)
    assert k_direct.config is None
    assert k_direct.bound_args["threads"] == 64
    assert len(jit_impl.compile_calls) == 3


def test_standalone_autotuner_default_compile_direct_jit_forwards_caller_args(monkeypatch):
    """Standalone AutoTuner direct-JIT using _default_compile must compile with explicit caller args (including across repeated runs)."""
    import tilelang.autotuner.tuner as tuner_mod
    from tilelang.autotuner.param import CompileArgs

    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tuner_mod.env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(tuner_mod.env, "is_autotune_cache_disabled", lambda: False)
    monkeypatch.setattr(AutoTuner, "_load_result_from_disk", lambda self, key: None)
    monkeypatch.setattr(AutoTuner, "_save_result_to_disk", lambda self, key, result: None)

    compiled_programs = []

    def fake_compile_program(self, prog):
        compiled_programs.append(prog)
        return _FakeCompiledKernel(
            {"M": getattr(prog, "M", None), "threads": prog.threads},
            latency=0.2 if prog.threads == 256 else 1.0,
        )

    monkeypatch.setattr(CompileArgs, "compile_program", fake_compile_program)

    params = inspect.signature(_cpu_standalone_default).parameters
    tuner = AutoTuner.from_kernel(_cpu_standalone_default, configs=[{"threads": 64}, {"threads": 256}])
    tuner.compile_args = CompileArgs(target="c", execution_backend="auto")

    # Run 1: direct-JIT with threads=64 (must NOT compile default threads=128).
    tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {"threads": 64}))
    res_64 = tuner.run(warmup=1, rep=1, timeout=0)
    assert res_64.config is None
    assert res_64.kernel.bound_args["threads"] == 64
    assert [p.threads for p in compiled_programs] == [64]

    # Run 2 on the SAME AutoTuner instance with threads=256 (self.jit_compile must still forward caller args).
    tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {"threads": 256}))
    res_256 = tuner.run(warmup=1, rep=1, timeout=0)
    assert res_256.config is None
    assert res_256.kernel.bound_args["threads"] == 256
    assert [p.threads for p in compiled_programs] == [64, 256]

    # Run 3: memory cache hit for threads=64 returns the threads=64 kernel without recompiling.
    tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {"threads": 64}))
    res_64_cached = tuner.run(warmup=1, rep=1, timeout=0)
    assert res_64_cached.kernel is res_64.kernel
    assert [p.threads for p in compiled_programs] == [64, 256]

    # Run 4: untuned call (no override) must autotune instead of colliding with cached direct-JIT entries.
    tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {}))
    res_tuned = tuner.run(warmup=1, rep=1, timeout=0)
    assert res_tuned.config == {"threads": 256}
    assert res_tuned.kernel is not res_64.kernel
    assert res_tuned.kernel is not res_256.kernel

    # Run 5: standalone kernel with required positional arg + keyword tunable override.
    params_m = inspect.signature(_cpu_standalone_with_m).parameters
    tuner_m = AutoTuner.from_kernel(_cpu_standalone_with_m, configs=[{"threads": 64}, {"threads": 256}])
    tuner_m.compile_args = CompileArgs(target="c", execution_backend="auto")
    tuner_m.set_kernel_parameters(((512,), (("threads", 64),)), params_m)
    res_m = tuner_m.run(warmup=1, rep=1, timeout=0)
    assert res_m.config is None
    assert res_m.kernel.bound_args == {"M": 512, "threads": 64}


def test_do_not_specialize_callable_configs_caller_dependent_tunable_keys(_isolate_autotuner_caches):
    """Callable configs whose tunable keys depend on caller args must not hide later explicit tunable overrides behind an earlier cache entry."""
    seen_calls = []

    def get_configs(M, N, K, block_M=64, threads=128):
        seen_calls.append((M, N, K, block_M, threads))
        if threads != 128:
            return [{"threads": 64}, {"threads": 256}]
        return [{"block_M": 64}, {"block_M": 128}]

    jit_impl = _FakeJITImpl(
        _cpu_kernel_two_tunables,
        latency_fn=lambda resolved: 0.2 if resolved["block_M"] == 128 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=get_configs,
        do_not_specialize=["N", "K", "block_M", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    # Call 1 omits threads -> configs only exposes {"block_M"}, autotunes block_M=128 with default threads=128.
    k_tuned = impl(512, 256, 256)
    assert k_tuned.config == {"block_M": 128}
    assert k_tuned.bound_args["threads"] == 128
    assert len(jit_impl.compile_calls) == 2

    # Call 2 passes threads=64 -> configs now exposes {"threads"}; must NOT hit Call 1's cached threads=128 kernel!
    k_threads64 = impl(512, 256, 256, threads=64)
    assert k_threads64 is not k_tuned
    assert k_threads64.config is None
    assert k_threads64.bound_args["threads"] == 64
    assert len(jit_impl.compile_calls) == 3

    # Call 3 varies non-tunable N/K while keeping threads=64 -> reuses k_threads64 with no recompilation.
    assert impl(512, 999, 777, threads=64) is k_threads64
    assert len(jit_impl.compile_calls) == 3

    # Call 4 omits threads with different N/K -> reuses k_tuned with no recompilation.
    assert impl(512, 999, 777) is k_tuned
    assert len(jit_impl.compile_calls) == 3

    # When NO do_not_specialize argument is dropped on a cache hit, callable configs is NOT re-invoked.
    no_drop_calls = []

    def get_configs_m(M, threads=128):
        no_drop_calls.append((M, threads))
        return [{"threads": 64}, {"threads": 256}]

    jit_m = _FakeJITImpl(
        _cpu_kernel_m_threads,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl_m = AutoTuneImpl(
        jit_impl=jit_m,
        configs=get_configs_m,
        do_not_specialize=["threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )
    km_tuned = impl_m(512)
    assert km_tuned.config == {"threads": 256}
    assert len(no_drop_calls) == 1
    assert impl_m(512) is km_tuned
    assert len(no_drop_calls) == 1

    km_64 = impl_m(512, threads=64)
    assert km_64.config is None
    assert km_64.bound_args["threads"] == 64
    assert len(no_drop_calls) == 2
    assert impl_m(512, threads=64) is km_64
    assert len(no_drop_calls) == 2


def _cpu_kernel_m_block_threads(M, block_M=64, threads=128):
    return (M, block_M, threads)


def _cpu_standalone_two_tunables(block_M=64, threads=128):
    return SimpleNamespace(block_M=block_M, threads=threads, params=[], buffer_map={})


def _cpu_kernel_posonly_with_extras(threads=128, /, **extras):
    return (threads, extras)


def _cpu_kernel_with_var_kwargs(M, threads=128, **opts):
    return (M, threads, opts)


def _cpu_kernel_two_tunables_with_opts(M, block_M=64, threads=128, **opts):
    return (M, block_M, threads, opts)


def test_do_not_specialize_callable_configs_shrink_and_replace_tunable_keys(_isolate_autotuner_caches):
    """Callable configs switching tunable sets must dispatch with the current call's resolved_tunable_keys, not a stale union."""

    # Case 1: N and threads both in do_not_specialize; N=256 tunes `threads`, N=512 tunes `block_M`.
    def get_configs_by_n(M, N, K, block_M=64, threads=128):
        if N == 256:
            return [{"threads": 64}, {"threads": 256}]
        return [{"block_M": 64}, {"block_M": 128}]

    jit_n = _FakeJITImpl(
        _cpu_kernel_two_tunables,
        latency_fn=lambda resolved: 0.2 if resolved["block_M"] == 128 else 1.0,
    )
    impl_n = AutoTuneImpl(
        jit_impl=jit_n,
        configs=get_configs_by_n,
        do_not_specialize=["N", "K", "block_M", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    # Call 1: N=256, threads=64 -> resolved={"threads"} -> direct-JIT threads=64.
    k_direct_64 = impl_n(512, 256, 256, threads=64)
    assert k_direct_64.config is None
    assert k_direct_64.bound_args["threads"] == 64
    assert len(jit_n.compile_calls) == 1

    # Call 2: N=512, threads=64 -> resolved={"block_M"} (`threads` is NOT tunable here) -> must autotune block_M, NOT hit Call 1!
    k_tuned_block_m = impl_n(512, 512, 256, threads=64)
    assert k_tuned_block_m is not k_direct_64
    assert k_tuned_block_m.config == {"block_M": 128}
    assert k_tuned_block_m.bound_args["threads"] == 64
    assert len(jit_n.compile_calls) == 3

    # Call 3: repeat N=256, threads=64 (varying K) -> hits Call 1's direct-JIT kernel with zero recompile.
    assert impl_n(512, 256, 999, threads=64) is k_direct_64
    assert len(jit_n.compile_calls) == 3

    # Call 4: repeat N=512, threads=64 (varying K) -> hits Call 2's tuned kernel with zero recompile.
    assert impl_n(512, 512, 999, threads=64) is k_tuned_block_m
    assert len(jit_n.compile_calls) == 3

    # Case 2: only `threads` is in do_not_specialize; threads=64 tunes `threads`, threads=256 tunes `block_M`.
    seen_t_calls = []

    def get_configs_by_threads(M, block_M=64, threads=128):
        seen_t_calls.append((M, block_M, threads))
        if threads == 64:
            return [{"threads": 64}, {"threads": 128}]
        return [{"block_M": 64}, {"block_M": 128}]

    jit_t = _FakeJITImpl(
        _cpu_kernel_m_block_threads,
        latency_fn=lambda resolved: 0.2 if resolved["block_M"] == 128 else 1.0,
    )
    impl_t = AutoTuneImpl(
        jit_impl=jit_t,
        configs=get_configs_by_threads,
        do_not_specialize=["threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    kt_direct_64 = impl_t(512, threads=64)
    assert kt_direct_64.config is None
    assert kt_direct_64.bound_args["threads"] == 64
    assert len(jit_t.compile_calls) == 1

    kt_tuned_block_m = impl_t(512, threads=256)
    assert kt_tuned_block_m is not kt_direct_64
    assert kt_tuned_block_m.config == {"block_M": 128}
    assert kt_tuned_block_m.bound_args["threads"] == 256
    assert len(jit_t.compile_calls) == 3

    calls_before_hit = len(seen_t_calls)
    assert impl_t(512, threads=64) is kt_direct_64
    assert len(seen_t_calls) == calls_before_hit
    assert impl_t(512, threads=256) is kt_tuned_block_m
    assert len(jit_t.compile_calls) == 3


@pytest.mark.parametrize("cache_enabled", [False, True])
def test_standalone_autotuner_callable_configs_preserved_across_repeated_runs(monkeypatch, cache_enabled):
    """AutoTuner.run() must not overwrite callable self.configs so repeated runs on the same instance re-evaluate it."""
    import tilelang.autotuner.tuner as tuner_mod
    from tilelang.autotuner.param import CompileArgs

    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tuner_mod.env, "is_cache_enabled", lambda: cache_enabled)
    monkeypatch.setattr(tuner_mod.env, "is_autotune_cache_disabled", lambda: not cache_enabled)
    monkeypatch.setattr(AutoTuner, "_load_result_from_disk", lambda self, key: None)
    monkeypatch.setattr(AutoTuner, "_save_result_to_disk", lambda self, key, result: None)

    compiled_programs = []

    def fake_compile_program(self, prog):
        compiled_programs.append((prog.block_M, prog.threads))
        return _FakeCompiledKernel(
            {"block_M": prog.block_M, "threads": prog.threads},
            latency=0.2 if prog.block_M == 128 else 1.0,
        )

    monkeypatch.setattr(CompileArgs, "compile_program", fake_compile_program)

    seen_config_calls = []

    def get_configs(block_M=64, threads=128):
        seen_config_calls.append((block_M, threads))
        if threads != 128:
            return [{"threads": 64}, {"threads": 256}]
        return [{"block_M": 64}, {"block_M": 128}]

    params = inspect.signature(_cpu_standalone_two_tunables).parameters
    tuner = AutoTuner.from_kernel(_cpu_standalone_two_tunables, configs=get_configs)
    tuner.compile_args = CompileArgs(target="c", execution_backend="auto")

    # Run 1: untuned -> resolves [{"block_M": 64}, {"block_M": 128}] and autotunes block_M=128.
    tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {}))
    res_tuned = tuner.run(warmup=1, rep=1, timeout=0)
    assert callable(tuner.configs)
    assert res_tuned.config == {"block_M": 128}
    assert res_tuned.kernel.bound_args == {"block_M": 128, "threads": 128}

    # Run 2: direct-JIT threads=64 -> callable configs must be re-invoked and return [{"threads": 64}, {"threads": 256}].
    tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {"threads": 64}))
    res_64 = tuner.run(warmup=1, rep=1, timeout=0)
    assert callable(tuner.configs)
    assert res_64.config is None
    assert res_64.kernel is not res_tuned.kernel
    assert res_64.kernel.bound_args == {"block_M": 64, "threads": 64}

    # Run 3: direct-JIT threads=256 on the SAME tuner instance.
    tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {"threads": 256}))
    res_256 = tuner.run(warmup=1, rep=1, timeout=0)
    assert callable(tuner.configs)
    assert res_256.config is None
    assert res_256.kernel is not res_64.kernel
    assert res_256.kernel is not res_tuned.kernel
    assert res_256.kernel.bound_args == {"block_M": 64, "threads": 256}
    assert seen_config_calls == [(64, 128), (64, 64), (64, 256)]
    assert len(compiled_programs) == 4

    if cache_enabled:
        # Cached runs reuse prior results without recompiling and keep tuner.configs callable.
        tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {"threads": 64}))
        assert tuner.run(warmup=1, rep=1, timeout=0).kernel is res_64.kernel
        tuner.set_kernel_parameters(((), ()), params, raw_parameters=((), {}))
        assert tuner.run(warmup=1, rep=1, timeout=0).kernel is res_tuned.kernel
        assert len(compiled_programs) == 4
        assert callable(tuner.configs)


def test_positional_only_tunable_with_same_name_extra_kwarg_stays_isolated(monkeypatch):
    """A **extras kwarg sharing a name with a positional-only tunable must not overwrite the positional-only value."""
    import tilelang.autotuner.tuner as tuner_mod

    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tuner_mod.env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(tuner_mod.env, "is_autotune_cache_disabled", lambda: False)
    monkeypatch.setattr(AutoTuner, "_load_result_from_disk", lambda self, key: None)
    monkeypatch.setattr(AutoTuner, "_save_result_to_disk", lambda self, key, result: None)

    jit_impl = _FakeJITImpl(_cpu_kernel_posonly_with_extras)
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k64 = impl(64, threads=7)
    assert k64.config is None
    assert k64.bound_args["threads"] == 64
    assert k64.bound_args["extras"] == {"threads": 7}

    # Clear _tuner_cache to also exercise AutoTuner._memory_cache key distinctness.
    impl._tuner_cache.clear()
    k256 = impl(256, threads=7)
    assert k256 is not k64
    assert k256.config is None
    assert k256.bound_args["threads"] == 256
    assert k256.bound_args["extras"] == {"threads": 7}
    assert len(jit_impl.compile_calls) == 2


def test_do_not_specialize_var_keyword_collector_parameter_name(_isolate_autotuner_caches):
    """Listing a **kwargs collector name in do_not_specialize must ignore non-tunable extra kwargs while preserving tunable overrides."""
    # 1. Static configs with do_not_specialize=["opts", "threads"]
    jit_impl = _FakeJITImpl(
        _cpu_kernel_with_var_kwargs,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=[{"threads": 64}, {"threads": 256}],
        do_not_specialize=["opts", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k_tuned = impl(512, hint=1)
    assert k_tuned.config == {"threads": 256}
    assert len(jit_impl.compile_calls) == 2
    assert len(impl._tuner_cache) == 1

    # Varying only extra kwargs collected into `opts` must reuse the single tuned entry (0 re-tuning).
    assert impl(512, hint=2) is k_tuned
    assert len(jit_impl.compile_calls) == 2
    assert len(impl._tuner_cache) == 1

    # Explicit tunable override `threads=64` must still isolate direct-JIT from untuned.
    k_direct_64 = impl(512, hint=1, threads=64)
    assert k_direct_64 is not k_tuned
    assert k_direct_64.config is None
    assert k_direct_64.bound_args["threads"] == 64
    assert len(jit_impl.compile_calls) == 3
    assert len(impl._tuner_cache) == 2

    # Varying `opts` while keeping `threads=64` reuses the direct-JIT entry.
    assert impl(512, hint=2, threads=64) is k_direct_64
    assert len(jit_impl.compile_calls) == 3

    # 2. Callable configs with `opts` in do_not_specialize must still detect dropped **opts entries.
    def get_configs_from_opts(M, block_M=64, threads=128, **opts):
        if opts.get("mode") == "block":
            return [{"block_M": 64}, {"block_M": 128}]
        return [{"threads": 64}, {"threads": 256}]

    jit_opts = _FakeJITImpl(
        _cpu_kernel_two_tunables_with_opts,
        latency_fn=lambda resolved: 0.2 if resolved["block_M"] == 128 else 1.0,
    )
    impl_opts = AutoTuneImpl(
        jit_impl=jit_opts,
        configs=get_configs_from_opts,
        do_not_specialize=["opts", "block_M", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    k_block = impl_opts(512, mode="block")
    assert k_block.config == {"block_M": 128}
    assert len(jit_opts.compile_calls) == 2

    k_threads_64 = impl_opts(512, mode="threads", threads=64)
    assert k_threads_64 is not k_block
    assert k_threads_64.config is None
    assert k_threads_64.bound_args["threads"] == 64
    assert len(jit_opts.compile_calls) == 3

    assert impl_opts(512, mode="block", extra=99) is k_block
    assert len(jit_opts.compile_calls) == 3


def _cpu_kernel_default_n_two_tunables(M, N=128, block_M=64, threads=128):
    return (M, N, block_M, threads)


def test_do_not_specialize_callable_configs_omitted_default_dns_param_rechecks_configs(_isolate_autotuner_caches):
    """Omitting a defaulted do_not_specialize param must not hit a cached entry created with an explicit dropped value."""

    def get_configs(M, N=128, block_M=64, threads=128):
        if N == 256:
            return [{"threads": 64}, {"threads": 256}]
        return [{"block_M": 64}, {"block_M": 128}]

    jit_impl = _FakeJITImpl(
        _cpu_kernel_default_n_two_tunables,
        latency_fn=lambda resolved: 0.2 if resolved["block_M"] == 128 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=get_configs,
        do_not_specialize=["N", "block_M", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    # Call 1 passes N=256 (dropped) -> resolved={"threads"} -> direct-JIT threads=64.
    k1 = impl(512, N=256, threads=64)
    assert k1.config is None
    assert k1.bound_args["threads"] == 64

    # Call 2 omits N (default N=128) -> must re-evaluate configs and autotune block_M=128 instead of hitting k1.
    k2 = impl(512, threads=64)
    assert k2 is not k1
    assert k2.config == {"block_M": 128}
    assert k2.bound_args["N"] == 128
    assert k2.bound_args["threads"] == 64


def test_do_not_specialize_callable_configs_omitted_var_keyword_rechecks_configs(_isolate_autotuner_caches):
    """Omitting **opts after a call that passed dropped **opts entries must re-evaluate callable configs."""

    def get_configs_from_opts(M, block_M=64, threads=128, **opts):
        if opts.get("mode") == "block":
            return [{"block_M": 64}, {"block_M": 128}]
        return [{"threads": 64}, {"threads": 256}]

    jit_impl = _FakeJITImpl(
        _cpu_kernel_two_tunables_with_opts,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=get_configs_from_opts,
        do_not_specialize=["opts", "block_M", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    # Call 1 drops mode='block' -> resolved={"block_M"} -> direct-JIT block_M=32.
    k1 = impl(512, mode="block", block_M=32)
    assert k1.config is None
    assert k1.bound_args["block_M"] == 32

    # Call 2 omits **opts -> resolved={"threads"} -> must autotune threads=256 instead of hitting k1.
    k2 = impl(512, block_M=32)
    assert k2 is not k1
    assert k2.config == {"threads": 256}
    assert k2.bound_args["block_M"] == 32


def test_do_not_specialize_callable_configs_union_saturation_rechecks_dropped_entry(_isolate_autotuner_caches):
    """Even after known_tunable_keys covers all of do_not_specialize, hitting a dropped-arg entry must re-evaluate configs."""

    def get_configs(M, block_M=64, threads=64):
        if threads == 128:
            return [{"block_M": 32}, {"block_M": 64}]
        return [{"threads": 64}, {"threads": 256}]

    jit_impl = _FakeJITImpl(
        _cpu_kernel_m_block_threads,
        latency_fn=lambda resolved: 0.2 if resolved["threads"] == 256 else 1.0,
    )
    impl = AutoTuneImpl(
        jit_impl=jit_impl,
        configs=get_configs,
        do_not_specialize=["block_M", "threads"],
        warmup=1,
        rep=1,
        timeout=0,
    )

    # Call 1 drops threads=128 -> resolved={"block_M"} -> caches direct-JIT under (M=512, block_M=16).
    k1 = impl(512, block_M=16, threads=128)
    assert k1.config is None
    assert k1.bound_args == {"M": 512, "block_M": 16, "threads": 128}

    # Call 2 resolves {"threads"}, saturating known_tunable_keys == {"block_M", "threads"} == dns_set.
    k2 = impl(512, threads=64)
    assert k2.config is None
    assert k2.bound_args["threads"] == 64

    # Call 3 omits threads (default 64) -> must NOT hit k1; must resolve {"threads"} and autotune threads=256.
    k3 = impl(512, block_M=16)
    assert k3 is not k1
    assert k3.config == {"threads": 256}
    assert k3.bound_args["block_M"] == 16


if __name__ == "__main__":
    tilelang.testing.main()
