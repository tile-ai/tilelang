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


# Pure-CPU unit tests for do_not_specialize, callable configs, and direct JIT
_EMPTY_PRIM = SimpleNamespace(params=[], buffer_map={})
_THREADS_CFGS = [{"threads": 64}, {"threads": 256}]
_BLOCK_CFGS = [{"block_M": 64}, {"block_M": 128}]


class _FakeCompiledKernel:
    def __init__(self, bound_args: dict, latency: float):
        self.bound_args, self.prim_func, self._latency, self.config = bound_args, _EMPTY_PRIM, latency, None

    def get_kernel_source(self) -> str:
        return ""

    def get_profiler(self, tensor_supply_type=None):
        return SimpleNamespace(_get_params=lambda **kw: [], _get_inputs=lambda **kw: [], do_bench=lambda *a, **kw: self._latency)

    def update_tuner_result(self, latency, config, ref_latency):
        self.latency, self.config, self.ref_latency = latency, config, ref_latency
        return self


class _FakeJITImpl:
    def __init__(self, fn, *, reject_none_params=(), prefer=None, const_params=()):
        self.func, self.signature = fn, inspect.signature(fn)
        self.func._parse_phase1_key = lambda *a, **kw: ((a, tuple(sorted(kw.items()))), (), {})
        self.out_idx, self.execution_backend, self.target, self.target_host = None, "auto", "c", None
        self.verbose, self.pass_configs, self.compile_flags = False, None, None
        self.reject_none_params, self.const_params, self.prefer = set(reject_none_params), set(const_params), prefer
        self.compile_calls = []

    def initialize_jit_mode(self, *args, **kwargs):
        return "lazy"

    def get_tir(self, *args, **kwargs):
        return _EMPTY_PRIM

    def __call__(self, *args, **kwargs):
        tune_params = kwargs.pop("__tune_params", None) or {}
        merged = {**kwargs, **tune_params}
        const_vals = {k: merged.pop(k) for k in list(merged) if k in self.const_params}
        bound = self.signature.bind(*args, **merged)
        bound.apply_defaults()
        resolved = {**bound.arguments, **const_vals}
        for name in self.reject_none_params:
            if resolved.get(name) is None:
                raise TypeError(f"{name} must not be None")
        self.compile_calls.append(resolved)
        lat = 0.2 if self.prefer and resolved.get(self.prefer[0]) == self.prefer[1] else 1.0
        return _FakeCompiledKernel(resolved, latency=lat)


def _make_impl(fn, configs, dns, **jit_kw):
    jit_impl = _FakeJITImpl(fn, **jit_kw)
    return jit_impl, AutoTuneImpl(jit_impl=jit_impl, configs=configs, do_not_specialize=dns, warmup=1, rep=1, timeout=0)


def _make_tuner(fn, configs, compile_fn):
    tuner = AutoTuner.from_kernel(fn, configs=configs)
    tuner.jit_compile, tuner.jit_elaborate = compile_fn, (lambda **cfg: _EMPTY_PRIM)
    return tuner


@pytest.fixture
def _cpu_cache(monkeypatch):
    import tilelang.autotuner.tuner as tuner_mod

    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tuner_mod.env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(tuner_mod.env, "is_autotune_cache_disabled", lambda: False)
    monkeypatch.setattr(AutoTuner, "_load_result_from_disk", lambda self, key: None)
    monkeypatch.setattr(AutoTuner, "_save_result_to_disk", lambda self, key, result: None)


@pytest.mark.parametrize(
    ("fn", "configs", "key", "best", "extra"),
    [
        (lambda M, N, K, threads=128: (M, N, K, threads), _THREADS_CFGS, "threads", 256, {}),
        (lambda M, N, K, block_M=None: (M, N, K, block_M), _BLOCK_CFGS, "block_M", 128, {"reject_none_params": ("block_M",)}),
        (lambda M, N, K, block_M: (M, N, K, block_M), _BLOCK_CFGS, "block_M", 64, {}),
    ],
    ids=["concrete_default", "none_default", "no_default"],
)
def test_do_not_specialize_omitted_tunable_autotunes_and_reuses_cache(_cpu_cache, fn, configs, key, best, extra):
    jit_impl, impl = _make_impl(fn, configs, ["N", "K"], prefer=(key, best), **extra)
    k1 = impl(512, 256, 256)
    assert sorted(c[key] for c in jit_impl.compile_calls) == sorted(cfg[key] for cfg in configs)
    assert k1.config == {key: best}
    assert impl(M=512, N=1024, K=512) is k1 and len(jit_impl.compile_calls) == 2


def test_do_not_specialize_explicit_overrides_and_isolation(_cpu_cache):
    kernel = lambda M, N, K, threads=128: (M, N, K, threads)  # noqa: E731
    _, impl1 = _make_impl(kernel, _THREADS_CFGS, ["N", "K"], prefer=("threads", 256))
    k_tuned, k_default, k_pos = impl1(512, 256, 256), impl1(512, 256, 256, threads=128), impl1(512, 512, 512, 64)
    assert k_tuned.config == {"threads": 256}
    assert k_default.config is None and k_default.bound_args["threads"] == 128 and k_default is not k_tuned
    assert k_pos.config is None and k_pos.bound_args["threads"] == 64

    # Tunable also listed in do_not_specialize stays isolated across direct-JIT and untuned calls while N/K share cache.
    _, impl2 = _make_impl(kernel, _THREADS_CFGS, ["N", "K", "threads"], prefer=("threads", 256))
    k_dir, k_auto = impl2(512, 256, 256, threads=64), impl2(512, 256, 256)
    assert k_dir.config is None and k_dir.bound_args["threads"] == 64 and k_auto.config == {"threads": 256}
    assert impl2(512, 999, 777, threads=64) is k_dir and impl2(512, 999, 777) is k_auto and impl2(512, 512, 512, 64) is k_dir

    # Heterogeneous configs union keys (any(...) direct JIT); *args + kw-only tunable does not false-trigger.
    _, impl_het = _make_impl(lambda M, N, block_M=64, threads=128: (M, N, block_M, threads), [{"block_M": 64}, {"threads": 256}], ["N"])
    assert impl_het(512, 256, threads=64).config is None
    _, impl_va = _make_impl(lambda M, *rest, threads=128: (M, rest, threads), _THREADS_CFGS, ["M"], prefer=("threads", 256))
    assert impl_va(512, 1, 2, 3).config == {"threads": 256}


def test_do_not_specialize_callable_configs_key_sets_and_generators(_cpu_cache):
    seen = []

    def gen_configs(M, N=128, threads=128, block_M=64):
        seen.append((M, N, threads))
        return ({"threads": t} for t in (64, 128)) if N == 256 else ({"block_M": b} for b in (64, 128))

    kernel = lambda M, N=128, threads=128, block_M=64: (M, N, threads, block_M)  # noqa: E731
    jit_impl, impl = _make_impl(kernel, gen_configs, ["N"], prefer=("block_M", 128))
    k1 = impl(512, N=256, threads=64)
    assert k1.config is None and k1.bound_args["threads"] == 64

    # Omitting N switches resolved config space to block_M; must NOT collide with k1's (M=512, threads=64) entry.
    k2 = impl(512, threads=64)
    assert k2 is not k1 and k2.config == {"block_M": 128}
    n_compiles = len(jit_impl.compile_calls)
    assert impl(512, N=512, threads=64) is k2 and len(jit_impl.compile_calls) == n_compiles
    assert seen == [(512, 256, 64), (512, 128, 64), (512, 512, 64)]


def test_do_not_specialize_extra_t_const_and_var_keyword(_cpu_cache):
    eager_fn = lambda A=None, B=None, thread_num=128: (A, B, thread_num)  # noqa: E731
    cfgs = [{"thread_num": 64}, {"thread_num": 256}]
    _, impl_e = _make_impl(eager_fn, cfgs, ["N"], const_params=("M", "N", "K"), prefer=("thread_num", 256))
    k1 = impl_e(M=512, N=256, K=256)
    assert k1.config == {"thread_num": 256}
    assert impl_e(M=512, N=1024, K=256) is k1 and impl_e(M=1024, N=256, K=256) is not k1
    assert impl_e(M=512, N=256, K=256, thread_num=64).config is None

    _, impl_kw = _make_impl(lambda M, threads=128, **opts: (M, threads, opts), _THREADS_CFGS, ["opts"], prefer=("threads", 256))
    k_kw = impl_kw(512, tag="a")
    assert k_kw.config == {"threads": 256} and impl_kw(512, tag="b") is k_kw and impl_kw(512, threads=64, tag="a").config is None


def test_autotuner_standalone_callable_configs_and_direct_jit(_cpu_cache, monkeypatch):
    from tilelang.autotuner.param import CompileArgs

    fn = lambda M=512, threads=128: SimpleNamespace(M=M, threads=threads, params=[], buffer_map={})  # noqa: E731
    seen = []
    cfgs = lambda M=512: (seen.append(M), ({"threads": t} for t in ((64, 128) if M == 512 else (256,))))[1]  # noqa: E731
    tuner = _make_tuner(fn, cfgs, lambda **cfg: _FakeCompiledKernel(cfg, latency=0.2 if cfg["threads"] == 128 else 0.5))
    assert tuner.run(warmup=1, rep=1, timeout=0).config == {"threads": 128}
    tuner.set_kernel_parameters(((1024,), ()), inspect.signature(fn).parameters, raw_parameters=((1024,), {}))
    assert tuner.run(warmup=1, rep=1, timeout=0).config == {"threads": 256} and seen == [512, 1024]

    # Standalone _default_compile direct-JIT forwards explicit caller args across repeated runs.
    compiled = []
    compile_stub = lambda self, p: (compiled.append(p.threads), _FakeCompiledKernel({"threads": p.threads}, 0.1))[1]  # noqa: E731
    monkeypatch.setattr(CompileArgs, "compile_program", compile_stub)
    t_dir = AutoTuner.from_kernel(fn, configs=_THREADS_CFGS)
    t_dir.compile_args = CompileArgs(target="c", execution_backend="auto")
    params = inspect.signature(fn).parameters
    for threads in (64, 256, 64):
        t_dir.set_kernel_parameters(((), ()), params, raw_parameters=((), {"threads": threads}))
        assert t_dir.run(warmup=1, rep=1, timeout=0).kernel.bound_args["threads"] == threads
    assert compiled == [64, 256]


def test_autotuner_legacy_two_arg_posonly_and_cache_isolation(_cpu_cache):
    # Legacy 2-arg normalized key on positional-only param must not crash bind_partial and invokes custom hook.
    posonly_fn = lambda M, /, threads=128: (M, threads)  # noqa: E731
    hook_calls = []
    t_pos = _make_tuner(posonly_fn, _THREADS_CFGS, lambda **cfg: (hook_calls.append(cfg), _FakeCompiledKernel({"threads": 64}, 0.1))[1])
    t_pos.set_kernel_parameters(((), (("M", 512), ("threads", 64))), inspect.signature(posonly_fn).parameters)
    assert t_pos.run(warmup=1, rep=1, timeout=0).config is None and hook_calls == [{}]

    # Legacy 2-arg direct-JIT entry must not satisfy a later raw-args tuning call sharing the same normalized key.
    fn = lambda M, threads=128: (M, threads)  # noqa: E731
    params, norm_key = inspect.signature(fn).parameters, ((), (("M", 512), ("threads", 128)))
    t_shared = _make_tuner(fn, _THREADS_CFGS, lambda **cfg: _FakeCompiledKernel(cfg, latency=0.2 if cfg.get("threads") == 256 else 1.0))
    t_shared.set_kernel_parameters(norm_key, params)
    assert t_shared.run(warmup=1, rep=1, timeout=0).config is None
    t_shared.set_kernel_parameters(norm_key, params, raw_parameters=((), {}))
    assert t_shared.run(warmup=1, rep=1, timeout=0).config == {"threads": 256}


if __name__ == "__main__":
    tilelang.testing.main()
