import pytest
import torch
import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.cache import _resolve_cache_dispatch
from tilelang.env import CacheState, env
from tilelang.jit.kernel import JITKernel

pytest.importorskip("torch_npu")


@T.prim_func
def probe(
    source: T.Tensor((16,), T.int64),
    output: T.Tensor((16, 8), T.int64),
    a: T.int8,
    b: T.int16,
    c: T.int64,
    d: T.uint8,
    e: T.uint16,
    f: T.int32,
    g: T.float32,
):
    with T.Kernel(16) as block, T.SimtVF(threads=32):
        for i in T.Parallel(32):
            if i == 0:
                output[block, 0] = source[block]
                output[block, 1] = T.cast(a, T.int64)
                output[block, 2] = T.cast(b, T.int64)
                output[block, 3] = c
                output[block, 4] = T.cast(d, T.int64)
                output[block, 5] = T.cast(e, T.int64)
                output[block, 6] = T.cast(f, T.int64)
                output[block, 7] = T.cast(g, T.int64)


def test_replicated_abi_and_disk_cache(tmp_path, monkeypatch):
    if not torch.npu.is_available():
        pytest.skip("an Ascend NPU is required")
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0")
    monkeypatch.setattr(CacheState, "_enabled", True)
    cache, _, _ = _resolve_cache_dispatch("ascend", None, "tvm_ffi", False)
    monkeypatch.setattr(cache, "_memory_cache", {})
    func = probe.with_attr("tl.ascend_replicate_args", True)
    options = dict(target="ascend", execution_backend="tvm_ffi", out_idx=1)

    def check(kernel, values):
        source = torch.arange(16, dtype=torch.int64, device="npu") * 3 + values[5]
        output = kernel(source, *values).cpu()
        expected = torch.tensor([[x, *values[:-1], int(values[-1])] for x in source.cpu().tolist()], dtype=torch.int64)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    check(tilelang.compile(func, **options), (-121, -23456, (1 << 44) + 557, 249, 65523, -1521300, 6553.0))
    cache._memory_cache.clear()

    def forbid_recompile(*args, **kwargs):
        pytest.fail("expected a disk-cache hit")

    monkeypatch.setattr(JITKernel, "_compile_and_create_adapter", forbid_recompile)
    restored = tilelang.compile(tvm.ir.load_json(tvm.ir.save_json(func)), **options)
    check(restored, (117, 31999, -(1 << 37) + 17, 13, 93, 175223, -94.0))


@pytest.mark.parametrize("target,backend", [("ascend", "cython"), ("pto", "tvm_ffi"), ("ascend", "pto")])
def test_reject_unsupported_replicated_abi(target, backend):
    with pytest.raises(ValueError, match="tl.ascend_replicate_args requires"):
        tilelang.compile(probe.with_attr("tl.ascend_replicate_args", True), target=target, execution_backend=backend, out_idx=1)
