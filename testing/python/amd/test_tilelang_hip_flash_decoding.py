import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

import tilelang
import tilelang.testing
from tilelang.cache.kernel_cache import KernelCache
from tilelang.contrib.hip_resource_info import KernelResourceUsage


_EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "flash_decoding"
sys.path.insert(0, str(_EXAMPLE_DIR))

import example_mha_inference as mha  # noqa: E402


def _fake_hip_kernel(
    mcpu: str,
    dynamic_smem_buf: dict[str, int | None],
    resource_usage: dict[str, KernelResourceUsage],
):
    return SimpleNamespace(
        target=SimpleNamespace(kind=SimpleNamespace(name="hip"), attrs={"mcpu": mcpu}),
        adapter=SimpleNamespace(dynamic_smem_buf=dynamic_smem_buf),
        resource_usage=resource_usage,
    )


def _usage(vgprs: int, agprs: int = 0, occupancy: int = 1, lds_static: int = 0, spills: int = 0, scratch: int = 0):
    return KernelResourceUsage(
        n_regs=vgprs,
        n_spills=spills,
        scratch_bytes=scratch,
        extra={
            "VGPRs": str(vgprs),
            "AGPRs": str(agprs),
            "Occupancy [waves/SIMD]": str(occupancy),
            "LDS Size [bytes/block]": str(lds_static),
        },
    )


def test_hip_resource_check_enforces_lds_spills_and_unified_vgprs(monkeypatch):
    monkeypatch.setattr(mha, "_hip_device_limits", lambda target: (65536, 131072, 64, 4))

    oversize_dyn_lds = _fake_hip_kernel(
        "gfx942",
        {"split": 98304, "combine": 32768},
        {"split": _usage(216, occupancy=2), "combine": _usage(108, occupancy=4)},
    )
    fits, reason = mha._fits_current_hip_device(oversize_dyn_lds)
    assert not fits
    assert "98304" in reason

    oversize_combined_lds = _fake_hip_kernel(
        "gfx942",
        {"split": 40960},
        {"split": _usage(216, occupancy=2, lds_static=32768)},
    )
    fits, reason = mha._fits_current_hip_device(oversize_combined_lds)
    assert not fits
    assert "73728" in reason

    spilling = _fake_hip_kernel(
        "gfx950",
        {"split": 49152},
        {"split": _usage(256, agprs=50, occupancy=1, spills=4, scratch=16)},
    )
    fits, reason = mha._fits_current_hip_device(spilling)
    assert not fits
    assert "spills" in reason

    over_unified_vgprs = _fake_hip_kernel(
        "gfx942",
        {"split": 49152},
        {"split": _usage(256, agprs=260, occupancy=1)},
    )
    fits, reason = mha._fits_current_hip_device(over_unified_vgprs)
    assert not fits
    assert "unified" in reason


def test_compile_flashattn_prefers_vgpr_headroom_and_accepts_gfx950_pipelined_tiles(monkeypatch):
    # gfx942: 128x64 sits at 256 VGPRs while 64x64 fits with 216 VGPRs (2 waves/SIMD) -> selects 64x64.
    gfx942_candidates = {
        (128, 64): _fake_hip_kernel(
            "gfx942",
            {"split": 65536, "combine": 32768},
            {"split": _usage(256, agprs=50, occupancy=1), "combine": _usage(146, occupancy=3)},
        ),
        (64, 64): _fake_hip_kernel(
            "gfx942",
            {"split": 49152, "combine": 16384},
            {"split": _usage(216, agprs=0, occupancy=2), "combine": _usage(108, occupancy=4)},
        ),
    }
    monkeypatch.setattr(mha, "_hip_device_limits", lambda target: (65536, 131072, 64, 4))
    monkeypatch.setattr(mha, "flashattn", lambda *args: gfx942_candidates[(args[-2], args[-1])])
    kernel, config = mha.compile_flashattn_for_current_device(1, 2, 128, 512, 128, False)
    assert config == {"block_M": 64, "block_N": 64}
    assert kernel is gfx942_candidates[(64, 64)]

    # gfx950: software pipelining uses 256 ArchVGPRs with 0 spills on both candidates and fits 160 KB LDS -> retains 128x64.
    gfx950_candidates = {
        (128, 64): _fake_hip_kernel(
            "gfx950",
            {"split": 98304, "combine": 32768},
            {"split": _usage(256, agprs=50, occupancy=1), "combine": _usage(146, occupancy=3)},
        ),
        (64, 64): _fake_hip_kernel(
            "gfx950",
            {"split": 81920, "combine": 16384},
            {"split": _usage(256, agprs=5, occupancy=1), "combine": _usage(106, occupancy=4)},
        ),
    }
    monkeypatch.setattr(mha, "_hip_device_limits", lambda target: (163840, 131072, 64, 4))
    monkeypatch.setattr(mha, "flashattn", lambda *args: gfx950_candidates[(args[-2], args[-1])])
    kernel, config = mha.compile_flashattn_for_current_device(1, 2, 128, 512, 128, False)
    assert config == {"block_M": 128, "block_N": 64}
    assert kernel is gfx950_candidates[(128, 64)]

    # Rejects all candidates when none fit the device LDS limit.
    monkeypatch.setattr(mha, "_hip_device_limits", lambda target: (65536, 131072, 64, 4))
    with pytest.raises(RuntimeError, match="No feasible flash-decoding tile"):
        mha.compile_flashattn_for_current_device(1, 2, 128, 512, 128, False)


@tilelang.testing.requires_rocm
def test_mha_flash_decoding_selects_launchable_tile():
    """Run the resource-selected MHA kernel against its PyTorch reference."""
    batch, heads, query_length, kv_length, head_dim = 1, 2, 128, 512, 128
    kernel, config = mha.compile_flashattn_for_current_device(
        batch,
        heads,
        query_length,
        kv_length,
        head_dim,
        False,
    )

    mcpu = str(kernel.target.attrs.get("mcpu", ""))
    assert config in ({"block_M": 128, "block_N": 64}, {"block_M": 64, "block_N": 64})
    assert mha._max_dynamic_shared_memory(kernel) > 0
    if "gfx942" in mcpu:
        assert config == {"block_M": 64, "block_N": 64}
    elif "gfx950" in mcpu:
        assert config == {"block_M": 128, "block_N": 64}

    if tilelang.env.is_cache_enabled():
        KernelCache()._memory_cache.clear()
        cached_kernel, cached_config = mha.compile_flashattn_for_current_device(
            batch,
            heads,
            query_length,
            kv_length,
            head_dim,
            False,
        )
        assert cached_config == config
        assert mha._max_dynamic_shared_memory(cached_kernel) == mha._max_dynamic_shared_memory(kernel)

    profiler = kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Normal)
    profiler.assert_allclose(partial(mha.ref_program, causal=False), rtol=1e-2, atol=1e-2)
