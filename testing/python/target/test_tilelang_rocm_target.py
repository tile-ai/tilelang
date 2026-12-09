import pytest


import tilelang.testing
from tilelang import tvm as tvm
from tvm_tirx.target import Target

from tilelang.backend.target import determine_target
from tilelang.rocm.target import (
    normalize_rocm_arch,
    rocm_warp_size_for_arch,
    target_get_mcpu,
    target_get_rdna_generation,
    target_get_warp_size,
    target_is_cdna,
    target_is_rdna,
)


def _hip_target(mcpu: str) -> Target:
    return Target({"kind": "hip", "mcpu": mcpu})


def test_normalize_rocm_arch_strips_feature_suffix():
    assert normalize_rocm_arch("gfx1151:sramecc+:xnack-") == "gfx1151"
    assert normalize_rocm_arch("gfx942") == "gfx942"
    assert normalize_rocm_arch("") is None
    assert normalize_rocm_arch("sm_90") is None
    assert rocm_warp_size_for_arch("gfx1151") == 32
    assert rocm_warp_size_for_arch("gfx1030") == 32
    assert rocm_warp_size_for_arch("gfx1200") == 32
    assert rocm_warp_size_for_arch("gfx942") == 64


def test_target_mcpu_helpers():
    target = _hip_target("gfx1151:sramecc+:xnack-")
    assert target_get_mcpu(target) == "gfx1151"


def test_determine_target_adds_rdna_thread_warp_size():
    target = determine_target({"kind": "hip", "mcpu": "gfx1151"}, return_object=True)
    assert target_get_mcpu(target) == "gfx1151"
    assert int(target.attrs["thread_warp_size"]) == 32


def test_determine_target_adds_known_gfx12_thread_warp_size():
    target = determine_target({"kind": "hip", "mcpu": "gfx1200"}, return_object=True)
    assert target_get_mcpu(target) == "gfx1200"
    assert int(target.attrs["thread_warp_size"]) == 32


def test_determine_target_rejects_legacy_option_string():
    with pytest.raises(AssertionError, match="Pass target options as a dict"):
        determine_target("hip -mcpu=gfx1151", return_object=True)


def test_auto_target_uses_registered_detector_order_for_rocm():
    import tilelang.backend.target as target_registry

    old_detectors = dict(target_registry._TARGET_DETECTORS)
    try:
        target_registry._TARGET_DETECTORS.clear()
        target_registry.register_target_detector(
            "unit-hip",
            lambda: Target({"kind": "hip", "mcpu": "gfx1151"}),
            override=True,
        )
        target_registry.register_target_detector(
            "unit-cuda",
            lambda: Target({"kind": "cuda", "arch": "sm_90"}),
            override=True,
        )

        target = determine_target("auto", return_object=True)
        assert target.kind.name == "hip"
        assert target_get_mcpu(target) == "gfx1151"
        assert int(target.attrs["thread_warp_size"]) == 32
    finally:
        target_registry._TARGET_DETECTORS.clear()
        target_registry._TARGET_DETECTORS.update(old_detectors)


def test_rocm_arch_detection_reads_current_device(monkeypatch):
    import torch

    import tilelang.rocm.target as rocm_target

    probed = []

    class _Props:
        gcnArchName = "gfx942:sramecc+:xnack-"

    def fake_get_device_properties(index):
        probed.append(index)
        return _Props()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_get_device_properties)

    assert rocm_target._detect_rocm_arch() == "gfx942"
    assert probed == [1]


def test_rdna_gfx1151_target_classification():
    target = _hip_target("gfx1151")
    assert target_is_rdna(target)
    assert not target_is_cdna(target)
    assert target_get_rdna_generation(target) == 11
    assert target_get_warp_size(target) == 32


@pytest.mark.parametrize("bad_mcpu", ["gfxabc", "gfx942-bad", "gfx", "gfx:sramecc+", "sm_90"])
def test_hip_target_rejects_invalid_mcpu(bad_mcpu):
    with pytest.raises(ValueError):
        _hip_target(bad_mcpu)


@pytest.mark.parametrize(
    ("mcpu", "expected_warp_size"),
    [("gfx90a", 64), ("gfx942:sramecc+:xnack-", 64), ("gfx1151:sramecc+:xnack-", 32), ("gfx1200", 32)],
)
def test_hip_target_warp_size_consistency(mcpu, expected_warp_size):
    target = _hip_target(mcpu)
    assert int(target.attrs["thread_warp_size"]) == expected_warp_size
    assert target_get_warp_size(target) == expected_warp_size


@pytest.mark.skipif(
    not tilelang.testing.rocm_backend_compiled(),
    reason="Requires the ROCm backend to be built",
)
def test_rocm_device_existence_probe_does_not_raise():
    # Linux builds enable USE_ROCM with hip_stub even on hosts without ROCm
    # installed; probing tvm.rocm().exist (used at import time by requires_rocm)
    # must return a bool rather than throwing from the stub.
    assert isinstance(tvm.rocm(0).exist, bool)
    assert not tvm.rocm(-1).exist


if __name__ == "__main__":
    tilelang.testing.main()
