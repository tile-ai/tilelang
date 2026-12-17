import pytest


import tilelang.testing
import tvm_tirx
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


def _rocm_target(mcpu: str) -> Target:
    return determine_target({"kind": "rocm", "mcpu": mcpu}, return_object=True)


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
    target = _rocm_target("gfx1151:sramecc+:xnack-")
    assert target_get_mcpu(target) == "gfx1151"


def test_determine_target_adds_rdna_thread_warp_size():
    target = determine_target({"kind": "rocm", "mcpu": "gfx1151"}, return_object=True)
    assert target.kind.name == "rocm"
    assert target_get_mcpu(target) == "gfx1151"
    assert int(target.attrs["thread_warp_size"]) == 32


def test_determine_target_adds_known_gfx12_thread_warp_size():
    target = determine_target({"kind": "rocm", "mcpu": "gfx1200"}, return_object=True)
    assert target.kind.name == "rocm"
    assert target_get_mcpu(target) == "gfx1200"
    assert int(target.attrs["thread_warp_size"]) == 32


def test_determine_target_normalizes_hip_alias_to_rocm():
    plain = determine_target("hip", return_object=True)
    assert plain.kind.name == "rocm"
    configured = determine_target({"kind": "hip", "mcpu": "gfx950"}, return_object=True)
    assert configured.kind.name == "rocm"
    assert target_get_mcpu(configured) == "gfx950"
    assert int(configured.attrs["thread_warp_size"]) == 64


def test_determine_target_rejects_legacy_option_string():
    with pytest.raises(AssertionError, match="Pass target options as a dict"):
        determine_target("hip -mcpu=gfx1151", return_object=True)


def test_auto_target_uses_registered_detector_order_for_rocm():
    import tilelang.backend.target as target_registry

    old_detectors = dict(target_registry._TARGET_DETECTORS)
    try:
        target_registry._TARGET_DETECTORS.clear()
        target_registry.register_target_detector(
            "unit-rocm",
            lambda: Target({"kind": "rocm", "mcpu": "gfx1151"}),
            override=True,
        )
        target_registry.register_target_detector(
            "unit-cuda",
            lambda: Target({"kind": "cuda", "arch": "sm_90"}),
            override=True,
        )

        target = determine_target("auto", return_object=True)
        assert target.kind.name == "rocm"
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


def test_rocm_auto_detect_skips_non_hip_torch(monkeypatch):
    import torch

    import tilelang.backend.target as target_registry
    import tilelang.cuda.target as cuda_target
    import tilelang.rocm.target as rocm_target

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rocm_target, "check_hip_availability", lambda: True)
    monkeypatch.setattr(cuda_target, "check_cuda_availability", lambda: True)
    monkeypatch.setattr(cuda_target, "_detect_torch_cuda_arch", lambda: "sm_89")

    assert rocm_target._detect_rocm_target() is None

    old_detectors = dict(target_registry._TARGET_DETECTORS)
    try:
        target_registry._TARGET_DETECTORS.clear()
        target_registry.register_target_detector("rocm", rocm_target._detect_rocm_target, override=True)
        target_registry.register_target_detector("cuda", cuda_target._detect_cuda_target, override=True)

        target = determine_target("auto", return_object=True)
        assert target.kind.name == "cuda"
        assert str(target.attrs["arch"]) == "sm_89"
    finally:
        target_registry._TARGET_DETECTORS.clear()
        target_registry._TARGET_DETECTORS.update(old_detectors)


def test_rocm_auto_detect_requires_available_device(monkeypatch):
    import torch

    import tilelang.rocm.target as rocm_target

    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(rocm_target, "check_hip_availability", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert rocm_target._detect_rocm_target() is None


def test_rocm_auto_detect_returns_hip_target_for_hip_torch(monkeypatch):
    import torch

    import tilelang.rocm.target as rocm_target

    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(rocm_target, "check_hip_availability", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rocm_target, "_detect_rocm_arch", lambda: "gfx942")

    target = rocm_target._detect_rocm_target()
    assert isinstance(target, Target)
    assert target.kind.name == "rocm"
    assert target_get_mcpu(target) == "gfx942"
    assert int(target.attrs["thread_warp_size"]) == 64


def test_rdna_gfx1151_target_classification():
    target = _rocm_target("gfx1151")
    assert target_is_rdna(target)
    assert not target_is_cdna(target)
    assert target_get_rdna_generation(target) == 11
    assert target_get_warp_size(target) == 32


@pytest.mark.parametrize("bad_mcpu", ["gfxabc", "gfx942-bad", "gfx", "gfx:sramecc+", "sm_90"])
def test_hip_target_rejects_invalid_mcpu(bad_mcpu):
    with pytest.raises(ValueError):
        _rocm_target(bad_mcpu)


@pytest.mark.parametrize(
    ("mcpu", "expected_warp_size"),
    [("gfx90a", 64), ("gfx942:sramecc+:xnack-", 64), ("gfx1151:sramecc+:xnack-", 32), ("gfx1200", 32)],
)
def test_hip_target_warp_size_consistency(mcpu, expected_warp_size):
    target = _rocm_target(mcpu)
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
    assert isinstance(tvm_tirx.rocm(0).exist, bool)
    assert not tvm_tirx.rocm(-1).exist


@pytest.mark.skipif(
    not tilelang.testing.rocm_backend_compiled(),
    reason="Requires the ROCm backend to be built",
)
def test_rocm_lower_hip_intrin_codegen():
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def kernel(
        A: T.Tensor((64,), "float32"),
        B: T.Tensor((64,), "float32"),
        C: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            x = A[tx]
            y = B[tx]
            C[tx] = T.round(x) + T.exp(x) + T.__exp(y) + T.sigmoid(x) + (x * y + x)

    artifact = tilelang.lower(kernel, target={"kind": "hip", "mcpu": "gfx942"}, enable_device_compile=False)
    src = artifact.kernel_source
    assert "nearbyintf(" in src
    assert "expf(" in src
    assert "__expf(" in src
    assert "llvm." not in src


@pytest.mark.skipif(
    not tilelang.testing.rocm_backend_compiled(),
    reason="Requires the ROCm backend to be built",
)
@pytest.mark.parametrize(
    ("dtype", "expect_volatile"),
    [("bfloat16", False), ("float16", True), ("int16", True)],
)
def test_rocm_allreduce_volatile_only_on_supported_types(dtype, expect_volatile):
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def kernel(A: T.Tensor((8,), dtype), C: T.Tensor((1,), dtype)):
        with T.Kernel(1, threads=(8,)):
            tk = T.get_thread_binding(0)
            v = T.alloc_local((1,), dtype)
            v[0] = A[tk]
            Cr = T.alloc_local((1,), dtype)
            T.evaluate(
                T.tvm_thread_allreduce(
                    T.Lambda([dtype, dtype], lambda x, y: (x + y,)),
                    (T.cast(0, dtype),),
                    (v[0],),
                    True,
                    (Cr[0],),
                    (tk,),
                )
            )
            C[0] = Cr[0]

    pass_cfg = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
    with tvm_tirx.transform.PassContext(config=pass_cfg):
        artifact = tilelang.lower(
            kernel,
            target={"kind": "rocm", "mcpu": "gfx942"},
            enable_device_compile=False,
        )
    assert ("volatile " in artifact.kernel_source) is expect_volatile


if __name__ == "__main__":
    tilelang.testing.main()
