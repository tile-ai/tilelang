from __future__ import annotations

import re

from tvm_tirx.target import Target

from tilelang.backend.target import TargetLike, register_target_detector, register_target_normalizer

ROCM_MTRIPLE = "amdgcn-amd-amdhsa-hcc"
_ROCM_MCPU_RE = re.compile(r"^gfx[0-9][0-9a-fA-F]*(?::.*)?$")


def _target_ffi_api():
    from tilelang import _ffi_api

    return _ffi_api


def _validate_rocm_mcpu(mcpu: object) -> str:
    mcpu_str = str(mcpu)
    if not _ROCM_MCPU_RE.match(mcpu_str):
        raise ValueError(f"ROCm target gets an invalid GFX version: -mcpu={mcpu_str}")
    return mcpu_str


def normalize_rocm_arch(arch: str | None) -> str | None:
    if arch is None:
        return None
    normalized = str(arch).strip().split(":", maxsplit=1)[0]
    return normalized if normalized.startswith("gfx") else None


def target_get_mcpu(target: str | Target | None) -> str | None:
    if target is None:
        return None
    if isinstance(target, str):
        target = Target("rocm" if target.strip() == "hip" else target)
    return normalize_rocm_arch(target.attrs.get("mcpu"))


def rocm_warp_size_for_arch(arch: str | None) -> int | None:
    if arch is None:
        return None
    if arch.startswith("gfx9"):
        return 64
    if arch.startswith(("gfx10", "gfx11", "gfx12")):
        return 32
    return None


def with_rocm_target_attrs(target: Target) -> Target:
    if target.kind.name != "rocm":
        return target
    arch = target_get_mcpu(target)
    if arch is None:
        return target

    target_dict = dict(target.export())
    target_dict.setdefault("mtriple", ROCM_MTRIPLE)
    warp_size = rocm_warp_size_for_arch(arch)
    if warp_size is not None:
        target_dict["thread_warp_size"] = warp_size
    else:
        target_dict.pop("thread_warp_size", None)
    return Target(target_dict)


def _detect_rocm_arch() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            return normalize_rocm_arch(getattr(torch.cuda.get_device_properties(device), "gcnArchName", None))
    except Exception:
        pass
    return None


def _target_from_arch(arch: str | None) -> Target | str:
    if arch is None:
        return "rocm"
    target_dict: dict[str, object] = {
        "kind": "rocm",
        "mcpu": arch,
        "mtriple": ROCM_MTRIPLE,
    }
    warp_size = rocm_warp_size_for_arch(arch)
    if warp_size is not None:
        target_dict["thread_warp_size"] = warp_size
    return Target(target_dict)


def check_hip_availability() -> bool:
    """
    Check if HIP (ROCm) is available on the system by locating the ROCm path.
    Returns:
        bool: True if HIP is available, False otherwise.
    """
    try:
        from tilelang.contrib import rocm

        rocm.find_rocm_path()
        return True
    except Exception:
        return False


def _detect_rocm_target() -> Target | str | None:
    import torch

    if getattr(torch.version, "hip", None) is None:
        return None
    if not check_hip_availability():
        return None
    if not torch.cuda.is_available():
        return None

    return _target_from_arch(_detect_rocm_arch())


def normalize_rocm_target(target: TargetLike) -> Target | None:
    if isinstance(target, Target):
        if target.kind.name != "rocm":
            return None
        if "mcpu" in target.attrs:
            _validate_rocm_mcpu(target.attrs["mcpu"])
        parsed_target = target
    elif isinstance(target, str):
        if target.strip() not in ("rocm", "hip"):
            return None
        parsed_target = Target("rocm")
    elif isinstance(target, dict):
        if target.get("kind") not in ("rocm", "hip"):
            return None
        if "mcpu" in target:
            _validate_rocm_mcpu(target["mcpu"])
        normalized_dict = {**target, "kind": "rocm"}
        try:
            parsed_target = Target(normalized_dict)
        except Exception:
            return None
    else:
        return None

    if parsed_target.kind.name != "rocm":
        return None
    if target_get_mcpu(parsed_target) is None:
        return parsed_target if isinstance(target, Target) else None
    return with_rocm_target_attrs(parsed_target)


def target_is_hip(target: Target) -> bool:
    return _target_ffi_api().TargetIsRocm(target)


def target_is_cdna(target: Target) -> bool:
    return _target_ffi_api().TargetIsCDNA(target)


def target_is_rdna(target: Target) -> bool:
    return _target_ffi_api().TargetIsRDNA(target)


def target_is_gfx950(target: Target) -> bool:
    return _target_ffi_api().TargetIsGfx950(target)


def target_get_warp_size(target: Target) -> int:
    return _target_ffi_api().TargetRocmGetWarpSize(target)


def target_get_rdna_generation(target: Target) -> int:
    return _target_ffi_api().TargetGetRDNAGeneration(target)


register_target_detector("rocm", _detect_rocm_target, override=True)
register_target_normalizer("rocm", normalize_rocm_target, override=True)
