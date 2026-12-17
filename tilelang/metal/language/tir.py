"""Metal-specific low-level TIR language operators."""

from __future__ import annotations

from tvm_tirx.backend.metal import script_namespace as _metal_script_namespace

from tilelang.language.tir.exports import METAL_ONLY_TIR_EXPORTS

_METAL_NS = _metal_script_namespace()


def __getattr__(name: str):
    if name in METAL_ONLY_TIR_EXPORTS:
        return getattr(_METAL_NS, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = tuple(sorted(METAL_ONLY_TIR_EXPORTS))
