"""Backend-neutral view of the upstream ``tvm_tirx`` script IR builder."""

from __future__ import annotations

import keyword

import tvm_tirx.script.ir_builder.tirx as _tir_ib

from .exports import BACKEND_ONLY_TIR_EXPORTS

_DIALECT_SUBMODULES = frozenset(
    {
        "cuda",
        "metal",
        "nki",
        "nvshmem",
        "opencl",
        "ptx",
        "ptx_legacy",
        "s_tir",
        "trn",
        "webgpu",
    }
)

_EXCLUDED_EXPORTS = BACKEND_ONLY_TIR_EXPORTS | _DIALECT_SUBMODULES

__all__ = tuple(
    dict.fromkeys(
        name
        for name in _tir_ib.__all__
        if name not in _EXCLUDED_EXPORTS and not keyword.iskeyword(name)
    )
)


def __getattr__(name: str):
    if name in __all__:
        return getattr(_tir_ib, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
