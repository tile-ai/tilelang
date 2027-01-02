from __future__ import annotations

from tvm.target import Target
from tilelang.backend.target import register_target_normalizer


def normalize_aicpu_target(target):
    if isinstance(target, str) and target.strip() in ("aicpu", "ascend_aicpu"):
        return Target({"kind": "ascend_aicpu"})
    return None


register_target_normalizer("ascend_aicpu", normalize_aicpu_target, override=True)
register_target_normalizer("aicpu", normalize_aicpu_target, override=True)
