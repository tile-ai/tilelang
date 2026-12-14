"""Serial device metadata dialect; AI Core operations are not available."""

from tilelang.language.common import *  # noqa: F401,F403
from tilelang.language.common import __all__ as _COMMON_ALL
from tilelang.language.kernel import kernel_launch_factory, launch_kernel

__tilelang_dialect__ = "ascend_aicpu"


@kernel_launch_factory
def Kernel(blocks=1, *, prelude=None):
    """Declare one AI CPU metadata task (no physical core/thread binding)."""
    try:
        valid = int(blocks) == 1
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("ascend_aicpu requires T.Kernel(1); AI CPU grid splitting is not supported")
    return launch_kernel((1,), prelude=prelude)


__all__ = tuple(dict.fromkeys((*_COMMON_ALL, "Kernel")))
del _COMMON_ALL
