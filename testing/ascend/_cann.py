"""Version requirements for Ascend regression tests."""

import pytest

from tilelang.contrib.bisheng import get_active_cann_version

requires_cann_91 = pytest.mark.skipif(
    not get_active_cann_version().startswith("9.1."),
    reason="This regression exercises the CANN 9.1.x compatibility path",
)
