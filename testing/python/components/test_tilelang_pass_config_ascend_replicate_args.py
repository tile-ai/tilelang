import pytest

from tilelang import PassConfigKey, tvm
from tilelang.jit.kernel import JITKernel


def test_disabled_ascend_replicate_args_is_always_registered():
    key = PassConfigKey.TL_ENABLE_ASCEND_REPLICATE_ARGS
    with tvm.transform.PassContext(config={key: False}) as ctx:
        assert not bool(ctx.config[key])


def test_enabled_ascend_replicate_args_rejected_on_cpu():
    with pytest.raises(ValueError, match="tl.enable_ascend_replicate_args requires"):
        JITKernel(target="c", from_database=True, pass_configs={PassConfigKey.TL_ENABLE_ASCEND_REPLICATE_ARGS: True})
