"""Regression test for multi-kernel HIP init() dynamic shared memory validation."""

from __future__ import annotations

from tilelang.jit.adapter.wrapper import TLHIPSourceWrapper


def test_hip_multi_kernel_init_does_not_return_early_before_second_kernel():
    """init() must validate dynamic shared memory for every kernel without an early return 0."""
    wrapper = TLHIPSourceWrapper.__new__(TLHIPSourceWrapper)
    wrapper.dynamic_smem_buf = {
        "kernel_first": 49152,
        "kernel_second": 65536,
    }

    init_code = wrapper.get_init_func()
    init_body = init_code.split("int init() {", maxsplit=1)[1]

    first_check_pos = init_body.index("max_smem_kernel_first")
    second_check_pos = init_body.index("max_smem_kernel_second")
    assert first_check_pos < second_check_pos

    between_checks = init_body[first_check_pos:second_check_pos]
    assert "return 0;" not in between_checks
    assert init_body.count("return 0;") == 1
