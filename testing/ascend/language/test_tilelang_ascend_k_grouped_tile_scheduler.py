"""Regression for AscendKGroupedTileScheduler with empty groups and after exhaustion.

Covers issue #5253: when num_groups=0, grouped_layout[0] must not be read and
valid_flag must stay 0. After the schedule is exhausted, another next_block
must not revive valid.
"""

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
import tilelang.testing

# Bound the walk so a buggy always-valid scheduler cannot loop forever.
_MAX_WALK_STEPS = 8
_BLOCK_M = 16
_BLOCK_N = 16
_SHAPE_M = 16
_SHAPE_N = 16
_SHAPE_K = 256


def _make_walk_kernel(*, num_groups, layout_len, shape_m=_SHAPE_M, shape_n=_SHAPE_N, shape_k=_SHAPE_K):
    """Build a minimal kernel that only walks the scheduler and writes valid/group back to GM."""

    @T.prim_func
    def walk(
        grouped_layout: T.Tensor((layout_len,), T.int32),
        valid_trace: T.Tensor((_MAX_WALK_STEPS + 2,), T.int32),
        group_trace: T.Tensor((_MAX_WALK_STEPS,), T.int32),
        issued: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1) as bx:
            sched = T.AscendKGroupedTileScheduler(
                block_m=_BLOCK_M,
                block_n=_BLOCK_N,
                num_cores=1,
                shape_m=shape_m,
                shape_n=shape_n,
                shape_k=shape_k,
                grouped_layout=grouped_layout,
                num_groups=num_groups,
                name="sched",
            )
            sched.init(bx)
            # valid_trace[0]: whether the scheduler is valid immediately after init.
            valid_trace[0] = T.if_then_else(sched.valid(), 1, 0)
            issued[0] = 0
            step = T.alloc_var(T.int32, init=0)
            while sched.valid() and step < _MAX_WALK_STEPS:
                group_trace[step] = sched.get_group_idx()
                issued[0] = issued[0] + 1
                sched.next_block()
                step = step + 1
            # After the walk, call next_block once more and check that valid does not revive from 0.
            sched.next_block()
            valid_trace[1] = T.if_then_else(sched.valid(), 1, 0)
            valid_trace[2] = step

    return walk


def _expected_tiles_per_group(shape_m=_SHAPE_M, shape_n=_SHAPE_N):
    """Independent M x N tile count for one k-group; the scheduler does not compute this."""
    num_m_blocks = (shape_m + _BLOCK_M - 1) // _BLOCK_M
    num_n_blocks = (shape_n + _BLOCK_N - 1) // _BLOCK_N
    return num_m_blocks * num_n_blocks


def _run_walk_kernel(*, num_groups, grouped_layout_values, shape_k=_SHAPE_K):
    """Compile and execute the walk kernel on NPU, returning host copies of the traces."""
    layout_len = len(grouped_layout_values)
    walk = _make_walk_kernel(num_groups=num_groups, layout_len=layout_len, shape_k=shape_k)
    kernel = tilelang.compile(walk, target="ascend")

    device = torch.device("npu")
    if layout_len == 0:
        grouped_layout = torch.empty((0,), dtype=torch.int32, device=device)
    else:
        grouped_layout = torch.tensor(grouped_layout_values, dtype=torch.int32, device=device)
    valid_trace = torch.full((_MAX_WALK_STEPS + 2,), -1, dtype=torch.int32, device=device)
    group_trace = torch.full((_MAX_WALK_STEPS,), -1, dtype=torch.int32, device=device)
    issued = torch.full((1,), -1, dtype=torch.int32, device=device)

    kernel(grouped_layout, valid_trace, group_trace, issued)
    torch.npu.synchronize()
    return valid_trace.cpu(), group_trace.cpu(), int(issued.cpu()[0])


@tilelang.testing.requires_ascend(support_required="compile-only")
def test_k_grouped_scheduler_empty_groups_prim_func_lowers():
    """An empty group list should still lower; init must not require a non-empty layout buffer."""
    walk = _make_walk_kernel(num_groups=0, layout_len=0)
    script = walk.script()
    assert "AscendKGroupedTileScheduler" not in script
    assert "while" in script
    lowered = tilelang.lower(walk, target="ascend")
    assert lowered.kernel_source


@tilelang.testing.requires_ascend
def test_k_grouped_scheduler_empty_groups_runtime_stays_invalid():
    """Empty groups: after init the scheduler is invalid, issues no blocks, and stays invalid."""
    valid_trace, group_trace, issued = _run_walk_kernel(num_groups=0, grouped_layout_values=[])

    assert int(valid_trace[0]) == 0, "scheduler must be invalid immediately after init when num_groups=0"
    assert issued == 0, "empty groups must not issue any blocks"
    assert int(valid_trace[2]) == 0, "the valid walk must not enter the loop body"
    assert int(valid_trace[1]) == 0, "an extra next_block after the empty walk must stay invalid"
    assert int(group_trace[0]) == -1, "no group index should be recorded when nothing is issued"


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "grouped_layout_values,num_groups",
    [
        ([_SHAPE_K], 1),
        ([_SHAPE_K, _SHAPE_K * 2], 2),
    ],
)
def test_k_grouped_scheduler_nonempty_groups_runtime_exhausts(grouped_layout_values, num_groups):
    """Non-empty groups: scheduling issues every tile, then an extra next_block stays invalid."""
    valid_trace, group_trace, issued = _run_walk_kernel(
        num_groups=num_groups,
        grouped_layout_values=grouped_layout_values,
        shape_k=grouped_layout_values[-1],
    )
    expected_issued = num_groups * _expected_tiles_per_group()

    assert int(valid_trace[0]) == 1, "scheduler must be valid immediately after init for non-empty groups"
    assert issued == expected_issued, "normal scheduling must issue every tile of every non-empty group"
    assert int(valid_trace[2]) == expected_issued, "the walk must stop because the schedule is exhausted"
    assert issued < _MAX_WALK_STEPS, "the walk bound must not be what stopped a correct scheduler"
    assert int(valid_trace[1]) == 0, "an extra next_block after exhaustion must stay invalid"
    for step in range(expected_issued):
        group_idx = int(group_trace[step])
        assert 0 <= group_idx < num_groups


if __name__ == "__main__":
    tilelang.testing.main()
