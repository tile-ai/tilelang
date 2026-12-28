"""Regression for tile-ai/tilelang issue #2433."""

import torch
import tilelang
import tilelang.language as T
import tilelang.testing


_PERSISTENT_CASES = [
    (4, 1, 3),
    (4, 2, 3),
    (4, 4, 3),
    (4, 8, 3),
    (4, 9, 3),
    (4, 10, 3),
    (4, 11, 3),
    (4, 12, 3),
    (4, 9, 36),
    (7, 11, 5),
    (2, 3, 16),
]


def _all_persistent_visit_kernel():
    @T.prim_func
    def main(
        V0: T.Tensor((4, 1), T.int32),
        V1: T.Tensor((4, 2), T.int32),
        V2: T.Tensor((4, 4), T.int32),
        V3: T.Tensor((4, 8), T.int32),
        V4: T.Tensor((4, 9), T.int32),
        V5: T.Tensor((4, 10), T.int32),
        V6: T.Tensor((4, 11), T.int32),
        V7: T.Tensor((4, 12), T.int32),
        V8: T.Tensor((4, 9), T.int32),
        V9: T.Tensor((7, 11), T.int32),
        V10: T.Tensor((3, 5, 10), T.int32),
        V11: T.Tensor((2, 3), T.int32),
    ):
        buffers = [V0, V1, V2, V3, V4, V5, V6, V7, V8, V9, V11]
        for index, (m_blocks, n_blocks, sm_num) in enumerate(_PERSISTENT_CASES):
            with T.Kernel(sm_num, threads=1) as block_id:
                for bx, by in T.Persistent([m_blocks, n_blocks], sm_num, block_id):
                    buffers[index][bx, by] += 1
        with T.Kernel(4, threads=1) as block_id:
            for i, j, k in T.Persistent([3, 5, 10], 4, block_id):
                V10[i, j, k] += 1

    return main


@tilelang.testing.requires_cuda
def test_issue_2433():
    """Reproduce the failure table from the issue and the divisor controls.

    With group_size defaulting to min(8, n_blocks), only the rows where
    n_blocks % group_size != 0 trip the bug; the divisor rows act as
    controls to make sure the fix doesn't regress them.
    """
    shapes = [(m_blocks, n_blocks) for m_blocks, n_blocks, _ in _PERSISTENT_CASES]
    shapes.insert(10, (3, 5, 10))
    visited = [torch.zeros(shape, device="cuda", dtype=torch.int32) for shape in shapes]
    kernel = tilelang.compile(_all_persistent_visit_kernel())
    kernel(*visited)
    for index, actual in enumerate(visited):
        expected = torch.ones_like(actual)
        assert torch.equal(actual, expected), f"T.Persistent visited grid mismatch for case {index}: {actual}"


if __name__ == "__main__":
    tilelang.testing.main()
