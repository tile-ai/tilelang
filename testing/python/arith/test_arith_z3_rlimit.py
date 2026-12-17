"""A larger Z3 budget makes the reduction projection from #3698 provable."""

import pytest

import tilelang.testing
import tvm_tirx


def test_z3_rlimit_proves_reduction_projection():
    if not tvm_tirx.sym.Analyzer().is_z3_enabled:
        pytest.skip("Z3 support is disabled")

    def index(x):
        return x % 32 // 16 * 16 + x % 16 // 8 * 2

    for config, expected in [({"sym.z3_rlimit": 10_000}, False), ({}, True)]:
        with tvm_tirx.transform.PassContext(config=config):
            analyzer = tvm_tirx.sym.Analyzer()
            rv = tvm_tirx.tirx.Var("rv", "int32")
            ctx = tvm_tirx.sym.ConstraintContext()
            ctx.append(tvm_tirx.sym.RangeConstraint(rv, tvm_tirx.ir.Range(0, 128)))
            analyzer.sync_constraint_context(ctx)
            projected = rv - rv // 32 % 2 * 32 - rv % 8
            # The equality exhausts the old 10,000-unit resource budget.
            assert analyzer.can_prove_equal(index(projected), index(rv)) == expected


if __name__ == "__main__":
    tilelang.testing.main()
