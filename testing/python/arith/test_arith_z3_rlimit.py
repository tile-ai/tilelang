"""A larger Z3 budget makes the reduction projection from #3698 provable."""

import pytest

import tilelang.testing
import tvm_tirx as tvm


def test_z3_rlimit_proves_reduction_projection():
    if not tvm.sym.Analyzer().is_z3_enabled:
        pytest.skip("Z3 support is disabled")

    def index(x):
        return x % 32 // 16 * 16 + x % 16 // 8 * 2

    for config, expected in [({"sym.z3_rlimit": 10_000}, False), ({}, True)]:
        with tvm.transform.PassContext(config=config):
            analyzer = tvm.sym.Analyzer()
            rv = tvm.tirx.Var("rv", "int32")
            ctx = tvm.sym.ConstraintContext()
            ctx.append(tvm.sym.RangeConstraint(rv, tvm.ir.Range(0, 128)))
            analyzer.sync_constraint_context(ctx)
            projected = rv - rv // 32 % 2 * 32 - rv % 8
            # The equality exhausts the old 10,000-unit resource budget.
            assert analyzer.can_prove_equal(index(projected), index(rv)) == expected


if __name__ == "__main__":
    tilelang.testing.main()
