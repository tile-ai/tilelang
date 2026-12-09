from tvm_tirx import ir
from tvm_tirx.ir import Expr as PrimExpr, TensorLoad

from tilelang.language.tir.op import call_intrin
from tilelang.utils.language import retrieve_ptr

__all__ = [
    "cluster_arrive_relaxed",
    "cluster_arrive",
    "cluster_wait",
    "cluster_sync",
    "block_rank_in_cluster",
    "clc_try_cancel",
    "clc_try_cancel_multicast",
    "clc_is_canceled",
    "clc_get_first_ctaid_x",
    "clc_get_first_ctaid_y",
    "clc_get_first_ctaid_z",
]


def _to_ptr(value, access_type: str):
    if isinstance(value, TensorLoad):
        return retrieve_ptr(value, access_type=access_type)
    return retrieve_ptr(value, access_type=access_type)


def cluster_arrive_relaxed() -> PrimExpr:
    """Issue barrier.cluster.arrive.relaxed.aligned."""
    return call_intrin("void", ir.Op.get("tl.cluster_arrive_relaxed"))


def cluster_arrive() -> PrimExpr:
    """Issue barrier.cluster.arrive.aligned."""
    return call_intrin("void", ir.Op.get("tl.cluster_arrive"))


def cluster_wait() -> PrimExpr:
    """Issue barrier.cluster.wait.aligned."""
    return call_intrin("void", ir.Op.get("tl.cluster_wait"))


def cluster_sync() -> PrimExpr:
    """Issue cluster barrier arrive + wait (full synchronization)."""
    return call_intrin("void", ir.Op.get("tl.cluster_sync"))


def block_rank_in_cluster() -> PrimExpr:
    """Return the 1-D rank of the calling CTA within its cluster (%%cluster_ctarank)."""
    return call_intrin("int32", ir.Op.get("tl.block_rank_in_cluster"))


def clc_try_cancel(result, mbarrier) -> PrimExpr:
    """Issue a single-CTA cluster launch control query."""
    return call_intrin(
        "void",
        ir.Op.get("tl.clc_try_cancel"),
        _to_ptr(result, "w"),
        _to_ptr(mbarrier, "rw"),
    )


def clc_try_cancel_multicast(result, mbarrier) -> PrimExpr:
    """Issue a cluster-wide multicast cluster launch control query."""
    return call_intrin(
        "void",
        ir.Op.get("tl.clc_try_cancel_multicast"),
        _to_ptr(result, "w"),
        _to_ptr(mbarrier, "rw"),
    )


def clc_is_canceled(result) -> PrimExpr:
    """Return 1 when the CLC query successfully canceled a future launch."""
    return call_intrin(
        "int32",
        ir.Op.get("tl.clc_is_canceled"),
        _to_ptr(result, "r"),
    )


def clc_get_first_ctaid_x(result) -> PrimExpr:
    """Return the x coordinate of the first CTA in a successful CLC response."""
    return call_intrin(
        "uint32",
        ir.Op.get("tl.clc_get_first_ctaid_x"),
        _to_ptr(result, "r"),
    )


def clc_get_first_ctaid_y(result) -> PrimExpr:
    """Return the y coordinate of the first CTA in a successful CLC response."""
    return call_intrin(
        "uint32",
        ir.Op.get("tl.clc_get_first_ctaid_y"),
        _to_ptr(result, "r"),
    )


def clc_get_first_ctaid_z(result) -> PrimExpr:
    """Return the z coordinate of the first CTA in a successful CLC response."""
    return call_intrin(
        "uint32",
        ir.Op.get("tl.clc_get_first_ctaid_z"),
        _to_ptr(result, "r"),
    )
