import tvm_ffi
import tvm_tirx as tvm
from tvm_tirx import ir, tirx
from tvm_tirx.ir import CallSiteLoc, Location, Node, Scriptable, SourceLoc, SourceName
from tvm_tirx.target import Target
from tilelang import _ffi_api


@tvm_ffi.register_object("tl.Fill")
class Fill(Node, Scriptable): ...


@tvm_ffi.register_object("tl.AtomicAdd")
class AtomicAdd(Node, Scriptable): ...


@tvm_ffi.register_object("tl.Copy")
class Copy(Node, Scriptable): ...


@tvm_ffi.register_object("tl.Im2Col")
class Im2ColOp(Node, Scriptable): ...


@tvm_ffi.register_object("tl.GemmWarpPolicy")
class GemmWarpPolicy(Node, Scriptable):
    policy_type: int
    m_warp: int
    n_warp: int

    def compute_warp_partition(self, M: int, N: int, block_size: int, target: Target, gemm_inst: str):
        _ffi_api.GemmWarpPolicyComputeWarpPartition(self, int(M), int(N), int(block_size), target, gemm_inst)
        return self.m_warp, self.n_warp


@tvm_ffi.register_object("tl.GemmSPWarpPolicy")
class GemmSPWarpPolicy(Node, Scriptable):
    policy_type: int
    m_warp: int
    n_warp: int

    def compute_warp_partition(self, M: int, N: int, block_size: int, target: Target, gemm_inst: str):
        _ffi_api.GemmSPWarpPolicyComputeWarpPartition(self, int(M), int(N), int(block_size), target, gemm_inst)
        return self.m_warp, self.n_warp


@tvm_ffi.register_object("tl.FinalizeReducerOp")
class FinalizeReducerOp(Node, Scriptable): ...


@tvm_ffi.register_object("tl.ParallelOp")
class ParallelOp(Node, Scriptable): ...


@tvm_ffi.register_object("tl.ReduceOp")
class ReduceOp(Node, Scriptable): ...


@tvm_ffi.register_object("tl.CumSumOp")
class CumSumOp(Node, Scriptable): ...


@tvm_ffi.register_object("tl.CumMaxOp")
class CumMaxOp(Node, Scriptable): ...


@tvm_ffi.register_object("tl.ReduceType")
class ReduceType(Node, Scriptable): ...


# ---------------------------------------------------------------------------
# Source location helpers
#
# tirx Stmt/TensorVar/Function nodes carry a `loc` field (tvm_tirx.ir.Location)
# that never participates in structural equality/hashing. The functions below
# write SourceLoc entries during script parsing and read them back from
# diagnostics, the LSP analyzer, and visualization tools.
# ---------------------------------------------------------------------------


_span_ffi_cache: dict = {}


def _span_ffi(name: str):
    # `tl.ir.*` names contain a dot and are therefore skipped by
    # `init_ffi_api`; fetch them from the global registry directly. Cache the
    # lookup: the stamping hot path calls this per IR node.
    f = _span_ffi_cache.get(name)
    if f is None:
        f = tvm_ffi.get_global_func(f"tl.ir.{name}")
        _span_ffi_cache[name] = f
    return f


def _extract_source_loc(loc: Location | None) -> SourceLoc | None:
    """Unwrap a Location (possibly a CallSiteLoc) to its innermost SourceLoc."""
    while isinstance(loc, CallSiteLoc):
        loc = loc.callee
    if isinstance(loc, SourceLoc) and loc.source_name is not None:
        return loc
    return None


def make_span(file: str, line: int) -> SourceLoc:
    """Create a SourceLoc covering a whole source line."""
    return SourceLoc(SourceName(file), line, 1, line, 1 << 20)


def set_stmt_span(stmt, span: Location) -> None:
    _span_ffi("SetStmtSpan")(stmt, span)


def get_stmt_span(stmt) -> SourceLoc | None:
    return _extract_source_loc(_span_ffi("GetStmtSpan")(stmt))


def set_buffer_span(buffer, span: Location) -> None:
    _span_ffi("SetBufferSpan")(buffer, span)


def get_buffer_span(buffer) -> SourceLoc | None:
    return _extract_source_loc(_span_ffi("GetBufferSpan")(buffer))


def set_prim_func_span(func, span: Location) -> None:
    _span_ffi("SetPrimFuncSpan")(func, span)


def stamp_stmt_spans(stmt, span: Location | None) -> None:
    """Fill in `loc` on every Stmt in the subtree whose location is UnknownLoc.

    Nodes that already carry a SourceLoc are left untouched. Intended for passes
    that rebuild a user statement into a fresh subtree: stamping the result
    with the original statement's location keeps source-line information alive
    through lowering.
    """
    if span is None:
        return
    _span_ffi("StampSubtreeSpans")(stmt, span)


def get_prim_func_span(func) -> SourceLoc | None:
    return _extract_source_loc(_span_ffi("GetPrimFuncSpan")(func))


def span_to_location(span: Location | None) -> tuple[str, int] | None:
    """Convert a Location to a (file, line) tuple, or None when undefined."""
    sl = _extract_source_loc(span)
    if sl is None:
        return None
    return (sl.source_name.name, sl.start_line)


def span_coverage(func) -> dict:
    """Statistics on source-location injection coverage for a tirx.Function.

    Returns {"stmts": [with_span, total], "buffers": [with_span, total]},
    where buffers cover both TensorVar function parameters and Bind-allocated
    TensorVars (i.e. T.alloc_* sites). New nodes synthesized by passes
    legitimately have no location; this metric is meant for freshly parsed IR.
    """
    stmts = [0, 0]
    buffers = [0, 0]
    seen_buffers: list = []

    def count_buffer(tensor_var):
        if any(tensor_var.same_as(b) for b in seen_buffers):
            return
        seen_buffers.append(tensor_var)
        buffers[1] += 1
        if get_buffer_span(tensor_var) is not None:
            buffers[0] += 1

    def _visit_stmt(node):
        stmts[1] += 1
        if get_stmt_span(node) is not None:
            stmts[0] += 1
        if isinstance(node, ir.Bind) and tirx.is_tensor_var(node.var):
            count_buffer(node.var)

    tvm_ffi.structural_walk(func.body, (ir.Stmt, _visit_stmt))

    for param in func.params:
        if tirx.is_tensor_var(param):
            count_buffer(param)
    return {"stmts": stmts, "buffers": buffers}


@tvm_ffi.register_object("tl.Tcgen05Meta")
class Tcgen05Meta(Node, Scriptable):
    """One tcgen05.ld/st data-movement shape: the per-warp single-issue
    CUTLASS TV atom plus the wrapper's chaining limit."""

    intrinsics_name: str
    max_chunks: int


@tvm_ffi.register_object("tl.Tcgen05CopyPlan")
class Tcgen05CopyPlan(Node, Scriptable):
    """The tiled copy of one TMEM tile built by tl.ExpandTcgen05Layout."""

    num_chunks_each_wg: int
    num_issues: int
    vals_per_issue: int
