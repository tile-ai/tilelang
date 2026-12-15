"""CPU-specific transformation frontends."""

from .. import _ffi_api


def LowerCPUKernelLaunch():
    """Prepare grid markers and per-launch thread counts before MaterializeKernelLaunch."""
    return _ffi_api.LowerCPUKernelLaunch()  # type: ignore


def LowerCPUAtomics(defer_llvm_add=False):
    """Lower scalar-path tl.atomic_*_elem_op intrinsics on CPU targets.

    The pass rewrites scalar atomics into BufferLoad/BufferStore operations
    for the C and LLVM codegens. Eligible relaxed adds on LLVM targets
    lower to tirx.atomic_add. Tile-region atomics are lowered separately by
    the cpu.AtomicAdd/cpu.AtomicReduce implementations inside LowerTileOp.

    Parameters
    ----------
    defer_llvm_add : bool
        Preserve eligible LLVM adds through bounds legalization. A later
        invocation with False (the default) lowers them to tirx.atomic_add.

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass
    """
    return _ffi_api.LowerCPUAtomics(defer_llvm_add)  # type: ignore


def LowerCPUAnyAll():
    """Lower tl.any_of/all_of to serial short-circuit loops on CPU targets."""
    return _ffi_api.LowerCPUAnyAll()  # type: ignore


def MarkCPUAtomics():
    """Mark atomic kernels before LowerTileOp to prevent parallel RMW races."""
    return _ffi_api.MarkCPUAtomics()  # type: ignore


def MaterializeCPUParallelGrid():
    """Convert the annotated CPU grid loop nest to OpenMP parallel loops.

    CPU targets only; runs at the tail of the CPU pipeline (only inserted
    when the ``tl.cpu_parallel`` pass config is enabled). Consumes the
    ``tl.cpu_grid_dim`` annotations added by LowerCPUKernelLaunch,
    converts the grid loops to ForKind::kParallel (all dims on the ``c``
    target for collapse(n); the first non-unit dim on ``llvm``), and sinks
    function-scope allocations whose uses all lie inside the parallel
    region into the parallel loop body for per-worker privacy.

    Returns
    -------
    fpass : tvm.transform.Pass
        The result pass
    """
    return _ffi_api.MaterializeCPUParallelGrid()  # type: ignore
