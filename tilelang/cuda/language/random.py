from tvm import tirx
import tilelang.language.common as T

__all__ = ["rng_init", "rng_rand", "rng_rand_float"]


# https://docs.nvidia.com/cuda/curand/device-api-overview.html#device-api-overview
def rng_init(seed, seq=None, off=0, generator="curandStatePhilox4_32_10_t") -> tirx.PrimExpr:
    """Initialize CUDA curand random number generator state

    Parameters
    ----------
    seed : PrimExpr
        Random seed value.
    seq : PrimExpr
        Sequence number for parallel random number generation.
    off : PrimExpr
        Offset number for parallel random number generation.
    generator : StringImm
        Set random generator.
        See https://docs.nvidia.com/cuda/curand/group__DEVICE.html

    Returns
    -------
    call : PrimExpr
        The void ``tl.rng_init`` call. It has no value: the state it initializes
        is implicit and is used by later ``rng_rand`` / ``rng_rand_float`` calls.
    """
    assert generator in ["curandStateMRG32k3a_t", "curandStatePhilox4_32_10_t", "curandStateXORWOW_t"]
    seed = tirx.convert(seed)
    if seq is None:
        # Row-major linear id over every thread and block axis, so threads that
        # differ only in y/z get distinct sequences. Unit axes are skipped, which
        # keeps the previous ``tx + bx * blockDim.x`` for 1-D launches.
        axes = list(zip(T.get_thread_bindings(), T.get_thread_extents()))
        axes += list(zip(T.get_block_bindings(), T.KernelLaunchFrame.Current().grid_extents))
        id, stride = 0, 1
        for index, extent in axes:
            if not (isinstance(extent, (int, tirx.IntImm)) and int(extent) == 1):
                id = id + index * stride
            stride = stride * extent
        seq = tirx.convert(id)
    else:
        seq = tirx.convert(seq)
    off = tirx.convert(off)
    return tirx.call_intrin("void", tirx.op.Op.get("tl.rng_init"), seed, seq, off, generator)


def rng_rand() -> tirx.PrimExpr:
    """Generate a 32-bit unsigned random integer

    Returns
    -------
    random_value : PrimExpr
        A 32-bit unsigned random integer.
    """
    return tirx.call_intrin("uint32", tirx.op.Op.get("tl.rng_rand"))


def rng_rand_float(bit=32, dist="uniform") -> tirx.PrimExpr:
    """Generate a random float

    Parameters
    ----------
    bit : int = [32, 64]
        Bitwidth of random float.
    dist : StringImm = ["uniform", "normal"]
        Random distribution.

    Returns
    -------
    random_value : PrimExpr
        A random float.
    """
    assert bit in [32, 64]
    assert dist in ["uniform", "normal"]
    return tirx.call_intrin("float" + str(bit), tirx.op.Op.get("tl.rng_rand_float"), dist)
