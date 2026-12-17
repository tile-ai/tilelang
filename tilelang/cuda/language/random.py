from tvm_tirx import ir, tirx
import tilelang.language.common as T
from tilelang.language.tir.op import call_intrin

__all__ = ["rng_init", "rng_rand", "rng_rand_float"]


# https://docs.nvidia.com/cuda/curand/device-api-overview.html#device-api-overview
def rng_init(seed, seq=None, off=0, generator="curandStatePhilox4_32_10_t") -> ir.Expr:
    """Initialize CUDA curand random number generator state"""
    assert generator in ["curandStateMRG32k3a_t", "curandStatePhilox4_32_10_t", "curandStateXORWOW_t"]
    seed = tirx.convert(seed)
    if seq is None:
        bx = T.get_block_binding()
        ex = T.get_thread_extent()
        tx = T.get_thread_binding()
        id = tx + bx * ex
        seq = tirx.convert(id)
    else:
        seq = tirx.convert(seq)
    off = tirx.convert(off)
    return call_intrin("void", ir.Op.get("tl.rng_init"), seed, seq, off, generator)


def rng_rand() -> ir.Expr:
    """Generate a 32-bit unsigned random integer"""
    return call_intrin("uint32", ir.Op.get("tl.rng_rand"))


def rng_rand_float(bit=32, dist="uniform") -> ir.Expr:
    """Generate a random float"""
    assert bit in [32, 64]
    assert dist in ["uniform", "normal"]
    return call_intrin("float" + str(bit), ir.Op.get("tl.rng_rand_float"), dist)
