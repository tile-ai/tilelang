"""PTODSL tracing helpers for TileLang PTO SIMT codegen."""

from __future__ import annotations

import ptodsl._scalar as _scalar
from ptodsl import pto
from ptodsl._scalar import _emit_llvm_byte_pointer
from ptodsl._surface_values import VecValue, unwrap_surface_value, wrap_surface_value, resolve_address_access
from ptodsl._types import _DType, _restore_integer_signedness, _signless_integer_type
from ptoas.mlir.dialects import llvm, pto as _pto
from ptoas.mlir.ir import IntegerType


def _vector_lane(value, index):
    raw_index = unwrap_surface_value(pto.const(index, dtype=pto.i32))
    return wrap_surface_value(llvm.ExtractElementOp(unwrap_surface_value(value), raw_index).res)


def shuffle_vec(dtype: _DType, values: list | tuple, indices: list[int] | tuple[int, ...]):
    """Pick lanes by constant index from concatenated scalar/vector inputs."""
    entries = [(value, value.size) if isinstance(value, VecValue) else (value, 1) for value in values]
    picked = []
    for index in indices:
        lane = index
        for value, size in entries:
            if lane < size:
                picked.append(_vector_lane(value, lane) if size > 1 else value)
                break
            lane -= size
        else:
            raise IndexError(f"shuffle_vec index {index} is outside the concatenated inputs")
    if len(picked) == 1:
        return picked[0]
    return vector_from_list(dtype, picked)


def vector_from_list(dtype: _DType, values: list | tuple) -> VecValue:
    """Build a PTODSL builtin vector from scalar values in a Python sequence."""
    values = tuple(values)
    return pto.Vec(dtype, len(values), init=values)


def vector_to_list(value: VecValue) -> list:
    """Extract all lanes of a PTODSL builtin vector into a Python list."""
    return [_vector_lane(value, lane) for lane in range(value.size)]


def store_vector_to_list(dst: list, offset: int, value: VecValue) -> None:
    """Store all lanes of a PTODSL vector into a Python-list local buffer."""
    for lane, scalar in enumerate(vector_to_list(value)):
        dst[offset + lane] = scalar


def vectorize_unary_f32x2(op, value):
    return pto.Vec(
        pto.f32,
        2,
        init=(
            op(_vector_lane(value, 0)),
            op(_vector_lane(value, 1)),
        ),
    )


def vectorize_binary_f32x2(op, lhs, rhs):
    return pto.Vec(
        pto.f32,
        2,
        init=(
            op(_vector_lane(lhs, 0), _vector_lane(rhs, 0)),
            op(_vector_lane(lhs, 1), _vector_lane(rhs, 1)),
        ),
    )


def vectorize_binary_fp8(op, lhs, rhs, dtype):
    """Compute FP8 vectors through the supported packed two-lane conversions."""
    if op not in {"+", "-", "*"}:
        raise ValueError(f"unsupported FP8 binary operation: {op}")
    if lhs.size != rhs.size or lhs.size not in {2, 4, 8}:
        raise ValueError("FP8 binary operands must have equal 2, 4, or 8 lanes")

    def compute_pair(a, b):
        a = pto.cast(a, pto.f32, rounding="r", saturation="nosat")
        b = pto.cast(b, pto.f32, rounding="r", saturation="nosat")
        value = {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b}[op]()
        return pto.cast(value, dtype, rounding="r", saturation="sat")

    if lhs.size == 2:
        return compute_pair(lhs, rhs)

    # FP8 builtin vectors cannot be split with llvm.extractelement. Local
    # storage allows the same bit pattern to be reloaded as supported x2 pairs.
    lhs_local = pto.alloc_buffer((lhs.size,), dtype)
    rhs_local = pto.alloc_buffer((rhs.size,), dtype)
    out_local = pto.alloc_buffer((lhs.size,), dtype)
    pto.store(lhs, lhs_local, 0, contiguous=lhs.size)
    pto.store(rhs, rhs_local, 0, contiguous=rhs.size)
    for offset in range(0, lhs.size, 2):
        a = pto.load(lhs_local, offset, contiguous=2)
        b = pto.load(rhs_local, offset, contiguous=2)
        pto.store(compute_pair(a, b), out_local, offset, contiguous=2)
    return pto.load(out_local, 0, contiguous=lhs.size)


def fp8_byte_load(buffer, index, dtype):
    """Load one FP8 storage byte without materializing an unsupported scalar FP8."""
    address, offset = resolve_address_access(buffer, index)
    pointer = _emit_llvm_byte_pointer(address, offset, dtype.resolve())
    return wrap_surface_value(llvm.LoadOp(IntegerType.get_signless(8), pointer).res)


def fp8_byte_store(value, buffer, index, dtype):
    """Store one FP8 storage byte through its integer representation."""
    address, offset = resolve_address_access(buffer, index)
    pointer = _emit_llvm_byte_pointer(address, offset, dtype.resolve())
    llvm.StoreOp(unwrap_surface_value(value), pointer)


def scalar_binary_fp8(op, lhs, rhs, dtype):
    """Use the packed FP8 conversion primitive for one logical element."""
    if op not in {"+", "-", "*"}:
        raise ValueError(f"unsupported FP8 binary operation: {op}")
    a_local = pto.alloc_buffer((2,), dtype)
    b_local = pto.alloc_buffer((2,), dtype)
    out_local = pto.alloc_buffer((2,), dtype)
    for index in range(2):
        fp8_byte_store(lhs, a_local, index, dtype)
        fp8_byte_store(rhs, b_local, index, dtype)
    a = pto.load(a_local, 0, contiguous=2)
    b = pto.load(b_local, 0, contiguous=2)
    a = pto.cast(a, pto.f32, rounding="r", saturation="nosat")
    b = pto.cast(b, pto.f32, rounding="r", saturation="nosat")
    value = {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b}[op]()
    result = pto.cast(value, dtype, rounding="r", saturation="sat")
    pto.store(result, out_local, 0, contiguous=2)
    return fp8_byte_load(out_local, 0, dtype)


def scalar_div(lhs, rhs):
    return lhs / rhs


def scalar_rsqrt(value):
    return 1.0 / pto.sqrt(value)


_scalar_select = _scalar.select


def _scalar_select_compat(cond, true_val, false_val):
    # PTOAS's select drops the authored signedness of integer operands, which
    # breaks e.g. uint32 allreduce branch merges; restore it.
    authored_type = unwrap_surface_value(true_val).type
    result = _scalar_select(cond, true_val, false_val)
    raw_result = unwrap_surface_value(result)
    if IntegerType.isinstance(authored_type) and _signless_integer_type(authored_type) == raw_result.type:
        result = wrap_surface_value(_restore_integer_signedness(raw_result, authored_type))
    return result


_scalar.select = _scalar_select_compat


def _atomic_signless_ptr(ptr, payload_dtype):
    """Re-author an integer pointer with its signless PTO element type."""
    payload_type = payload_dtype.resolve()
    pointer_type = _pto.PtrType(unwrap_surface_value(ptr).type)
    if pointer_type.element_type == payload_type:
        return ptr
    payload_ptr_type = _pto.PtrType.get(payload_type, memory_space=pointer_type.memory_space)
    return pto.castptr(ptr, payload_ptr_type)


def _atomic_integer_compat(op, ptr, value, logical_dtype, *, l2cache, with_signedness):
    # PTO atomics require signless i32/i64 operands. TileLang carries integer
    # signedness in siXX/uiXX, so convert the operand to the destination width
    # through the signless carrier and restore signedness on the returned old
    # value. The logical dtype defines the atomic's signedness.
    from .common import wrap_const

    resolved_type = logical_dtype.resolve()
    if not IntegerType.isinstance(resolved_type):
        return op(ptr, value, l2cache=l2cache)
    logical_type = IntegerType(resolved_type)
    payload_dtype = {32: pto.i32, 64: pto.i64}[logical_type.width]
    signedness = "unsigned" if logical_type.is_unsigned else "signed"
    converted_value = pto.cast(wrap_const(value, logical_dtype), payload_dtype)
    signless_ptr = _atomic_signless_ptr(ptr, payload_dtype)
    if with_signedness:
        result = op(signless_ptr, converted_value, l2cache=l2cache, signedness=signedness)
    else:
        result = op(signless_ptr, converted_value, l2cache=l2cache)
    return wrap_surface_value(_restore_integer_signedness(unwrap_surface_value(result), logical_type))


def atomic_add(ptr, value, logical_dtype, *, l2cache="nmfv"):
    """Atomically add an integer value through PTO's signless atomic carrier."""
    return _atomic_integer_compat(pto.atomic_add, ptr, value, logical_dtype, l2cache=l2cache, with_signedness=False)


def atomic_max(ptr, value, logical_dtype, *, l2cache="nmfv"):
    """Atomically max an integer value through PTO's signless atomic carrier."""
    return _atomic_integer_compat(pto.atomic_max, ptr, value, logical_dtype, l2cache=l2cache, with_signedness=True)


def atomic_min(ptr, value, logical_dtype, *, l2cache="nmfv"):
    """Atomically min an integer value through PTO's signless atomic carrier."""
    return _atomic_integer_compat(pto.atomic_min, ptr, value, logical_dtype, l2cache=l2cache, with_signedness=True)


def simt_trap() -> None:
    """Trigger a SIMT device trap via a volatile out-of-bounds GM byte store.

    ``pto.trap`` lowers to Bisheng's AICore-only ``@llvm.hivm.TRAP()``
    intrinsic, which segfaults Bisheng when emitted inside an outlined
    ``simt_entry`` function. Mirror AscendC's SIMT ``__trap()`` sequence
    (``*((volatile __gm__ uint8_t *)-1) = 0``) so SIMT assertions compile
    cleanly and fault immediately when reached at runtime.
    """
    gm_ptr_type = llvm.PointerType.get(1)
    bad_addr = llvm.IntToPtrOp(gm_ptr_type, unwrap_surface_value(pto.const(-1, dtype=pto.i64))).res
    zero_i8 = unwrap_surface_value(pto.const(0, dtype=pto.i8))
    llvm.StoreOp(zero_i8, bad_addr, alignment=1, volatile_=True)
