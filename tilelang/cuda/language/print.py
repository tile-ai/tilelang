"""
This module provides macros and utilities for debugging TileLang (tl) programs.
It includes functionality to print variables, print values in buffers, conditionally execute debug prints and assert.
"""

from tvm_tirx import ir, tirx
from typing import Any
from tilelang._typing import BufferLikeType
from tilelang.cuda.debug import device_assert as device_assert
from tilelang.language.kernel import get_thread_bindings
from tilelang.language.common import alloc_shared, copy, macro, serial
from tilelang.language.tir.op import call_extern
from tilelang.language.utils import index_to_coordinates

__all__ = ["device_assert", "print"]


@macro
def print_var(var: ir.Expr, msg: str = "") -> None:
    """Prints the value of a TIRx expression for debugging purposes."""
    call_extern("void", "debug_print_var", msg, var)


@macro
def print_var_with_condition(condition: ir.Expr, var: ir.Expr, msg: str = "") -> None:
    """Conditionally prints a TIRx expression if a given condition is True."""
    if condition:
        call_extern("void", "debug_print_var", msg, var)


@macro
def print_global_buffer_with_condition(condition: ir.Expr, buffer: BufferLikeType, elems: int, msg: str = "") -> ir.Expr:
    """Conditionally prints the values of a flattened TIRx buffer if the condition is True."""
    if condition:
        # Iterate through the buffer elements and print each one.
        for i in serial(elems):
            coords = index_to_coordinates(i, buffer.shape)
            call_extern("void", "debug_print_buffer_value", msg, buffer.name, i, buffer[coords])


@macro
def print_shared_buffer_with_condition(condition: ir.Expr, buffer: BufferLikeType, elems: int, msg: str = "") -> None:
    """Conditionally prints the values of a flattened TIRx buffer if the condition is True."""
    if condition:
        # Iterate through the buffer elements and print each one.
        for i in serial(elems):
            coords = index_to_coordinates(i, buffer.shape)
            call_extern("void", "debug_print_buffer_value", msg, buffer.name, i, buffer[coords])


@macro
def print_fragment_buffer_with_condition(condition: ir.Expr, buffer: BufferLikeType, elems: int, msg: str = "") -> None:
    """Conditionally prints the values of a flattened TIRx buffer if the condition is True."""
    smem = alloc_shared(buffer.shape, buffer.dtype, "shared")
    copy(buffer, smem)
    if condition:
        # Iterate through the buffer elements and print each one.
        for i in serial(elems):
            coords = index_to_coordinates(i, buffer.shape)
            call_extern("void", "debug_print_buffer_value", msg, buffer.name, i, smem[coords])


@macro
def print_msg(msg: str) -> None:
    """Prints a message string."""
    assert isinstance(msg, str), "msg must be a string"
    assert msg != "", "msg must not be empty"
    call_extern("void", "debug_print_msg", msg)


@macro
def print_local_buffer_with_condition(condition: ir.Expr, buffer: BufferLikeType, elems: int, msg: str = "") -> None:
    """Conditionally prints the values of a flattened TIRx buffer if the condition is True."""
    if condition:
        # Iterate through the buffer elements and print each one.
        for i in serial(elems):
            coords = index_to_coordinates(i, buffer.shape)
            call_extern("void", "debug_print_buffer_value", msg, buffer.name, i, buffer[coords])


# NOTE(chaofan): T.print is implemented as a macro, so no return
def print(obj: Any = None, msg: str = "", warp_group_id: int = 0, warp_id: int = 0) -> None:
    """A generic print function that handles both TIRx tensors and primitive expressions."""
    if tirx.is_tensor_var(obj):
        # Buffers must be printed in just one thread to avoid duplicate outputs.
        # Retrieve the thread bindings for thread x, y, and z.
        tx, ty, tz = get_thread_bindings()
        warp_group_size = 128
        warp_size = 32
        main_lane = warp_group_id * warp_group_size + warp_id * warp_size

        # Flatten the buffer for consistent printing. This assumes a 1D flattened buffer.
        buffer = obj
        scope = str(buffer.scope())
        if scope == "local":
            elems = 1
            for dim in buffer.shape:
                elems *= dim
            condition = True
            if not msg:
                msg = f"buffer<{buffer.name}, {buffer.dtype}>"
            print_local_buffer_with_condition(condition, buffer, elems, msg)
        elif scope == "local.fragment":
            elems = 1
            for dim in buffer.shape:
                elems *= dim

            # Ensure only the first thread (tx=0, ty=0, tz=0) executes the print.
            condition = tx == main_lane and ty == 0 and tz == 0
            if not msg:
                msg = f"buffer<{buffer.name}, {buffer.dtype}>"
            print_fragment_buffer_with_condition(condition, buffer, elems, msg)
        elif scope in {"shared", "shared.dyn"}:
            elems = 1
            for dim in buffer.shape:
                elems *= dim

            # Ensure only the first thread (tx=0, ty=0, tz=0) executes the print.
            condition = tx == main_lane and ty == 0 and tz == 0
            if not msg:
                msg = f"buffer<{buffer.name}, {buffer.dtype}>"
            print_shared_buffer_with_condition(condition, buffer, elems, msg)
        elif scope == "global":
            elems = 1
            for dim in buffer.shape:
                elems *= dim
            condition = True
            print_global_buffer_with_condition(condition, buffer, elems, msg)
        else:
            raise ValueError(f"Unsupported buffer scope: {scope}")

    elif isinstance(obj, ir.Expr):
        if not msg:
            msg = f"expr<{obj}>"
        # Directly print primitive expressions.
        print_var(obj, msg)

    elif obj is None:
        print_msg(msg)

    else:
        # Unsupported object type.
        raise ValueError(f"Unexpected type: {type(obj)}. Supported types are TensorVar, ir.Expr, and None.")
