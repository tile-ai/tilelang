from __future__ import annotations

from tvm_tirx import ir
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass


def ASTPrinter():
    """
    A visitor pass that renders the TileLang AST hierarchy in a visual tree format.

    Comparing with TL script, this printer is more suitable for debugging
    and understanding the internal structure of TIRx, like the class structure of
    each node and their connections.
    """

    def pass_fn(func: Function, mod, ctx) -> Function:
        print(ir.format_tree(func))
        return func

    return function_pass(pass_fn, opt_level=0, name="tl.ASTPrinter")
