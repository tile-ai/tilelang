from tvm_tirx import ir

from tilelang.language.tir.op import call_intrin

__all__ = [
    "pdl_trigger",
    "pdl_sync",
]


def pdl_trigger() -> ir.Expr:
    return call_intrin(
        "void",
        ir.Op.get("tl.pdl_trigger"),
    )


def pdl_sync() -> ir.Expr:
    return call_intrin(
        "void",
        ir.Op.get("tl.pdl_sync"),
    )
