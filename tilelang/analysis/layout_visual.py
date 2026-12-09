from __future__ import annotations

from collections.abc import Sequence
import warnings

import tvm_ffi
from tvm_tirx.ir import RegionStmt
from tvm_tirx.tirx import Function
from tvm_tirx.tirx.transform import function_pass

import tilelang.language as T
from tilelang.layout import PartialFragment
from tilelang.tools.plot_layout import plot_layout


def print_fragment_format(layout: T.Fragment) -> None:
    """
    Format fragment layout information into a human-readable string.

    Parameters
    ----------
    layout : T.Fragment
        The fragment layout to format
    """
    if isinstance(layout, T.Fragment):
        input_shape = layout.get_input_shape()
        output_shape = layout.get_output_shape()
        # A reducer partial's replicas are addends awaiting the finalize
        # collective, not equal copies — label them to avoid misreading.
        rep_suffix = " (partials)" if isinstance(layout, PartialFragment) else ""
        lines = [
            f"  Shape: {input_shape} -> {output_shape}",
            f"  Thread: {layout.forward_thread}",
            f"  Index:  {layout.forward_index}",
            f"  Replicate:  {layout.replicate_size}{rep_suffix}",
        ]
        print("\n".join(lines))
    else:
        raise ValueError(f"Expected T.Fragment, but got {type(layout).__name__}")


def _parse_formats(formats: str | Sequence[str] = "") -> list[str]:
    if formats is None:
        parsed: list[str] = []
    elif isinstance(formats, str):
        formats_str = formats.strip()
        if formats_str == "":
            parsed = []
        elif formats_str == "all":
            parsed = ["pdf", "png", "svg"]
        else:
            parsed = [f.strip() for f in formats_str.split(",") if f.strip()]
    else:
        parsed = [str(f).strip() for f in formats if str(f).strip()]
    return [f for f in parsed if f != "txt"]


def LayoutVisual(formats: str | Sequence[str] = ""):
    formats_list = _parse_formats(formats)

    def _emit_layout_map(layout_map):
        for key, layout in layout_map.items():
            if isinstance(layout, T.Fragment):
                print(f"{key} inferred layout:")
                print_fragment_format(layout)
                for fmt in formats_list:
                    input_shape = layout.get_input_shape()
                    if len(input_shape) != 2:
                        warnings.warn(
                            f"Skip plotting {key} layout: input_shape={input_shape} is not 2D.",
                            stacklevel=2,
                        )
                        continue
                    plot_layout(layout, name=f"{key}_layout", formats=fmt)

    def pass_fn(func: Function, mod, ctx):
        if func.attrs is not None and "layout_map" in func.attrs:
            _emit_layout_map(func.attrs["layout_map"])

        def on_region(op: RegionStmt, visitor):
            if op.attrs is not None and "layout_map" in op.attrs:
                _emit_layout_map(op.attrs["layout_map"])
            return visitor.default_visit(op)

        tvm_ffi.structural_visit(func.body, (RegionStmt, on_region))
        return func

    return function_pass(pass_fn, opt_level=0, name="tl.LayoutVisual")
