"""Turn Python classes/methods into TIRx, in both eager and lazy modes.

Two DSL primitives -- ``inline`` (method -> inlined TIRx) and ``meta_class``
(class of JIT-time stateful helpers) -- that behave the same in eager
(``@tilelang.jit``) and lazy (``@T.prim_func``) frontends. See each function's
docstring for the details.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import textwrap
from collections.abc import Callable
from typing import Any, TypeVar

_C = TypeVar("_C", bound=type)


class _InlineMethod:
    """Descriptor that inlines a method through the eager macro builder."""

    def __init__(self, func: Callable) -> None:
        self._func = func
        self._eager = None  # eager macro, built lazily
        self.__name__ = getattr(func, "__name__", "inline")
        self.__doc__ = getattr(func, "__doc__", None)

    def _eager_macro(self):
        if self._eager is None:
            from tilelang.language.eager.builder import macro

            self._eager = macro(self._func)
        return self._eager

    def _dispatch(self, obj: Any, *args: Any, **kwargs: Any):
        from tilelang.language.eager.builder import Builder

        if Builder.current() is not None:
            return self._eager_macro()(obj, *args, **kwargs)
        return self._func(obj, *args, **kwargs)

    def __get__(self, obj: Any, owner: type | None = None):
        if obj is None:
            return self
        return lambda *args, **kwargs: self._dispatch(obj, *args, **kwargs)


def inline(func: Callable) -> _InlineMethod:
    """Decorator: lower a method body to TIRx, inlined at each call site.

    ``self`` is bound automatically. Inside an active TileLang builder
    (``@tilelang.jit`` or ``@T.prim_func``) the method runs through the eager
    macro engine. Inside an inlined method, read scalar state via
    ``self.x[0]`` and write via ``self.x[0] = ...``; the store lowers to
    ``TensorStore``.
    """
    return _InlineMethod(func)


def _emits_store(func: Callable) -> bool:
    """True if ``func`` contains a tensor store (subscript-target assignment).

    A subscript target ``self.x[...] = ...`` (or its augmented form) is how state
    methods lower to ``TensorStore``, so such methods must be inlined. Methods
    without any store only build/return primitive expressions and are kept plain
    Python.
    """
    try:
        src = textwrap.dedent(inspect.getsource(func))
        fn = ast.parse(src).body[0]
        for node in ast.walk(fn):
            targets = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for tgt in targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Subscript):
                        return True
        return False
    except Exception:  # noqa: BLE001 - if we cannot tell, default to inlining
        return True


def _name_buffer(meta_name: str, attr: str, value: Any) -> None:
    """Give a state tensor a readable name ``{meta_name}_{attr}`` in the IR."""
    from tvm_tirx import tirx
    from tvm_tirx.script.ir_builder import IRBuilder

    if not tirx.is_tensor_var(value):
        return
    with contextlib.suppress(Exception):  # naming is best-effort, never fatal
        IRBuilder.name(f"{meta_name}_{attr}", value)


def _install_buffer_naming(cls: type) -> None:
    """Make ``self.<attr> = <tensor>`` auto-name the tensor using ``name``."""
    if cls.__dict__.get("_tl_buffer_naming_installed", False):
        return

    orig_init = cls.__init__
    init_sig = inspect.signature(orig_init)

    def __init__(self, *args, **kwargs):
        meta_name = None
        try:
            bound = init_sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            meta_name = bound.arguments.get("name")
        except TypeError:
            meta_name = None
        object.__setattr__(self, "_meta_name", meta_name)
        orig_init(self, *args, **kwargs)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        meta_name = getattr(self, "_meta_name", None)
        # State tensors live behind underscore attributes (public access goes
        # through properties), so strip leading underscores for the IR name.
        if meta_name and name.lstrip("_"):
            _name_buffer(meta_name, name.lstrip("_"), value)

    cls.__init__ = __init__
    cls.__setattr__ = __setattr__
    cls._tl_buffer_naming_installed = True


def meta_class(cls: _C) -> _C:
    """Class decorator for JIT-time stateful helpers (e.g. tile schedulers)."""
    cls._is_meta_class = True
    _install_buffer_naming(cls)
    for name, attr in list(cls.__dict__.items()):
        if name.startswith("__"):
            continue
        if isinstance(attr, _InlineMethod):
            continue
        if isinstance(attr, (staticmethod, classmethod, property)):
            continue
        if inspect.isfunction(attr) and _emits_store(attr):
            setattr(cls, name, inline(attr))
    return cls
