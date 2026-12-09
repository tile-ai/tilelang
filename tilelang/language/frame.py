"""Python-side let-value tracking for flat TIRx Bind statements."""

from __future__ import annotations

from collections import deque
import threading

from tvm_tirx.ir import Expr, TensorRegion, Var


class FrameStack:
    """A stack-like container for managing variable bindings."""

    def __init__(self):
        self._stack = deque()
        self._var_value_map = {}

    def push(self, item):
        self._stack.append(item)
        if hasattr(item, "var") and hasattr(item, "value"):
            self._var_value_map[item.var] = item.value

    def pop(self):
        if self._stack:
            item = self._stack.pop()
            if hasattr(item, "var"):
                self._var_value_map.pop(item.var, None)
            return item
        raise IndexError(f"{self.__class__.__name__} is empty")

    def get_value(self, var):
        return self._var_value_map.get(var)

    def set_value(self, var, value):
        self._var_value_map[var] = value

    def clear_values(self):
        self._var_value_map.clear()

    def has_value(self, var):
        return var in self._var_value_map

    def top(self):
        if self._stack:
            return self._stack[-1]
        raise IndexError(f"{self.__class__.__name__} is empty")

    def __len__(self):
        return len(self._stack)

    def __bool__(self):
        return bool(self._stack)


# Use thread local to store the stack to avoid cross-thread interference.
_local_let = threading.local()


def _get_let_stack() -> FrameStack:
    if not hasattr(_local_let, "let_frame_stack"):
        _local_let.let_frame_stack = FrameStack()
    return _local_let.let_frame_stack


def register_let_value(var: Var, value: Expr | TensorRegion):
    """Record the value behind a flat tirx Bind statement."""
    _get_let_stack().set_value(var, value)


def clear_let_values():
    """Clear all Python-side bindings recorded for the current thread."""
    _get_let_stack().clear_values()


def has_let_value(var: Var) -> bool:
    """Check if a variable has a binding in the current let stack."""
    return _get_let_stack().has_value(var)


def get_let_value(var: Var) -> Expr | TensorRegion | None:
    """Get the value bound to a variable in the current let stack."""
    return _get_let_stack().get_value(var)
