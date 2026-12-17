"""TileLang-specific override for TIR Buffer __getitem__ to provide
user-friendly error messages when the number of indices does not match
the buffer's dimensionality."""

from __future__ import annotations

from tvm import tirx


_original_buffer_getitem = tirx.Buffer.__getitem__


def _patched_buffer_getitem(self, indices):
    if not isinstance(indices, (tuple, list)):
        indices = [indices]
    ndim = len(self.shape)
    if len(indices) != ndim:
        raise IndexError(
            f"Buffer {self.name} is {ndim}-dimensional (shape={self.shape}), "
            f"but {len(indices)} index(es) were provided: {indices}. "
            f"Please provide exactly {ndim} index/indices or slice(s)."
        )
    result = _original_buffer_getitem(self, indices)
    if isinstance(result, tirx.BufferRegion):
        # A fixed index (A[0]) and a length-one slice (A[0:1]) both lower to
        # Range(extent=1), so BufferRegion alone cannot distinguish them. Record
        # which axes originated from a slice so that these two indexing forms
        # can be told apart.
        result._slice_axes = tuple(i for i, index in enumerate(indices) if isinstance(index, slice))
    return result


tirx.Buffer.__getitem__ = _patched_buffer_getitem
