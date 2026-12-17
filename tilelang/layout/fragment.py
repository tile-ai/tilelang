"""Wrapping Layouts."""

# pylint: disable=invalid-name, unsupported-binary-operation
import tvm_ffi
from tvm_tirx.ir import Expr, Var
from tvm_tirx.tirx import IndexMap
from tilelang import _ffi_api
from tilelang.layout import Layout


@tvm_ffi.register_object("tl.Fragment")
class Fragment(Layout):
    """
    A Fragment layout object that encapsulates iteration variables (forward_vars),
    thread iteration variables (forward_thread), and index transformations
    (forward_index). This class supports replication (replicate_var) and
    index mapping for fine-grained control over multi-dimensional data layouts.
    """

    # Disable the linter warning about not calling super().__init__()
    # because this object is created via TVM's FFI constructor mechanism.
    # pylint: disable=super-init-not-called
    def __init__(self, shape, forward_fn=None, forward_thread_fn=None, replicate=1, forward_index_fn=None):
        """
        Initialize the Fragment with iteration variables and optional thread replication.
        """
        input_size = list(shape)
        forward_vars = [Var(f"i{idx}", "int32") for idx in range(len(input_size))]

        forward_thread = None
        forward_index = None
        replicate_var = Var("rep", "int32") if replicate > 1 else None

        if forward_fn is not None:
            if replicate_var is not None:
                forward_thread, forward_index = forward_fn(*forward_vars, replicate_var)
            else:
                forward_thread, forward_index = forward_fn(*forward_vars)
        else:
            forward_index = forward_index_fn(*forward_vars) if forward_index_fn else None
            if replicate_var is not None:
                forward_thread = forward_thread_fn(*forward_vars, replicate_var)
            else:
                forward_thread = forward_thread_fn(*forward_vars)

        if forward_index is None:
            forward_index = []
        elif isinstance(forward_index, Expr):
            forward_index = [forward_index]
        elif isinstance(forward_index, tuple):
            forward_index = list(forward_index)
        elif not isinstance(forward_index, (list, tvm_ffi.Array)):
            forward_index = [forward_index]

        self.__init_handle_by_constructor__(
            _ffi_api.Fragment,
            input_size,
            forward_vars,
            forward_index,
            forward_thread,
            replicate,
            replicate_var,
        )

    @property
    def thread(self):
        """
        Returns the forward_thread (IterVar) of the Fragment, representing
        the thread dimension or mapping.
        """
        return _ffi_api.Fragment_thread(self)

    def get_thread_size(self):
        """
        Returns the extent (range size) of the thread dimension.
        If the Fragment was replicated over threads, this will reflect
        the number of threads.
        """
        return _ffi_api.Fragment_thread_size(self)

    def repeat(self, repeats, repeat_on_thread: bool = False, lower_dim_first: bool = True) -> "Fragment":
        """
        Returns a new Fragment that repeats the iteration space a given number of times.

        Parameters
        ----------
        repeats : int
            Number of times to repeat.
        repeat_on_thread : bool, optional
            If set, the repeat will happen on the thread dimension.
        lower_dim_first : bool, optional
            If set to True, repeat on lower dimensions first.

        Returns
        -------
        Fragment
            A new Fragment with the repeated iteration space.
        """
        return _ffi_api.Fragment_repeat(self, repeats, repeat_on_thread, lower_dim_first)

    def replicate(self, replicate: int) -> "Fragment":
        """
        Replicate the Fragment across a new thread dimension.

        Parameters
        ----------
        replicate : int
            The replication factor or number of threads.

        Returns
        -------
        Fragment
            A new Fragment with an additional replicate dimension.
        """
        return _ffi_api.Fragment_replicate(self, replicate)

    def condense_rep_var(self) -> "Fragment":
        """
        Condense or fold the replicate variable into the existing iteration space.
        This operation may be used to reduce dimensionality if the replicate variable
        is no longer needed as a separate dimension.

        Returns
        -------
        Fragment
            A new Fragment where the replicate variable is condensed.
        """
        return _ffi_api.Fragment_condense_rep_var(self)

    def map_forward_thread(self, indices: list[Expr]) -> Expr:
        """
        Get the thread mapping expression for a given set of argument indices.

        Parameters
        ----------
        indices : list of PrimExpr
            Indices for which to compute the thread mapping.

        Returns
        -------
        PrimExpr
            The computed thread expression for the provided indices.
        """
        # Retrieve the forward iteration variables
        forward_vars = self.get_forward_vars()
        # The thread dimension (IterVar) is accessed via the `thread` property
        forward_thread = self.thread
        # Construct an IndexMap to map the provided args into the final thread index
        index_map = IndexMap(initial_indices=forward_vars, final_indices=[forward_thread], inverse_index_map=None)
        return index_map.map_indices(indices)

    def __repr__(self):
        """
        String representation of the Fragment for debugging and logging.

        Returns
        -------
        str
            A string showing the thread dimension and the index dimension.
        """
        return self._DebugOutput()
        # return f"Fragment<{self.get_input_shape()}->{self.get_output_shape()}, thread={self.thread}, index={self.index}>"

    def is_equal(self, other: "Fragment") -> bool:
        """
        Check if the current fragment is equal to another fragment.
        """
        return _ffi_api.Fragment_is_equal(self, other)
