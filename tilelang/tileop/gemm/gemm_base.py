from __future__ import annotations

from dataclasses import dataclass
import tvm_tirx as tvm
from tvm_tirx.target import Target
from tvm_tirx.ir import Expr, Node, Range, TensorLoad, Var
from tvm_tirx import tirx
from tilelang import language as T
from tilelang.utils.language import is_shared, is_fragment, is_tensor_memory
from tilelang.tileop.base import GemmWarpPolicy
from tilelang.language.dtypes import get_tvm_dtype, validate_gemm_ab_dtypes


@dataclass
class GemmBase:
    """Base class for GEMM tile operators.

    Classifies the GEMM variant by the memory scopes of operands A and B
    (SS, SR, RS, TS, RR) and provides common property accessors for the
    underlying ``gemm_node`` IR node.
    """

    gemm_node: Node

    def __post_init__(self) -> None:
        validate_gemm_ab_dtypes(
            self.a_dtype,
            self.b_dtype,
            a_in_tmem=is_tensor_memory(self.A),
            allow_f8f6f4_mixed=self.allow_f8f6f4_mixed_dtypes,
        )

    @property
    def allow_f8f6f4_mixed_dtypes(self) -> bool:
        # TODO(wt): Consider enabling mixed f8f6f4 operands for MMA paths too.
        return False

    def infer_layout(self, target: Target, thread_nums: int):
        raise NotImplementedError("infer_layout is not implemented")

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: Expr,
        mbar_phase_expr: Expr | None = None,
    ):
        raise NotImplementedError("lower is not implemented")

    def is_gemm_ss(self) -> bool:
        """Return True if both A and B are in shared memory (SS variant)."""
        return is_shared(self.A) and is_shared(self.B)

    def is_gemm_sr(self) -> bool:
        """Return True if A is in shared memory and B is in registers (SR variant)."""
        return is_shared(self.A) and is_fragment(self.B)

    def is_gemm_rs(self) -> bool:
        """Return True if A is in registers and B is in shared memory (RS variant)."""
        return is_fragment(self.A) and is_shared(self.B)

    def is_gemm_ts(self) -> bool:
        """Return True if A is in tensor memory and B is in shared memory (TS variant)."""
        return is_tensor_memory(self.A) and is_shared(self.B)

    def is_gemm_rr(self) -> bool:
        """Return True if both A and B are in registers (RR variant)."""
        return is_fragment(self.A) and is_fragment(self.B)

    @property
    def M(self) -> int:
        return getattr(self.gemm_node, "m", None)

    @property
    def N(self) -> int:
        return getattr(self.gemm_node, "n", None)

    @property
    def K(self) -> int:
        return getattr(self.gemm_node, "k", None)

    @property
    def trans_A(self) -> bool:
        return getattr(self.gemm_node, "transA", None)

    @property
    def trans_B(self) -> bool:
        return getattr(self.gemm_node, "transB", None)

    @property
    def a_dtype(self):
        """A operand dtype (resolving Scheme A dtype_tags if present)."""
        dtype_tags = getattr(self.gemm_node, "dtype_tags", None)
        if dtype_tags is not None and self.A in dtype_tags:
            return get_tvm_dtype(dtype_tags[self.A])
        return self.A.dtype

    @property
    def b_dtype(self):
        """B operand dtype (resolving Scheme A dtype_tags if present)."""
        dtype_tags = getattr(self.gemm_node, "dtype_tags", None)
        if dtype_tags is not None and self.B in dtype_tags:
            return get_tvm_dtype(dtype_tags[self.B])
        return self.B.dtype

    @property
    def accum_dtype(self) -> str:
        return self.C.dtype

    @property
    def chunk(self) -> int:
        return self.K

    @property
    def A(self) -> Var:
        return getattr(self.gemm_node, "a", None)

    @property
    def B(self) -> Var:
        return getattr(self.gemm_node, "b", None)

    @property
    def C(self) -> Var:
        return getattr(self.gemm_node, "c", None)

    @property
    def ARegion(self):
        return getattr(self.gemm_node, "aRegion", None)

    @property
    def BRegion(self):
        return getattr(self.gemm_node, "bRegion", None)

    @property
    def CRegion(self):
        return getattr(self.gemm_node, "cRegion", None)

    @property
    def clear_accum(self) -> Expr:
        return getattr(self.gemm_node, "clearAccum", None)

    @property
    def k_pack(self) -> int:
        return getattr(self.gemm_node, "kPack", None)

    @property
    def wg_wait(self) -> int:
        return getattr(self.gemm_node, "wgWait", 0)

    @property
    def is_tcgen05(self) -> bool:
        return getattr(self.gemm_node, "isTcgen05", False)

    @property
    def policy(self) -> GemmWarpPolicy:
        return getattr(self.gemm_node, "policy", None)

    @property
    def mbarptr(self) -> Expr:
        return getattr(self.gemm_node, "mbarPtr", tvm.tirx.const(0, T.uint32))

    @property
    def mbar(self) -> TensorLoad | None:
        return getattr(self.gemm_node, "mbar", None)

    @property
    def C_coords(self):
        coords = getattr(self.gemm_node, "cCoords", None)
        if coords is None or len(coords) == 0:
            zero = tvm.tirx.const(0, T.int32)
            return [zero, zero]
        return [coords[i] for i in range(len(coords))]

    def get_region_base_offsets(self, region):
        """
        Get the base offset (start index) for each dimension from a TensorRegion.

        For example, if region is A_shared[ko % 2, 0:128, 0:64],
        this returns [ko % 2, 0, 0]

        Args:
            region: TensorRegion object

        Returns:
            List of Expr representing the base offset for each dimension
        """
        if region is None:
            return []
        return [r.begin for r in region.region]

    @property
    def A_base_offsets(self):
        """Get base offsets for each dimension of A region"""
        return self.get_region_base_offsets(self.ARegion)

    @property
    def B_base_offsets(self):
        """Get base offsets for each dimension of B region"""
        return self.get_region_base_offsets(self.BRegion)

    @property
    def C_base_offsets(self):
        """Get base offsets for each dimension of C region"""
        return self.get_region_base_offsets(self.CRegion)
