"""gfx950 native block-scaled MFMA GEMM lowering."""

from __future__ import annotations

from tilelang import language as T
from tilelang.layout import make_swizzled_layout
from tilelang.rocm.intrinsics.mfma_macro_generator import MatrixCoreScaledIntrinEmitter
from tilelang.rocm.target import target_is_gfx950
from tilelang.tileop.gemm_blockscaled.gemm_blockscaled_base import GemmBlockScaledMixin
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_full_region, is_shared
from tvm import arith, tirx
from tvm.ir import Range
from tvm.target import Target

from .gemm_mfma import GemmMFMA


GEMM_INST_MFMA_BLOCK_SCALED = "rocm.mfma.blockscaled"


class GemmMFMABlockScaled(GemmBlockScaledMixin, GemmMFMA):
    """Lower row-major E8M0 block scaling to gfx950 scaled MFMA.

    Initial contract: shared A/B, fragment FP32 C, 16x16x128 atoms,
    row-major uint8 E8M0 scales, and one scale byte per 32 K elements.
    Each scale region is the physical staged window for the corresponding
    A/B tile; its K minimum locates the first staged scale.  ``sf_k_start``
    is the logical global K coordinate and may be symbolic (e.g. a pipelined
    K-loop); it is only checked for 128 alignment.
    Unsupported targets or representations are rejected rather than falling
    back to an unscaled GEMM.
    """

    @property
    def allow_f8f6f4_mixed_dtypes(self) -> bool:
        return True

    @staticmethod
    def _validate_target(target: Target) -> None:
        if not target_is_gfx950(target):
            raise ValueError("ROCm block-scaled MFMA requires a gfx950 target")

    def _validate_operands(self) -> None:
        if not self.is_gemm_ss():
            raise ValueError("ROCm block-scaled MFMA requires shared-memory A and B operands")
        if not is_full_region(self.CRegion):
            raise ValueError("ROCm block-scaled MFMA requires a full fragment C region")
        if str(self.accum_dtype) != "float32":
            raise ValueError(f"ROCm block-scaled MFMA requires float32 C, got {self.accum_dtype}")
        MatrixCoreScaledIntrinEmitter.format_code(self.a_dtype)
        MatrixCoreScaledIntrinEmitter.format_code(self.b_dtype)
        if self.M % 16 != 0 or self.N % 16 != 0 or self.K % 128 != 0:
            raise ValueError(f"ROCm block-scaled MFMA requires M/N multiples of 16 and K a multiple of 128; got {self.M}x{self.N}x{self.K}")
        if self.k_pack != 1:
            raise ValueError("ROCm block-scaled MFMA requires k_pack=1")
        if self.sf_layout != "rowmajor":
            raise ValueError(f"ROCm block-scaled MFMA supports sf_layout='rowmajor' only, got {self.sf_layout!r}")
        if self.sf_a_granularity_k != 32 or self.sf_b_granularity_k != 32:
            raise ValueError("ROCm block-scaled MFMA requires sf_a_granularity_k=sf_b_granularity_k=32")
        required_scale_cols = self.K // self.sf_a_granularity_k
        analyzer = arith.Analyzer()
        for name, region, rows in (("SFA", self.SFARegion, self.M), ("SFB", self.SFBRegion, self.N)):
            buffer = region.buffer
            if not is_shared(buffer):
                raise ValueError(f"ROCm block-scaled MFMA requires {name} in shared memory")
            if str(buffer.dtype) != "uint8":
                raise ValueError(f"ROCm block-scaled MFMA requires uint8 E8M0 {name}, got {buffer.dtype}")
            if len(region.region) < 2:
                raise ValueError(f"ROCm block-scaled MFMA requires {name}[..., row, k/32]")
            # Leading dimensions (e.g. pipeline stages) must select a single
            # 2D slice; only reject extents provably different from 1.
            if any(analyzer.can_prove(r.extent != 1) for r in region.region[:-2]):
                raise ValueError(f"ROCm block-scaled MFMA requires unit extents in the leading {name} dimensions")
            row_extent = region.region[-2].extent
            if isinstance(row_extent, tirx.IntImm) and int(row_extent) < rows:
                raise ValueError(f"ROCm block-scaled MFMA requires at least {rows} {name} rows")
            k_extent = region.region[-1].extent
            if analyzer.can_prove(k_extent < required_scale_cols):
                raise ValueError(f"ROCm block-scaled MFMA requires at least {required_scale_cols} {name} scale columns")
        if analyzer.can_prove(tirx.floormod(self.sf_k_start, 128) != 0):
            raise ValueError("ROCm block-scaled MFMA requires k_start aligned to 128")

    def _make_emitter(self, target: Target, thread_nums: int, thread_var: tirx.Var | None = None):
        m_warp, n_warp = self.policy.compute_warp_partition(
            self.M,
            self.N,
            thread_nums,
            target,
            GEMM_INST_MFMA_BLOCK_SCALED,
        )
        return MatrixCoreScaledIntrinEmitter(
            a_dtype=self.a_dtype,
            b_dtype=self.b_dtype,
            accum_dtype=self.accum_dtype,
            a_transposed=self.trans_A,
            b_transposed=self.trans_B,
            block_row_warps=m_warp,
            block_col_warps=n_warp,
            warp_row_tiles=int(self.M // m_warp),
            warp_col_tiles=int(self.N // n_warp),
            chunk=self.chunk,
            thread_var=thread_var,
            target=target,
        )

    def infer_layout(self, target: Target, thread_nums: int):
        self._validate_target(target)
        self._validate_operands()
        emitter = self._make_emitter(target, thread_nums)
        return {
            self.A: make_swizzled_layout(self.A),
            self.B: make_swizzled_layout(self.B),
            self.C: emitter.make_mfma_store_layout(self.C),
        }

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_index: tirx.PrimExpr,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        del layout_map, mbar_phase_expr
        self._validate_target(target)
        self._validate_operands()
        emitter = self._make_emitter(target, thread_bounds.extent, thread_var=thread_index)

        warp_rows = emitter.warp_rows
        warp_cols = emitter.warp_cols
        local_size_a = emitter.local_size_a
        local_size_b = emitter.local_size_b
        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion
        C_buf = C_region.buffer
        clear_accum = self.clear_accum

        @T.prim_func
        def _gemm_ss_blockscaled() -> None:
            A_local = T.alloc_local((warp_rows * local_size_a), self.a_dtype)
            B_local = T.alloc_local((warp_cols * local_size_b), self.b_dtype)
            SFA_local = T.alloc_local((warp_rows,), "uint32")
            SFB_local = T.alloc_local((warp_cols,), "uint32")
            if clear_accum:
                T.clear(C_buf)
            for ki in T.unroll(self.K // emitter.micro_size_k, explicit=True):
                emitter.ldmatrix_a(A_local, A_region, ki)
                emitter.ldmatrix_b(B_local, B_region, ki)
                emitter.ldscale(
                    SFA_local,
                    SFB_local,
                    self.SFARegion,
                    self.SFBRegion,
                    ki=ki,
                )
                emitter.mfma_scale(
                    A_local,
                    B_local,
                    C_buf,
                    SFA_local,
                    SFB_local,
                )

        return _Simplify(_gemm_ss_blockscaled, inline_let=True)
