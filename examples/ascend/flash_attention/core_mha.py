"""MHA forward kernel builder for Ascend NPU (Cube + Vector).

Q and O have shape [q_len, D]; K and V have shape [kv_len, D].
The softmax writes compact NZ probabilities directly for the second GEMM.
This implementation uses 128-by-128 score tiles and 128-wide heads.
"""

import math
from dataclasses import dataclass

import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout
from tilelang.ascend.language import simd as S


@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 2


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    return_lse=False,
    split_kv=False,
):
    tiling = tiling or FwdTiling()

    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    ROWS = BR // 2
    VL = 64  # Ascend fp32 SIMD lane count
    D = head_dim
    dtype = "bfloat16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."
    assert BR == BC == 2 * VL
    if isinstance(q_len, int):
        assert q_len > 0 and q_len % BR == 0
    if isinstance(kv_len, int):
        assert kv_len > 0 and kv_len % BC == 0

    # Ascend copies clamp GM tails and zero-pad partial L1 tiles.
    NUM_M_TILES = (q_len + BR - 1) // BR
    NUM_KV_BLOCKS = kv_len // BC
    if num_blocks is None:
        NUM_BLOCKS = NUM_M_TILES
        M_TILES_PER_BLOCK = 1
    else:
        NUM_BLOCKS = num_blocks
        assert NUM_BLOCKS > 0
        if not split_kv and isinstance(q_len, int):
            assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."
        M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."
    )

    assert math.isfinite(scale) and scale > 0
    if split_kv:
        assert num_blocks is not None and not is_cast_out

    # -- shared T.macros (capture the compile-time locals above) -------------

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    prev = S.vld(O_ub[i, c], "NORM")
                    cur = S.vld(O_tmp_ub[i, c], "NORM")
                    updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_query_lanes(
        kv,
        K,
        V,
        K_shared,
        V_shared,
        P_shared,
        k_l0a,
        q_l0b,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
    ):
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared)
        T.copy(K_shared, k_l0a)
        T.gemm(k_l0a, q_l0b, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)

        with T.SimdVF(latency=1000):
            mask = S.pset(32, "PAT_ALL")
            previous_max = S.vld(m_ub[0], "NORM")
            packed_mask = S.pset(16, "PAT_VL64")
            probability_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16")
            maximum = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                maximum[i] = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    score = S.vld(S_ub[j + i, 0], "NORM")
                    maximum[i] = S.vmax(maximum[i], score, mask)
            maximum01 = S.vmax(maximum[0], maximum[1], mask)
            maximum23 = S.vmax(maximum[2], maximum[3], mask)
            scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)
            next_max = S.vmax(previous_max, scaled_max, mask)
            alpha = S.vexpdif(previous_max, next_max, mask)
            S.vsts(m_ub[0], next_max, mask, "NORM_B32")
            S.vsts(alpha_ub[0], alpha, mask, "NORM_B32")
            sums = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                sums[i] = S.vdup(T.float32(0), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    value = S.vmuls(S.vld(S_ub[j + i, 0], "NORM"), T.float32(scale), mask)
                    probability = S.vexpdif(value, next_max, mask)
                    sums[i] = S.vadd(sums[i], probability, mask)
                    cast = S.vcvt(probability, "bfloat16", mask, part=0)
                    packed_bits = S.vpack(T.reinterpret(cast, "uint32x64"), part=0)
                    probability_ptr = S.vsstb(
                        T.reinterpret(packed_bits, "bfloat16x128"),
                        probability_ptr,
                        T.int32(BC + 1 << 16 | 1),
                        packed_mask,
                        update=True,
                    )
            sum01 = S.vadd(sums[0], sums[1], mask)
            sum23 = S.vadd(sums[2], sums[3], mask)
            block_sum = S.vadd(sum01, sum23, mask)
            denominator = S.alloc_var(accum_dtype)
            denominator = S.vld(l_ub[0], "NORM")
            S.vmadd(denominator, alpha, block_sum, mask)
            S.vsts(l_ub[0], denominator, mask, "NORM_B32")

        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared)
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared)
        T.copy(P_shared, pv_a_l0)
        T.copy(V_shared, pv_b_l0)
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(pv_acc_l0c, O_tmp_ub, unit_flag_ctrl=3)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, "PAT_ALL")
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, "PAT_ALL")
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, "PAT_ALL")
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])

    TOTAL_TASKS = NUM_M_TILES * NUM_KV_BLOCKS
    PARTIAL_ROWS = (NUM_M_TILES + NUM_BLOCKS - 1) * BR
    if split_kv:
        PARTIAL_SLOTS = T.ceildiv(T.ceildiv(TOTAL_TASKS, NUM_BLOCKS), NUM_KV_BLOCKS) + 1

    @T.macro
    def forward(Q, K, V, O, LSE):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((BC, D), dtype)
            P_shared = T.alloc_l1((BC, BR), dtype)

            qk_a_l0 = T.alloc_l0a((BC, D), dtype)
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)
            pv_a_l0 = T.alloc_l0a((BC, BR), dtype)
            pv_b_l0 = T.alloc_l0b((BC, D), dtype)
            qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
            pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)

            S_ub = T.alloc_shared((BC, ROWS), accum_dtype)
            P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)
            m_ub = T.alloc_shared((ROWS,), accum_dtype)
            l_ub = T.alloc_shared((ROWS,), accum_dtype)
            alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
            if split_kv or return_lse:
                lse_ub = T.alloc_shared((ROWS,), accum_dtype)
            T.annotate_buffer_versions(
                {
                    K_shared: 2,
                    V_shared: 2,
                    qk_acc_l0c: 2,
                    pv_acc_l0c: 2,
                    S_ub: 2,
                    P_nz_ub: 2,
                    alpha_ub: 3,
                    O_tmp_ub: 2,
                }
            )

            if split_kv:
                flat_begin = bx * TOTAL_TASKS // NUM_BLOCKS
                flat_end = (bx + 1) * TOTAL_TASKS // NUM_BLOCKS
                first_tile = flat_begin // NUM_KV_BLOCKS
                tile_count = PARTIAL_SLOTS
            else:
                first_tile = bx * M_TILES_PER_BLOCK
                tile_count = M_TILES_PER_BLOCK

            for local_mt in T.serial(tile_count):
                mt = first_tile + local_mt
                if split_kv:
                    kv_begin = T.max(flat_begin - mt * NUM_KV_BLOCKS, 0)
                    kv_end = T.min(flat_end - mt * NUM_KV_BLOCKS, NUM_KV_BLOCKS)
                else:
                    kv_begin = 0
                    kv_end = NUM_KV_BLOCKS
                if not split_kv or kv_begin < kv_end:
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])

                    T.copy(Q_shared, qk_b_l0)

                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)

                    for kv in T.Pipelined(
                        kv_end - kv_begin,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_query_lanes(
                            kv_begin + kv,
                            K,
                            V,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                        )

                    out_tile = mt + bx if split_kv else mt
                    if split_kv or return_lse:
                        store_lse(out_tile, LSE, m_ub, l_ub, lse_ub)
                    if is_cast_out:
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(out_tile, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(out_tile, O, O_ub, l_ub)

    if split_kv:

        @T.prim_func
        def partial(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((PARTIAL_ROWS, D), accum_dtype),
            LSE: T.Buffer((PARTIAL_ROWS,), accum_dtype),
        ):
            forward(Q, K, V, O, LSE)

        return partial

    if not return_lse:

        @T.prim_func
        def main(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((q_len, D), out_dtype),
        ):
            forward(Q, K, V, O, O)

        return main

    @T.prim_func
    def main_with_lse(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), out_dtype),
        LSE: T.Buffer((q_len,), accum_dtype),
    ):
        forward(Q, K, V, O, LSE)

    return main_with_lse
