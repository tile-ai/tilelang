"""Fused single-MixedKernel FlashMLA sparse attention backward for Ascend 950.

Fuses preprocess (O*dO -> Delta, LSE_tot, dSink), main 5-GEMM backward loop
(dQ + atomic FP32 dKV_accum), hardware full-core SyncAll barrier, and Phase 3
FP32->BF16 dKV conversion into one MixedKernel (BLOCK_N=64, H=64, D=512).

Key optimizations:
  - L2 residency policy: streaming Q/dO/O/Indices=NOTALLOC_KEEP, dQ/dKV=NOTALLOC_PW,
    KV gather=NORMAL_PERS, dKV_accum atomic-add=WBH_RED (G=1, 8 MiB at nk=4096),
    Phase 3 dKV_accum load=NOTALLOC_DROP.
  - Semi-manual MTE2<->MTE1 sync via T.assume_no_conflict(q_l1/do_l1) + 5 explicit
    flags: manual job&1 double buffering loads Q/dO once per query at k_pref.
  - Pair gather2 (KV) and scatter2 (dKV) via T.StridedTensor burst<=2.
  - Independent 8 KiB dq_final UB + hoisted dQ drain before dKV atomic-add.
"""

import tilelang.ascend.language as T
from tilelang.layout import (
    make_ascend_compact_nz_layout,
    make_ascend_l0c_layout,
    make_ascend_major_k_layout,
    make_ascend_major_mn_layout,
)


def sparse_attention_bwd(
    nq,
    nk,
    topk,
    *,
    scale=512 ** (-0.5),
    sink=True,
    num_groups=1,
    atomic_l2_mode="WBH_RED",
    q_strides=None,
    index_stride=None,
    core_count=36,
):
    """Fused single-MixedKernel FlashMLA backward."""
    if nq <= 0 or nk <= 0 or topk <= 0 or topk % 64:
        raise ValueError("nq/nk must be positive and topk a positive multiple of 64")
    if core_count <= 0 or num_groups <= 0:
        raise ValueError("core_count and num_groups must be positive integers")

    q_strides = q_strides or (64 * 512, 512, 1)
    index_stride = index_stride or topk
    nb = topk // 64
    n_chunks = 2 if nb >= 2 else 1
    num_blocks = core_count
    valid_limit = T.uint32(nk)
    num_aiv = core_count * 2

    @T.prim_func
    def main(
        Q: T.StridedTensor((nq, 64, 512), q_strides, "bfloat16"),
        KV: T.Tensor((nk, 512), "bfloat16"),
        O: T.Tensor((nq, 64, 512), "bfloat16"),
        dO: T.Tensor((nq, 64, 512), "bfloat16"),
        Indices: T.StridedTensor((nq, topk), (index_stride, 1), "int32"),
        LSE: T.Tensor((nq, 64), "float32"),
        Sink: T.Tensor((64,), "float32"),
        Delta: T.Tensor((nq, 64), "float32"),
        LSE_tot: T.Tensor((nq, 64), "float32"),
        dQ: T.Tensor((nq, 64, 512), "bfloat16"),
        dKV_accum: T.Tensor((num_groups * nk, 512), "float32"),
        dKV: T.Tensor((nk, 512), "bfloat16"),
        dSink: T.Tensor((64,), "float32"),
    ):
        with T.MixedKernel(num_blocks) as (bx, sid):
            q_l1 = T.alloc_l1((2, 64, 512), "bfloat16")
            do_l1 = T.alloc_l1((2, 64, 512), "bfloat16")
            kv_l1_0 = T.alloc_l1((32, 512), "bfloat16")
            kv_l1_1 = T.alloc_l1((32, 512), "bfloat16")
            pds_l1 = T.alloc_l1((2, 64, 64), "bfloat16")
            sync_l1 = T.alloc_l1((2, 16, 16), "bfloat16")

            aq_q = T.alloc_l0a((64, 128), "bfloat16")
            aq_do = T.alloc_l0a((64, 128), "bfloat16")
            ap = T.alloc_l0a((64, 64), "bfloat16")
            ads = T.alloc_l0a((64, 64), "bfloat16")
            ads_t = T.alloc_l0a((64, 64), "bfloat16")
            bq = T.alloc_l0b((64, 128), "bfloat16")
            bv_do = T.alloc_l0b((64, 128), "bfloat16")
            bv_q = T.alloc_l0b((64, 128), "bfloat16")

            cdq = T.alloc_l0c((4, 64, 128), "float32")
            cs = T.alloc_l0c((64, 64), "float32")
            cdp = T.alloc_l0c((64, 64), "float32")
            cdkv = T.alloc_l0c((64, 128), "float32")

            kv_ub = T.alloc_shared((32, 512), "bfloat16")
            nz_ub = T.alloc_shared((33, 512), "bfloat16")
            s_ub = T.alloc_shared((32, 64), "float32")
            dp_ub = T.alloc_shared((32, 64), "float32")
            p_ub = T.alloc_shared((32, 64), "bfloat16")
            ds_ub = T.alloc_shared((32, 64), "bfloat16")
            dkv_full = T.alloc_shared((32, 512), "float32")
            dq_ub = T.alloc_shared((32, 128), "float32")
            dq_final = T.alloc_shared((32, 128), "bfloat16")
            lse_ub = T.alloc_shared((32,), "float32")
            delta_ub = T.alloc_shared((32,), "float32")
            lse_next_ub = T.alloc_shared((32,), "float32")
            delta_next_ub = T.alloc_shared((32,), "float32")
            lse_rep = T.alloc_shared((64,), "float32")
            delta_rep = T.alloc_shared((64,), "float32")
            idx_ub = T.alloc_shared((64,), "int32")
            smaller = T.alloc_shared((32,), "uint32")
            larger = T.alloc_shared((32,), "uint32")
            sink_ub = T.alloc_shared((64,), "float32")
            dsink_ub = T.alloc_shared((64,), "float32")
            # Views for Phase 3 postprocess (reusing single-version ND buffers, 0 extra UB)
            tmp_fp32_ub = T.view(kv_ub, shape=(16, 512), dtype="float32")
            out_bf16_ub = T.view(dq_ub, shape=(16, 512), dtype="bfloat16")

            T.annotate_buffer_addresses(
                {
                    q_l1: 0,
                    do_l1: 131072,
                    kv_l1_0: 262144,
                    kv_l1_1: 360448,
                    pds_l1: 458752,
                    sync_l1: 491520,
                }
            )
            T.annotate_layout(
                {
                    q_l1: make_ascend_major_k_layout(q_l1),
                    do_l1: make_ascend_major_k_layout(do_l1),
                    kv_l1_0: make_ascend_major_k_layout(kv_l1_0),
                    kv_l1_1: make_ascend_major_k_layout(kv_l1_1),
                    pds_l1: make_ascend_major_k_layout(pds_l1),
                    sync_l1: make_ascend_major_k_layout(sync_l1),
                    aq_q: make_ascend_major_k_layout(aq_q),
                    aq_do: make_ascend_major_k_layout(aq_do),
                    ap: make_ascend_major_k_layout(ap),
                    ads: make_ascend_major_k_layout(ads),
                    ads_t: make_ascend_major_k_layout(ads_t),
                    bq: make_ascend_major_k_layout(bq),
                    bv_do: make_ascend_major_mn_layout(bv_do),
                    bv_q: make_ascend_major_mn_layout(bv_q),
                    nz_ub: make_ascend_compact_nz_layout(nz_ub),
                    s_ub: make_ascend_l0c_layout(s_ub),
                    dp_ub: make_ascend_l0c_layout(dp_ub),
                    p_ub: make_ascend_compact_nz_layout(p_ub),
                    ds_ub: make_ascend_compact_nz_layout(ds_ub),
                }
            )
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    do_l1: 1,
                    kv_l1_0: 3,
                    kv_l1_1: 3,
                    pds_l1: 2,
                    sync_l1: 1,
                    aq_q: 1,
                    aq_do: 1,
                    ap: 1,
                    ads: 1,
                    ads_t: 1,
                    bq: 2,
                    bv_do: 1,
                    bv_q: 1,
                    cs: 1,
                    cdp: 1,
                    cdq: 1,
                    cdkv: 2,
                    kv_ub: 1,
                    nz_ub: 1,
                    s_ub: 1,
                    dp_ub: 1,
                    p_ub: 1,
                    ds_ub: 1,
                    dkv_full: 2,
                    dq_ub: 1,
                    dq_final: 1,
                    lse_ub: 1,
                    delta_ub: 1,
                    lse_next_ub: 1,
                    delta_next_ub: 1,
                    lse_rep: 2,
                    delta_rep: 2,
                    idx_ub: 1,
                    smaller: 4,
                    larger: 4,
                    sink_ub: 1,
                    dsink_ub: 1,
                }
            )

            # ---- Fused Main Pipeline with On-the-fly Stage 0 Preprocess (k == 0) ----
            if bx < nq:
                if sink:
                    T.copy(Sink[sid * 32 : sid * 32 + 32], sink_ub[:32])
                    with T.SimdVF():
                        T.fill(dsink_ub, 0.0)

                # Preload job=0 (qidx=bx) Q/dO into slot 0 + manual MTE2->MTE1 flag 6
                with T.Task():
                    T.copy(Q[bx, :, :], q_l1[0, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    T.copy(dO[bx, :, :], do_l1[0, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    T.ascend_set_flag("MTE2_MTE1", 6)
                # Precompute job=0 (qidx=bx) Delta/LSE_tot/dSink before main pipeline
                T.copy(LSE[bx, sid * 32 : sid * 32 + 32], lse_ub[:])
                for half in T.Serial(2):
                    row_off = sid * 32 + half * 16
                    T.copy(O[bx, row_off : row_off + 16, :], kv_ub[:16, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    T.copy(dO[bx, row_off : row_off + 16, :], kv_ub[16:, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    with T.SimdVF():
                        mask32 = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        for r in range(16):
                            acc = T.alloc_var("float32x64", init=T.simd.vdup(0.0, "float32"))
                            for c in T.unroll(4):
                                o_v = T.simd.vld(kv_ub[r, c * 128], "NORM")
                                do_v = T.simd.vld(kv_ub[16 + r, c * 128], "NORM")
                                o0 = T.simd.vcvt(o_v, "float32", part=0)
                                o1 = T.simd.vcvt(o_v, "float32", part=1)
                                do0 = T.simd.vcvt(do_v, "float32", part=0)
                                do1 = T.simd.vcvt(do_v, "float32", part=1)
                                prod = T.simd.vadd(T.simd.vmul(o0, do0, mask32), T.simd.vmul(o1, do1, mask32), mask32)
                                acc = T.simd.vadd(acc, prod, mask32)
                            row_sum = T.simd.vcadd(acc, mask32)
                            T.simd.vsts(delta_ub[half * 16 + r], row_sum, one, "ONEPT_B32")
                with T.SimdVF():
                    mask32 = T.simd.pset(32, "PAT_VL32")
                    zero = T.simd.vdup(0.0, "float32")
                    l_v = T.simd.vld(lse_ub[0])
                    d_v = T.simd.vld(delta_ub[0])
                    if sink:
                        s_v = T.simd.vld(sink_ub[0])
                        ds_v = T.simd.vld(dsink_ub[0])
                        l_inv = T.simd.vcmps(l_v, T.float32(1e30), mask32, op="gt")
                        s_hi = T.simd.vcmps(s_v, T.float32(1e30), mask32, op="gt")
                        s_lo = T.simd.vcmps(s_v, T.float32(-1e30), mask32, op="lt")
                        l_safe = T.simd.vsel(zero, l_v, l_inv)
                        s_safe = T.simd.vsel(zero, s_v, s_hi)
                        s_safe = T.simd.vsel(zero, s_safe, s_lo)
                        m = T.simd.vmax(l_safe, s_safe, mask32)
                        ex = T.simd.vadd(T.simd.vexpdif(l_safe, m, mask32), T.simd.vexpdif(s_safe, m, mask32), mask32)
                        lt_fin = T.simd.vadd(m, T.simd.vln(ex, mask32), mask32)
                        contrib = T.simd.vmul(T.simd.vexpdif(s_safe, lt_fin, mask32), d_v, mask32)
                        lt = T.simd.vsel(l_v, lt_fin, s_lo)
                        lt = T.simd.vsel(s_v, lt, s_hi)
                        lt = T.simd.vsel(l_v, lt, l_inv)
                        contrib = T.simd.vsel(zero, contrib, s_lo)
                        contrib = T.simd.vsel(zero, contrib, s_hi)
                        contrib = T.simd.vsel(zero, contrib, l_inv)
                        T.simd.vsts(lse_ub[0], lt, mask32, extent=32)
                        T.simd.vsts(dsink_ub[0], T.simd.vsub(ds_v, contrib, mask32), mask32, extent=32)
                    else:
                        T.simd.vsts(lse_ub[0], l_v, mask32, extent=32)

                n_qjobs = T.ceildiv(nq - bx, num_blocks)
                gid = bx % num_groups
                g_row_base = gid * nk
                n_steps = n_qjobs * nb
                for step in T.Pipelined(n_steps, num_stages=3, annotations={"enable_offset": True}):
                    job = step // nb
                    k = step % nb
                    qidx = bx + job * num_blocks

                    with T.Stage(0):
                        # Amortized prefetch/precompute of next Query (job + 1) O*dO (always <=16 rows/copy so kv_ub[:32] never overflows)
                        if k < n_chunks and job + 1 < n_qjobs:
                            next_qidx = qidx + num_blocks
                            if nb >= 2:
                                row_off = sid * 32 + k * 16
                                T.copy(O[next_qidx, row_off : row_off + 16, :], kv_ub[:16, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                T.copy(dO[next_qidx, row_off : row_off + 16, :], kv_ub[16:, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                with T.SimdVF():
                                    mask32 = T.simd.pset(32)
                                    one = T.simd.pset(32, "PAT_VL1")
                                    for r in range(16):
                                        acc = T.alloc_var("float32x64", init=T.simd.vdup(0.0, "float32"))
                                        for c in T.unroll(4):
                                            o_v = T.simd.vld(kv_ub[r, c * 128], "NORM")
                                            do_v = T.simd.vld(kv_ub[16 + r, c * 128], "NORM")
                                            o0 = T.simd.vcvt(o_v, "float32", part=0)
                                            o1 = T.simd.vcvt(o_v, "float32", part=1)
                                            do0 = T.simd.vcvt(do_v, "float32", part=0)
                                            do1 = T.simd.vcvt(do_v, "float32", part=1)
                                            prod = T.simd.vadd(T.simd.vmul(o0, do0, mask32), T.simd.vmul(o1, do1, mask32), mask32)
                                            acc = T.simd.vadd(acc, prod, mask32)
                                        row_sum = T.simd.vcadd(acc, mask32)
                                        T.simd.vsts(delta_next_ub[k * 16 + r], row_sum, one, "ONEPT_B32")
                            else:
                                for half in T.Serial(2):
                                    row_off = sid * 32 + half * 16
                                    T.copy(O[next_qidx, row_off : row_off + 16, :], kv_ub[:16, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                    T.copy(dO[next_qidx, row_off : row_off + 16, :], kv_ub[16:, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                    with T.SimdVF():
                                        mask32 = T.simd.pset(32)
                                        one = T.simd.pset(32, "PAT_VL1")
                                        for r in range(16):
                                            acc = T.alloc_var("float32x64", init=T.simd.vdup(0.0, "float32"))
                                            for c in T.unroll(4):
                                                o_v = T.simd.vld(kv_ub[r, c * 128], "NORM")
                                                do_v = T.simd.vld(kv_ub[16 + r, c * 128], "NORM")
                                                o0 = T.simd.vcvt(o_v, "float32", part=0)
                                                o1 = T.simd.vcvt(o_v, "float32", part=1)
                                                do0 = T.simd.vcvt(do_v, "float32", part=0)
                                                do1 = T.simd.vcvt(do_v, "float32", part=1)
                                                prod = T.simd.vadd(T.simd.vmul(o0, do0, mask32), T.simd.vmul(o1, do1, mask32), mask32)
                                                acc = T.simd.vadd(acc, prod, mask32)
                                            row_sum = T.simd.vcadd(acc, mask32)
                                            T.simd.vsts(delta_next_ub[half * 16 + r], row_sum, one, "ONEPT_B32")

                        T.copy(Indices[qidx, k * 64 : (k + 1) * 64], idx_ub, l2_cache_ctrl="NOTALLOC_KEEP")
                        with T.SimdVF():
                            mask32 = T.simd.pset(32)
                            l_v = T.simd.vld(lse_ub[0])
                            d_v = T.simd.vld(delta_ub[0])
                            l_rep, _ig0 = T.simd.vintlv(l_v, l_v)
                            d_rep, _ig1 = T.simd.vintlv(d_v, d_v)
                            T.simd.vsts(lse_rep[0], l_rep, mask32)
                            T.simd.vsts(delta_rep[0], d_rep, mask32)
                            pairs32 = T.simd.pset(32, "PAT_VL32")
                            x = T.reinterpret("uint32x64", T.simd.vld(idx_ub[0]))
                            even, odd = T.simd.vdintlv(x, x)
                            lo = T.simd.vmins(T.simd.vmin(even, odd), valid_limit)
                            hi = T.simd.vmax(even, odd)
                            T.simd.vsts(smaller[0], lo, pairs32, extent=32)
                            T.simd.vsts(larger[0], hi, pairs32, extent=32)
                        if k == nb - 1 and job + 1 < n_qjobs:
                            next_qidx = qidx + num_blocks
                            T.copy(LSE[next_qidx, sid * 32 : sid * 32 + 32], lse_next_ub[:])
                            with T.SimdVF():
                                mask32 = T.simd.pset(32, "PAT_VL32")
                                zero = T.simd.vdup(0.0, "float32")
                                l_v = T.simd.vld(lse_next_ub[0])
                                d_v = T.simd.vld(delta_next_ub[0])
                                if sink:
                                    s_v = T.simd.vld(sink_ub[0])
                                    ds_v = T.simd.vld(dsink_ub[0])
                                    l_inv = T.simd.vcmps(l_v, T.float32(1e30), mask32, op="gt")
                                    s_hi = T.simd.vcmps(s_v, T.float32(1e30), mask32, op="gt")
                                    s_lo = T.simd.vcmps(s_v, T.float32(-1e30), mask32, op="lt")
                                    l_safe = T.simd.vsel(zero, l_v, l_inv)
                                    s_safe = T.simd.vsel(zero, s_v, s_hi)
                                    s_safe = T.simd.vsel(zero, s_safe, s_lo)
                                    m = T.simd.vmax(l_safe, s_safe, mask32)
                                    ex = T.simd.vadd(T.simd.vexpdif(l_safe, m, mask32), T.simd.vexpdif(s_safe, m, mask32), mask32)
                                    lt_fin = T.simd.vadd(m, T.simd.vln(ex, mask32), mask32)
                                    contrib = T.simd.vmul(T.simd.vexpdif(s_safe, lt_fin, mask32), d_v, mask32)
                                    lt = T.simd.vsel(l_v, lt_fin, s_lo)
                                    lt = T.simd.vsel(s_v, lt, s_hi)
                                    lt = T.simd.vsel(l_v, lt, l_inv)
                                    contrib = T.simd.vsel(zero, contrib, s_lo)
                                    contrib = T.simd.vsel(zero, contrib, s_hi)
                                    contrib = T.simd.vsel(zero, contrib, l_inv)
                                    T.simd.vsts(lse_ub[0], lt, mask32, extent=32)
                                    T.simd.vsts(dsink_ub[0], T.simd.vsub(ds_v, contrib, mask32), mask32, extent=32)
                                else:
                                    T.simd.vsts(lse_ub[0], l_v, mask32, extent=32)
                                T.simd.vsts(delta_ub[0], d_v, mask32, extent=32)

                        for i in T.unroll(16):
                            lo = smaller[sid * 16 + i]
                            hi = larger[sid * 16 + i]
                            second = T.if_then_else(hi < valid_limit, hi, lo)
                            n_burst = T.alloc_var("int32", init=T.if_then_else(lo < valid_limit, 2, 0))
                            safe_lo = T.if_then_else(n_burst == 0, T.uint32(0), lo)
                            stride = T.alloc_var("int64", init=T.Cast("int64", second - lo))
                            main_pairs = T.StridedTensor(
                                (nk, 2, 512), (512, stride * 512, 1), "bfloat16", data=KV.data
                            )
                            for _ in T.Serial(1):
                                T.assume(n_burst > 0)
                                T.assume(n_burst == 0 or safe_lo < main_pairs.shape[0])
                                T.copy(main_pairs[safe_lo, :n_burst, :], kv_ub[i * 2 : i * 2 + n_burst, :], l2_cache_ctrl="NORMAL_PERS")
                        with T.SimdVF():
                            nd_mask = T.simd.pset(16)
                            src_ptr = T.simd.make_ubuf_ptr(
                                T.access_ptr(kv_ub[0, 0], "r", extent=16384), "bfloat16"
                            )
                            dst0 = T.simd.make_ubuf_ptr(
                                T.access_ptr(nz_ub[0, 0], "w", extent=16896), "bfloat16"
                            )
                            dst1 = T.simd.make_ubuf_ptr(
                                T.access_ptr(nz_ub[0, 128], "w", extent=12672), "bfloat16"
                            )
                            for _col in T.unroll(2, unroll_factor=1):
                                for row in T.unroll(32):
                                    x0, src_ptr = T.simd.vld(src_ptr, post_inc=128)
                                    x1, src_ptr = T.simd.vld(
                                        src_ptr, post_inc=T.if_then_else(row == 31, -15744, 384)
                                    )
                                    config = (33 << 16) | T.if_then_else(row == 31, 497, 1)
                                    dst0 = T.simd.vsstb(x0, dst0, config, nd_mask, update=True)
                                    dst1 = T.simd.vsstb(x1, dst1, config, nd_mask, update=True)

                        if sid == 0:
                            T.copy(nz_ub[:32, :], kv_l1_0)
                        else:
                            T.copy(nz_ub[:32, :], kv_l1_1)

                    with T.Stage(1):
                        T.assume_no_conflict(q_l1)
                        T.assume_no_conflict(do_l1)
                        if k == 0:
                            T.ascend_wait_flag("MTE2_MTE1", 6 + (job & 1))

                        T.set_mmad_direction("m")
                        for d in T.Pipelined(4, num_stages=2):
                            with T.Task():
                                T.copy(kv_l1_0[:, d * 128 : (d + 1) * 128], bq[:32, :], l0_pitch=4)
                                T.copy(kv_l1_1[:, d * 128 : (d + 1) * 128], bq[32:, :], l0_pitch=4)
                            T.copy(q_l1[job & 1, :, d * 128 : (d + 1) * 128], aq_q)
                            T.gemm(
                                aq_q,
                                bq,
                                cs,
                                transpose_B=True,
                                clear_accum=d == 0,
                                unit_flag_ctrl=T.if_then_else(d == 3, 3, 2),
                            )
                            T.copy(do_l1[job & 1, :, d * 128 : (d + 1) * 128], aq_do)
                            T.gemm(
                                aq_do,
                                bq,
                                cdp,
                                transpose_B=True,
                                clear_accum=d == 0,
                                unit_flag_ctrl=T.if_then_else(d == 3, 3, 2),
                            )
                        T.dual_copy(cs, s_ub, unit_flag_ctrl=3)
                        T.dual_copy(cdp, dp_ub, unit_flag_ctrl=3)
                        k_pref = 5 if nb >= 6 else (nb - 1)
                        if k == k_pref and job + 1 < n_qjobs:
                            with T.Task():
                                if job >= 1:
                                    T.ascend_wait_flag("MTE1_MTE2", 6 + ((job + 1) & 1))
                                T.copy(Q[qidx + num_blocks, :, :], q_l1[(job + 1) & 1, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                T.copy(dO[qidx + num_blocks, :, :], do_l1[(job + 1) & 1, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                T.ascend_set_flag("MTE2_MTE1", 6 + ((job + 1) & 1))

                        with T.SimdVF():
                            full = T.simd.pset(32)
                            masks = T.alloc_local((4,), "boolx256")
                            for col in T.unroll(4):
                                lo = T.simd.vld(T.access_ptr(smaller[col * 8], "r", extent=8), "BLK")
                                hi = T.simd.vld(T.access_ptr(larger[col * 8], "r", extent=8), "BLK")
                                paired, _ig = T.simd.vintlv(lo, hi)
                                masks[col] = T.simd.vcmps(paired, valid_limit, op="lt")

                            for r in T.unroll(4, unroll_factor=1):
                                l_row = T.alloc_local((2,), "float32x64")
                                d_row = T.alloc_local((2,), "float32x64")
                                row_valid = T.alloc_local((2,), "boolx256")
                                p_packed = T.alloc_local((2, 2), "bfloat16x128")
                                ds_packed = T.alloc_local((2, 2), "bfloat16x128")
                                for rr in T.unroll(2):
                                    l_row[rr] = T.simd.vld(lse_rep[r * 16 + rr * 8], "E2B_B32")
                                    d_row[rr] = T.simd.vld(delta_rep[r * 16 + rr * 8], "E2B_B32")
                                    row_valid[rr] = T.simd.vcmps(l_row[rr], T.float32(1e30), full, op="lt")
                                for pair in T.unroll(2):
                                    for cc in T.unroll(2):
                                        for rr in T.unroll(2):
                                            vmask = T.simd.pand(masks[pair * 2 + cc], row_valid[rr], full)
                                            s_x = T.simd.vld(s_ub[r * 8 + rr * 4, (pair * 2 + cc) * 16])
                                            dp_x = T.simd.vld(dp_ub[r * 8 + rr * 4, (pair * 2 + cc) * 16])
                                            prob = T.simd.vexpdif(
                                                T.simd.vmuls(s_x, T.float32(scale), full), l_row[rr], vmask
                                            )
                                            ds_val = T.simd.vmuls(
                                                T.simd.vmul(prob, T.simd.vsub(dp_x, d_row[rr], full), vmask),
                                                T.float32(scale),
                                                vmask,
                                            )
                                            if cc == 0:
                                                p_packed[rr, cc] = T.simd.vcvt(prob, "bfloat16", full, part=0)
                                                ds_packed[rr, cc] = T.simd.vcvt(ds_val, "bfloat16", full, part=0)
                                            else:
                                                p_packed[rr, cc] = T.simd.vcvt(prob, "bfloat16", full, part=1)
                                                ds_packed[rr, cc] = T.simd.vcvt(ds_val, "bfloat16", full, part=1)
                                    pm0 = T.simd.vadd(p_packed[0, 0], p_packed[0, 1])
                                    pm1 = T.simd.vadd(p_packed[1, 0], p_packed[1, 1])
                                    pcol0, pcol1 = T.simd.vdintlv(pm0, pm1)
                                    T.simd.vsts(p_ub[r * 8, pair * 32], pcol0)
                                    T.simd.vsts(p_ub[r * 8, pair * 32 + 16], pcol1)

                                    dm0 = T.simd.vadd(ds_packed[0, 0], ds_packed[0, 1])
                                    dm1 = T.simd.vadd(ds_packed[1, 0], ds_packed[1, 1])
                                    dcol0, dcol1 = T.simd.vdintlv(dm0, dm1)
                                    T.simd.vsts(ds_ub[r * 8, pair * 32], dcol0)
                                    T.simd.vsts(ds_ub[r * 8, pair * 32 + 16], dcol1)

                        T.copy(p_ub, pds_l1[0, sid * 32 : sid * 32 + 32, :])
                        T.copy(ds_ub, pds_l1[1, sid * 32 : sid * 32 + 32, :])
                    with T.Stage(2):
                        T.set_mmad_direction("n")
                        T.copy(pds_l1[0, :, :], ap, transpose=True)
                        T.copy(pds_l1[1, :, :], ads_t, transpose=True)
                        for d in T.Pipelined(4, num_stages=2):
                            T.copy(do_l1[job & 1, :, d * 128 : (d + 1) * 128], bv_do)
                            T.gemm(ap, bv_do, cdkv, clear_accum=True, unit_flag_ctrl=2)
                            T.copy(q_l1[job & 1, :, d * 128 : (d + 1) * 128], bv_q)
                            if d == 3 and k == nb - 1 and job + 2 < n_qjobs:
                                T.ascend_set_flag("MTE1_MTE2", 6 + (job & 1))
                            T.gemm(ads_t, bv_q, cdkv, clear_accum=False, unit_flag_ctrl=3)
                            T.dual_copy(cdkv, dkv_full[:, d * 128 : (d + 1) * 128], unit_flag_ctrl=3)

                        T.copy(pds_l1[1, :, :], ads)
                        for d2 in T.Pipelined(2, num_stages=2):
                            with T.Task():
                                T.copy(kv_l1_0[:, (d2 * 2) * 128 : (d2 * 2 + 1) * 128], bv_do[:32, :], l0_pitch=8)
                                T.copy(kv_l1_1[:, (d2 * 2) * 128 : (d2 * 2 + 1) * 128], bv_do[32:, :], l0_pitch=8)
                            T.gemm(ads, bv_do, cdq[d2 * 2, :, :], clear_accum=k == 0)
                            with T.Task():
                                T.copy(kv_l1_0[:, (d2 * 2 + 1) * 128 : (d2 * 2 + 2) * 128], bv_q[:32, :], l0_pitch=8)
                                T.copy(kv_l1_1[:, (d2 * 2 + 1) * 128 : (d2 * 2 + 2) * 128], bv_q[32:, :], l0_pitch=8)
                            T.gemm(ads, bv_q, cdq[d2 * 2 + 1, :, :], clear_accum=k == 0)

                        if k == nb - 1:
                            for d in T.Serial(4):
                                T.dual_copy(cdq[d, :, :], dq_ub)
                                with T.SimdVF():
                                    mask16 = T.simd.pset(16)
                                    mask32 = T.simd.pset(32)
                                    for r in range(16):
                                        packed = T.alloc_local((2, 2), "bfloat16x128")
                                        for rr in T.unroll(2):
                                            for cc in T.unroll(2):
                                                x = T.simd.vld(dq_ub[r * 2 + rr, cc * 64])
                                                if rr == 0:
                                                    packed[rr, cc] = T.simd.vcvt(x, "bfloat16", mask32, part=0)
                                                else:
                                                    packed[rr, cc] = T.simd.vcvt(x, "bfloat16", mask32, part=1)
                                        m0 = T.simd.vadd(packed[0, 0], packed[1, 0], mask16)
                                        m1 = T.simd.vadd(packed[0, 1], packed[1, 1], mask16)
                                        row0, row1 = T.simd.vdintlv(m0, m1)
                                        T.simd.vsts(dq_final[r * 2, 0], row0, mask16)
                                        T.simd.vsts(dq_final[r * 2 + 1, 0], row1, mask16)
                                T.copy(
                                    dq_final[:, :],
                                    dQ[qidx, sid * 32 : sid * 32 + 32, d * 128 : (d + 1) * 128],
                                    l2_cache_ctrl="NOTALLOC_PW",
                                )


                        T.set_atomic("add", "float32")
                        for i in T.unroll(16):
                            lo = smaller[sid * 16 + i]
                            hi = larger[sid * 16 + i]
                            n_burst = T.alloc_var(
                                "int32",
                                init=T.if_then_else(hi < valid_limit, 2, T.if_then_else(lo < valid_limit, 1, 0)),
                            )
                            safe_lo = T.if_then_else(n_burst == 0, T.uint32(0), lo)
                            second = T.if_then_else(hi < valid_limit, hi, lo)
                            stride = T.alloc_var("int64", init=T.Cast("int64", second - lo))
                            dst_pairs = T.StridedTensor(
                                (num_groups * nk, 2, 512),
                                (512, stride * 512, 1),
                                "float32",
                                data=dKV_accum.data,
                            )
                            for _ in T.Serial(1):
                                T.assume(n_burst > 0)
                                T.assume(n_burst == 0 or safe_lo < nk)
                                T.assume_no_conflict(dKV_accum)
                                T.copy(
                                    dkv_full[i * 2 : i * 2 + n_burst, :],
                                    dst_pairs[g_row_base + safe_lo, :n_burst, :],
                                    l2_cache_ctrl=atomic_l2_mode,
                                )
                        T.set_atomic_none()
                if sink:
                    T.set_atomic("add", "float32")
                    T.copy(dsink_ub[:32], dSink[sid * 32 : sid * 32 + 32])
                    T.set_atomic_none()

            # ---- Hardware full-core SyncAll barrier (unconditional for ALL 2*core_count AIVs) ----
            # Both arrive & wait on PIPE_MTE3 so AutoSchedule preserves strict arrive->wait order.
            # Follow with a tiny UB(kv_ub)->L1(kv_l1_0) copy on PIPE_MTE3 to create a WAR edge
            # forcing Phase 3 PIPE_MTE2 (which writes tmp_fp32_ub = view(kv_ub)) to wait until
            # after SyncAll completes.
            T.ascend_sync_inter_arrive("PIPE_MTE3", 15)
            T.ascend_sync_inter_wait("PIPE_MTE3", 15)
            T.copy(nz_ub[:16, :16], sync_l1[sid, :, :])
            with T.SimdVF():
                z = T.simd.vdup(0.0, "bfloat16")
                m16 = T.simd.pset(16)
                T.simd.vsts(nz_ub[0, 0], z, m16)
                T.simd.vsts(kv_ub[0, 0], z, m16)

            # ---- Phase 3: In-kernel postprocess (cross-group reduce + BF16 cast -> dKV) ----
            aiv_id = bx * 2 + sid
            total_kv_tiles_16 = (nk + 15) // 16
            if aiv_id < total_kv_tiles_16:
                for tile_job in T.Serial(T.ceildiv(total_kv_tiles_16 - aiv_id, num_aiv)):
                    tile_id = aiv_id + tile_job * num_aiv
                    row_start = tile_id * 16
                    rows = T.min(16, nk - row_start)
                    T.copy(dKV_accum[row_start : row_start + rows, :], tmp_fp32_ub[:rows, :], l2_cache_ctrl="NOTALLOC_DROP")
                    if num_groups > 1:
                        for g in T.Serial(num_groups - 1):
                            g_off = (g + 1) * nk + row_start
                            T.copy(dKV_accum[g_off : g_off + rows, :], dkv_full[:rows, :], l2_cache_ctrl="NOTALLOC_DROP")
                            with T.SimdVF():
                                mask32 = T.simd.pset(32)
                                for r in range(16):
                                    for c in T.unroll(8):
                                        a = T.simd.vld(tmp_fp32_ub[r, c * 64])
                                        b = T.simd.vld(dkv_full[r, c * 64])
                                        T.simd.vsts(tmp_fp32_ub[r, c * 64], T.simd.vadd(a, b, mask32), mask32)
                    with T.SimdVF():
                        mask16 = T.simd.pset(16)
                        mask32 = T.simd.pset(32)
                        for r in range(8):
                            for d in T.unroll(4):
                                packed = T.alloc_local((2, 2), "bfloat16x128")
                                for rr in T.unroll(2):
                                    for cc in T.unroll(2):
                                        x = T.simd.vld(tmp_fp32_ub[r * 2 + rr, d * 128 + cc * 64])
                                        if rr == 0:
                                            packed[rr, cc] = T.simd.vcvt(x, "bfloat16", mask32, part=0)
                                        else:
                                            packed[rr, cc] = T.simd.vcvt(x, "bfloat16", mask32, part=1)
                                m0 = T.simd.vadd(packed[0, 0], packed[1, 0], mask16)
                                m1 = T.simd.vadd(packed[0, 1], packed[1, 1], mask16)
                                row0, row1 = T.simd.vdintlv(m0, m1)
                                T.simd.vsts(out_bf16_ub[r * 2, d * 128], row0, mask16)
                                T.simd.vsts(out_bf16_ub[r * 2 + 1, d * 128], row1, mask16)
                    T.copy(out_bf16_ub[:rows, :], dKV[row_start : row_start + rows, :], l2_cache_ctrl="NOTALLOC_PW")

    return main
