"""Forward FlashAttnMetadata example: AI CPU scheduling and AI Core consumption.

The uint32 header/FA/FD layout follows ops-transformer:
attention/flash_attn_metadata/op_kernel_aicpu/flash_attn_metadata.h and
flash_attn_metadata_aicpu.cpp (SetMetadataHead/SetMetadataFa/CheckNeedInitOutput).
This example supports dense TND cumulative lengths and GQA, with one section,
fixed tiles, whole-M-tile balancing and no FlashDecode/gradient metadata.
It is an illustrative scheduler, not a replacement for SectionStreamK or the
FlashAttention operator. Reserved and FD records remain zero.
"""

import numpy as np

import tilelang
import tilelang.ascend.aicpu.language as T
import tilelang.ascend.language as C

P = T.dynamic("prefix_length", "int64")
STRIDE = 16
UINT32_MAX = (1 << 32) - 1
INT32_MAX = (1 << 31) - 1
MAX_BATCH = 65535

HEAD_SECTION_NUM = 0
HEAD_IS_FD = 1
HEAD_M_BASE = 2
HEAD_S2_BASE = 3
HEAD_AIC_NUM = 4
HEAD_AIV_NUM = 5
HEAD_SKIP_INIT_OUTPUT = 8
FA_BN_START = 0
FA_M_START = 1
FA_BN_END = 3
FA_M_END = 4

STATUS_OK = 0
STATUS_BAD_BATCH = 1
STATUS_BAD_PREFIX = 2
STATUS_NONMONOTONIC = 3
STATUS_TOO_LARGE = 4


def _configuration(num_heads_q, num_heads_kv, aic_num, m_base, s2_base):
    values = dict(num_heads_q=num_heads_q, num_heads_kv=num_heads_kv, aic_num=aic_num, m_base=m_base, s2_base=s2_base)
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= UINT32_MAX:
            raise ValueError(f"{name} must be a positive uint32 integer")
    if num_heads_q % num_heads_kv:
        raise ValueError("num_heads_q must be divisible by num_heads_kv")
    aiv_num = 2 * aic_num
    words = STRIDE * (1 + aic_num + aiv_num)
    if words > UINT32_MAX:
        raise ValueError("metadata capacity exceeds uint32 indexing")
    return num_heads_q // num_heads_kv, aiv_num, words


def make_flash_attn_metadata(num_heads_q=8, num_heads_kv=2, aic_num=4, m_base=128, s2_base=128):
    """Return the AI CPU PrimFunc producing a single-section FA layout.

    Inputs are equally shaped int32 cumulative lengths starting at zero.
    Status is 0 on success, 1 for invalid batch count, 2 for a nonzero prefix,
    3 for decreasing lengths, and 4 for uint32 metadata/task overflow.
    Invalid inputs leave metadata zero.
    """
    group, aiv_num, words = _configuration(num_heads_q, num_heads_kv, aic_num, m_base, s2_base)

    @T.prim_func
    def flash_attn_metadata(
        cu_q: T.Tensor((P,), T.int32),
        cu_kv: T.Tensor((P,), T.int32),
        metadata: T.Tensor((words,), T.uint32),
        status: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(1):
            T.fill(metadata, T.uint32(0))
            status[0] = STATUS_OK
            total_tiles = T.alloc_var(T.int64, init=0)
            need_init = T.alloc_var(T.bool, init=False)
            if P < 2 or P > MAX_BATCH + 1:
                status[0] = STATUS_BAD_BATCH
            else:
                if cu_q[0] != 0 or cu_kv[0] != 0:
                    status[0] = STATUS_BAD_PREFIX
                # Check the complete prefix arrays before computing task counts.
                for batch in T.serial(P - 1):
                    if status[0] == STATUS_OK and (cu_q[batch + 1] < cu_q[batch] or cu_kv[batch + 1] < cu_kv[batch]):
                        status[0] = STATUS_NONMONOTONIC
                if status[0] == STATUS_OK:
                    if (P - 1) * T.int64(num_heads_kv) > T.int64(UINT32_MAX):
                        status[0] = STATUS_TOO_LARGE
                    for batch in T.serial(P - 1):
                        if status[0] == STATUS_OK:
                            q_len = T.int64(cu_q[batch + 1]) - T.int64(cu_q[batch])
                            kv_len = T.int64(cu_kv[batch + 1]) - T.int64(cu_kv[batch])
                            if q_len > 0 and kv_len == 0:
                                need_init = True
                            if kv_len > 0:
                                m_tiles = (q_len * T.int64(group) + T.int64(m_base) - 1) // T.int64(m_base)
                                # Bound the product before multiplying to avoid overflow.
                                if m_tiles > T.int64(UINT32_MAX // num_heads_kv):
                                    status[0] = STATUS_TOO_LARGE
                                else:
                                    contribution = m_tiles * T.int64(num_heads_kv)
                                    if total_tiles > T.int64(UINT32_MAX) - contribution:
                                        status[0] = STATUS_TOO_LARGE
                                    else:
                                        total_tiles += contribution

            if status[0] == STATUS_OK:
                metadata[HEAD_SECTION_NUM] = T.uint32(1)
                metadata[HEAD_M_BASE] = T.uint32(m_base)
                metadata[HEAD_S2_BASE] = T.uint32(s2_base)
                metadata[HEAD_AIC_NUM] = T.uint32(aic_num)
                metadata[HEAD_AIV_NUM] = T.uint32(aiv_num)
                metadata[HEAD_SKIP_INIT_OUTPUT] = T.uint32(not need_init)
                # HEAD_IS_FD, layout BN2_S1G_S2, FAG offset and reserved words are zero.
                active = T.alloc_var(T.int64, init=1)
                if total_tiles > 0:
                    active = T.min(total_tiles, T.int64(aic_num))
                previous_bn = T.alloc_var(T.int64, init=0)
                previous_m = T.alloc_var(T.int64, init=0)
                for core in T.serial(aic_num):
                    if core < active:
                        # The first remainder workers get one additional whole M tile.
                        end_tile = (total_tiles // active) * (core + 1) + T.min(total_tiles % active, core + 1)
                        end_bn = T.alloc_var(T.int64, init=(P - 1) * T.int64(num_heads_kv))
                        end_m = T.alloc_var(T.int64, init=0)
                        prefix = T.alloc_var(T.int64, init=0)
                        for batch in T.serial(P - 1):
                            q_len = T.int64(cu_q[batch + 1]) - T.int64(cu_q[batch])
                            kv_len = T.int64(cu_kv[batch + 1]) - T.int64(cu_kv[batch])
                            if q_len > 0 and kv_len > 0:
                                m_tiles = (q_len * T.int64(group) + T.int64(m_base) - 1) // T.int64(m_base)
                                batch_tiles = m_tiles * T.int64(num_heads_kv)
                                if end_tile >= prefix and end_tile < prefix + batch_tiles:
                                    local_tile = end_tile - prefix
                                    end_bn = batch * T.int64(num_heads_kv) + local_tile // m_tiles
                                    end_m = local_tile % m_tiles
                                prefix += batch_tiles
                        base = STRIDE + core * STRIDE
                        metadata[base + FA_BN_START] = T.uint32(previous_bn)
                        metadata[base + FA_M_START] = T.uint32(previous_m)
                        metadata[base + FA_BN_END] = T.uint32(end_bn)
                        metadata[base + FA_M_END] = T.uint32(end_m)
                        previous_bn = end_bn
                        previous_m = end_m

    return flash_attn_metadata


def make_consume_flash_attn_metadata(num_heads_q=8, num_heads_kv=2, aic_num=4, m_base=128, s2_base=128):
    """Return the AI Core PrimFunc consuming forward FA scheduling metadata.

    Use the same configuration as the producer. Tile sizes are read from its
    metadata, and a nonzero producer status yields zero work counts.
    """
    group, _, words = _configuration(num_heads_q, num_heads_kv, aic_num, m_base, s2_base)

    @C.prim_func
    def consume_flash_attn_metadata(
        cu_q: C.Tensor((P,), C.int32),
        cu_kv: C.Tensor((P,), C.int32),
        metadata: C.Tensor((words,), C.uint32),
        status: C.Tensor((1,), C.int32),
        work: C.Tensor((aic_num, 3), C.int64),
    ):
        with C.Kernel(aic_num) as core, C.SimtVF(threads=32):
            for column in C.Parallel(3):
                count = C.alloc_var(C.int64, init=0)
                if status[0] == STATUS_OK and metadata[HEAD_SECTION_NUM] == 1 and metadata[HEAD_IS_FD] == 0:
                    base = STRIDE + C.int64(core) * STRIDE
                    start_bn = C.int64(metadata[base + FA_BN_START])
                    start_m = C.int64(metadata[base + FA_M_START])
                    end_bn = C.int64(metadata[base + FA_BN_END])
                    end_m = C.int64(metadata[base + FA_M_END])
                    tile_m = C.int64(metadata[HEAD_M_BASE])
                    tile_s2 = C.int64(metadata[HEAD_S2_BASE])
                    if tile_m > 0 and tile_s2 > 0:
                        for bn in C.serial(start_bn, C.min(end_bn + 1, (P - 1) * C.int64(num_heads_kv))):
                            batch = bn // C.int64(num_heads_kv)
                            q_len = C.int64(cu_q[batch + 1]) - C.int64(cu_q[batch])
                            kv_len = C.int64(cu_kv[batch + 1]) - C.int64(cu_kv[batch])
                            if q_len > 0 and kv_len > 0:
                                rows = q_len * C.int64(group)
                                m_tiles = (rows + tile_m - 1) // tile_m
                                low = C.alloc_var(C.int64, init=0)
                                high = C.alloc_var(C.int64, init=m_tiles)
                                if bn == start_bn:
                                    low = start_m
                                if bn == end_bn:
                                    high = end_m
                                tiles = C.max(high - low, C.int64(0))
                                if column == 0:
                                    count += tiles
                                elif column == 1:
                                    count += tiles * ((kv_len + tile_s2 - 1) // tile_s2)
                                else:
                                    count += C.min(rows, high * tile_m) - C.min(rows, low * tile_m)
                work[core, column] = count

    return consume_flash_attn_metadata


def flash_attn_metadata_reference(cu_q, cu_kv, num_heads_q=8, num_heads_kv=2, aic_num=4, m_base=128, s2_base=128):
    """Independent NumPy oracle enumerating M tiles rather than scanning cut points."""
    group, aiv_num, words = _configuration(num_heads_q, num_heads_kv, aic_num, m_base, s2_base)
    q, kv = np.asarray(cu_q), np.asarray(cu_kv)
    if q.ndim != 1 or kv.ndim != 1 or q.shape != kv.shape:
        raise ValueError("cumulative lengths must be equally shaped one-dimensional arrays")
    if q.dtype.kind not in "iu" or kv.dtype.kind not in "iu":
        raise TypeError("cumulative lengths must contain integers")
    if np.any(q < -(1 << 31)) or np.any(q > INT32_MAX) or np.any(kv < -(1 << 31)) or np.any(kv > INT32_MAX):
        raise ValueError("cumulative lengths must fit int32")
    q, kv = q.astype(np.int64), kv.astype(np.int64)
    metadata = np.zeros(words, dtype=np.uint32)
    work = np.zeros((aic_num, 3), dtype=np.int64)
    if not 2 <= q.size <= MAX_BATCH + 1:
        return metadata, STATUS_BAD_BATCH, work
    if q[0] != 0 or kv[0] != 0:
        return metadata, STATUS_BAD_PREFIX, work
    q_lengths, kv_lengths = np.diff(q), np.diff(kv)
    if np.any(q_lengths < 0) or np.any(kv_lengths < 0):
        return metadata, STATUS_NONMONOTONIC, work
    batches = q_lengths.size
    if batches * num_heads_kv > UINT32_MAX:
        return metadata, STATUS_TOO_LARGE, work
    tile_counts = [
        (int(length) * group + m_base - 1) // m_base if key_length > 0 else 0 for length, key_length in zip(q_lengths, kv_lengths)
    ]
    if sum(tile_counts) * num_heads_kv > UINT32_MAX:
        return metadata, STATUS_TOO_LARGE, work
    need_init = np.any((q_lengths > 0) & (kv_lengths == 0))
    metadata[:10] = [1, 0, m_base, s2_base, aic_num, aiv_num, 0, 0, int(not need_init), 0]
    # Tasks are (BN, M tile, S2 tile count, valid fused S1/G rows).
    tasks = [
        (
            batch * num_heads_kv + head,
            m,
            (int(kv_lengths[batch]) + s2_base - 1) // s2_base,
            min(m_base, int(q_lengths[batch]) * group - m * m_base),
        )
        for batch in range(batches)
        for head in range(num_heads_kv)
        for m in range(tile_counts[batch])
    ]
    if not tasks:
        metadata[STRIDE + FA_BN_END] = batches * num_heads_kv
        return metadata, STATUS_OK, work
    active = min(aic_num, len(tasks))
    previous = (0, 0, 0)
    for core, indices in enumerate(np.array_split(np.arange(len(tasks)), active)):
        stop = int(indices[-1]) + 1
        end = (batches * num_heads_kv, 0, 0) if stop == len(tasks) else (*tasks[stop][:2], 0)
        base = STRIDE * (core + 1)
        metadata[base : base + 6] = (*previous, *end)
        assigned = [tasks[int(index)] for index in indices]
        work[core] = (len(assigned), sum(task[2] for task in assigned), sum(task[3] for task in assigned))
        previous = end
    return metadata, STATUS_OK, work


def main():
    import argparse

    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-source", action="store_true", help="print generated AI CPU and AI Core sources")
    args = parser.parse_args()
    config = dict(num_heads_q=4, num_heads_kv=2, aic_num=4, m_base=4, s2_base=4)
    producer_ir = make_flash_attn_metadata(**config)
    consumer_ir = make_consume_flash_attn_metadata(**config)
    producer = tilelang.compile(producer_ir, target="ascend_aicpu", out_idx=[2, 3])
    consumer = tilelang.compile(consumer_ir, target="ascend", out_idx=4)
    if args.print_source:
        print(producer.get_kernel_source())
        print(consumer.get_kernel_source())
    cu_q = np.array([0, 3, 3, 8], dtype=np.int32)
    cu_kv = np.array([0, 5, 12, 13], dtype=np.int32)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        q = torch.tensor(cu_q, device="npu")
        kv = torch.tensor(cu_kv, device="npu")
        metadata, status = producer(q, kv)
        work = consumer(q, kv, metadata, status)
    stream.synchronize()
    expected, expected_status, expected_work = flash_attn_metadata_reference(cu_q, cu_kv, **config)
    actual = metadata.cpu().numpy()
    np.testing.assert_array_equal(actual, expected)
    assert status.item() == expected_status == STATUS_OK
    np.testing.assert_array_equal(work.cpu().numpy(), expected_work)
    print("Header:", actual[:STRIDE])
    print("FA records (start BN/M/S2, end BN/M/S2, FD workspace):")
    print(actual[STRIDE : STRIDE * (1 + config["aic_num"])].reshape(config["aic_num"], STRIDE)[:, :7])
    print("AI Core work (M tiles, S2 tiles, fused query/head rows):")
    print(work.cpu().numpy())
    print("FlashAttnMetadata AI CPU producer and AI Core consumer passed.")


if __name__ == "__main__":
    main()
