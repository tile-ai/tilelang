"""Generate sequence metadata on AI CPU, then consume it on AI Core."""

import numpy as np
import torch
import torch_npu  # noqa: F401

import tilelang
import tilelang.ascend.aicpu.language as T
import tilelang.ascend.language as C

N = T.dynamic("n", "int64")


@T.prim_func
def sequence_metadata(
    lengths: T.Tensor((N,), T.int64),
    metadata: T.Tensor((N, 2), T.int64),
    status: T.Tensor((1,), T.int32),
):
    with T.Kernel(1):
        offset = T.alloc_var(T.int64, init=0)
        status[0] = 0
        for i in T.serial(N):
            if lengths[i] < 0:
                status[0] = 1
            metadata[i, 0] = offset
            metadata[i, 1] = T.max(lengths[i], T.int64(0))
            offset += T.max(lengths[i], T.int64(0))


@C.prim_func
def consume_metadata(
    metadata: C.Tensor((N, 2), C.int64),
    status: C.Tensor((1,), C.int32),
    output: C.Tensor((N, 128), C.float32),
):
    with C.Kernel(N) as row, C.SimtVF(threads=128):
        for col in C.Parallel(128):
            if status[0] == 0:
                output[row, col] = C.float32(metadata[row, 0] + metadata[row, 1]) + C.float32(col)
            else:
                output[row, col] = C.float32(-1)


def main():
    metadata_kernel = tilelang.compile(sequence_metadata, target="ascend_aicpu", out_idx=[1, 2])
    print(metadata_kernel.get_kernel_source())
    consumer = tilelang.compile(consume_metadata, target="ascend", out_idx=2)
    print(consumer.get_kernel_source())
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        lengths = torch.tensor([3, 0, 4, 5], dtype=torch.int64, device="npu")
        metadata, status = metadata_kernel(lengths)
        result = consumer(metadata, status)
    stream.synchronize()
    expected_metadata = np.array([[0, 3], [3, 0], [3, 4], [7, 5]], dtype=np.int64)
    np.testing.assert_array_equal(metadata.cpu().numpy(), expected_metadata)
    assert status.item() == 0
    expected = expected_metadata.sum(axis=1).astype(np.float32)[:, None] + np.arange(128, dtype=np.float32)[None, :]
    np.testing.assert_array_equal(result.cpu().numpy(), expected)
    print("AI CPU metadata and AI Core consumer passed.")


if __name__ == "__main__":
    main()
