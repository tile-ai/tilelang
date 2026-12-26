"""Forward FlashAttnMetadata layout, scheduling and device-consumer regressions."""

import numpy as np
import pytest

import tilelang
import tilelang.testing
import flash_attn_metadata as example

pytestmark = tilelang.testing.requires_ascend.marks("compile-only")

CONFIG = dict(num_heads_q=4, num_heads_kv=2, aic_num=4, m_base=4, s2_base=4)
Q = [0, 3, 3, 8]
KV = [0, 5, 12, 13]


def test_golden_wire_layout_and_coverage():
    metadata, status, work = example.flash_attn_metadata_reference(Q, KV, **CONFIG)
    expected = np.zeros(208, dtype=np.uint32)
    expected[:10] = [1, 0, 4, 4, 4, 8, 0, 0, 1, 0]
    records = [
        [0, 0, 0, 1, 1, 0, 0],
        [1, 1, 0, 4, 2, 0, 0],
        [4, 2, 0, 5, 1, 0, 0],
        [5, 1, 0, 6, 0, 0, 0],
    ]
    for core, record in enumerate(records):
        expected[16 * (core + 1) : 16 * (core + 1) + 7] = record
    assert status == example.STATUS_OK
    np.testing.assert_array_equal(metadata, expected)
    np.testing.assert_array_equal(work, [[3, 6, 10], [3, 4, 10], [2, 2, 6], [2, 2, 6]])
    assert work[:, 2].sum() == Q[-1] * CONFIG["num_heads_q"]


@pytest.mark.parametrize(
    "override",
    [
        dict(num_heads_q=3),
        dict(num_heads_kv=0),
        dict(aic_num=-1),
        dict(aic_num=True),
        dict(m_base=1.5),
        dict(s2_base=1 << 32),
        dict(aic_num=1 << 28),
    ],
)
def test_invalid_static_configuration(override):
    with pytest.raises(ValueError):
        example.make_flash_attn_metadata(**(CONFIG | override))


def test_lower_without_sdk(monkeypatch):
    import tilelang.ascend.aicpu.toolchain as toolchain

    def unavailable():
        raise AssertionError("source lowering must not discover CANN")

    monkeypatch.setattr(toolchain, "_cann_root", unavailable)
    producer = example.make_flash_attn_metadata(**CONFIG)
    consumer = example.make_consume_flash_attn_metadata(**CONFIG)
    cpu_source = tilelang.lower(producer, target="ascend_aicpu", enable_device_compile=False).kernel_source
    with tilelang.tvm.target.Target("ascend"):
        core_source = tilelang.lower(consumer, target="ascend", enable_device_compile=False).kernel_source
    assert "tl_aicpu_kernel_entry" in cpu_source
    assert "AscendC::DataStoreBarrier()" in cpu_source
    assert "consume_flash_attn_metadata" in core_source


@pytest.fixture(scope="module")
def npu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    return torch


@pytest.fixture(scope="module")
def compiled(npu):
    cache = {}

    def get(config):
        key = tuple(sorted(config.items()))
        if key not in cache:
            producer = example.make_flash_attn_metadata(**config)
            consumer = example.make_consume_flash_attn_metadata(**config)
            cache[key] = (
                tilelang.compile(producer, target="ascend_aicpu", out_idx=[2, 3]),
                tilelang.compile(consumer, target="ascend", out_idx=4),
            )
        return cache[key]

    return get


CASES = [
    pytest.param(Q, KV, example.STATUS_OK, 1, id="variable-gqa"),
    pytest.param([0, 0, 1], [0, 4, 5], example.STATUS_OK, 1, id="fewer-tiles-than-cores"),
    pytest.param([0, 2, 3], [0, 0, 5], example.STATUS_OK, 0, id="empty-kv-needs-init"),
    pytest.param([0, 0, 0], [0, 3, 3], example.STATUS_OK, 1, id="no-query-tasks"),
    pytest.param([0, 2, 3], [0, 0, 0], example.STATUS_OK, 0, id="no-key-tasks"),
    pytest.param([0, 0, 3, 3], [0, 2, 7, 9], example.STATUS_OK, 1, id="leading-trailing-empty"),
    pytest.param([], [], example.STATUS_BAD_BATCH, None, id="empty-prefix"),
    pytest.param(
        np.zeros(example.MAX_BATCH + 2, dtype=np.int32),
        np.zeros(example.MAX_BATCH + 2, dtype=np.int32),
        example.STATUS_BAD_BATCH,
        None,
        id="too-many-batches",
    ),
    pytest.param([0], [0], example.STATUS_BAD_BATCH, None, id="no-batches"),
    pytest.param([1, 4], [0, 5], example.STATUS_BAD_PREFIX, None, id="bad-query-origin"),
    pytest.param([0, 3], [1, 5], example.STATUS_BAD_PREFIX, None, id="bad-key-origin"),
    pytest.param([0, 5, 3], [0, 2, 5], example.STATUS_NONMONOTONIC, None, id="decreasing-query"),
    pytest.param([0, 2, 3], [0, 5, 4], example.STATUS_NONMONOTONIC, None, id="decreasing-key"),
]


def assert_outputs(metadata, status, work, q, kv, config):
    expected, expected_status, expected_work = example.flash_attn_metadata_reference(
        np.asarray(q, dtype=np.int32), np.asarray(kv, dtype=np.int32), **config
    )
    assert status.item() == expected_status
    np.testing.assert_array_equal(metadata.cpu().numpy(), expected)
    np.testing.assert_array_equal(work.cpu().numpy(), expected_work)


@pytest.mark.parametrize("q,kv,expected_status,skip_init", CASES)
def test_device_forward_metadata(npu, compiled, q, kv, expected_status, skip_init):
    producer, consumer = compiled(CONFIG)
    stream = npu.npu.Stream()
    with npu.npu.stream(stream):
        q_device = npu.tensor(q, dtype=npu.int32, device="npu")
        kv_device = npu.tensor(kv, dtype=npu.int32, device="npu")
        metadata, status = producer(q_device, kv_device)
        work = consumer(q_device, kv_device, metadata, status)
    stream.synchronize()
    assert_outputs(metadata, status, work, q, kv, CONFIG)
    assert status.item() == expected_status
    if skip_init is not None:
        assert metadata[example.HEAD_SKIP_INIT_OUTPUT].item() == skip_init
    np.testing.assert_array_equal(q_device.cpu().numpy(), q)
    np.testing.assert_array_equal(kv_device.cpu().numpy(), kv)


@pytest.mark.parametrize("m_base,expected_status", [(example.INT32_MAX, example.STATUS_OK), (1, example.STATUS_TOO_LARGE)])
def test_device_wide_gqa_arithmetic_and_overflow(npu, compiled, m_base, expected_status):
    config = CONFIG | dict(num_heads_kv=1, m_base=m_base)
    producer, consumer = compiled(config)
    q, kv = [0, example.INT32_MAX], [0, 1]
    q_device = npu.tensor(q, dtype=npu.int32, device="npu")
    kv_device = npu.tensor(kv, dtype=npu.int32, device="npu")
    metadata, status = producer(q_device, kv_device)
    work = consumer(q_device, kv_device, metadata, status)
    npu.npu.synchronize()
    assert_outputs(metadata, status, work, q, kv, config)
    assert status.item() == expected_status
    if expected_status == example.STATUS_OK:
        np.testing.assert_array_equal(work.cpu().numpy(), [[1, 1, example.INT32_MAX]] * 4)


@pytest.mark.parametrize("nondefault", [False, True])
def test_reused_inputs_observe_device_updates(npu, compiled, nondefault):
    producer, consumer = compiled(CONFIG)
    stream = npu.npu.Stream() if nondefault else npu.npu.current_stream()
    cases = [(Q, KV), ([0, 1, 4, 4], [0, 0, 5, 5]), ([0, 0, 0, 0], KV)]
    results = []
    with npu.npu.stream(stream):
        q_device = npu.empty(4, dtype=npu.int32, device="npu")
        kv_device = npu.empty_like(q_device)
        for q, kv in cases:
            q_device.copy_(npu.tensor(q, dtype=npu.int32, device="npu"))
            kv_device.copy_(npu.tensor(kv, dtype=npu.int32, device="npu"))
            metadata, status = producer(q_device, kv_device)
            work = consumer(q_device, kv_device, metadata, status)
            results.append((metadata, status, work))
    stream.synchronize()
    for (q, kv), outputs in zip(cases, results):
        assert_outputs(*outputs, q, kv, CONFIG)
