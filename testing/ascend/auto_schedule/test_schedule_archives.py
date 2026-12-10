"""Verbose scheduling archives keep each run's JSON."""

import json
import sys
from pathlib import Path

import pytest

from tilelang.ascend.transform.z3_scheduler import z3_schedule_loop_python


def _archive_schedule(latency):
    z3_schedule_loop_python(
        num_stages=1,
        latencies=[latency],
        iis=[1],
        resource_flags=[1],
        data_deps=[],
        resource_deps=[],
        owner_exclusion_deps=[],
        pipe_order_deps=[],
        buffer_sizes=[],
        memory_groups=[],
        verbose=True,
    )


@pytest.mark.parametrize("occupy_with_file", [False, True])
def test_archiving_skips_files_and_duplicate_numbers(tmp_path, monkeypatch, occupy_with_file):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    debug = tmp_path / "debug"
    archive_names = ["schedule_000", "schedule_001", "schedule_1"]
    if not occupy_with_file:
        archive_names.append("schedule_002")
    for name in archive_names:
        (debug / name).mkdir(parents=True)
        (debug / name / "schedule_info.json").write_text("{}", encoding="utf-8")
    occupied_file = debug / "schedule_002"
    if occupy_with_file:
        occupied_file.write_text("keep", encoding="utf-8")

    _archive_schedule(2)

    if occupy_with_file:
        assert occupied_file.read_text(encoding="utf-8") == "keep"
    for name in archive_names:
        assert (debug / name / "schedule_info.json").read_text(encoding="utf-8") == "{}"
    assert json.loads((debug / "schedule_003" / "schedule_info.json").read_text(encoding="utf-8"))["latencies"] == [2]


def test_archiving_skips_slot_claimed_by_another_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    debug = tmp_path / "debug"
    debug.mkdir()
    mkdir = Path.mkdir

    def claim_first_slot(path, *args, **kwargs):
        if path.name == "schedule_000" and not path.exists():
            mkdir(path, parents=True)
            (path / "schedule_info.json").write_text('{"latencies": [1]}', encoding="utf-8")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", claim_first_slot)
    _archive_schedule(2)

    assert json.loads((debug / "schedule_000" / "schedule_info.json").read_text(encoding="utf-8"))["latencies"] == [1]
    assert json.loads((debug / "schedule_001" / "schedule_info.json").read_text(encoding="utf-8"))["latencies"] == [2]
