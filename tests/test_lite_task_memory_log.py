import json
import logging
import os
import time
from types import SimpleNamespace

# Settings needs these two to import; dummy values are fine for this test.
os.environ.setdefault("OPTEXITY_API_KEY", "test")
os.environ.setdefault("DEPLOYMENT", "dev")

from optexity.inference import child_process  # noqa: E402
from optexity.inference.child_process import (  # noqa: E402
    LITE_TASK_MEMORY_LOG_PREFIX,
    _peak_rss_mb,
    _rss_mb,
    log_lite_task_memory,
)


def _task():
    return SimpleNamespace(
        task_id="t1", endpoint_name="marketplace/ecw/print_demo", status="success"
    )


def test_rss_numbers_are_sane():
    rss, peak = _rss_mb(), _peak_rss_mb()
    assert 1 < rss < 100_000
    assert peak >= rss - 1


def test_logs_one_json_line_with_ids_and_numbers_only(caplog):
    caplog.set_level(logging.INFO, logger=child_process.logger.name)
    before = child_process._lite_tasks_done
    log_lite_task_memory(_task(), _rss_mb(), _peak_rss_mb(), time.monotonic())

    lines = [r.getMessage() for r in caplog.records]
    line = next(m for m in lines if m.startswith(LITE_TASK_MEMORY_LOG_PREFIX))
    data = json.loads(line[len(LITE_TASK_MEMORY_LOG_PREFIX) :])
    assert data["task_id"] == "t1"
    assert data["endpoint"] == "marketplace/ecw/print_demo"
    assert data["tasks_done"] == before + 1
    assert set(data) == {
        "task_id",
        "endpoint",
        "status",
        "duration_s",
        "rss_start_mb",
        "rss_end_mb",
        "rss_delta_mb",
        "peak_mb",
        "peak_raised",
        "tasks_done",
    }


def test_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("no psutil")

    monkeypatch.setattr(child_process, "_rss_mb", boom)
    log_lite_task_memory(_task(), 1.0, 1.0, time.monotonic())


def test_track_system_info_appends_snapshot_and_never_raises():
    calls = []
    mem = SimpleNamespace(update_system_info=lambda: calls.append(1))
    child_process._track_system_info(mem)
    assert calls == [1]

    def boom():
        raise RuntimeError("no cgroup")

    child_process._track_system_info(SimpleNamespace(update_system_info=boom))


def test_memory_readers_return_zero_instead_of_raising(monkeypatch):
    def boom():
        raise RuntimeError("no process info")

    monkeypatch.setattr(child_process.psutil, "Process", boom)
    assert _rss_mb() == 0.0
