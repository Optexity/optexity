import json
import logging
import os
import sys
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


def test_free_memory_returns_numbers(monkeypatch):
    monkeypatch.setattr(child_process.settings, "LITE_FREE_MEMORY_AFTER_TASK", True)
    freed = child_process.free_lite_worker_memory()
    assert set(freed) == {"rss_after_free_mb", "free_ms", "malloc_trim"}
    assert freed["rss_after_free_mb"] > 0
    # No glibc on macOS: trim is skipped, GC still runs.
    if sys.platform == "darwin":
        assert freed["malloc_trim"] is None


def test_free_memory_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(child_process.settings, "LITE_FREE_MEMORY_AFTER_TASK", False)
    assert child_process.free_lite_worker_memory() is None


def test_free_memory_never_raises(monkeypatch):
    monkeypatch.setattr(child_process.settings, "LITE_FREE_MEMORY_AFTER_TASK", True)

    def boom():
        raise RuntimeError("gc broke")

    monkeypatch.setattr(child_process.gc, "collect", boom)
    assert child_process.free_lite_worker_memory() is None


def test_malloc_trim_missing_libc_is_none(monkeypatch):
    monkeypatch.setattr(child_process, "_malloc_trim_fn", False)
    assert child_process._malloc_trim() is None


def test_malloc_trim_calls_libc_with_zero(monkeypatch):
    calls = []
    monkeypatch.setattr(
        child_process, "_malloc_trim_fn", lambda pad: calls.append(pad) or 1
    )
    assert child_process._malloc_trim() is True
    assert calls == [0]


def test_log_line_includes_freed_numbers(caplog):
    caplog.set_level(logging.INFO, logger=child_process.logger.name)
    freed = {"rss_after_free_mb": 200, "free_ms": 12, "malloc_trim": True}
    log_lite_task_memory(_task(), 180.0, 300.0, time.monotonic(), 700.0, freed)

    line = next(
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith(LITE_TASK_MEMORY_LOG_PREFIX)
    )
    data = json.loads(line[len(LITE_TASK_MEMORY_LOG_PREFIX) :])
    assert data["rss_end_mb"] == 700
    assert data["freed_mb"] == 500
    assert data["free_ms"] == 12 and data["malloc_trim"] is True


def test_task_loop_frees_memory_after_the_task_and_logs_it(monkeypatch):
    import asyncio

    order = []

    async def fake_run(task, arn, cid):
        order.append("run")
        return 100.0, 150.0, time.monotonic()

    def fake_free():
        order.append("free")
        return {"rss_after_free_mb": 90, "free_ms": 1, "malloc_trim": None}

    def fake_log(task, rss_start, peak_start, started, rss_end, freed):
        order.append(("log", rss_start, freed["rss_after_free_mb"]))

    monkeypatch.setattr(child_process, "run_marketplace_function", fake_run)
    monkeypatch.setattr(child_process, "free_lite_worker_memory", fake_free)
    monkeypatch.setattr(child_process, "log_lite_task_memory", fake_log)

    task = SimpleNamespace(
        task_id="t1",
        endpoint_name="marketplace/ecw/print_demo",
        is_browser=False,
        max_timeout_in_minutes=5,
    )

    async def main():
        queue = asyncio.PriorityQueue()
        monkeypatch.setattr(child_process, "task_queue", queue)
        queue.put_nowait((0, 0, task))
        worker = asyncio.create_task(child_process.task_processor())
        while len(order) < 3:
            await asyncio.sleep(0.01)
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(main())
    assert order == ["run", "free", ("log", 100.0, 90)]
