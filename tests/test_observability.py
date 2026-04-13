from __future__ import annotations

import logging
from dataclasses import dataclass

import pytest
from prometheus_client import CollectorRegistry, generate_latest

from model_rate_semaphore import (
    FamilyStatistics,
    PrometheusStatisticsExporter,
    StatisticsSnapshot,
)
from model_rate_semaphore.observability import _PassiveJobEventLogger
from model_rate_semaphore.types import JobState


def _snapshot(*families: FamilyStatistics) -> StatisticsSnapshot:
    started_jobs = sum(family.started_jobs for family in families)
    finished_running_jobs = sum(family.finished_running_jobs for family in families)
    total_wait_seconds = sum(family.total_wait_seconds for family in families)
    total_running_seconds = sum(family.total_running_seconds for family in families)
    return StatisticsSnapshot(
        queued_jobs=sum(family.queued_jobs for family in families),
        running_jobs=sum(family.running_jobs for family in families),
        submitted_jobs=sum(family.submitted_jobs for family in families),
        started_jobs=started_jobs,
        finished_running_jobs=finished_running_jobs,
        completed_jobs=sum(family.completed_jobs for family in families),
        failed_jobs=sum(family.failed_jobs for family in families),
        rate_limited_jobs=sum(family.rate_limited_jobs for family in families),
        total_wait_seconds=total_wait_seconds,
        average_wait_seconds=(0.0 if started_jobs == 0 else total_wait_seconds / started_jobs),
        total_running_seconds=total_running_seconds,
        average_running_seconds=(
            0.0
            if finished_running_jobs == 0
            else total_running_seconds / finished_running_jobs
        ),
        families=families,
    )


@dataclass
class _FakeSemaphore:
    snapshots: list[StatisticsSnapshot]
    index: int = 0

    async def get_statistics(self) -> StatisticsSnapshot:
        snapshot = self.snapshots[self.index]
        self.index += 1
        return snapshot


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.asyncio
async def test_prometheus_exporter_removes_stale_family_labels() -> None:
    registry = CollectorRegistry()
    exporter = PrometheusStatisticsExporter(registry=registry)
    first = FamilyStatistics(
        model_family="alpha",
        queued_jobs=1,
        running_jobs=0,
        submitted_jobs=2,
        started_jobs=2,
        finished_running_jobs=2,
        completed_jobs=2,
        failed_jobs=0,
        rate_limited_jobs=0,
        total_wait_seconds=1.0,
        average_wait_seconds=0.5,
        total_running_seconds=3.0,
        average_running_seconds=1.5,
    )
    second = FamilyStatistics(
        model_family="beta",
        queued_jobs=0,
        running_jobs=1,
        submitted_jobs=3,
        started_jobs=2,
        finished_running_jobs=1,
        completed_jobs=1,
        failed_jobs=1,
        rate_limited_jobs=1,
        total_wait_seconds=2.0,
        average_wait_seconds=1.0,
        total_running_seconds=4.0,
        average_running_seconds=4.0,
    )
    semaphore = _FakeSemaphore([_snapshot(first), _snapshot(second)])

    await exporter.refresh(semaphore)
    await exporter.refresh(semaphore)

    output = generate_latest(registry).decode("utf-8")
    assert 'family="alpha"' not in output
    assert 'family="beta"' in output


def test_passive_job_summary_aggregates_success_events() -> None:
    now_ns = 0

    def fake_time_ns() -> int:
        return now_ns

    logger = logging.getLogger("model_rate_semaphore.summary.test")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = _CaptureHandler()
    logger.addHandler(handler)

    summarizer = _PassiveJobEventLogger(time_ns=fake_time_ns)
    summarizer.configure(mode="summary", summary_interval_seconds=1.0)

    summarizer.emit_admission(
        logger,
        backend="RedisCoordinator",
        model_family="gpt-5",
        estimated_tokens=100,
        timeout_seconds=None,
        requested_job_id="job-1",
        job_id="job-1",
        waited_seconds=0.2,
    )
    summarizer.emit_release(
        logger,
        backend="RedisCoordinator",
        job_id="job-1",
        actual_tokens=90,
        rate_limited=False,
        failure_message=None,
        retry_after_seconds=None,
        model_family="gpt-5",
        state=JobState.COMPLETED,
        waited_seconds=0.2,
        running_jobs_in_family=0,
        adaptive_multiplier=1.0,
    )
    assert handler.records == []

    now_ns = 1_200_000_000
    summarizer.emit_admission(
        logger,
        backend="RedisCoordinator",
        model_family="gpt-5",
        estimated_tokens=120,
        timeout_seconds=None,
        requested_job_id="job-2",
        job_id="job-2",
        waited_seconds=0.1,
    )

    assert len(handler.records) == 1
    record = handler.records[0]
    assert record.event == "semaphore.summary"
    assert record.backend == "RedisCoordinator"
    assert record.admitted_jobs == 1
    assert record.completed_jobs == 1
    assert record.failed_jobs == 0
    assert record.rate_limited_jobs == 0
    assert record.total_actual_tokens == 90


def test_passive_job_summary_keeps_anomalies_immediate() -> None:
    logger = logging.getLogger("model_rate_semaphore.summary.anomaly")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    handler = _CaptureHandler()
    logger.addHandler(handler)

    summarizer = _PassiveJobEventLogger(time_ns=lambda: 0)
    summarizer.configure(mode="summary", summary_interval_seconds=1.0)

    summarizer.emit_release(
        logger,
        backend="RedisCoordinator",
        job_id="job-failed",
        actual_tokens=50,
        rate_limited=True,
        failure_message="429",
        retry_after_seconds=None,
        model_family="gpt-5",
        state=JobState.FAILED,
        waited_seconds=0.0,
        running_jobs_in_family=0,
        adaptive_multiplier=0.9,
    )

    assert len(handler.records) == 1
    record = handler.records[0]
    assert record.levelno == logging.WARNING
    assert record.event == "semaphore.released"
    assert record.rate_limited is True