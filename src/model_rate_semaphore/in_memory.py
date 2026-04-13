from __future__ import annotations

import asyncio
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field

from .clock import (
    AsyncClock,
    FixedWindow,
    MonotonicClock,
    SystemWallClock,
    WallClock,
    fixed_window_for_epoch,
)
from .errors import (
    AcquireTimeoutError,
    DailyRequestLimitExceededError,
    DuplicateJobError,
    JobNotFoundError,
    RateSemaphoreError,
)
from .shaper import (
    FamilyState,
    ShaperCosts,
    compute_costs,
    compute_expires_at_us,
    compute_token_cost_us,
    retry_after_us,
    try_admit,
)
from .types import (
    FamilyStatistics,
    JobState,
    JobStatus,
    ModelLimits,
    ModelLimitsLike,
    Permit,
    StatisticsSnapshot,
    normalize_model_limits,
    validate_actual_tokens,
    validate_estimated_tokens,
    validate_job_id,
    validate_model_family,
    validate_model_name_for_limits,
    validate_retry_after_seconds,
)


@dataclass(frozen=True, slots=True)
class InMemorySnapshot:
    families: tuple[str, ...]


@dataclass(slots=True)
class _AdaptiveState:
    multiplier: float = 1.0
    baseline_tokens_per_second: float | None = None
    slow_job_streak: int = 0
    healthy_job_streak: int = 0
    running_jobs: int = 0


@dataclass(slots=True)
class _FamilyStatisticsAccumulator:
    submitted_jobs: int = 0
    started_jobs: int = 0
    finished_running_jobs: int = 0
    completed_jobs: int = 0
    failed_jobs: int = 0
    rate_limited_jobs: int = 0
    total_wait_us: int = 0
    total_running_us: int = 0

    def snapshot(
        self,
        *,
        model_family: str,
        queued_jobs: int,
        running_jobs: int,
    ) -> FamilyStatistics:
        total_wait_seconds = self.total_wait_us / 1_000_000
        average_wait_seconds = 0.0
        if self.started_jobs > 0:
            average_wait_seconds = total_wait_seconds / self.started_jobs

        total_running_seconds = self.total_running_us / 1_000_000
        average_running_seconds = 0.0
        if self.finished_running_jobs > 0:
            average_running_seconds = total_running_seconds / self.finished_running_jobs

        return FamilyStatistics(
            model_family=model_family,
            queued_jobs=queued_jobs,
            running_jobs=running_jobs,
            submitted_jobs=self.submitted_jobs,
            started_jobs=self.started_jobs,
            finished_running_jobs=self.finished_running_jobs,
            completed_jobs=self.completed_jobs,
            failed_jobs=self.failed_jobs,
            rate_limited_jobs=self.rate_limited_jobs,
            total_wait_seconds=total_wait_seconds,
            average_wait_seconds=average_wait_seconds,
            total_running_seconds=total_running_seconds,
            average_running_seconds=average_running_seconds,
        )


@dataclass(slots=True)
class _DailyRequestBucket:
    used_requests: int = 0
    expires_at_epoch_seconds: int = 0


@dataclass(slots=True)
class _JobRecord:
    job_id: str
    model_family: str
    model_name: str | None
    limits: ModelLimits
    estimated_tokens: int
    submitted_at_us: int
    state: JobState = JobState.QUEUED
    started_at_us: int | None = None
    finished_at_us: int | None = None
    actual_tokens: int | None = None
    failure_message: str | None = None
    expires_at_us: int = 0
    lease_expires_at_us: int = 0
    admission_costs: ShaperCosts | None = None

    def waited_seconds(self, now_us: int) -> float:
        marker_us = self.started_at_us
        if marker_us is None:
            marker_us = self.finished_at_us
        if marker_us is None:
            marker_us = now_us
        return max(0.0, (marker_us - self.submitted_at_us) / 1_000_000)

    def snapshot(
        self,
        *,
        now_us: int,
        queue_position: int | None,
        scheduler: _FamilyScheduler | None,
    ) -> JobStatus:
        running_jobs = 0 if scheduler is None else scheduler.adaptive.running_jobs
        adaptive_multiplier = 1.0 if scheduler is None else scheduler.adaptive.multiplier
        return JobStatus(
            job_id=self.job_id,
            model_family=self.model_family,
            estimated_tokens=self.estimated_tokens,
            state=self.state,
            queue_position=queue_position,
            waited_seconds=self.waited_seconds(now_us),
            actual_tokens=self.actual_tokens,
            running_jobs_in_family=running_jobs,
            adaptive_multiplier=adaptive_multiplier,
            failure_message=self.failure_message,
            model_name=self.model_name,
        )


@dataclass(slots=True)
class _FamilyScheduler:
    limits: ModelLimits | None = None
    shaper_state: FamilyState = field(default_factory=FamilyState)
    queue: deque[str] = field(default_factory=deque)
    adaptive: _AdaptiveState = field(default_factory=_AdaptiveState)


class InMemoryCoordinator:
    """
    Thread-safe, process-local coordinator.

    Each model family keeps a FIFO queue so callers are admitted in submission
    order while still respecting the family-specific RPM and TPM limits.
    """

    def __init__(
        self,
        *,
        clock: AsyncClock | None = None,
        wall_clock: WallClock | None = None,
        cleanup_interval_seconds: float = 30.0,
        finished_job_ttl_seconds: float = 300.0,
        active_job_ttl_seconds: float = 3_600.0,
    ) -> None:
        if cleanup_interval_seconds <= 0:
            raise ValueError("cleanup_interval_seconds must be > 0")
        if finished_job_ttl_seconds <= 0:
            raise ValueError("finished_job_ttl_seconds must be > 0")
        if active_job_ttl_seconds <= 0:
            raise ValueError("active_job_ttl_seconds must be > 0")
        self._clock = clock or MonotonicClock()
        self._cleanup_interval_us = int(cleanup_interval_seconds * 1_000_000)
        self._finished_job_ttl_us = int(finished_job_ttl_seconds * 1_000_000)
        self._active_job_ttl_us = int(active_job_ttl_seconds * 1_000_000)
        self._queue_poll_interval_us = 50_000
        self._next_cleanup_us = 0
        self._lock = threading.RLock()
        self._wall_clock = wall_clock or SystemWallClock()
        self._families: dict[str, _FamilyScheduler] = {}
        self._jobs: dict[str, _JobRecord] = {}
        self._statistics: dict[str, _FamilyStatisticsAccumulator] = {}
        self._daily_request_buckets: dict[tuple[str, int], _DailyRequestBucket] = {}

    async def acquire(
        self,
        *,
        model_family: str,
        model_limits: ModelLimitsLike,
        estimated_tokens: int,
        model_name: str | None = None,
        job_id: str | None = None,
        timeout: float | None = None,
    ) -> Permit:
        family = validate_model_family(model_family)
        limits = normalize_model_limits(model_limits)
        resolved_model_name = validate_model_name_for_limits(model_name, limits)
        tokens = validate_estimated_tokens(estimated_tokens)
        resolved_job_id = validate_job_id(job_id)
        submitted_at_us = self._clock.now_us()
        deadline_us = None if timeout is None else submitted_at_us + int(timeout * 1_000_000)
        job_registered = False

        try:
            while True:
                now_us = self._clock.now_us()
                with self._lock:
                    self._cleanup_if_due(now_us)
                    scheduler = self._families.get(family)
                    if scheduler is None:
                        scheduler = _FamilyScheduler(limits=limits)
                        self._families[family] = scheduler
                    elif scheduler.limits is None:
                        scheduler.limits = limits
                    elif scheduler.limits != limits:
                        if self._family_has_active_configuration_locked(
                            scheduler,
                            now_us=now_us,
                        ):
                            raise RateSemaphoreError(
                                "model_family="
                                f"{family!r} was already configured with different limits"
                            )
                        scheduler = _FamilyScheduler(limits=limits)
                        self._families[family] = scheduler

                    if not job_registered:
                        if resolved_job_id is None:
                            resolved_job_id = self._generate_job_id_locked()
                        if resolved_job_id in self._jobs:
                            raise DuplicateJobError(f"job_id={resolved_job_id!r} already exists")
                        self._jobs[resolved_job_id] = _JobRecord(
                            job_id=resolved_job_id,
                            model_family=family,
                            model_name=resolved_model_name,
                            limits=limits,
                            estimated_tokens=tokens,
                            submitted_at_us=submitted_at_us,
                        )
                        scheduler.queue.append(resolved_job_id)
                        self._family_stats_locked(family).submitted_jobs += 1
                        job_registered = True

                    assert resolved_job_id is not None
                    record = self._jobs[resolved_job_id]
                    if record.state in (JobState.COMPLETED, JobState.FAILED):
                        raise RateSemaphoreError(f"job_id={resolved_job_id!r} has already finished")

                    retry_after_for_head_us = self._queue_poll_interval_us
                    if scheduler.queue and scheduler.queue[0] == resolved_job_id:
                        daily_window = self._daily_request_window_locked(record)
                        if isinstance(daily_window, DailyRequestLimitExceededError):
                            self._transition_job_to_terminal_locked(
                                record,
                                now_us=now_us,
                                state=JobState.FAILED,
                                message=str(daily_window),
                                rate_limited=False,
                            )
                            raise daily_window
                        if self._is_concurrency_saturated_locked(scheduler, record.limits):
                            retry_after_for_head_us = self._queue_poll_interval_us
                        else:
                            active_costs = compute_costs(
                                record.limits,
                                record.estimated_tokens,
                                adaptive_multiplier=scheduler.adaptive.multiplier,
                            )
                            attempt = try_admit(
                                state=scheduler.shaper_state,
                                now_us=now_us,
                                costs=active_costs,
                            )
                            retry_after_for_head_us = max(1, attempt.retry_after_us)
                            if attempt.admitted:
                                if daily_window is not None:
                                    self._record_daily_request_locked(record, window=daily_window)
                                scheduler.queue.popleft()
                                scheduler.adaptive.running_jobs += 1
                                self._record_job_started_locked(record, now_us=now_us)
                                record.state = JobState.RUNNING
                                record.started_at_us = now_us
                                record.actual_tokens = None
                                record.failure_message = None
                                record.lease_expires_at_us = now_us + self._active_job_ttl_us
                                record.admission_costs = active_costs
                                return Permit(
                                    job_id=resolved_job_id,
                                    model_family=family,
                                    estimated_tokens=tokens,
                                    waited_seconds=record.waited_seconds(now_us),
                                    model_name=record.model_name,
                                )
                    elif scheduler.queue:
                        head_record = self._jobs[scheduler.queue[0]]
                        head_costs = compute_costs(
                            head_record.limits,
                            head_record.estimated_tokens,
                            adaptive_multiplier=scheduler.adaptive.multiplier,
                        )
                        retry_after_for_head_us = retry_after_us(
                            state=scheduler.shaper_state,
                            now_us=now_us,
                            costs=head_costs,
                        )
                        retry_after_for_head_us = max(1, retry_after_for_head_us)
                        retry_after_for_head_us = min(
                            retry_after_for_head_us,
                            self._queue_poll_interval_us,
                        )

                if deadline_us is not None and now_us + retry_after_for_head_us > deadline_us:
                    timeout_message = (
                        f"timed out while waiting for model_family={family!r} "
                        f"after {timeout:.3f}s"
                    )
                    with self._lock:
                        self._cleanup_if_due(now_us)
                        self._fail_job_locked(
                            resolved_job_id,
                            now_us=now_us,
                            message=timeout_message,
                            rate_limited=False,
                        )
                    raise AcquireTimeoutError(timeout_message)
                await self._clock.sleep(retry_after_for_head_us / 1_000_000)
        except asyncio.CancelledError:
            now_us = self._clock.now_us()
            with self._lock:
                self._cleanup_if_due(now_us)
                self._fail_job_locked(
                    resolved_job_id,
                    now_us=now_us,
                    message="acquire cancelled",
                    rate_limited=False,
                )
            raise

    async def release(
        self,
        job_id: str,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        failure_message: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> JobStatus:
        resolved_job_id = validate_job_id(job_id)
        settled_tokens = validate_actual_tokens(actual_tokens)
        validated_retry_after_seconds = validate_retry_after_seconds(retry_after_seconds)
        assert resolved_job_id is not None
        now_us = self._clock.now_us()
        with self._lock:
            self._cleanup_if_due(now_us, preserve_job_ids=frozenset({resolved_job_id}))
            record = self._jobs.get(resolved_job_id)
            if record is None:
                raise JobNotFoundError(f"job_id={resolved_job_id!r} was not found")

            scheduler = self._families.get(record.model_family)
            if record.state in (JobState.COMPLETED, JobState.FAILED):
                return record.snapshot(
                    now_us=now_us,
                    queue_position=self._queue_position_locked(record),
                    scheduler=scheduler,
                )

            resolved_failure = failure_message
            if not resolved_failure and rate_limited:
                resolved_failure = "rate limited"

            if record.state is JobState.QUEUED:
                if not resolved_failure:
                    raise RateSemaphoreError(f"job_id={resolved_job_id!r} is still queued")
                record.actual_tokens = (
                    record.estimated_tokens if settled_tokens is None else settled_tokens
                )
                self._transition_job_to_terminal_locked(
                    record,
                    now_us=now_us,
                    state=JobState.FAILED,
                    message=resolved_failure,
                    rate_limited=rate_limited,
                )
                return record.snapshot(
                    now_us=now_us,
                    queue_position=None,
                    scheduler=scheduler,
                )

            if scheduler is None:
                raise JobNotFoundError(f"model_family={record.model_family!r} was not found")

            reported_tokens = record.estimated_tokens if settled_tokens is None else settled_tokens
            record.actual_tokens = reported_tokens
            admission_costs = record.admission_costs
            if admission_costs is None:
                admission_costs = compute_costs(
                    record.limits,
                    record.estimated_tokens,
                    adaptive_multiplier=scheduler.adaptive.multiplier,
                )
                record.admission_costs = admission_costs

            self._settle_actual_tokens_locked(
                scheduler=scheduler,
                record=record,
                actual_tokens=reported_tokens,
                admission_costs=admission_costs,
                now_us=now_us,
            )
            self._apply_feedback_locked(
                scheduler=scheduler,
                record=record,
                actual_tokens=reported_tokens,
                admission_costs=admission_costs,
                now_us=now_us,
                rate_limited=rate_limited,
                retry_after_seconds=validated_retry_after_seconds,
            )

            scheduler.adaptive.running_jobs = max(0, scheduler.adaptive.running_jobs - 1)
            terminal_state = JobState.FAILED if resolved_failure is not None else JobState.COMPLETED
            self._transition_job_to_terminal_locked(
                record,
                now_us=now_us,
                state=terminal_state,
                message=resolved_failure,
                rate_limited=rate_limited,
            )
            return record.snapshot(now_us=now_us, queue_position=None, scheduler=scheduler)

    async def complete_job(
        self,
        job_id: str,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        await self.release(
            job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            retry_after_seconds=retry_after_seconds,
        )

    async def fail_job(
        self,
        job_id: str,
        message: str | None = None,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        await self.release(
            job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=message,
            retry_after_seconds=retry_after_seconds,
        )

    async def get_job_status(self, job_id: str) -> JobStatus:
        resolved_job_id = validate_job_id(job_id)
        assert resolved_job_id is not None
        now_us = self._clock.now_us()
        with self._lock:
            self._cleanup_if_due(now_us)
            record = self._jobs.get(resolved_job_id)
            if record is None:
                raise JobNotFoundError(f"job_id={resolved_job_id!r} was not found")
            scheduler = self._families.get(record.model_family)
            return record.snapshot(
                now_us=now_us,
                queue_position=self._queue_position_locked(record),
                scheduler=scheduler,
            )

    async def get_statistics(self) -> StatisticsSnapshot:
        now_us = self._clock.now_us()
        with self._lock:
            self._cleanup_if_due(now_us)
            families: list[FamilyStatistics] = []
            family_names = sorted(set(self._statistics) | set(self._families))
            for family in family_names:
                scheduler = self._families.get(family)
                stats = self._statistics.get(family)
                if stats is None:
                    continue
                families.append(
                    stats.snapshot(
                        model_family=family,
                        queued_jobs=0 if scheduler is None else len(scheduler.queue),
                        running_jobs=0 if scheduler is None else scheduler.adaptive.running_jobs,
                    )
                )

            return self._statistics_snapshot_from_families(tuple(families))

    async def aclose(self) -> None:
        return None

    def snapshot(self) -> InMemorySnapshot:
        with self._lock:
            return InMemorySnapshot(families=tuple(sorted(self._families.keys())))

    def _cleanup_if_due(
        self,
        now_us: int,
        *,
        preserve_job_ids: frozenset[str] = frozenset(),
    ) -> None:
        if now_us < self._next_cleanup_us:
            return

        expired_running_jobs = [
            record
            for record in self._jobs.values()
            if record.state is JobState.RUNNING
            and record.lease_expires_at_us != 0
            and now_us >= record.lease_expires_at_us
            and record.job_id not in preserve_job_ids
        ]
        for record in expired_running_jobs:
            self._expire_running_job_locked(record, now_us=now_us)

        expired_jobs = [
            job_id
            for job_id, record in self._jobs.items()
            if record.state in (JobState.COMPLETED, JobState.FAILED)
            and record.expires_at_us != 0
            and now_us >= record.expires_at_us
        ]
        for job_id in expired_jobs:
            self._jobs.pop(job_id, None)

        stale_families = [
            family
            for family, scheduler in self._families.items()
            if not self._family_has_active_configuration_locked(scheduler, now_us=now_us)
        ]
        for family in stale_families:
            self._families.pop(family, None)

        now_epoch_seconds = self._wall_clock.now_epoch_seconds()
        expired_daily_buckets = [
            key
            for key, bucket in self._daily_request_buckets.items()
            if now_epoch_seconds >= bucket.expires_at_epoch_seconds
        ]
        for key in expired_daily_buckets:
            self._daily_request_buckets.pop(key, None)
        self._next_cleanup_us = now_us + self._cleanup_interval_us

    def _generate_job_id_locked(self) -> str:
        candidate = uuid.uuid4().hex
        while candidate in self._jobs:
            candidate = uuid.uuid4().hex
        return candidate

    def _family_has_active_configuration_locked(
        self,
        scheduler: _FamilyScheduler,
        *,
        now_us: int,
    ) -> bool:
        return (
            scheduler.adaptive.running_jobs > 0
            or bool(scheduler.queue)
            or now_us < scheduler.shaper_state.cooldown_until_us
            or (
                scheduler.shaper_state.expires_at_us != 0
                and now_us < scheduler.shaper_state.expires_at_us
            )
        )

    def _queue_position_locked(self, record: _JobRecord) -> int | None:
        if record.state is not JobState.QUEUED:
            return None
        scheduler = self._families.get(record.model_family)
        if scheduler is None:
            return None
        for index, queued_job_id in enumerate(scheduler.queue, start=1):
            if queued_job_id == record.job_id:
                return index
        return None

    def _record_job_started_locked(self, record: _JobRecord, *, now_us: int) -> None:
        stats = self._family_stats_locked(record.model_family)
        stats.started_jobs += 1
        stats.total_wait_us += max(0, now_us - record.submitted_at_us)

    def _transition_job_to_terminal_locked(
        self,
        record: _JobRecord,
        *,
        now_us: int,
        state: JobState,
        message: str | None = None,
        rate_limited: bool,
    ) -> None:
        was_running = record.state is JobState.RUNNING
        if record.state is JobState.QUEUED:
            self._remove_from_queue_locked(record)

        stats = self._family_stats_locked(record.model_family)
        if state is JobState.COMPLETED:
            stats.completed_jobs += 1
        elif state is JobState.FAILED:
            stats.failed_jobs += 1
        if rate_limited:
            stats.rate_limited_jobs += 1
        if was_running:
            stats.finished_running_jobs += 1
            if record.started_at_us is not None:
                stats.total_running_us += max(0, now_us - record.started_at_us)

        record.state = state
        record.finished_at_us = now_us
        record.failure_message = message
        record.expires_at_us = now_us + self._finished_job_ttl_us
        record.lease_expires_at_us = 0

    def _expire_running_job_locked(self, record: _JobRecord, *, now_us: int) -> None:
        scheduler = self._families.get(record.model_family)
        if scheduler is not None:
            scheduler.adaptive.running_jobs = max(0, scheduler.adaptive.running_jobs - 1)
        self._transition_job_to_terminal_locked(
            record,
            now_us=now_us,
            state=JobState.FAILED,
            message="job expired before release",
            rate_limited=False,
        )

    def _fail_job_locked(
        self,
        job_id: str | None,
        *,
        now_us: int,
        message: str | None,
        rate_limited: bool,
    ) -> None:
        if job_id is None:
            return
        record = self._jobs.get(job_id)
        if record is None:
            raise JobNotFoundError(f"job_id={job_id!r} was not found")
        if record.state in (JobState.COMPLETED, JobState.FAILED):
            return
        self._transition_job_to_terminal_locked(
            record,
            now_us=now_us,
            state=JobState.FAILED,
            message=message,
            rate_limited=rate_limited,
        )

    def _remove_from_queue_locked(self, record: _JobRecord) -> None:
        scheduler = self._families.get(record.model_family)
        if scheduler is None:
            return
        try:
            scheduler.queue.remove(record.job_id)
        except ValueError:
            return

    def _is_concurrency_saturated_locked(
        self,
        scheduler: _FamilyScheduler,
        limits: ModelLimits,
    ) -> bool:
        max_concurrency = limits.max_concurrency
        if max_concurrency is None:
            return False
        return scheduler.adaptive.running_jobs >= max_concurrency

    def _daily_request_window_locked(
        self,
        record: _JobRecord,
    ) -> FixedWindow | DailyRequestLimitExceededError | None:
        limit = record.limits.rpd
        model_name = record.model_name
        if limit is None or model_name is None:
            return None

        now_epoch_seconds = self._wall_clock.now_epoch_seconds()
        window = fixed_window_for_epoch(now_epoch_seconds)
        bucket = self._daily_request_buckets.get((model_name, window.window_id))
        used_requests = 0 if bucket is None else bucket.used_requests
        if used_requests < limit:
            return window

        return DailyRequestLimitExceededError(
            model_name=model_name,
            limit=limit,
            retry_after_seconds=window.retry_after_seconds(
                now_epoch_seconds=now_epoch_seconds,
            ),
        )

    def _record_daily_request_locked(
        self,
        record: _JobRecord,
        *,
        window: FixedWindow,
    ) -> None:
        model_name = record.model_name
        if model_name is None or record.limits.rpd is None:
            return

        key = (model_name, window.window_id)
        bucket = self._daily_request_buckets.get(key)
        if bucket is None:
            bucket = _DailyRequestBucket(
                expires_at_epoch_seconds=window.expires_at_epoch_seconds,
            )
            self._daily_request_buckets[key] = bucket
        bucket.used_requests += 1
        bucket.expires_at_epoch_seconds = window.expires_at_epoch_seconds

    def _settle_actual_tokens_locked(
        self,
        *,
        scheduler: _FamilyScheduler,
        record: _JobRecord,
        actual_tokens: int,
        admission_costs: ShaperCosts,
        now_us: int,
    ) -> None:
        delta_tokens = actual_tokens - record.estimated_tokens
        if delta_tokens == 0:
            return

        delta_cost_us = compute_token_cost_us(
            tokens=abs(delta_tokens),
            effective_tpm=admission_costs.effective_tpm,
        )
        if delta_cost_us == 0:
            return
        if delta_tokens > 0:
            scheduler.shaper_state.token_next_free_us = (
                max(scheduler.shaper_state.token_next_free_us, now_us) + delta_cost_us
            )
        else:
            scheduler.shaper_state.token_next_free_us = max(
                now_us,
                scheduler.shaper_state.token_next_free_us - delta_cost_us,
            )
        scheduler.shaper_state.expires_at_us = compute_expires_at_us(
            now_us=now_us,
            request_next_free_us=scheduler.shaper_state.request_next_free_us,
            token_next_free_us=scheduler.shaper_state.token_next_free_us,
            costs=admission_costs,
        )

    def _apply_feedback_locked(
        self,
        *,
        scheduler: _FamilyScheduler,
        record: _JobRecord,
        actual_tokens: int,
        admission_costs: ShaperCosts,
        now_us: int,
        rate_limited: bool,
        retry_after_seconds: float | None,
    ) -> None:
        adaptive = scheduler.adaptive
        limits = record.limits

        if rate_limited:
            adaptive.slow_job_streak = 0
            adaptive.healthy_job_streak = 0
            adaptive.multiplier = self._clamp_multiplier(
                limits,
                adaptive.multiplier - limits.adaptive_adjustment_step_fraction,
            )
            self._apply_rate_limit_penalty_locked(
                scheduler=scheduler,
                costs=admission_costs,
                now_us=now_us,
                retry_after_seconds=retry_after_seconds,
            )
            return

        runtime_us = 0 if record.started_at_us is None else max(0, now_us - record.started_at_us)
        if actual_tokens <= 0 or runtime_us <= 0:
            self._apply_recovery_locked(adaptive=adaptive, limits=limits)
            return

        tokens_per_second = actual_tokens / (runtime_us / 1_000_000)
        baseline = adaptive.baseline_tokens_per_second
        if baseline is None:
            adaptive.baseline_tokens_per_second = tokens_per_second
            adaptive.slow_job_streak = 0
            adaptive.healthy_job_streak = 0
            return

        if tokens_per_second < baseline * limits.slow_job_ratio_threshold:
            adaptive.slow_job_streak += 1
            adaptive.healthy_job_streak = 0
            if adaptive.slow_job_streak >= limits.slow_job_penalty_count:
                adaptive.multiplier = self._clamp_multiplier(
                    limits,
                    adaptive.multiplier - limits.adaptive_adjustment_step_fraction,
                )
                adaptive.slow_job_streak = 0
        else:
            adaptive.slow_job_streak = 0
            self._apply_recovery_locked(adaptive=adaptive, limits=limits)

        adaptive.baseline_tokens_per_second = (baseline * 0.8) + (tokens_per_second * 0.2)

    def _apply_rate_limit_penalty_locked(
        self,
        *,
        scheduler: _FamilyScheduler,
        costs: ShaperCosts,
        now_us: int,
        retry_after_seconds: float | None,
    ) -> None:
        retry_after_us = 0
        if retry_after_seconds is not None:
            retry_after_us = int(retry_after_seconds * 1_000_000)
        scheduler.shaper_state.cooldown_until_us = max(
            scheduler.shaper_state.cooldown_until_us,
            now_us + max(costs.request_cost_us, costs.token_cost_us, retry_after_us),
        )
        if costs.request_cost_us > 0:
            scheduler.shaper_state.request_next_free_us = (
                max(scheduler.shaper_state.request_next_free_us, now_us) + costs.request_cost_us
            )
        else:
            scheduler.shaper_state.request_next_free_us = now_us
        if costs.token_cost_us > 0:
            scheduler.shaper_state.token_next_free_us = (
                max(scheduler.shaper_state.token_next_free_us, now_us) + costs.token_cost_us
            )
        else:
            scheduler.shaper_state.token_next_free_us = now_us
        scheduler.shaper_state.expires_at_us = compute_expires_at_us(
            now_us=now_us,
            request_next_free_us=scheduler.shaper_state.request_next_free_us,
            token_next_free_us=scheduler.shaper_state.token_next_free_us,
            costs=costs,
        )

    def _apply_recovery_locked(self, *, adaptive: _AdaptiveState, limits: ModelLimits) -> None:
        adaptive.healthy_job_streak += 1
        if adaptive.healthy_job_streak < limits.recovery_job_count:
            return
        adaptive.multiplier = self._clamp_multiplier(
            limits,
            adaptive.multiplier + limits.adaptive_adjustment_step_fraction,
        )
        adaptive.healthy_job_streak = 0

    def _clamp_multiplier(self, limits: ModelLimits, candidate: float) -> float:
        minimum = max(0.05, 1.0 - limits.adaptive_limit_range_fraction)
        maximum = 1.0
        return min(maximum, max(minimum, candidate))

    def _family_stats_locked(self, family: str) -> _FamilyStatisticsAccumulator:
        stats = self._statistics.get(family)
        if stats is None:
            stats = _FamilyStatisticsAccumulator()
            self._statistics[family] = stats
        return stats

    def _statistics_snapshot_from_families(
        self,
        families: tuple[FamilyStatistics, ...],
    ) -> StatisticsSnapshot:
        return StatisticsSnapshot(
            queued_jobs=sum(family.queued_jobs for family in families),
            running_jobs=sum(family.running_jobs for family in families),
            submitted_jobs=sum(family.submitted_jobs for family in families),
            started_jobs=sum(family.started_jobs for family in families),
            finished_running_jobs=sum(
                family.finished_running_jobs for family in families
            ),
            completed_jobs=sum(family.completed_jobs for family in families),
            failed_jobs=sum(family.failed_jobs for family in families),
            rate_limited_jobs=sum(family.rate_limited_jobs for family in families),
            total_wait_seconds=sum(family.total_wait_seconds for family in families),
            average_wait_seconds=(
                0.0
                if sum(family.started_jobs for family in families) == 0
                else sum(family.total_wait_seconds for family in families)
                / sum(family.started_jobs for family in families)
            ),
            total_running_seconds=sum(
                family.total_running_seconds for family in families
            ),
            average_running_seconds=(
                0.0
                if sum(family.finished_running_jobs for family in families) == 0
                else sum(family.total_running_seconds for family in families)
                / sum(family.finished_running_jobs for family in families)
            ),
            families=families,
        )
