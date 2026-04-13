from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TypedDict


class ModelLimitsDict(TypedDict, total=False):
    rpm: float | None
    tpm: float | None
    rpd: int | None
    RPM: float | None
    TPM: float | None
    RPD: int | None
    max_concurrency: int
    burst_seconds: float
    idle_ttl_seconds: float
    utilization_fraction: float
    adaptive_limit_range_fraction: float
    adaptive_adjustment_step_fraction: float
    slow_job_ratio_threshold: float
    slow_job_penalty_count: int
    recovery_job_count: int


@dataclass(frozen=True, slots=True)
class ModelLimits:
    rpm: float | None = None
    tpm: float | None = None
    rpd: int | None = None
    max_concurrency: int | None = None
    burst_seconds: float = 0.0
    idle_ttl_seconds: float = 300.0
    utilization_fraction: float = 1.0
    adaptive_limit_range_fraction: float = 0.0
    adaptive_adjustment_step_fraction: float = 0.05
    slow_job_ratio_threshold: float = 0.6
    slow_job_penalty_count: int = 3
    recovery_job_count: int = 5

    def __post_init__(self) -> None:
        if self.rpm is not None and self.rpm <= 0:
            raise ValueError("rpm must be > 0 when provided")
        if self.tpm is not None and self.tpm <= 0:
            raise ValueError("tpm must be > 0 when provided")
        if self.rpd is not None and self.rpd <= 0:
            raise ValueError("rpd must be > 0 when provided")
        if self.max_concurrency is not None and self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be > 0 when provided")
        if self.burst_seconds < 0:
            raise ValueError("burst_seconds must be >= 0")
        if self.idle_ttl_seconds <= 0:
            raise ValueError("idle_ttl_seconds must be > 0")
        if self.utilization_fraction <= 0 or self.utilization_fraction > 1:
            raise ValueError("utilization_fraction must be > 0 and <= 1")
        if self.adaptive_limit_range_fraction < 0 or self.adaptive_limit_range_fraction >= 1:
            raise ValueError("adaptive_limit_range_fraction must be >= 0 and < 1")
        if (
            self.adaptive_adjustment_step_fraction <= 0
            or self.adaptive_adjustment_step_fraction > 1
        ):
            raise ValueError("adaptive_adjustment_step_fraction must be > 0 and <= 1")
        if self.slow_job_ratio_threshold <= 0 or self.slow_job_ratio_threshold >= 1:
            raise ValueError("slow_job_ratio_threshold must be > 0 and < 1")
        if self.slow_job_penalty_count <= 0:
            raise ValueError("slow_job_penalty_count must be > 0")
        if self.recovery_job_count <= 0:
            raise ValueError("recovery_job_count must be > 0")


type ModelLimitsLike = ModelLimits | ModelLimitsDict | Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Permit:
    job_id: str
    model_family: str
    estimated_tokens: int
    waited_seconds: float
    model_name: str | None = None


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class JobStatus:
    job_id: str
    model_family: str
    estimated_tokens: int
    state: JobState
    queue_position: int | None
    waited_seconds: float
    actual_tokens: int | None = None
    running_jobs_in_family: int = 0
    adaptive_multiplier: float = 1.0
    failure_message: str | None = None
    model_name: str | None = None


@dataclass(frozen=True, slots=True)
class FamilyStatistics:
    model_family: str
    queued_jobs: int
    running_jobs: int
    submitted_jobs: int
    started_jobs: int
    finished_running_jobs: int
    completed_jobs: int
    failed_jobs: int
    rate_limited_jobs: int
    total_wait_seconds: float
    average_wait_seconds: float
    total_running_seconds: float
    average_running_seconds: float


@dataclass(frozen=True, slots=True)
class StatisticsSnapshot:
    queued_jobs: int
    running_jobs: int
    submitted_jobs: int
    started_jobs: int
    finished_running_jobs: int
    completed_jobs: int
    failed_jobs: int
    rate_limited_jobs: int
    total_wait_seconds: float
    average_wait_seconds: float
    total_running_seconds: float
    average_running_seconds: float
    families: tuple[FamilyStatistics, ...]


def normalize_model_limits(model_limits: ModelLimitsLike) -> ModelLimits:
    if isinstance(model_limits, ModelLimits):
        return model_limits

    if not isinstance(model_limits, Mapping):
        raise TypeError("model_limits must be a ModelLimits instance or a mapping")

    def to_float(value: object) -> float:
        if isinstance(value, bool):
            raise TypeError("boolean values are not valid numeric limits")
        if isinstance(value, int | float | str):
            return float(value)
        raise TypeError(f"unsupported numeric value: {value!r}")

    def to_int(value: object) -> int:
        if isinstance(value, bool):
            raise TypeError("boolean values are not valid integer limits")
        if isinstance(value, int):
            return value
        if isinstance(value, float | str):
            return int(value)
        raise TypeError(f"unsupported integer value: {value!r}")

    def pick(*keys: str, default: float | None = None) -> float:
        for key in keys:
            value = model_limits.get(key)
            if value is not None:
                return to_float(value)
        if default is None:
            key_list = ", ".join(keys)
            raise KeyError(f"model_limits is missing one of: {key_list}")
        return default

    def pick_int(*keys: str, default: int | None = None) -> int:
        for key in keys:
            value = model_limits.get(key)
            if value is not None:
                return to_int(value)
        if default is None:
            key_list = ", ".join(keys)
            raise KeyError(f"model_limits is missing one of: {key_list}")
        return default

    def pick_optional_int(*keys: str) -> int | None:
        for key in keys:
            value = model_limits.get(key)
            if value is not None:
                return to_int(value)
        return None

    def pick_optional_float(*keys: str) -> float | None:
        for key in keys:
            if key not in model_limits:
                continue
            value = model_limits.get(key)
            if value is None:
                return None
            return to_float(value)
        return None

    return ModelLimits(
        rpm=pick_optional_float("rpm", "RPM"),
        tpm=pick_optional_float("tpm", "TPM"),
        rpd=pick_optional_int("rpd", "RPD"),
        max_concurrency=pick_optional_int("max_concurrency"),
        burst_seconds=pick("burst_seconds", default=0.0),
        idle_ttl_seconds=pick("idle_ttl_seconds", default=300.0),
        utilization_fraction=pick("utilization_fraction", default=1.0),
        adaptive_limit_range_fraction=pick("adaptive_limit_range_fraction", default=0.0),
        adaptive_adjustment_step_fraction=pick("adaptive_adjustment_step_fraction", default=0.05),
        slow_job_ratio_threshold=pick("slow_job_ratio_threshold", default=0.6),
        slow_job_penalty_count=pick_int("slow_job_penalty_count", default=3),
        recovery_job_count=pick_int("recovery_job_count", default=5),
    )


def validate_model_family(model_family: str) -> str:
    family = model_family.strip()
    if not family:
        raise ValueError("model_family must be a non-empty string")
    return family


def validate_estimated_tokens(estimated_tokens: int) -> int:
    if estimated_tokens <= 0:
        raise ValueError("estimated_tokens must be > 0")
    return estimated_tokens


def validate_model_name(model_name: str | None) -> str | None:
    if model_name is None:
        return None
    candidate = model_name.strip()
    if not candidate:
        raise ValueError("model_name must be a non-empty string")
    return candidate


def validate_model_name_for_limits(
    model_name: str | None,
    model_limits: ModelLimits,
) -> str | None:
    candidate = validate_model_name(model_name)
    if model_limits.rpd is not None and candidate is None:
        raise ValueError("model_name must be provided when model_limits includes rpd")
    return candidate


def validate_job_id(job_id: str | None) -> str | None:
    if job_id is None:
        return None
    candidate = job_id.strip()
    if not candidate:
        raise ValueError("job_id must be a non-empty string")
    return candidate


def validate_actual_tokens(actual_tokens: int | None) -> int | None:
    if actual_tokens is None:
        return None
    if actual_tokens < 0:
        raise ValueError("actual_tokens must be >= 0")
    return actual_tokens


def validate_retry_after_seconds(retry_after_seconds: float | None) -> float | None:
    if retry_after_seconds is None:
        return None
    if retry_after_seconds < 0:
        raise ValueError("retry_after_seconds must be >= 0")
    return retry_after_seconds
