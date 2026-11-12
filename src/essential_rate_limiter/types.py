from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

from .config import ModelLimits

ChunkT = TypeVar("ChunkT")


class QueuePriority(str, Enum):
    PRIORITY = "priority"
    STANDARD = "standard"


class CompletionStatus(str, Enum):
    SUCCESS = "success"
    ERROR = "error"
    RATE_LIMITED = "rate_limited"


class ErrorClassification(str, Enum):
    PROVIDER_TRANSIENT = "provider_transient"
    PROVIDER_OVERLOADED = "provider_overloaded"
    PROVIDER_PERMANENT = "provider_permanent"
    CALLER = "caller"
    INTERNAL = "internal"
    UNKNOWN = "unknown"


class RetryProgressStage(str, Enum):
    JOB_STARTED = "job_started"
    WAITING_FOR_CAPACITY = "waiting_for_capacity"
    ATTEMPT_STARTED = "attempt_started"
    RETRY_SCHEDULED = "retry_scheduled"
    QUEUE_DEFERRAL_RESCHEDULED = "queue_deferral_rescheduled"
    JOB_SUCCEEDED = "job_succeeded"
    JOB_FAILED = "job_failed"


@dataclass(frozen=True, slots=True)
class RetryProgressEvent:
    stage: RetryProgressStage
    provider: str
    model: str
    operation: str
    base_job_id: str
    streaming: bool
    attempt_number: int | None = None
    max_attempts: int | None = None
    limiter_job_id: str | None = None
    retryable: bool | None = None
    reason: str | None = None
    retry_delay_seconds: float | None = None
    queue_position: int | None = None
    wait_seconds: float | None = None
    execution_seconds: float | None = None
    message: str | None = None
    eta_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class RetryStreamChunk(Generic[ChunkT]):
    chunk: ChunkT


@dataclass(frozen=True, slots=True)
class LeaseInfo:
    job_id: str
    model: str
    estimated_tokens: int
    priority: QueuePriority
    waited_seconds: float


@dataclass(frozen=True, slots=True)
class CompletionFeedback:
    status: CompletionStatus = CompletionStatus.SUCCESS
    output_tokens: int | None = None
    total_tokens: int | None = None
    elapsed_seconds: float | None = None
    rate_limit_retry_after_seconds: float | None = None
    error_classification: ErrorClassification | None = None

    def __post_init__(self) -> None:
        if self.output_tokens is not None and self.output_tokens < 0:
            raise ValueError("output_tokens must be >= 0")
        if self.total_tokens is not None and self.total_tokens < 0:
            raise ValueError("total_tokens must be >= 0")
        if (
            self.output_tokens is not None
            and self.total_tokens is not None
            and self.output_tokens > self.total_tokens
        ):
            raise ValueError("output_tokens must be <= total_tokens")
        if self.elapsed_seconds is not None:
            if not math.isfinite(self.elapsed_seconds):
                raise ValueError("elapsed_seconds must be finite")
            if self.elapsed_seconds < 0:
                raise ValueError("elapsed_seconds must be >= 0")
        if self.rate_limit_retry_after_seconds is not None:
            if not math.isfinite(self.rate_limit_retry_after_seconds):
                raise ValueError("rate_limit_retry_after_seconds must be finite")
            if self.rate_limit_retry_after_seconds < 0:
                raise ValueError("rate_limit_retry_after_seconds must be >= 0")
        if self.status == CompletionStatus.SUCCESS and self.error_classification is not None:
            raise ValueError("error_classification must be omitted for successful feedback")


@dataclass(frozen=True, slots=True)
class QueueEstimate:
    eta_seconds: float
    queue_position: int | None
    priority_depth: int
    standard_depth: int


@dataclass(frozen=True, slots=True)
class ModelQueueEstimateRequest:
    model: str
    limits: ModelLimits
    estimated_tokens: int
    priority: bool = False
    busy_threshold_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ModelQueueEstimate:
    model: str
    queue_length: int
    eta_seconds: float
    queue_position: int | None
    priority_depth: int
    standard_depth: int


class QueueWarningKind(str, Enum):
    QUEUE_LENGTH = "queue_length"
    ETA_SECONDS = "eta_seconds"


@dataclass(frozen=True, slots=True)
class ModelQueueMonitorRequest:
    model: str
    limits: ModelLimits
    estimated_tokens: int
    priority: bool = False
    busy_threshold_seconds: float | None = None
    warning_queue_length: int | None = None
    warning_eta_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ModelQueueWarning:
    model: str
    kind: QueueWarningKind
    threshold: float
    observed: float
    message: str


@dataclass(frozen=True, slots=True)
class ModelQueueStats:
    model: str
    queue_length: int
    eta_seconds: float
    queue_position: int | None
    running_count: int
    priority_depth: int
    standard_depth: int
    next_request_free_in_seconds: float
    next_token_free_in_seconds: float
    next_day_free_in_seconds: float
    warnings: tuple[ModelQueueWarning, ...]
    adaptive_window_constrained_successes: int | None = None


@dataclass(frozen=True, slots=True)
class ModelSnapshot:
    model: str
    priority_depth: int
    standard_depth: int
    running_count: int
    next_request_free_in_seconds: float
    next_token_free_in_seconds: float
    next_day_free_in_seconds: float
    adaptive_target_rpm: float | None = None
    adaptive_effective_rpm: float | None = None
    adaptive_cooldown_remaining_seconds: float | None = None
    adaptive_window_successes: int | None = None
    adaptive_window_constrained_successes: int | None = None
    adaptive_window_rate_limits: int | None = None
    adaptive_window_slowdowns: int | None = None
    adaptive_last_transition_reason: str | None = None
    rate_limit_backoff_remaining_seconds: float | None = None
    rate_limit_backoff_level: float | None = None
    rate_limit_backoff_last_penalty_seconds: float | None = None
    admitted_total: int = 0
