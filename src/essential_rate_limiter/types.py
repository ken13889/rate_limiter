from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import ModelLimits


class QueuePriority(str, Enum):
    PRIORITY = "priority"
    STANDARD = "standard"


@dataclass(frozen=True, slots=True)
class LeaseInfo:
    job_id: str
    model: str
    estimated_tokens: int
    priority: QueuePriority
    waited_seconds: float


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


@dataclass(frozen=True, slots=True)
class ModelSnapshot:
    model: str
    priority_depth: int
    standard_depth: int
    running_count: int
    next_request_free_in_seconds: float
    next_token_free_in_seconds: float
    next_day_free_in_seconds: float
