from importlib.metadata import PackageNotFoundError, version

from .config import (
    AdaptivePolicySettings,
    ModelLimits,
    RateLimitBackoffSettings,
    RedisLimiterSettings,
)
from .errors import (
    AcquireTimeoutError,
    ConfigurationMismatchError,
    CoordinationStateLostError,
    DuplicateJobError,
    JobResolutionError,
    LeaseLostError,
    LeaseNotFoundError,
    ModelBusyError,
    RateLimiterError,
)
from .limiter import DistributedRateLimiter
from .monitoring import collect_model_queue_stats, poll_model_queue_stats
from .types import (
    CompletionFeedback,
    ErrorClassification,
    CompletionStatus,
    LeaseInfo,
    ModelQueueEstimate,
    ModelQueueEstimateRequest,
    ModelQueueMonitorRequest,
    ModelQueueStats,
    ModelQueueWarning,
    ModelSnapshot,
    QueueEstimate,
    QueuePriority,
    QueueWarningKind,
)

try:
    __version__ = version("essential-rate-limiter")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "AcquireTimeoutError",
    "AdaptivePolicySettings",
    "CompletionFeedback",
    "ErrorClassification",
    "CompletionStatus",
    "ConfigurationMismatchError",
    "CoordinationStateLostError",
    "DistributedRateLimiter",
    "DuplicateJobError",
    "JobResolutionError",
    "LeaseInfo",
    "LeaseLostError",
    "LeaseNotFoundError",
    "ModelBusyError",
    "ModelLimits",
    "ModelQueueEstimate",
    "ModelQueueEstimateRequest",
    "ModelQueueMonitorRequest",
    "ModelQueueStats",
    "ModelQueueWarning",
    "ModelSnapshot",
    "QueueEstimate",
    "QueuePriority",
    "QueueWarningKind",
    "RateLimitBackoffSettings",
    "RateLimiterError",
    "RedisLimiterSettings",
    "__version__",
    "collect_model_queue_stats",
    "poll_model_queue_stats",
]
