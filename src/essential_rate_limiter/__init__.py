from importlib.metadata import PackageNotFoundError, version

from .config import (
    AdaptivePolicySettings,
    ModelLimits,
    RateLimitBackoffSettings,
    RedisLimiterSettings,
)
from .errors import (
    AcquireTimeoutError,
    CleanupFailureError,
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
from .retry import (
    AttemptContext,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryDecision,
    RetryPolicy,
    default_exception_classifier,
    default_exception_feedback,
    default_result_feedback,
)
from .retry_errors import RetryExhaustedError, StreamInterruptedError, UserVisibleError
from .retry_observability import (
    LokiJsonFormatter,
    NoOpRetryMetrics,
    NoOpSpanRecorder,
    PrometheusRetryMetrics,
    TempoSpanRecorder,
    maybe_tempo_span_recorder,
)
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
    "AttemptContext",
    "CleanupFailureError",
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
    "LokiJsonFormatter",
    "ModelBusyError",
    "ModelLimits",
    "ModelQueueEstimate",
    "ModelQueueEstimateRequest",
    "ModelQueueMonitorRequest",
    "ModelQueueStats",
    "ModelQueueWarning",
    "ModelSnapshot",
    "NoOpRetryMetrics",
    "NoOpSpanRecorder",
    "QueueEstimate",
    "QueuePriority",
    "QueueWarningKind",
    "PrometheusRetryMetrics",
    "RateLimitedRequest",
    "RateLimitedRetryExecutor",
    "RateLimitBackoffSettings",
    "RateLimiterError",
    "RetryDecision",
    "RetryExhaustedError",
    "RetryPolicy",
    "RedisLimiterSettings",
    "StreamInterruptedError",
    "TempoSpanRecorder",
    "UserVisibleError",
    "__version__",
    "collect_model_queue_stats",
    "default_exception_classifier",
    "default_exception_feedback",
    "default_result_feedback",
    "maybe_tempo_span_recorder",
    "poll_model_queue_stats",
]
