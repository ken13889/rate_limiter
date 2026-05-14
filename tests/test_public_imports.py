from __future__ import annotations

from essential_rate_limiter import (
    CompletionFeedback,
    ErrorClassification,
    CompletionStatus,
    DistributedRateLimiter,
    JobResolutionError,
    ModelBusyError,
    ModelLimits,
    RateLimitBackoffSettings,
    RedisLimiterSettings,
    __version__,
    poll_model_queue_stats,
)
from essential_rate_limiter_retry import (
    LokiJsonFormatter,
    NoOpRetryMetrics,
    NoOpSpanRecorder,
    PrometheusRetryMetrics,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryExhaustedError,
    RetryPolicy,
    StreamInterruptedError,
    TempoSpanRecorder,
    UserVisibleError,
    default_exception_classifier,
    default_exception_feedback,
    default_result_feedback,
    maybe_tempo_span_recorder,
)


def test_top_level_import_surface_is_available() -> None:
    assert CompletionFeedback.__name__ == "CompletionFeedback"
    assert ErrorClassification.__name__ == "ErrorClassification"
    assert CompletionStatus.__name__ == "CompletionStatus"
    assert DistributedRateLimiter.__name__ == "DistributedRateLimiter"
    assert JobResolutionError.__name__ == "JobResolutionError"
    assert ModelBusyError.__name__ == "ModelBusyError"
    assert ModelLimits.__name__ == "ModelLimits"
    assert RateLimitBackoffSettings.__name__ == "RateLimitBackoffSettings"
    assert RedisLimiterSettings.__name__ == "RedisLimiterSettings"
    assert poll_model_queue_stats.__name__ == "poll_model_queue_stats"
    assert isinstance(__version__, str)
    assert __version__


def test_retry_package_import_surface_is_available() -> None:
    assert RateLimitedRetryExecutor.__name__ == "RateLimitedRetryExecutor"
    assert RateLimitedRequest.__name__ == "RateLimitedRequest"
    assert RetryPolicy.__name__ == "RetryPolicy"
    assert RetryExhaustedError.__name__ == "RetryExhaustedError"
    assert StreamInterruptedError.__name__ == "StreamInterruptedError"
    assert UserVisibleError.__name__ == "UserVisibleError"
    assert NoOpRetryMetrics.__name__ == "NoOpRetryMetrics"
    assert NoOpSpanRecorder.__name__ == "NoOpSpanRecorder"
    assert PrometheusRetryMetrics.__name__ == "PrometheusRetryMetrics"
    assert LokiJsonFormatter.__name__ == "LokiJsonFormatter"
    assert TempoSpanRecorder.__name__ == "TempoSpanRecorder"
    assert default_exception_classifier.__name__ == "default_exception_classifier"
    assert default_exception_feedback.__name__ == "default_exception_feedback"
    assert default_result_feedback.__name__ == "default_result_feedback"
    assert maybe_tempo_span_recorder.__name__ == "maybe_tempo_span_recorder"

