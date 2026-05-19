from __future__ import annotations

from essential_rate_limiter import (
    CompletionFeedback,
    ErrorClassification,
    CompletionStatus,
    DistributedRateLimiter,
    JobResolutionError,
    LokiJsonFormatter,
    ModelBusyError,
    ModelLimits,
    NoOpRetryMetrics,
    NoOpSpanRecorder,
    PrometheusRetryMetrics,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryLogPolicy,
    RetryObservability,
    RetryProgressCallback,
    RetryProgressEvent,
    RetryProgressStage,
    RateLimitBackoffSettings,
    RetryExhaustedError,
    RetryPolicy,
    RedisLimiterSettings,
    RetryStreamChunk,
    StreamInterruptedError,
    TempoSpanRecorder,
    UserVisibleError,
    __version__,
    default_exception_classifier,
    default_exception_feedback,
    default_result_feedback,
    maybe_tempo_span_recorder,
    poll_model_queue_stats,
)


def test_top_level_import_surface_is_available() -> None:
    assert CompletionFeedback.__name__ == "CompletionFeedback"
    assert ErrorClassification.__name__ == "ErrorClassification"
    assert CompletionStatus.__name__ == "CompletionStatus"
    assert DistributedRateLimiter.__name__ == "DistributedRateLimiter"
    assert JobResolutionError.__name__ == "JobResolutionError"
    assert ModelBusyError.__name__ == "ModelBusyError"
    assert ModelLimits.__name__ == "ModelLimits"
    assert RateLimitedRequest.__name__ == "RateLimitedRequest"
    assert RateLimitedRetryExecutor.__name__ == "RateLimitedRetryExecutor"
    assert RateLimitBackoffSettings.__name__ == "RateLimitBackoffSettings"
    assert RedisLimiterSettings.__name__ == "RedisLimiterSettings"
    assert RetryExhaustedError.__name__ == "RetryExhaustedError"
    assert RetryPolicy.__name__ == "RetryPolicy"
    assert StreamInterruptedError.__name__ == "StreamInterruptedError"
    assert UserVisibleError.__name__ == "UserVisibleError"
    assert poll_model_queue_stats.__name__ == "poll_model_queue_stats"
    assert isinstance(__version__, str)
    assert __version__


def test_retry_surface_is_available_from_main_package() -> None:
    assert RateLimitedRetryExecutor.__name__ == "RateLimitedRetryExecutor"
    assert RateLimitedRequest.__name__ == "RateLimitedRequest"
    assert RetryPolicy.__name__ == "RetryPolicy"
    assert RetryExhaustedError.__name__ == "RetryExhaustedError"
    assert StreamInterruptedError.__name__ == "StreamInterruptedError"
    assert UserVisibleError.__name__ == "UserVisibleError"
    assert NoOpRetryMetrics.__name__ == "NoOpRetryMetrics"
    assert NoOpSpanRecorder.__name__ == "NoOpSpanRecorder"
    assert PrometheusRetryMetrics.__name__ == "PrometheusRetryMetrics"
    assert RetryLogPolicy.__name__ == "RetryLogPolicy"
    assert RetryObservability.__name__ == "RetryObservability"
    assert RetryProgressCallback.__name__ == "RetryProgressCallback"
    assert RetryProgressEvent.__name__ == "RetryProgressEvent"
    assert RetryProgressStage.__name__ == "RetryProgressStage"
    assert RetryStreamChunk.__name__ == "RetryStreamChunk"
    assert LokiJsonFormatter.__name__ == "LokiJsonFormatter"
    assert TempoSpanRecorder.__name__ == "TempoSpanRecorder"
    assert default_exception_classifier.__name__ == "default_exception_classifier"
    assert default_exception_feedback.__name__ == "default_exception_feedback"
    assert default_result_feedback.__name__ == "default_result_feedback"
    assert maybe_tempo_span_recorder.__name__ == "maybe_tempo_span_recorder"

