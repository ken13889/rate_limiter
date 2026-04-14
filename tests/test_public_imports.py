from __future__ import annotations

from essential_rate_limiter import (
    DistributedRateLimiter,
    ModelBusyError,
    ModelLimits,
    RedisLimiterSettings,
    __version__,
    poll_model_queue_stats,
)


def test_top_level_import_surface_is_available() -> None:
    assert DistributedRateLimiter.__name__ == "DistributedRateLimiter"
    assert ModelBusyError.__name__ == "ModelBusyError"
    assert ModelLimits.__name__ == "ModelLimits"
    assert RedisLimiterSettings.__name__ == "RedisLimiterSettings"
    assert poll_model_queue_stats.__name__ == "poll_model_queue_stats"
    assert isinstance(__version__, str)
    assert __version__