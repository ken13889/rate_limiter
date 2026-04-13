from __future__ import annotations

import math
from dataclasses import dataclass

from .types import ModelLimits

MICROSECONDS_PER_MINUTE = 60_000_000
MICROSECONDS_PER_SECOND = 1_000_000
MILLISECONDS_PER_SECOND = 1_000


@dataclass(slots=True)
class FamilyState:
    request_next_free_us: int = 0
    token_next_free_us: int = 0
    cooldown_until_us: int = 0
    expires_at_us: int = 0


@dataclass(frozen=True, slots=True)
class AttemptResult:
    admitted: bool
    retry_after_us: int
    expires_at_us: int


@dataclass(frozen=True, slots=True)
class ShaperCosts:
    effective_rpm: float | None
    effective_tpm: float | None
    request_cost_us: int
    token_cost_us: int
    burst_us: int
    idle_ttl_us: int


def compute_costs(
    limits: ModelLimits,
    estimated_tokens: int,
    *,
    adaptive_multiplier: float = 1.0,
) -> ShaperCosts:
    effective_rpm = None
    if limits.rpm is not None:
        effective_rpm = limits.rpm * limits.utilization_fraction * adaptive_multiplier

    effective_tpm = None
    if limits.tpm is not None:
        effective_tpm = limits.tpm * limits.utilization_fraction * adaptive_multiplier

    request_cost_us = 0
    if effective_rpm is not None:
        request_cost_us = max(1, math.ceil(MICROSECONDS_PER_MINUTE / effective_rpm))

    token_cost_us = compute_token_cost_us(tokens=estimated_tokens, effective_tpm=effective_tpm)
    burst_us = max(0, math.floor(limits.burst_seconds * MICROSECONDS_PER_SECOND))
    idle_ttl_us = max(1, math.floor(limits.idle_ttl_seconds * MICROSECONDS_PER_SECOND))
    return ShaperCosts(
        effective_rpm=effective_rpm,
        effective_tpm=effective_tpm,
        request_cost_us=request_cost_us,
        token_cost_us=token_cost_us,
        burst_us=burst_us,
        idle_ttl_us=idle_ttl_us,
    )


def compute_expires_at_us(
    *,
    now_us: int,
    request_next_free_us: int,
    token_next_free_us: int,
    costs: ShaperCosts,
) -> int:
    drain_horizon_us = max(request_next_free_us, token_next_free_us) + costs.burst_us
    return max(now_us + costs.idle_ttl_us, drain_horizon_us + MICROSECONDS_PER_SECOND)


def try_admit(
    *,
    state: FamilyState,
    now_us: int,
    costs: ShaperCosts,
) -> AttemptResult:
    allowed_at_us = now_us + retry_after_us(state=state, now_us=now_us, costs=costs)

    if allowed_at_us > now_us:
        return AttemptResult(
            admitted=False,
            retry_after_us=allowed_at_us - now_us,
            expires_at_us=state.expires_at_us,
        )

    state.request_next_free_us = _advance_next_free_us(
        current_next_free_us=state.request_next_free_us,
        now_us=now_us,
        cost_us=costs.request_cost_us,
    )
    state.token_next_free_us = _advance_next_free_us(
        current_next_free_us=state.token_next_free_us,
        now_us=now_us,
        cost_us=costs.token_cost_us,
    )
    state.expires_at_us = compute_expires_at_us(
        now_us=now_us,
        request_next_free_us=state.request_next_free_us,
        token_next_free_us=state.token_next_free_us,
        costs=costs,
    )
    return AttemptResult(admitted=True, retry_after_us=0, expires_at_us=state.expires_at_us)


def ttl_ms_from_expires_at(*, now_us: int, expires_at_us: int) -> int:
    remaining_us = max(1, expires_at_us - now_us)
    return max(1, math.ceil(remaining_us / MILLISECONDS_PER_SECOND))


def retry_after_us(
    *,
    state: FamilyState,
    now_us: int,
    costs: ShaperCosts,
) -> int:
    request_ready_us = now_us
    if costs.request_cost_us > 0:
        request_ready_us = max(now_us, state.request_next_free_us - costs.burst_us)

    token_ready_us = now_us
    if costs.token_cost_us > 0:
        token_ready_us = max(now_us, state.token_next_free_us - costs.burst_us)

    allowed_at_us = max(request_ready_us, token_ready_us, state.cooldown_until_us)
    return max(0, allowed_at_us - now_us)


def compute_token_cost_us(*, tokens: int, effective_tpm: float | None) -> int:
    if tokens <= 0 or effective_tpm is None:
        return 0
    return max(1, math.ceil((MICROSECONDS_PER_MINUTE * tokens) / effective_tpm))


def _advance_next_free_us(*, current_next_free_us: int, now_us: int, cost_us: int) -> int:
    if cost_us <= 0:
        return now_us
    return max(current_next_free_us, now_us) + cost_us
