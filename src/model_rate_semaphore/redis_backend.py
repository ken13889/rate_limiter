from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Final, cast

from .clock import DEFAULT_DAILY_LIMIT_RETENTION_WINDOWS, DEFAULT_DAILY_LIMIT_WINDOW_SECONDS
from .errors import (
    AcquireTimeoutError,
    DailyRequestLimitExceededError,
    DuplicateJobError,
    JobNotFoundError,
    RateSemaphoreError,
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

if TYPE_CHECKING:
    from redis.asyncio.client import Redis
else:
    Redis = Any


_LOGGER = logging.getLogger("model_rate_semaphore.redis")
DEFAULT_FAMILY_REGISTRY_IDLE_TTL_SECONDS: Final[float] = 3_600.0


ACQUIRE_LUA: Final[str] = r'''
local family_key = KEYS[1]
local queue_key = KEYS[2]
local running_key = KEYS[3]
local job_key = KEYS[4]
local stats_key = KEYS[5]
local registry_key = KEYS[6]

local job_key_prefix = ARGV[1]
local base_prefix = string.sub(job_key_prefix, 1, #job_key_prefix - 5)
local family = ARGV[2]
local family_digest = ARGV[3]
local job_id = ARGV[4]
local model_name = ARGV[5]
local model_digest = ARGV[6]
local register_if_missing = ARGV[7] == '1'
local estimated_tokens = tonumber(ARGV[8])
local config_signature = ARGV[9]
local config_rpm = tonumber(ARGV[10])
local config_tpm = tonumber(ARGV[11])
local config_rpd = tonumber(ARGV[12]) or 0
local config_max_concurrency = tonumber(ARGV[13]) or 0
local config_burst_us = tonumber(ARGV[14])
local config_idle_ttl_us = tonumber(ARGV[15])
local config_utilization_fraction = tonumber(ARGV[16])
local config_adaptive_range = tonumber(ARGV[17])
local config_adjustment_step = tonumber(ARGV[18])
local config_slow_job_ratio = tonumber(ARGV[19])
local config_slow_job_penalty_count = tonumber(ARGV[20])
local config_recovery_job_count = tonumber(ARGV[21])
local poll_interval_us = tonumber(ARGV[22])
local active_job_ttl_ms = tonumber(ARGV[23])
local finished_job_ttl_ms = tonumber(ARGV[24])
local family_registry_idle_ttl_ms = tonumber(ARGV[25])
local daily_limit_window_seconds = tonumber(ARGV[26])
local daily_limit_retention_windows = tonumber(ARGV[27])

local time_parts = redis.call('TIME')
local now_epoch_seconds = tonumber(time_parts[1])
local now_us = (tonumber(time_parts[1]) * 1000000) + tonumber(time_parts[2])

local function compute_request_cost_us(effective_rpm)
    if not effective_rpm or effective_rpm <= 0 then
        return 0
    end
    return math.max(1, math.ceil(60000000 / effective_rpm))
end

local function compute_token_cost_us(tokens, effective_tpm)
    if tokens <= 0 or not effective_tpm or effective_tpm <= 0 then
        return 0
    end
    return math.max(1, math.ceil((60000000 * tokens) / effective_tpm))
end

local function compute_expires_at_us(request_next_free_us, token_next_free_us, burst_us, idle_ttl_us)
    local drain_horizon_us = math.max(request_next_free_us, token_next_free_us) + burst_us
    return math.max(now_us + idle_ttl_us, drain_horizon_us + 1000000)
end

local function compute_daily_counter_ttl_ms(retry_after_us)
    local retention_ms = math.max(0, daily_limit_retention_windows - 1)
    retention_ms = retention_ms * daily_limit_window_seconds * 1000
    return math.max(1, math.ceil(retry_after_us / 1000) + retention_ms)
end

local function daily_quota_state()
    if config_rpd <= 0 then
        return nil
    end

    local window_id = math.floor(now_epoch_seconds / daily_limit_window_seconds)
    local window_end_epoch_seconds = (window_id + 1) * daily_limit_window_seconds
    local retry_after_us = math.max(1, (window_end_epoch_seconds * 1000000) - now_us)
    local counter_key = base_prefix .. ':rpd:' .. model_digest .. ':' .. window_id
    local used_requests = tonumber(redis.call('GET', counter_key)) or 0
    return {
        counter_key,
        used_requests,
        retry_after_us,
        compute_daily_counter_ttl_ms(retry_after_us),
    }
end

local function consume_daily_quota(state)
    if not state then
        return
    end

    redis.call('INCR', state[1])
    local ttl_ms = redis.call('PTTL', state[1])
    if ttl_ms < 0 then
        redis.call('PEXPIRE', state[1], state[4])
    end
end

local function clamp_multiplier(candidate)
    local minimum = math.max(0.05, 1.0 - config_adaptive_range)
    local maximum = 1.0
    if candidate < minimum then
        return minimum
    end
    if candidate > maximum then
        return maximum
    end
    return candidate
end

local function refresh_family_ttl_ms(idle_ttl_us)
    local running_jobs = redis.call('ZCARD', running_key)
    local queue_depth = redis.call('ZCARD', queue_key)
    local expires_at_us = tonumber(redis.call('HGET', family_key, 'expires_at_us')) or 0
    local ttl_ms = active_job_ttl_ms
    local registry_ttl_ms = active_job_ttl_ms

    if running_jobs == 0 and queue_depth == 0 then
        if expires_at_us == 0 then
            ttl_ms = math.max(1, math.ceil(idle_ttl_us / 1000))
        else
            ttl_ms = math.max(1, math.ceil(math.max(1, expires_at_us - now_us) / 1000))
        end
        registry_ttl_ms = family_registry_idle_ttl_ms
    elseif expires_at_us > 0 then
        ttl_ms = math.max(active_job_ttl_ms, math.ceil(math.max(1, expires_at_us - now_us) / 1000))
        registry_ttl_ms = ttl_ms
    end

    redis.call('PEXPIRE', family_key, ttl_ms)
    redis.call('PEXPIRE', queue_key, ttl_ms)
    redis.call('PEXPIRE', running_key, ttl_ms)
    redis.call('PEXPIRE', stats_key, registry_ttl_ms)
    redis.call('SET', registry_key, family_digest, 'PX', registry_ttl_ms)
end

local function init_family_if_needed()
    local existing_signature = redis.call('HGET', family_key, 'config_signature')
    if existing_signature and existing_signature ~= config_signature then
        local queue_depth = redis.call('ZCARD', queue_key)
        local running_jobs = redis.call('ZCARD', running_key)
        local expires_at_us = tonumber(redis.call('HGET', family_key, 'expires_at_us')) or 0
        if queue_depth > 0 or running_jobs > 0 or (expires_at_us ~= 0 and now_us < expires_at_us) then
            return false
        end
        redis.call('DEL', family_key)
        existing_signature = false
    end

    if not existing_signature then
        redis.call(
            'HSET',
            family_key,
            'config_signature', config_signature,
            'config_rpm', config_rpm or '',
            'config_tpm', config_tpm or '',
            'config_max_concurrency', config_max_concurrency,
            'config_burst_us', config_burst_us,
            'config_idle_ttl_us', config_idle_ttl_us,
            'config_utilization_fraction', config_utilization_fraction,
            'config_adaptive_range', config_adaptive_range,
            'config_adjustment_step', config_adjustment_step,
            'config_slow_job_ratio', config_slow_job_ratio,
            'config_slow_job_penalty_count', config_slow_job_penalty_count,
            'config_recovery_job_count', config_recovery_job_count,
            'adaptive_multiplier', 1.0,
            'baseline_tokens_per_second', '',
            'slow_job_streak', 0,
            'healthy_job_streak', 0,
            'request_next_free_us', 0,
            'token_next_free_us', 0,
            'expires_at_us', 0,
            'queue_seq', 0,
            'cooldown_until_us', 0
        )
    end
    return true
end

local function reap_stale_running_jobs()
    local stale_job_ids = redis.call('ZRANGEBYSCORE', running_key, '-inf', now_us)
    for _, stale_job_id in ipairs(stale_job_ids) do
        local stale_job_key = job_key_prefix .. stale_job_id
        local stale_state = redis.call('HGET', stale_job_key, 'state')
        if stale_state == 'running' then
            local started_at_us = tonumber(redis.call('HGET', stale_job_key, 'started_at_us')) or now_us
            redis.call(
                'HSET',
                stale_job_key,
                'state', 'failed',
                'finished_at_us', now_us,
                'failure_message', 'job expired before release',
                'expires_at_us', now_us + (finished_job_ttl_ms * 1000)
            )
            redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
            redis.call('HINCRBY', stats_key, 'finished_running_jobs', 1)
            redis.call('HINCRBY', stats_key, 'failed_jobs', 1)
            redis.call('HINCRBY', stats_key, 'total_running_us', math.max(0, now_us - started_at_us))
            redis.call('PEXPIRE', stale_job_key, finished_job_ttl_ms)
        end
    end
    if #stale_job_ids > 0 then
        redis.call('ZREMRANGEBYSCORE', running_key, '-inf', now_us)
    end
end

local function cleanup_queue_head()
    while true do
        local head_job_id = redis.call('ZRANGE', queue_key, 0, 0)[1]
        if not head_job_id then
            return nil
        end

        local head_job_key = job_key_prefix .. head_job_id
        local head_state = redis.call('HGET', head_job_key, 'state')
        if head_state == 'queued' then
            return head_job_id
        end

        redis.call('ZREM', queue_key, head_job_id)
    end
end

local function queued_job_rank(job_id_value)
    local rank = redis.call('ZRANK', queue_key, job_id_value)
    if not rank then
        return nil
    end
    return rank + 1
end

local function compute_admission(tokens)
    local adaptive_multiplier = tonumber(redis.call('HGET', family_key, 'adaptive_multiplier')) or 1.0
    adaptive_multiplier = clamp_multiplier(adaptive_multiplier)
    local request_next_free_us = tonumber(redis.call('HGET', family_key, 'request_next_free_us')) or 0
    local token_next_free_us = tonumber(redis.call('HGET', family_key, 'token_next_free_us')) or 0
    local cooldown_until_us = tonumber(redis.call('HGET', family_key, 'cooldown_until_us')) or 0
    local effective_rpm = 0
    if config_rpm and config_rpm > 0 then
        effective_rpm = config_rpm * config_utilization_fraction * adaptive_multiplier
    end
    local effective_tpm = 0
    if config_tpm and config_tpm > 0 then
        effective_tpm = config_tpm * config_utilization_fraction * adaptive_multiplier
    end
    local request_cost_us = compute_request_cost_us(effective_rpm)
    local token_cost_us = compute_token_cost_us(tokens, effective_tpm)
    local request_ready_us = now_us
    if request_cost_us > 0 then
        request_ready_us = math.max(now_us, request_next_free_us - config_burst_us)
    end
    local token_ready_us = now_us
    if token_cost_us > 0 then
        token_ready_us = math.max(now_us, token_next_free_us - config_burst_us)
    end
    local allowed_at_us = math.max(request_ready_us, token_ready_us, cooldown_until_us)

    return {
        adaptive_multiplier,
        request_next_free_us,
        token_next_free_us,
        request_cost_us,
        token_cost_us,
        effective_tpm,
        allowed_at_us,
    }
end

local function concurrency_blocked()
    if config_max_concurrency <= 0 then
        return false
    end
    return redis.call('ZCARD', running_key) >= config_max_concurrency
end

if not init_family_if_needed() then
    return { 'error', 'limit_mismatch' }
end

reap_stale_running_jobs()

local current_state = redis.call('HGET', job_key, 'state')
if not current_state then
    if not register_if_missing then
        return { 'error', 'job_missing' }
    end

    local queue_seq = redis.call('HINCRBY', family_key, 'queue_seq', 1)
    redis.call(
        'HSET',
        job_key,
        'family', family,
        'family_digest', family_digest,
        'model_name', model_name,
        'model_digest', model_digest,
        'estimated_tokens', estimated_tokens,
        'submitted_at_us', now_us,
        'state', 'queued',
        'started_at_us', '',
        'finished_at_us', '',
        'actual_tokens', '',
        'failure_message', '',
        'queue_seq', queue_seq,
        'admission_effective_tpm', '',
        'admission_request_cost_us', '',
        'admission_token_cost_us', '',
        'admission_burst_us', '',
        'admission_idle_ttl_us', '',
        'expires_at_us', 0
    )
    redis.call('ZADD', queue_key, queue_seq, job_id)
    redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
    redis.call('HINCRBY', stats_key, 'submitted_jobs', 1)
    redis.call('PEXPIRE', job_key, active_job_ttl_ms)
    current_state = 'queued'
else
    local stored_family = redis.call('HGET', job_key, 'family')
    local stored_model_name = redis.call('HGET', job_key, 'model_name') or ''
    local stored_estimated_tokens = tonumber(redis.call('HGET', job_key, 'estimated_tokens')) or 0
    if stored_family ~= family or stored_model_name ~= model_name or stored_estimated_tokens ~= estimated_tokens then
        return { 'error', 'duplicate_job' }
    end

    if current_state == 'running' then
        return { 'error', 'duplicate_job' }
    end

    if current_state == 'completed' or current_state == 'failed' then
        return { 'error', 'job_finished' }
    end

    local current_rank = redis.call('ZRANK', queue_key, job_id)
    if not current_rank then
        local queue_seq = tonumber(redis.call('HGET', job_key, 'queue_seq'))
        if not queue_seq then
            queue_seq = redis.call('HINCRBY', family_key, 'queue_seq', 1)
            redis.call('HSET', job_key, 'queue_seq', queue_seq)
        end
        redis.call('ZADD', queue_key, queue_seq, job_id)
    end
    redis.call('PEXPIRE', job_key, active_job_ttl_ms)
end

local head_job_id = cleanup_queue_head()
if not head_job_id then
    refresh_family_ttl_ms(config_idle_ttl_us)
    return { 'wait', tostring(math.max(1, poll_interval_us)), '' }
end

if head_job_id ~= job_id then
    local head_job_key = job_key_prefix .. head_job_id
    local head_estimated_tokens = tonumber(redis.call('HGET', head_job_key, 'estimated_tokens')) or 0
    local head_admission = compute_admission(head_estimated_tokens)
    local retry_after_value = math.max(1, head_admission[7] - now_us)
    retry_after_value = math.min(retry_after_value, poll_interval_us)
    local queue_position = queued_job_rank(job_id)
    refresh_family_ttl_ms(config_idle_ttl_us)
    return {
        'wait',
        tostring(retry_after_value),
        queue_position and tostring(queue_position) or '',
    }
end

local daily_state = daily_quota_state()
if daily_state and daily_state[2] >= config_rpd then
    local failure_message = (
        'daily request limit reached for model_name=' .. model_name
        .. ' (limit=' .. tostring(config_rpd) .. '); retry after '
        .. string.format('%.3f', daily_state[3] / 1000000)
        .. 's'
    )
    redis.call('ZREM', queue_key, job_id)
    redis.call(
        'HSET',
        job_key,
        'state', 'failed',
        'finished_at_us', now_us,
        'actual_tokens', '',
        'failure_message', failure_message,
        'expires_at_us', now_us + (finished_job_ttl_ms * 1000)
    )
    redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
    redis.call('HINCRBY', stats_key, 'failed_jobs', 1)
    redis.call('PEXPIRE', job_key, finished_job_ttl_ms)
    refresh_family_ttl_ms(config_idle_ttl_us)
    return {
        'daily_limited',
        tostring(daily_state[3]),
        tostring(config_rpd),
        model_name,
    }
end

local admission = compute_admission(estimated_tokens)
if concurrency_blocked() or admission[7] > now_us then
    refresh_family_ttl_ms(config_idle_ttl_us)
    local retry_after_value = math.max(1, admission[7] - now_us)
    if concurrency_blocked() then
        retry_after_value = math.max(retry_after_value, poll_interval_us)
    end
    return { 'wait', tostring(retry_after_value), '1' }
end

local submitted_at_us = tonumber(redis.call('HGET', job_key, 'submitted_at_us')) or now_us
local waited_us = math.max(0, now_us - submitted_at_us)
local request_next_free_us = now_us
if admission[4] > 0 then
    request_next_free_us = math.max(admission[2], now_us) + admission[4]
end
local token_next_free_us = now_us
if admission[5] > 0 then
    token_next_free_us = math.max(admission[3], now_us) + admission[5]
end
local expires_at_us = compute_expires_at_us(
    request_next_free_us,
    token_next_free_us,
    config_burst_us,
    config_idle_ttl_us
)

redis.call(
    'HSET',
    family_key,
    'request_next_free_us', request_next_free_us,
    'token_next_free_us', token_next_free_us,
    'expires_at_us', expires_at_us,
    'adaptive_multiplier', admission[1]
)
consume_daily_quota(daily_state)
redis.call('ZREM', queue_key, job_id)
redis.call('ZADD', running_key, now_us + (active_job_ttl_ms * 1000), job_id)
redis.call(
    'HSET',
    job_key,
    'state', 'running',
    'started_at_us', now_us,
    'finished_at_us', '',
    'actual_tokens', '',
    'failure_message', '',
    'admission_effective_tpm', admission[6],
    'admission_request_cost_us', admission[4],
    'admission_token_cost_us', admission[5],
    'admission_burst_us', config_burst_us,
    'admission_idle_ttl_us', config_idle_ttl_us
)
redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
redis.call('HINCRBY', stats_key, 'started_jobs', 1)
redis.call('HINCRBY', stats_key, 'total_wait_us', waited_us)
redis.call('PEXPIRE', job_key, active_job_ttl_ms)
refresh_family_ttl_ms(config_idle_ttl_us)

return {
    'admitted',
    tostring(now_us),
    tostring(submitted_at_us),
}
'''


RELEASE_LUA: Final[str] = r'''
local job_key = KEYS[1]

local base_prefix = ARGV[1]
local job_id = ARGV[2]
local actual_tokens_arg = ARGV[3]
local rate_limited = ARGV[4] == '1'
local failure_message = ARGV[5]
local retry_after_seconds = tonumber(ARGV[6])
local finished_job_ttl_ms = tonumber(ARGV[7])
local active_job_ttl_ms = tonumber(ARGV[8])
local family_registry_idle_ttl_ms = tonumber(ARGV[9])

local time_parts = redis.call('TIME')
local now_us = (tonumber(time_parts[1]) * 1000000) + tonumber(time_parts[2])

local function empty_to_nil(value)
    if not value or value == '' then
        return nil
    end
    return value
end

local function empty_to_number(value)
    if not value or value == '' then
        return nil
    end
    return tonumber(value)
end

local family = redis.call('HGET', job_key, 'family')
if not family then
    return { 'error', 'not_found' }
end

local family_digest = redis.call('HGET', job_key, 'family_digest')
local family_key = base_prefix .. ':family:{' .. family_digest .. '}'
local queue_key = base_prefix .. ':queue:{' .. family_digest .. '}'
local running_key = base_prefix .. ':running:{' .. family_digest .. '}'
local stats_key = base_prefix .. ':stats:{' .. family_digest .. '}'
local registry_key = base_prefix .. ':family_registry:' .. family_digest
local job_key_prefix = base_prefix .. ':job:'

local function compute_token_cost_us(tokens, effective_tpm)
    if tokens <= 0 or not effective_tpm or effective_tpm <= 0 then
        return 0
    end
    return math.max(1, math.ceil((60000000 * tokens) / effective_tpm))
end

local function compute_expires_at_us(request_next_free_us, token_next_free_us, burst_us, idle_ttl_us)
    local drain_horizon_us = math.max(request_next_free_us, token_next_free_us) + burst_us
    return math.max(now_us + idle_ttl_us, drain_horizon_us + 1000000)
end

local config_adaptive_range = tonumber(redis.call('HGET', family_key, 'config_adaptive_range')) or 0
local config_adjustment_step = tonumber(redis.call('HGET', family_key, 'config_adjustment_step')) or 0.05
local config_slow_job_ratio = tonumber(redis.call('HGET', family_key, 'config_slow_job_ratio')) or 0.6
local config_slow_job_penalty_count = tonumber(redis.call('HGET', family_key, 'config_slow_job_penalty_count')) or 3
local config_recovery_job_count = tonumber(redis.call('HGET', family_key, 'config_recovery_job_count')) or 5

local function clamp_multiplier(candidate)
    local minimum = math.max(0.05, 1.0 - config_adaptive_range)
    local maximum = 1.0
    if candidate < minimum then
        return minimum
    end
    if candidate > maximum then
        return maximum
    end
    return candidate
end

local function refresh_family_ttl_ms(idle_ttl_us)
    local running_jobs = redis.call('ZCARD', running_key)
    local queue_depth = redis.call('ZCARD', queue_key)
    local expires_at_us = tonumber(redis.call('HGET', family_key, 'expires_at_us')) or 0
    local ttl_ms = active_job_ttl_ms
    local registry_ttl_ms = active_job_ttl_ms

    if running_jobs == 0 and queue_depth == 0 then
        if expires_at_us == 0 then
            ttl_ms = math.max(1, math.ceil(idle_ttl_us / 1000))
        else
            ttl_ms = math.max(1, math.ceil(math.max(1, expires_at_us - now_us) / 1000))
        end
        registry_ttl_ms = family_registry_idle_ttl_ms
    elseif expires_at_us > 0 then
        ttl_ms = math.max(active_job_ttl_ms, math.ceil(math.max(1, expires_at_us - now_us) / 1000))
        registry_ttl_ms = ttl_ms
    end

    redis.call('PEXPIRE', family_key, ttl_ms)
    redis.call('PEXPIRE', queue_key, ttl_ms)
    redis.call('PEXPIRE', running_key, ttl_ms)
    redis.call('PEXPIRE', stats_key, registry_ttl_ms)
    redis.call('SET', registry_key, family_digest, 'PX', registry_ttl_ms)
end

local function reap_stale_running_jobs()
    local stale_job_ids = redis.call('ZRANGEBYSCORE', running_key, '-inf', now_us)
    for _, stale_job_id in ipairs(stale_job_ids) do
        if stale_job_id ~= job_id then
            local stale_job_key = job_key_prefix .. stale_job_id
            local stale_state = redis.call('HGET', stale_job_key, 'state')
            if stale_state == 'running' then
                local started_at_us = tonumber(redis.call('HGET', stale_job_key, 'started_at_us')) or now_us
                redis.call(
                    'HSET',
                    stale_job_key,
                    'state', 'failed',
                    'finished_at_us', now_us,
                    'failure_message', 'job expired before release',
                    'expires_at_us', now_us + (finished_job_ttl_ms * 1000)
                )
                redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
                redis.call('HINCRBY', stats_key, 'finished_running_jobs', 1)
                redis.call('HINCRBY', stats_key, 'failed_jobs', 1)
                redis.call('HINCRBY', stats_key, 'total_running_us', math.max(0, now_us - started_at_us))
                redis.call('PEXPIRE', stale_job_key, finished_job_ttl_ms)
            end
        end
    end
    if #stale_job_ids > 0 then
        redis.call('ZREMRANGEBYSCORE', running_key, '-inf', now_us)
    end
end

local function cleanup_queue_head()
    while true do
        local head_job_id = redis.call('ZRANGE', queue_key, 0, 0)[1]
        if not head_job_id then
            return nil
        end

        local head_job_key = job_key_prefix .. head_job_id
        local head_state = redis.call('HGET', head_job_key, 'state')
        if head_state == 'queued' then
            return head_job_id
        end

        redis.call('ZREM', queue_key, head_job_id)
    end
end

local function status_payload(state, queue_position, actual_tokens, running_jobs, adaptive_multiplier, failure)
    local submitted_at_us = tonumber(redis.call('HGET', job_key, 'submitted_at_us')) or now_us
    local started_at_us = empty_to_number(redis.call('HGET', job_key, 'started_at_us'))
    local finished_at_us = empty_to_number(redis.call('HGET', job_key, 'finished_at_us'))
    local marker_us = started_at_us or finished_at_us or now_us
    local waited_us = math.max(0, marker_us - submitted_at_us)
    local model_name = empty_to_nil(redis.call('HGET', job_key, 'model_name'))
    local estimated_tokens = tonumber(redis.call('HGET', job_key, 'estimated_tokens')) or 0
    return {
        'status',
        family,
        model_name or '',
        tostring(estimated_tokens),
        state,
        queue_position and tostring(queue_position) or '',
        tostring(waited_us),
        actual_tokens and tostring(actual_tokens) or '',
        tostring(running_jobs),
        tostring(adaptive_multiplier),
        failure or '',
    }
end

reap_stale_running_jobs()
cleanup_queue_head()

local current_state = redis.call('HGET', job_key, 'state')
if current_state == 'completed' or current_state == 'failed' then
    local running_jobs = redis.call('ZCARD', running_key)
    local adaptive_multiplier = tonumber(redis.call('HGET', family_key, 'adaptive_multiplier')) or 1.0
    local actual_tokens = empty_to_number(redis.call('HGET', job_key, 'actual_tokens'))
    local stored_failure = empty_to_nil(redis.call('HGET', job_key, 'failure_message'))
    return status_payload(current_state, nil, actual_tokens, running_jobs, adaptive_multiplier, stored_failure)
end

local actual_tokens = empty_to_number(actual_tokens_arg)
if not actual_tokens then
    actual_tokens = tonumber(redis.call('HGET', job_key, 'estimated_tokens')) or 0
end

local adaptive_multiplier = tonumber(redis.call('HGET', family_key, 'adaptive_multiplier')) or 1.0
local baseline_tokens_per_second = empty_to_number(redis.call('HGET', family_key, 'baseline_tokens_per_second'))
local slow_job_streak = tonumber(redis.call('HGET', family_key, 'slow_job_streak')) or 0
local healthy_job_streak = tonumber(redis.call('HGET', family_key, 'healthy_job_streak')) or 0
local request_next_free_us = tonumber(redis.call('HGET', family_key, 'request_next_free_us')) or 0
local token_next_free_us = tonumber(redis.call('HGET', family_key, 'token_next_free_us')) or 0
local cooldown_until_us = tonumber(redis.call('HGET', family_key, 'cooldown_until_us')) or 0

if current_state == 'queued' then
    if failure_message == '' and not rate_limited then
        return { 'error', 'queued_job' }
    end

    redis.call('ZREM', queue_key, job_id)
    local resolved_failure = failure_message
    if resolved_failure == '' and rate_limited then
        resolved_failure = 'rate limited'
    end
    redis.call(
        'HSET',
        job_key,
        'state', 'failed',
        'finished_at_us', now_us,
        'actual_tokens', actual_tokens,
        'failure_message', resolved_failure,
        'expires_at_us', now_us + (finished_job_ttl_ms * 1000)
    )
    redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
    redis.call('HINCRBY', stats_key, 'failed_jobs', 1)
    if rate_limited then
        redis.call('HINCRBY', stats_key, 'rate_limited_jobs', 1)
    end
    redis.call('PEXPIRE', job_key, finished_job_ttl_ms)
    local idle_ttl_us = tonumber(redis.call('HGET', family_key, 'config_idle_ttl_us')) or 300000000
    refresh_family_ttl_ms(idle_ttl_us)
    return status_payload('failed', nil, actual_tokens, redis.call('ZCARD', running_key), adaptive_multiplier, resolved_failure)
end

if current_state ~= 'running' then
    return { 'error', 'not_found' }
end

local estimated_tokens = tonumber(redis.call('HGET', job_key, 'estimated_tokens')) or 0
local started_at_us = tonumber(redis.call('HGET', job_key, 'started_at_us')) or now_us
local admission_effective_tpm = tonumber(redis.call('HGET', job_key, 'admission_effective_tpm')) or 0
local admission_request_cost_us = tonumber(redis.call('HGET', job_key, 'admission_request_cost_us')) or 0
local admission_token_cost_us = tonumber(redis.call('HGET', job_key, 'admission_token_cost_us')) or 0
local admission_burst_us = tonumber(redis.call('HGET', job_key, 'admission_burst_us')) or 0
local admission_idle_ttl_us = tonumber(redis.call('HGET', job_key, 'admission_idle_ttl_us')) or 300000000
local runtime_us = math.max(0, now_us - started_at_us)

local delta_tokens = actual_tokens - estimated_tokens
if delta_tokens ~= 0 then
    local delta_cost_us = compute_token_cost_us(math.abs(delta_tokens), admission_effective_tpm)
    if delta_cost_us > 0 then
        if delta_tokens > 0 then
            token_next_free_us = math.max(token_next_free_us, now_us) + delta_cost_us
        else
            token_next_free_us = math.max(now_us, token_next_free_us - delta_cost_us)
        end
    end
end

if rate_limited then
    adaptive_multiplier = clamp_multiplier(adaptive_multiplier - config_adjustment_step)
    slow_job_streak = 0
    healthy_job_streak = 0
    local retry_after_us = 0
    if retry_after_seconds then
        retry_after_us = math.max(0, math.floor(retry_after_seconds * 1000000))
    end
    local cooldown_penalty_us = math.max(admission_request_cost_us, admission_token_cost_us, retry_after_us)
    cooldown_until_us = math.max(cooldown_until_us, now_us + cooldown_penalty_us)
    if admission_request_cost_us > 0 then
        request_next_free_us = math.max(request_next_free_us, now_us) + admission_request_cost_us
    else
        request_next_free_us = now_us
    end
    if admission_token_cost_us > 0 then
        token_next_free_us = math.max(token_next_free_us, now_us) + admission_token_cost_us
    else
        token_next_free_us = now_us
    end
    if failure_message == '' then
        failure_message = 'rate limited'
    end
else
    if actual_tokens > 0 and runtime_us > 0 then
        local tokens_per_second = actual_tokens / (runtime_us / 1000000)
        if not baseline_tokens_per_second or baseline_tokens_per_second <= 0 then
            baseline_tokens_per_second = tokens_per_second
            slow_job_streak = 0
            healthy_job_streak = 0
        else
            if tokens_per_second < baseline_tokens_per_second * config_slow_job_ratio then
                slow_job_streak = slow_job_streak + 1
                healthy_job_streak = 0
                if slow_job_streak >= config_slow_job_penalty_count then
                    adaptive_multiplier = clamp_multiplier(adaptive_multiplier - config_adjustment_step)
                    slow_job_streak = 0
                end
            else
                slow_job_streak = 0
                healthy_job_streak = healthy_job_streak + 1
                if healthy_job_streak >= config_recovery_job_count then
                    adaptive_multiplier = clamp_multiplier(adaptive_multiplier + config_adjustment_step)
                    healthy_job_streak = 0
                end
            end
            baseline_tokens_per_second = (baseline_tokens_per_second * 0.8) + (tokens_per_second * 0.2)
        end
    else
        healthy_job_streak = healthy_job_streak + 1
        if healthy_job_streak >= config_recovery_job_count then
            adaptive_multiplier = clamp_multiplier(adaptive_multiplier + config_adjustment_step)
            healthy_job_streak = 0
        end
    end
end

redis.call('ZREM', running_key, job_id)

local expires_at_us = compute_expires_at_us(
    request_next_free_us,
    token_next_free_us,
    admission_burst_us,
    admission_idle_ttl_us
)

redis.call(
    'HSET',
    family_key,
    'request_next_free_us', request_next_free_us,
    'token_next_free_us', token_next_free_us,
    'expires_at_us', expires_at_us,
    'adaptive_multiplier', adaptive_multiplier,
    'baseline_tokens_per_second', baseline_tokens_per_second or '',
    'slow_job_streak', slow_job_streak,
    'healthy_job_streak', healthy_job_streak,
    'cooldown_until_us', cooldown_until_us
)

local terminal_state = 'completed'
if failure_message ~= '' or rate_limited then
    terminal_state = 'failed'
end

redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
redis.call('HINCRBY', stats_key, 'finished_running_jobs', 1)
redis.call('HINCRBY', stats_key, 'total_running_us', runtime_us)
if terminal_state == 'completed' then
    redis.call('HINCRBY', stats_key, 'completed_jobs', 1)
else
    redis.call('HINCRBY', stats_key, 'failed_jobs', 1)
end
if rate_limited then
    redis.call('HINCRBY', stats_key, 'rate_limited_jobs', 1)
end

redis.call(
    'HSET',
    job_key,
    'state', terminal_state,
    'finished_at_us', now_us,
    'actual_tokens', actual_tokens,
    'failure_message', failure_message,
    'expires_at_us', now_us + (finished_job_ttl_ms * 1000)
)
redis.call('PEXPIRE', job_key, finished_job_ttl_ms)

refresh_family_ttl_ms(admission_idle_ttl_us)

return status_payload(
    terminal_state,
    nil,
    actual_tokens,
    redis.call('ZCARD', running_key),
    adaptive_multiplier,
    failure_message
)
'''


STATUS_LUA: Final[str] = r'''
local job_key = KEYS[1]
local base_prefix = ARGV[1]
local job_id = ARGV[2]
local finished_job_ttl_ms = tonumber(ARGV[3])
local family_registry_idle_ttl_ms = tonumber(ARGV[4])

local time_parts = redis.call('TIME')
local now_us = (tonumber(time_parts[1]) * 1000000) + tonumber(time_parts[2])

local family = redis.call('HGET', job_key, 'family')
if not family then
    return { 'error', 'not_found' }
end

local family_digest = redis.call('HGET', job_key, 'family_digest')
local family_key = base_prefix .. ':family:{' .. family_digest .. '}'
local queue_key = base_prefix .. ':queue:{' .. family_digest .. '}'
local running_key = base_prefix .. ':running:{' .. family_digest .. '}'
local stats_key = base_prefix .. ':stats:{' .. family_digest .. '}'
local registry_key = base_prefix .. ':family_registry:' .. family_digest
local job_key_prefix = base_prefix .. ':job:'

local function refresh_family_ttl_ms(idle_ttl_us)
    local running_jobs = redis.call('ZCARD', running_key)
    local queue_depth = redis.call('ZCARD', queue_key)
    local expires_at_us = tonumber(redis.call('HGET', family_key, 'expires_at_us')) or 0
    local ttl_ms = finished_job_ttl_ms
    local registry_ttl_ms = finished_job_ttl_ms

    if running_jobs == 0 and queue_depth == 0 then
        if expires_at_us == 0 then
            ttl_ms = math.max(1, math.ceil(idle_ttl_us / 1000))
        else
            ttl_ms = math.max(1, math.ceil(math.max(1, expires_at_us - now_us) / 1000))
        end
        registry_ttl_ms = family_registry_idle_ttl_ms
    elseif expires_at_us > 0 then
        ttl_ms = math.max(finished_job_ttl_ms, math.ceil(math.max(1, expires_at_us - now_us) / 1000))
        registry_ttl_ms = ttl_ms
    end

    redis.call('PEXPIRE', family_key, ttl_ms)
    redis.call('PEXPIRE', queue_key, ttl_ms)
    redis.call('PEXPIRE', running_key, ttl_ms)
    redis.call('PEXPIRE', stats_key, registry_ttl_ms)
    redis.call('SET', registry_key, family_digest, 'PX', registry_ttl_ms)
end

local function reap_stale_running_jobs()
    local reaped = false
    local stale_job_ids = redis.call('ZRANGEBYSCORE', running_key, '-inf', now_us)
    for _, stale_job_id in ipairs(stale_job_ids) do
        local stale_job_key = job_key_prefix .. stale_job_id
        local stale_state = redis.call('HGET', stale_job_key, 'state')
        if stale_state == 'running' then
            local started_at_us = tonumber(redis.call('HGET', stale_job_key, 'started_at_us')) or now_us
            redis.call(
                'HSET',
                stale_job_key,
                'state', 'failed',
                'finished_at_us', now_us,
                'failure_message', 'job expired before release',
                'expires_at_us', now_us + (finished_job_ttl_ms * 1000)
            )
            redis.call('HSET', stats_key, 'family', family, 'family_digest', family_digest)
            redis.call('HINCRBY', stats_key, 'finished_running_jobs', 1)
            redis.call('HINCRBY', stats_key, 'failed_jobs', 1)
            redis.call('HINCRBY', stats_key, 'total_running_us', math.max(0, now_us - started_at_us))
            redis.call('PEXPIRE', stale_job_key, finished_job_ttl_ms)
            reaped = true
        end
    end
    if #stale_job_ids > 0 then
        redis.call('ZREMRANGEBYSCORE', running_key, '-inf', now_us)
    end
    return reaped
end

local stale_jobs_reaped = reap_stale_running_jobs()

if stale_jobs_reaped then
    local idle_ttl_us = tonumber(redis.call('HGET', family_key, 'config_idle_ttl_us')) or 300000000
    refresh_family_ttl_ms(idle_ttl_us)
end

local state = redis.call('HGET', job_key, 'state') or 'failed'
local submitted_at_us = tonumber(redis.call('HGET', job_key, 'submitted_at_us')) or now_us
local started_at_us = redis.call('HGET', job_key, 'started_at_us')
local finished_at_us = redis.call('HGET', job_key, 'finished_at_us')
local model_name = redis.call('HGET', job_key, 'model_name')
local estimated_tokens = tonumber(redis.call('HGET', job_key, 'estimated_tokens')) or 0
local actual_tokens = redis.call('HGET', job_key, 'actual_tokens')
local failure_message = redis.call('HGET', job_key, 'failure_message')
local adaptive_multiplier = tonumber(redis.call('HGET', family_key, 'adaptive_multiplier')) or 1.0
local running_jobs = redis.call('ZCARD', running_key)

local marker_us = now_us
if started_at_us and started_at_us ~= '' then
    marker_us = tonumber(started_at_us)
elseif finished_at_us and finished_at_us ~= '' then
    marker_us = tonumber(finished_at_us)
end
local waited_us = math.max(0, marker_us - submitted_at_us)

local queue_position = ''
if state == 'queued' then
    local rank = redis.call('ZRANK', queue_key, job_id)
    if rank then
        queue_position = tostring(rank + 1)
    end
end

return {
    'status',
    family,
    model_name or '',
    tostring(estimated_tokens),
    state,
    queue_position,
    tostring(waited_us),
    actual_tokens or '',
    tostring(running_jobs),
    tostring(adaptive_multiplier),
    failure_message or '',
}
'''


RENEW_LUA: Final[str] = r'''
local job_key = KEYS[1]

local base_prefix = ARGV[1]
local job_id = ARGV[2]
local active_job_ttl_ms = tonumber(ARGV[3])
local family_registry_idle_ttl_ms = tonumber(ARGV[4])

local time_parts = redis.call('TIME')
local now_us = (tonumber(time_parts[1]) * 1000000) + tonumber(time_parts[2])

local family = redis.call('HGET', job_key, 'family')
if not family then
    return { 'stopped', 'missing' }
end

local family_digest = redis.call('HGET', job_key, 'family_digest')
local family_key = base_prefix .. ':family:{' .. family_digest .. '}'
local queue_key = base_prefix .. ':queue:{' .. family_digest .. '}'
local running_key = base_prefix .. ':running:{' .. family_digest .. '}'
local stats_key = base_prefix .. ':stats:{' .. family_digest .. '}'
local registry_key = base_prefix .. ':family_registry:' .. family_digest
local state = redis.call('HGET', job_key, 'state')
if state ~= 'running' then
    return { 'stopped', state or '' }
end

local expires_at_us = now_us + (active_job_ttl_ms * 1000)
local idle_ttl_us = tonumber(redis.call('HGET', family_key, 'config_idle_ttl_us')) or 300000000
local family_expires_at_us = tonumber(redis.call('HGET', family_key, 'expires_at_us')) or 0

redis.call('ZADD', running_key, expires_at_us, job_id)
redis.call('PEXPIRE', job_key, active_job_ttl_ms)

local family_ttl_ms = active_job_ttl_ms
if family_expires_at_us > 0 then
    family_ttl_ms = math.max(
        active_job_ttl_ms,
        math.ceil(math.max(1, family_expires_at_us - now_us) / 1000)
    )
else
    family_ttl_ms = math.max(active_job_ttl_ms, math.ceil(idle_ttl_us / 1000))
end

redis.call('PEXPIRE', family_key, family_ttl_ms)
redis.call('PEXPIRE', queue_key, family_ttl_ms)
redis.call('PEXPIRE', running_key, family_ttl_ms)
redis.call('PEXPIRE', stats_key, family_ttl_ms)
redis.call('SET', registry_key, family_digest, 'PX', family_ttl_ms)

return { 'renewed', tostring(expires_at_us) }
'''


def _compute_queued_sleep_us(
    *,
    retry_after_us: int,
    queue_position: int | None,
    min_poll_us: int,
    max_poll_us: int,
) -> int:
    sleep_us = max(1, retry_after_us)
    if queue_position is None or queue_position <= 1:
        return sleep_us

    effective_retry_us = max(min_poll_us, sleep_us)
    max_position_factor = max(1, max_poll_us // max(1, min_poll_us))
    position_factor = min(queue_position, max_position_factor)
    return min(max_poll_us, effective_retry_us * position_factor)


def _default_lease_refresh_interval_seconds(active_job_ttl_seconds: float) -> float:
    half_ttl = active_job_ttl_seconds / 2
    return min(30.0, max(half_ttl, active_job_ttl_seconds / 3))


class RedisCoordinator:
    """Distributed coordinator backed by Redis keys per model family and per job."""

    def __init__(
        self,
        client: Redis,
        *,
        namespace: str = "mrs",
        owns_client: bool = False,
        poll_interval_seconds: float = 0.05,
        max_queue_poll_interval_seconds: float = 1.0,
        finished_job_ttl_seconds: float = 300.0,
        active_job_ttl_seconds: float = 3_600.0,
        lease_refresh_interval_seconds: float | None = None,
        family_registry_idle_ttl_seconds: float = DEFAULT_FAMILY_REGISTRY_IDLE_TTL_SECONDS,
        statistics_cache_ttl_seconds: float = 0.5,
    ) -> None:
        if not namespace:
            raise ValueError("namespace must be a non-empty string")
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be > 0")
        if max_queue_poll_interval_seconds <= 0:
            raise ValueError("max_queue_poll_interval_seconds must be > 0")
        if max_queue_poll_interval_seconds < poll_interval_seconds:
            raise ValueError(
                "max_queue_poll_interval_seconds must be >= poll_interval_seconds"
            )
        if finished_job_ttl_seconds <= 0:
            raise ValueError("finished_job_ttl_seconds must be > 0")
        if active_job_ttl_seconds <= 0:
            raise ValueError("active_job_ttl_seconds must be > 0")
        if lease_refresh_interval_seconds is None:
            lease_refresh_interval_seconds = _default_lease_refresh_interval_seconds(
                active_job_ttl_seconds
            )
        elif lease_refresh_interval_seconds <= 0:
            raise ValueError("lease_refresh_interval_seconds must be > 0")
        if lease_refresh_interval_seconds >= active_job_ttl_seconds:
            raise ValueError(
                "lease_refresh_interval_seconds must be < active_job_ttl_seconds"
            )
        if family_registry_idle_ttl_seconds <= 0:
            raise ValueError("family_registry_idle_ttl_seconds must be > 0")
        if statistics_cache_ttl_seconds < 0:
            raise ValueError("statistics_cache_ttl_seconds must be >= 0")

        self._client = client
        self._owns_client = owns_client
        self._namespace = namespace
        self._base_prefix = f"{namespace}:v2"
        self._family_registry_key_prefix = f"{self._base_prefix}:family_registry:"
        self._job_key_prefix = f"{self._base_prefix}:job:"
        self._poll_interval_us = int(poll_interval_seconds * 1_000_000)
        self._max_queue_poll_us = int(max_queue_poll_interval_seconds * 1_000_000)
        self._finished_job_ttl_ms = int(finished_job_ttl_seconds * 1_000)
        self._active_job_ttl_ms = int(active_job_ttl_seconds * 1_000)
        self._lease_refresh_interval_seconds = lease_refresh_interval_seconds
        self._family_registry_idle_ttl_ms = int(family_registry_idle_ttl_seconds * 1_000)
        self._daily_limit_window_seconds = DEFAULT_DAILY_LIMIT_WINDOW_SECONDS
        self._daily_limit_retention_windows = DEFAULT_DAILY_LIMIT_RETENTION_WINDOWS
        self._statistics_cache_ttl_ns = int(statistics_cache_ttl_seconds * 1_000_000_000)
        self._statistics_cache_deadline_ns = 0
        self._statistics_cache: StatisticsSnapshot | None = None
        self._locally_running_job_ids: set[str] = set()
        self._lease_renewal_task: asyncio.Task[None] | None = None
        self._acquire_script = client.register_script(ACQUIRE_LUA)
        self._release_script = client.register_script(RELEASE_LUA)
        self._status_script = client.register_script(STATUS_LUA)
        self._renew_script = client.register_script(RENEW_LUA)

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        namespace: str = "mrs",
        poll_interval_seconds: float = 0.05,
        max_queue_poll_interval_seconds: float = 1.0,
        finished_job_ttl_seconds: float = 300.0,
        active_job_ttl_seconds: float = 3_600.0,
        lease_refresh_interval_seconds: float | None = None,
        family_registry_idle_ttl_seconds: float = DEFAULT_FAMILY_REGISTRY_IDLE_TTL_SECONDS,
        statistics_cache_ttl_seconds: float = 0.5,
        **redis_kwargs: Any,
    ) -> RedisCoordinator:
        try:
            import redis.asyncio as redis
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency path
            raise RuntimeError(
                "The Redis backend requires the optional dependency: "
                "pip install model-rate-semaphore[redis]"
            ) from exc

        redis_kwargs.setdefault("decode_responses", True)
        client = redis.from_url(url, **redis_kwargs)
        return cls(
            client,
            namespace=namespace,
            owns_client=True,
            poll_interval_seconds=poll_interval_seconds,
            max_queue_poll_interval_seconds=max_queue_poll_interval_seconds,
            finished_job_ttl_seconds=finished_job_ttl_seconds,
            active_job_ttl_seconds=active_job_ttl_seconds,
            lease_refresh_interval_seconds=lease_refresh_interval_seconds,
            family_registry_idle_ttl_seconds=family_registry_idle_ttl_seconds,
            statistics_cache_ttl_seconds=statistics_cache_ttl_seconds,
        )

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
        resolved_job_id = validate_job_id(job_id) or self._new_job_id()
        family_digest = self._family_digest(family)
        model_digest = self._model_digest(resolved_model_name)
        family_key, queue_key, running_key = self._family_keys_from_digest(family_digest)
        job_key = self._job_key(resolved_job_id)
        job_registered = False
        started_ns = time.monotonic_ns()
        deadline_ns = None if timeout is None else started_ns + int(timeout * 1_000_000_000)

        try:
            while True:
                result = await self._acquire_script(
                    keys=[
                        family_key,
                        queue_key,
                        running_key,
                        job_key,
                        self._stats_key(family_digest),
                        self._family_registry_key(family_digest),
                    ],
                    args=self._acquire_args(
                        family=family,
                        family_digest=family_digest,
                        job_id=resolved_job_id,
                        model_name=resolved_model_name,
                        model_digest=model_digest,
                        register_if_missing=not job_registered,
                        estimated_tokens=tokens,
                        limits=limits,
                    ),
                    client=self._client,
                )
                payload = self._require_sequence(result)
                action = self._decode_required_str(payload[0])

                if action == "admitted":
                    started_at_us = self._decode_int(payload[1])
                    submitted_at_us = self._decode_int(payload[2])
                    waited_seconds = max(0.0, (started_at_us - submitted_at_us) / 1_000_000)
                    self._track_local_running_job(resolved_job_id)
                    self._invalidate_statistics_cache()
                    return Permit(
                        job_id=resolved_job_id,
                        model_family=family,
                        estimated_tokens=tokens,
                        waited_seconds=waited_seconds,
                        model_name=resolved_model_name,
                    )

                if action == "wait":
                    job_registered = True
                    retry_after_value_us = self._decode_int(payload[1])
                    queue_position = self._decode_optional_int(payload[2])
                    sleep_us = _compute_queued_sleep_us(
                        retry_after_us=retry_after_value_us,
                        queue_position=queue_position,
                        min_poll_us=self._poll_interval_us,
                        max_poll_us=self._max_queue_poll_us,
                    )
                    now_ns = time.monotonic_ns()
                    if deadline_ns is not None and now_ns + (sleep_us * 1_000) > deadline_ns:
                        timeout_message = (
                            f"timed out while waiting for model_family={family!r} "
                            f"after {timeout:.3f}s"
                        )
                        await self.release(resolved_job_id, failure_message=timeout_message)
                        raise AcquireTimeoutError(timeout_message)
                    await asyncio.sleep(sleep_us / 1_000_000)
                    continue

                if action == "daily_limited":
                    self._invalidate_statistics_cache()
                    raise DailyRequestLimitExceededError(
                        model_name=self._decode_required_str(payload[3]),
                        limit=self._decode_optional_int(payload[2]),
                        retry_after_seconds=self._decode_int(payload[1]) / 1_000_000,
                    )

                if action == "error":
                    self._raise_script_error(
                        self._decode_required_str(payload[1]),
                        family=family,
                        job_id=resolved_job_id,
                    )

                raise RateSemaphoreError(f"unexpected Redis acquire response: {payload!r}")
        except asyncio.CancelledError:
            await self._cleanup_cancelled_acquire(resolved_job_id)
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

        result = await self._release_script(
            keys=[self._job_key(resolved_job_id)],
            args=[
                self._base_prefix,
                resolved_job_id,
                "" if settled_tokens is None else str(settled_tokens),
                "1" if rate_limited else "0",
                failure_message or "",
                (
                    ""
                    if validated_retry_after_seconds is None
                    else self._format_float(validated_retry_after_seconds)
                ),
                str(self._finished_job_ttl_ms),
                str(self._active_job_ttl_ms),
                str(self._family_registry_idle_ttl_ms),
            ],
            client=self._client,
        )
        payload = self._require_sequence(result)
        action = self._decode_required_str(payload[0])
        if action == "status":
            await self._stop_local_lease_renewal(resolved_job_id)
            self._invalidate_statistics_cache()
            return self._parse_job_status(resolved_job_id, payload)
        if action == "error":
            code = self._decode_required_str(payload[1])
            if code == "not_found":
                await self._stop_local_lease_renewal(resolved_job_id)
            self._raise_script_error(code, job_id=resolved_job_id)
        raise RateSemaphoreError(f"unexpected Redis release response: {payload!r}")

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

        result = await self._status_script(
            keys=[self._job_key(resolved_job_id)],
            args=[
                self._base_prefix,
                resolved_job_id,
                str(self._finished_job_ttl_ms),
                str(self._family_registry_idle_ttl_ms),
            ],
            client=self._client,
        )
        payload = self._require_sequence(result)
        action = self._decode_required_str(payload[0])
        if action == "status":
            return self._parse_job_status(resolved_job_id, payload)
        if action == "error":
            self._raise_script_error(
                self._decode_required_str(payload[1]),
                job_id=resolved_job_id,
            )
        raise RateSemaphoreError(f"unexpected Redis status response: {payload!r}")

    async def get_statistics(self) -> StatisticsSnapshot:
        cached_snapshot = self._cached_statistics_snapshot()
        if cached_snapshot is not None:
            return cached_snapshot

        family_digests = await self._family_digests()
        if not family_digests:
            snapshot = self._empty_statistics_snapshot()
            self._cache_statistics_snapshot(snapshot)
            return snapshot

        pipeline = self._client.pipeline(transaction=False)
        for family_digest in family_digests:
            pipeline.hgetall(self._stats_key(family_digest))
            _, queue_key, running_key = self._family_keys_from_digest(family_digest)
            pipeline.zcard(queue_key)
            pipeline.zcard(running_key)
        raw_family_data = self._require_sequence(await pipeline.execute())

        families: list[FamilyStatistics] = []
        for index, _family_digest in enumerate(family_digests):
            mapping = self._require_mapping(raw_family_data[index * 3])
            family = self._decode_optional_str(mapping.get("family"))
            if family is None:
                continue
            queue_jobs = self._decode_int(raw_family_data[(index * 3) + 1])
            running_jobs = self._decode_int(raw_family_data[(index * 3) + 2])
            submitted_jobs = self._mapping_int(mapping, "submitted_jobs")
            started_jobs = self._mapping_int(mapping, "started_jobs")
            finished_running_jobs = self._mapping_int(mapping, "finished_running_jobs")
            completed_jobs = self._mapping_int(mapping, "completed_jobs")
            failed_jobs = self._mapping_int(mapping, "failed_jobs")
            rate_limited_jobs = self._mapping_int(mapping, "rate_limited_jobs")
            total_wait_seconds = self._mapping_int(mapping, "total_wait_us") / 1_000_000
            total_running_seconds = self._mapping_int(mapping, "total_running_us") / 1_000_000
            average_wait_seconds = 0.0
            if started_jobs > 0:
                average_wait_seconds = total_wait_seconds / started_jobs
            average_running_seconds = 0.0
            if finished_running_jobs > 0:
                average_running_seconds = total_running_seconds / finished_running_jobs
            families.append(
                FamilyStatistics(
                    model_family=family,
                    queued_jobs=queue_jobs,
                    running_jobs=running_jobs,
                    submitted_jobs=submitted_jobs,
                    started_jobs=started_jobs,
                    finished_running_jobs=finished_running_jobs,
                    completed_jobs=completed_jobs,
                    failed_jobs=failed_jobs,
                    rate_limited_jobs=rate_limited_jobs,
                    total_wait_seconds=total_wait_seconds,
                    average_wait_seconds=average_wait_seconds,
                    total_running_seconds=total_running_seconds,
                    average_running_seconds=average_running_seconds,
                )
            )

        families.sort(key=lambda item: item.model_family)
        snapshot = self._statistics_snapshot_from_families(tuple(families))
        self._cache_statistics_snapshot(snapshot)
        return snapshot

    async def aclose(self) -> None:
        await self._shutdown_lease_renewal_loop()
        if self._owns_client:
            await self._client.aclose()

    def _track_local_running_job(self, job_id: str) -> None:
        self._locally_running_job_ids.add(job_id)
        if self._lease_renewal_task is None or self._lease_renewal_task.done():
            self._lease_renewal_task = asyncio.create_task(self._run_lease_renewal_loop())

    async def _stop_local_lease_renewal(self, job_id: str) -> None:
        self._locally_running_job_ids.discard(job_id)
        task = self._lease_renewal_task
        if self._locally_running_job_ids or task is None or task.done():
            return
        if asyncio.current_task() is task:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _shutdown_lease_renewal_loop(self) -> None:
        self._locally_running_job_ids.clear()
        task = self._lease_renewal_task
        if task is None or task.done():
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def _run_lease_renewal_loop(self) -> None:
        current_task = asyncio.current_task()
        try:
            while self._locally_running_job_ids:
                await asyncio.sleep(self._lease_refresh_interval_seconds)
                for job_id in tuple(self._locally_running_job_ids):
                    try:
                        if not await self._renew_job_lease(job_id):
                            self._locally_running_job_ids.discard(job_id)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        _LOGGER.warning(
                            "failed to renew Redis job lease",
                            extra={"job_id": job_id, "namespace": self._namespace},
                            exc_info=True,
                        )
        finally:
            if self._lease_renewal_task is current_task:
                self._lease_renewal_task = None

    async def _cleanup_cancelled_acquire(self, job_id: str) -> None:
        self._clear_task_cancellation()
        try:
            await self.release(job_id, failure_message="acquire cancelled")
        except JobNotFoundError:
            return
        except RateSemaphoreError:
            return

    def _clear_task_cancellation(self) -> None:
        task = asyncio.current_task()
        if task is None:
            return
        while task.cancelling():
            task.uncancel()

    async def _renew_job_lease(self, job_id: str) -> bool:
        result = await self._renew_script(
            keys=[self._job_key(job_id)],
            args=[
                self._base_prefix,
                job_id,
                str(self._active_job_ttl_ms),
                str(self._family_registry_idle_ttl_ms),
            ],
            client=self._client,
        )
        payload = self._require_sequence(result)
        action = self._decode_required_str(payload[0])
        if action == "renewed":
            return True
        if action == "stopped":
            return False
        if action == "error":
            code = self._decode_required_str(payload[1])
            if code == "not_found":
                return False
            self._raise_script_error(code, job_id=job_id)
        raise RateSemaphoreError(f"unexpected Redis renew response: {payload!r}")

    def _acquire_args(
        self,
        *,
        family: str,
        family_digest: str,
        job_id: str,
        model_name: str | None,
        model_digest: str,
        register_if_missing: bool,
        estimated_tokens: int,
        limits: ModelLimits,
    ) -> list[str]:
        return [
            self._job_key_prefix,
            family,
            family_digest,
            job_id,
            model_name or "",
            model_digest,
            "1" if register_if_missing else "0",
            str(estimated_tokens),
            self._limit_signature(limits),
            self._format_optional_float(limits.rpm),
            self._format_optional_float(limits.tpm),
            "" if limits.rpd is None else str(limits.rpd),
            "0" if limits.max_concurrency is None else str(limits.max_concurrency),
            str(int(limits.burst_seconds * 1_000_000)),
            str(int(limits.idle_ttl_seconds * 1_000_000)),
            self._format_float(limits.utilization_fraction),
            self._format_float(limits.adaptive_limit_range_fraction),
            self._format_float(limits.adaptive_adjustment_step_fraction),
            self._format_float(limits.slow_job_ratio_threshold),
            str(limits.slow_job_penalty_count),
            str(limits.recovery_job_count),
            str(self._poll_interval_us),
            str(self._active_job_ttl_ms),
            str(self._finished_job_ttl_ms),
            str(self._family_registry_idle_ttl_ms),
            str(self._daily_limit_window_seconds),
            str(self._daily_limit_retention_windows),
        ]

    def _limit_signature(self, limits: ModelLimits) -> str:
        return "|".join(
            [
                self._format_optional_float(limits.rpm),
                self._format_optional_float(limits.tpm),
                "" if limits.rpd is None else str(limits.rpd),
                "0" if limits.max_concurrency is None else str(limits.max_concurrency),
                self._format_float(limits.burst_seconds),
                self._format_float(limits.idle_ttl_seconds),
                self._format_float(limits.utilization_fraction),
                self._format_float(limits.adaptive_limit_range_fraction),
                self._format_float(limits.adaptive_adjustment_step_fraction),
                self._format_float(limits.slow_job_ratio_threshold),
                str(limits.slow_job_penalty_count),
                str(limits.recovery_job_count),
            ]
        )

    def _family_keys(self, family: str) -> tuple[str, str, str]:
        return self._family_keys_from_digest(self._family_digest(family))

    def _family_keys_from_digest(self, digest: str) -> tuple[str, str, str]:
        return (
            f"{self._base_prefix}:family:{{{digest}}}",
            f"{self._base_prefix}:queue:{{{digest}}}",
            f"{self._base_prefix}:running:{{{digest}}}",
        )

    def _family_registry_key(self, digest: str) -> str:
        return f"{self._family_registry_key_prefix}{digest}"

    def _stats_key(self, digest: str) -> str:
        return f"{self._base_prefix}:stats:{{{digest}}}"

    def _family_digest(self, model_family: str) -> str:
        return hashlib.blake2b(model_family.encode("utf-8"), digest_size=12).hexdigest()

    def _model_digest(self, model_name: str | None) -> str:
        if model_name is None:
            return ""
        return hashlib.blake2b(model_name.encode("utf-8"), digest_size=12).hexdigest()

    def _job_key(self, job_id: str) -> str:
        return f"{self._job_key_prefix}{job_id}"

    def _new_job_id(self) -> str:
        seed = f"{time.monotonic_ns()}:{id(self)}"
        return hashlib.blake2b(seed.encode("utf-8"), digest_size=16).hexdigest()

    def _parse_job_status(self, job_id: str, payload: list[Any]) -> JobStatus:
        return JobStatus(
            job_id=job_id,
            model_family=self._decode_required_str(payload[1]),
            estimated_tokens=self._decode_int(payload[3]),
            state=JobState(self._decode_required_str(payload[4])),
            queue_position=self._decode_optional_int(payload[5]),
            waited_seconds=self._decode_int(payload[6]) / 1_000_000,
            actual_tokens=self._decode_optional_int(payload[7]),
            running_jobs_in_family=self._decode_int(payload[8]),
            adaptive_multiplier=self._decode_float(payload[9]),
            failure_message=self._decode_optional_str(payload[10]),
            model_name=self._decode_optional_str(payload[2]),
        )

    def _raise_script_error(
        self,
        code: str,
        *,
        family: str | None = None,
        job_id: str | None = None,
    ) -> None:
        if code == "duplicate_job":
            raise DuplicateJobError(f"job_id={job_id!r} already exists")
        if code == "job_missing" or code == "not_found":
            raise JobNotFoundError(f"job_id={job_id!r} was not found")
        if code == "limit_mismatch":
            raise RateSemaphoreError(
                f"model_family={family!r} was already configured with different limits"
            )
        if code == "job_finished":
            raise RateSemaphoreError(f"job_id={job_id!r} has already finished")
        if code == "queued_job":
            raise RateSemaphoreError(f"job_id={job_id!r} is still queued")
        raise RateSemaphoreError(f"unexpected Redis script error: {code}")

    def _require_sequence(self, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise RateSemaphoreError(f"unexpected Redis script result: {value!r}")
        return value

    def _decode_required_str(self, value: Any) -> str:
        decoded = self._decode_optional_str(value)
        if decoded is None:
            raise RateSemaphoreError("unexpected empty Redis response value")
        return decoded

    def _decode_optional_str(self, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        text = str(value)
        return None if text == "" else text

    def _decode_int(self, value: Any) -> int:
        if isinstance(value, int):
            return value
        decoded = self._decode_required_str(value)
        try:
            return int(decoded)
        except ValueError:
            return int(float(decoded))

    def _decode_optional_int(self, value: Any) -> int | None:
        decoded = self._decode_optional_str(value)
        if decoded is None:
            return None
        try:
            return int(decoded)
        except ValueError:
            return int(float(decoded))

    def _decode_float(self, value: Any) -> float:
        if isinstance(value, float):
            return value
        if isinstance(value, int):
            return float(value)
        decoded = self._decode_required_str(value)
        return float(decoded)

    def _format_float(self, value: float) -> str:
        return format(value, ".17g")

    def _format_optional_float(self, value: float | None) -> str:
        if value is None:
            return ""
        return self._format_float(value)

    async def _scan_keys(self, pattern: str) -> list[str]:
        cursor = 0
        keys: list[str] = []
        while True:
            cursor, batch = await self._client.scan(cursor=cursor, match=pattern, count=100)
            if not isinstance(batch, list):
                raise RateSemaphoreError(f"unexpected Redis scan result: {batch!r}")
            for raw_key in batch:
                key = self._decode_optional_str(raw_key)
                if key is not None:
                    keys.append(key)
            if self._decode_int(cursor) == 0:
                return keys

    async def _family_digests(self) -> list[str]:
        registry_keys = await self._scan_keys(f"{self._family_registry_key_prefix}*")
        digests = sorted(
            digest
            for registry_key in registry_keys
            if (digest := registry_key.removeprefix(self._family_registry_key_prefix))
        )
        if digests:
            return digests

        legacy_stat_keys = await self._scan_keys(f"{self._base_prefix}:stats:*")
        if not legacy_stat_keys:
            return []

        prefix = f"{self._base_prefix}:stats:"
        digests = []
        for stat_key in legacy_stat_keys:
            if not stat_key.startswith(prefix):
                continue
            digest = stat_key[len(prefix) :]
            if digest.startswith("{") and digest.endswith("}"):
                digest = digest[1:-1]
            if digest:
                digests.append(digest)

        if digests:
            pipeline = self._client.pipeline(transaction=False)
            for digest in sorted(set(digests)):
                pipeline.set(
                    self._family_registry_key(digest),
                    digest,
                    px=self._family_registry_idle_ttl_ms,
                )
            await pipeline.execute()
        return sorted(set(digests))

    def _cached_statistics_snapshot(self) -> StatisticsSnapshot | None:
        if self._statistics_cache_ttl_ns <= 0:
            return None
        if self._statistics_cache is None:
            return None
        if time.monotonic_ns() >= self._statistics_cache_deadline_ns:
            self._statistics_cache = None
            self._statistics_cache_deadline_ns = 0
            return None
        return self._statistics_cache

    def _cache_statistics_snapshot(self, snapshot: StatisticsSnapshot) -> None:
        if self._statistics_cache_ttl_ns <= 0:
            return
        self._statistics_cache = snapshot
        self._statistics_cache_deadline_ns = time.monotonic_ns() + self._statistics_cache_ttl_ns

    def _invalidate_statistics_cache(self) -> None:
        self._statistics_cache = None
        self._statistics_cache_deadline_ns = 0

    def _mapping_int(self, mapping: dict[str, Any], key: str) -> int:
        value = mapping.get(key)
        if value is None:
            return 0
        return self._decode_int(value)

    def _require_mapping(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise RateSemaphoreError(f"unexpected Redis mapping result: {value!r}")
        return cast(dict[str, Any], value)

    def _empty_statistics_snapshot(self) -> StatisticsSnapshot:
        return StatisticsSnapshot(
            queued_jobs=0,
            running_jobs=0,
            submitted_jobs=0,
            started_jobs=0,
            finished_running_jobs=0,
            completed_jobs=0,
            failed_jobs=0,
            rate_limited_jobs=0,
            total_wait_seconds=0.0,
            average_wait_seconds=0.0,
            total_running_seconds=0.0,
            average_running_seconds=0.0,
            families=(),
        )

    def _statistics_snapshot_from_families(
        self,
        families: tuple[FamilyStatistics, ...],
    ) -> StatisticsSnapshot:
        started_jobs = sum(family.started_jobs for family in families)
        finished_running_jobs = sum(family.finished_running_jobs for family in families)
        total_wait_seconds = sum(family.total_wait_seconds for family in families)
        total_running_seconds = sum(family.total_running_seconds for family in families)
        average_wait_seconds = 0.0
        if started_jobs > 0:
            average_wait_seconds = total_wait_seconds / started_jobs
        average_running_seconds = 0.0
        if finished_running_jobs > 0:
            average_running_seconds = total_running_seconds / finished_running_jobs
        return StatisticsSnapshot(
            queued_jobs=sum(family.queued_jobs for family in families),
            running_jobs=sum(family.running_jobs for family in families),
            submitted_jobs=sum(family.submitted_jobs for family in families),
            started_jobs=started_jobs,
            finished_running_jobs=finished_running_jobs,
            completed_jobs=sum(family.completed_jobs for family in families),
            failed_jobs=sum(family.failed_jobs for family in families),
            rate_limited_jobs=sum(family.rate_limited_jobs for family in families),
            total_wait_seconds=total_wait_seconds,
            average_wait_seconds=average_wait_seconds,
            total_running_seconds=total_running_seconds,
            average_running_seconds=average_running_seconds,
            families=families,
        )
