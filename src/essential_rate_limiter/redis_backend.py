from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from .config import ModelLimits, RedisLimiterSettings
from .errors import (
    AcquireTimeoutError,
    ConfigurationMismatchError,
    CoordinationStateLostError,
    DuplicateJobError,
    LeaseLostError,
    ModelBusyError,
    RateLimiterError,
)
from .types import LeaseInfo, ModelSnapshot, QueueEstimate, QueuePriority

if TYPE_CHECKING:
    from redis.asyncio.client import Redis
else:  # pragma: no cover
    Redis = Any


LOGGER = logging.getLogger("essential_rate_limiter")


def _observe_background_task(
    task: asyncio.Task[Any],
    *,
    failure_message: str,
    extra: dict[str, Any],
) -> None:
    def _done_callback(completed_task: asyncio.Task[Any]) -> None:
        try:
            completed_task.result()
        except asyncio.CancelledError:
            return
        except Exception:
            LOGGER.warning(failure_message, extra=extra, exc_info=True)

    task.add_done_callback(_done_callback)


def _start_background_task(
    coroutine: Any,
    *,
    name: str,
    failure_message: str,
    extra: dict[str, Any],
) -> None:
    task = asyncio.create_task(coroutine, name=name)
    _observe_background_task(task, failure_message=failure_message, extra=extra)


ACQUIRE_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]

local job_prefix = ARGV[1]
local model = ARGV[2]
local job_id = ARGV[3]
local estimated_tokens = tonumber(ARGV[4])
local priority_flag = ARGV[5]
local config_signature = ARGV[6]
local rpm = tonumber(ARGV[7])
local tpm = tonumber(ARGV[8])
local rpd = tonumber(ARGV[9])
local idle_ttl_ms = tonumber(ARGV[10])
local queued_lease_ms = tonumber(ARGV[11])
local running_lease_ms = tonumber(ARGV[12])
local busy_threshold_ms = tonumber(ARGV[13])
local min_poll_ms = tonumber(ARGV[14])
local max_poll_ms = tonumber(ARGV[15])
local reaper_batch_size = tonumber(ARGV[16])

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
local effective_idle_ttl_ms = idle_ttl_ms

local function req_interval_ms()
    if not rpm or rpm <= 0 then
        return 0
    end
    return math.max(1, math.ceil(60000 / rpm))
end

local function token_cost_ms(tokens)
    if not tpm or tpm <= 0 then
        return 0
    end
    return math.max(1, math.ceil((tokens * 60000) / tpm))
end

local function day_interval_ms()
    if not rpd or rpd <= 0 then
        return 0
    end
    return math.max(1, math.ceil(86400000 / rpd))
end

local function refresh_ttls()
    redis.call("PEXPIRE", state_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", priority_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", standard_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", queued_lease_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", running_key, effective_idle_ttl_ms)
end

local function queue_key_for_priority(flag)
    if flag == "1" then
        return priority_key
    end
    return standard_key
end

local function remove_from_queued(candidate_job_id)
    local candidate_job_key = job_prefix .. candidate_job_id
    redis.call("ZREM", priority_key, candidate_job_id)
    redis.call("ZREM", standard_key, candidate_job_id)
    redis.call("ZREM", queued_lease_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "running" then
        redis.call("DEL", candidate_job_key)
    end
end

local function remove_from_running(candidate_job_id)
    local candidate_job_key = job_prefix .. candidate_job_id
    redis.call("ZREM", running_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "queued" then
        redis.call("DEL", candidate_job_key)
    end
end

local function queued_job_is_live(candidate_job_id)
    local candidate_job_key = job_prefix .. candidate_job_id
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "queued" then
        return false
    end
    local lease_deadline = tonumber(redis.call("ZSCORE", queued_lease_key, candidate_job_id))
    if not lease_deadline or lease_deadline <= now_ms then
        return false
    end
    return true
end

local function reap_expired_queued()
    while true do
        local expired = redis.call("ZRANGEBYSCORE", queued_lease_key, "-inf", now_ms, "LIMIT", 0, reaper_batch_size)
        if #expired == 0 then
            return
        end
        for _, expired_job_id in ipairs(expired) do
            remove_from_queued(expired_job_id)
        end
        if #expired < reaper_batch_size then
            return
        end
    end
end

local function reap_expired_running()
    while true do
        local expired = redis.call("ZRANGEBYSCORE", running_key, "-inf", now_ms, "LIMIT", 0, reaper_batch_size)
        if #expired == 0 then
            return
        end
        for _, expired_job_id in ipairs(expired) do
            remove_from_running(expired_job_id)
        end
        if #expired < reaper_batch_size then
            return
        end
    end
end

local function normalize_queue(queue_key)
    while true do
        local head_job_id = redis.call("ZRANGE", queue_key, 0, 0)[1]
        if not head_job_id then
            return
        end
        if queued_job_is_live(head_job_id) then
            return
        end
        remove_from_queued(head_job_id)
    end
end

local function has_active_entries()
    return redis.call("ZCARD", priority_key) > 0
        or redis.call("ZCARD", standard_key) > 0
        or redis.call("ZCARD", running_key) > 0
end

local function stored_idle_ttl_ms()
    local stored = tonumber(redis.call("HGET", state_key, "idle_ttl_ms"))
    if stored and stored > 0 then
        return stored
    end
    return idle_ttl_ms
end

local function init_state()
    local active_entries = has_active_entries()
    local existing_signature = redis.call("HGET", state_key, "config_signature")
    if existing_signature and existing_signature ~= config_signature then
        if active_entries then
            effective_idle_ttl_ms = stored_idle_ttl_ms()
            return "config_mismatch"
        end
        redis.call("DEL", state_key)
    end

    if redis.call("EXISTS", state_key) == 0 then
        if active_entries then
            return "state_missing"
        end
        effective_idle_ttl_ms = idle_ttl_ms
        redis.call(
            "HSET",
            state_key,
            "model", model,
            "config_signature", config_signature,
            "idle_ttl_ms", effective_idle_ttl_ms,
            "request_next_free_ms", 0,
            "token_next_free_ms", 0,
            "day_next_free_ms", 0,
            "queue_seq", 0
        )
    else
        if active_entries then
            effective_idle_ttl_ms = stored_idle_ttl_ms()
        else
            effective_idle_ttl_ms = idle_ttl_ms
            redis.call("HSET", state_key, "idle_ttl_ms", effective_idle_ttl_ms)
        end
    end
    return "ok"
end

local function ensure_queued()
    local job_key = job_prefix .. job_id
    local state = redis.call("HGET", job_key, "state")
    if not state then
        local seq = redis.call("HINCRBY", state_key, "queue_seq", 1)
        redis.call(
            "HSET",
            job_key,
            "model", model,
            "estimated_tokens", estimated_tokens,
            "priority", priority_flag,
            "submitted_at_ms", now_ms,
            "state", "queued",
            "seq", seq
        )
        redis.call("ZADD", queue_key_for_priority(priority_flag), seq, job_id)
        redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
        redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
        return seq
    end

    local stored_model = redis.call("HGET", job_key, "model")
    local stored_tokens = tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 0
    local stored_priority = redis.call("HGET", job_key, "priority")
    if stored_model ~= model or stored_tokens ~= estimated_tokens or stored_priority ~= priority_flag then
        return "duplicate"
    end
    if state == "running" then
        return "duplicate"
    end

    local seq = tonumber(redis.call("HGET", job_key, "seq")) or redis.call("HINCRBY", state_key, "queue_seq", 1)
    redis.call("HSET", job_key, "seq", seq, "state", "queued")
    redis.call("ZADD", queue_key_for_priority(priority_flag), seq, job_id)
    redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
    redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
    return seq
end

local function get_ahead_jobs()
    local ahead_ids = {}
    if priority_flag == "1" then
        local rank = redis.call("ZRANK", priority_key, job_id)
        if not rank then
            return nil
        end
        if rank and rank > 0 then
            local members = redis.call("ZRANGE", priority_key, 0, rank - 1)
            for _, member in ipairs(members) do
                if queued_job_is_live(member) then
                    table.insert(ahead_ids, member)
                else
                    remove_from_queued(member)
                end
            end
        end
        return ahead_ids
    end

    local priority_members = redis.call("ZRANGE", priority_key, 0, -1)
    for _, member in ipairs(priority_members) do
        if queued_job_is_live(member) then
            table.insert(ahead_ids, member)
        else
            remove_from_queued(member)
        end
    end

    local rank = redis.call("ZRANK", standard_key, job_id)
    if not rank then
        return nil
    end
    if rank and rank > 0 then
        local members = redis.call("ZRANGE", standard_key, 0, rank - 1)
        for _, member in ipairs(members) do
            if queued_job_is_live(member) then
                table.insert(ahead_ids, member)
            else
                remove_from_queued(member)
            end
        end
    end
    return ahead_ids
end

local function simulate_eta(ahead_ids)
    local request_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
    local token_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
    local day_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "day_next_free_ms")) or 0)
    local request_interval = req_interval_ms()
    local day_interval = day_interval_ms()

    for _, ahead_job_id in ipairs(ahead_ids) do
        local ahead_job_key = job_prefix .. ahead_job_id
        if not queued_job_is_live(ahead_job_id) then
            remove_from_queued(ahead_job_id)
        else
            local ahead_tokens = tonumber(redis.call("HGET", ahead_job_key, "estimated_tokens")) or 0
            local start_ms = math.max(request_at, token_at, day_at, now_ms)
            if request_interval > 0 then
                request_at = start_ms + request_interval
            end
            local ahead_token_cost = token_cost_ms(ahead_tokens)
            if ahead_token_cost > 0 then
                token_at = start_ms + ahead_token_cost
            end
            if day_interval > 0 then
                day_at = start_ms + day_interval
            end
            if math.max(request_at, token_at, day_at, now_ms) - now_ms > busy_threshold_ms then
                break
            end
        end
    end

    local caller_start_ms = math.max(request_at, token_at, day_at, now_ms)
    local caller_eta_ms = math.max(0, caller_start_ms - now_ms)
    return caller_eta_ms
end

reap_expired_queued()
reap_expired_running()
normalize_queue(priority_key)
normalize_queue(standard_key)

local init_state_result = init_state()
if init_state_result ~= "ok" then
    if init_state_result == "config_mismatch" then
        refresh_ttls()
    end
    return { "error", init_state_result }
end

local queued = ensure_queued()
if queued == "duplicate" then
    refresh_ttls()
    return { "error", "duplicate_job" }
end

local priority_depth = redis.call("ZCARD", priority_key)
local standard_depth = redis.call("ZCARD", standard_key)
local ahead_ids = get_ahead_jobs()
local position = nil
if ahead_ids then
    position = #ahead_ids + 1
end
local caller_eta_ms = simulate_eta(ahead_ids or {})

if caller_eta_ms > busy_threshold_ms then
    local job_key = job_prefix .. job_id
    redis.call("ZREM", priority_key, job_id)
    redis.call("ZREM", standard_key, job_id)
    redis.call("ZREM", queued_lease_key, job_id)
    redis.call("DEL", job_key)
    refresh_ttls()
    return { "busy", caller_eta_ms, position or "", priority_depth, standard_depth }
end

local effective_head = redis.call("ZRANGE", priority_key, 0, 0)[1]
if not effective_head then
    effective_head = redis.call("ZRANGE", standard_key, 0, 0)[1]
end

if effective_head ~= job_id or caller_eta_ms > 0 then
    refresh_ttls()
    local sleep_ms = math.min(max_poll_ms, math.max(min_poll_ms, math.min(caller_eta_ms, math.floor(queued_lease_ms / 2))))
    return { "wait", sleep_ms, caller_eta_ms, position or "", priority_depth, standard_depth }
end

local job_key = job_prefix .. job_id
local request_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
local token_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
local day_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "day_next_free_ms")) or 0)
local start_ms = math.max(request_at, token_at, day_at, now_ms)
local request_interval = req_interval_ms()
if request_interval > 0 then
    redis.call("HSET", state_key, "request_next_free_ms", start_ms + request_interval)
end
local caller_token_cost = token_cost_ms(estimated_tokens)
if caller_token_cost > 0 then
    redis.call("HSET", state_key, "token_next_free_ms", start_ms + caller_token_cost)
end
local day_interval = day_interval_ms()
if day_interval > 0 then
    redis.call("HSET", state_key, "day_next_free_ms", start_ms + day_interval)
end

redis.call("ZREM", priority_key, job_id)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZADD", running_key, now_ms + running_lease_ms, job_id)
redis.call("HSET", job_key, "state", "running", "started_at_ms", now_ms)
redis.call("PEXPIRE", job_key, running_lease_ms + 1000)
refresh_ttls()

local submitted_at_ms = tonumber(redis.call("HGET", job_key, "submitted_at_ms")) or now_ms
local admitted_priority_depth = priority_depth
local admitted_standard_depth = standard_depth
if priority_flag == "1" then
    admitted_priority_depth = math.max(0, admitted_priority_depth - 1)
else
    admitted_standard_depth = math.max(0, admitted_standard_depth - 1)
end
return { "admitted", math.max(0, now_ms - submitted_at_ms), admitted_priority_depth, admitted_standard_depth }
"""


ESTIMATE_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]

local job_prefix = ARGV[1]
local model = ARGV[2]
local estimated_tokens = tonumber(ARGV[3])
local priority_flag = ARGV[4]
local config_signature = ARGV[5]
local rpm = tonumber(ARGV[6])
local tpm = tonumber(ARGV[7])
local rpd = tonumber(ARGV[8])
local busy_threshold_ms = tonumber(ARGV[9])

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)

local function req_interval_ms()
    if not rpm or rpm <= 0 then
        return 0
    end
    return math.max(1, math.ceil(60000 / rpm))
end

local function token_cost_ms(tokens)
    if not tpm or tpm <= 0 then
        return 0
    end
    return math.max(1, math.ceil((tokens * 60000) / tpm))
end

local function day_interval_ms()
    if not rpd or rpd <= 0 then
        return 0
    end
    return math.max(1, math.ceil(86400000 / rpd))
end

local function queued_job_is_live(job_id)
    local job_key = job_prefix .. job_id
    local state = redis.call("HGET", job_key, "state")
    if state ~= "queued" then
        return false
    end
    local lease_deadline = tonumber(redis.call("ZSCORE", queued_lease_key, job_id))
    if not lease_deadline or lease_deadline <= now_ms then
        return false
    end
    return true
end

local function running_job_is_live(job_id)
    local job_key = job_prefix .. job_id
    local state = redis.call("HGET", job_key, "state")
    if state ~= "running" then
        return false
    end
    local lease_deadline = tonumber(redis.call("ZSCORE", running_key, job_id))
    if not lease_deadline or lease_deadline <= now_ms then
        return false
    end
    return true
end

local function collect_live_members(queue_key)
    local live_members = {}
    local members = redis.call("ZRANGE", queue_key, 0, -1)
    for _, member in ipairs(members) do
        if queued_job_is_live(member) then
            table.insert(live_members, member)
        end
    end
    return live_members
end

local function has_live_running_jobs()
    local members = redis.call("ZRANGE", running_key, 0, -1)
    for _, member in ipairs(members) do
        local lease_deadline = tonumber(redis.call("ZSCORE", running_key, member))
        if lease_deadline and lease_deadline > now_ms then
            local state = redis.call("HGET", job_prefix .. member, "state")
            if state == "running" or not state then
                return true
            end
        end
    end
    return false
end

local function has_active_entries_without_state(live_priority, live_standard)
    if #live_priority > 0 or #live_standard > 0 then
        return true
    end
    local members = redis.call("ZRANGE", running_key, 0, -1)
    for _, member in ipairs(members) do
        local lease_deadline = tonumber(redis.call("ZSCORE", running_key, member))
        if lease_deadline and lease_deadline > now_ms then
            local state = redis.call("HGET", job_prefix .. member, "state")
            if state == "running" or not state then
                return true
            end
        end
    end
    return false
end

local function has_live_running_jobs_for_config_check()
    local members = redis.call("ZRANGE", running_key, 0, -1)
    for _, member in ipairs(members) do
        if running_job_is_live(member) then
            return true
        end
    end
    return false
end

local function simulate_eta(ahead_ids, ignore_state_clocks)
    local request_at = now_ms
    local token_at = now_ms
    local day_at = now_ms
    if not ignore_state_clocks then
        request_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
        token_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
        day_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "day_next_free_ms")) or 0)
    end
    local request_interval = req_interval_ms()
    local day_interval = day_interval_ms()

    for _, ahead_job_id in ipairs(ahead_ids) do
        local ahead_job_key = job_prefix .. ahead_job_id
        local ahead_tokens = tonumber(redis.call("HGET", ahead_job_key, "estimated_tokens")) or 0
        local start_ms = math.max(request_at, token_at, day_at, now_ms)
        if request_interval > 0 then
            request_at = start_ms + request_interval
        end
        local ahead_token_cost = token_cost_ms(ahead_tokens)
        if ahead_token_cost > 0 then
            token_at = start_ms + ahead_token_cost
        end
        if day_interval > 0 then
            day_at = start_ms + day_interval
        end
        if math.max(request_at, token_at, day_at, now_ms) - now_ms > busy_threshold_ms then
            break
        end
    end

    local caller_start_ms = math.max(request_at, token_at, day_at, now_ms)
    return math.max(0, caller_start_ms - now_ms)
end

local live_priority = collect_live_members(priority_key)
local live_standard = collect_live_members(standard_key)
local existing_signature = redis.call("HGET", state_key, "config_signature")
local ignore_state_clocks = false
local state_exists = redis.call("EXISTS", state_key) == 1

if not state_exists then
    if has_active_entries_without_state(live_priority, live_standard) then
        return { "error", "state_missing" }
    end
    ignore_state_clocks = true
end

if existing_signature and existing_signature ~= config_signature then
    if #live_priority > 0 or #live_standard > 0 or has_live_running_jobs_for_config_check() then
        return { "error", "config_mismatch" }
    end
    ignore_state_clocks = true
end

local ahead_ids = {}

for _, member in ipairs(live_priority) do
    table.insert(ahead_ids, member)
end

if priority_flag ~= "1" then
    for _, member in ipairs(live_standard) do
        table.insert(ahead_ids, member)
    end
end

local priority_depth = #live_priority
local standard_depth = #live_standard
local position = priority_depth + 1
if priority_flag ~= "1" then
    position = priority_depth + standard_depth + 1
end

local caller_eta_ms = simulate_eta(ahead_ids, ignore_state_clocks)
if caller_eta_ms > busy_threshold_ms then
    return { "busy", caller_eta_ms, position, priority_depth, standard_depth }
end

return { "estimate", caller_eta_ms, position, priority_depth, standard_depth }
"""


CANCEL_LUA = r"""
local priority_key = KEYS[1]
local standard_key = KEYS[2]
local queued_lease_key = KEYS[3]
local running_key = KEYS[4]

local job_prefix = ARGV[1]
local job_id = ARGV[2]

local job_key = job_prefix .. job_id
local state = redis.call("HGET", job_key, "state")
if not state then
    return { "missing" }
end

redis.call("ZREM", priority_key, job_id)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZREM", running_key, job_id)
redis.call("DEL", job_key)
return { "cancelled" }
"""


RELEASE_LUA = r"""
local priority_key = KEYS[1]
local standard_key = KEYS[2]
local queued_lease_key = KEYS[3]
local running_key = KEYS[4]

local job_prefix = ARGV[1]
local job_id = ARGV[2]

local job_key = job_prefix .. job_id
local state = redis.call("HGET", job_key, "state")
if not state then
    return { "missing" }
end

redis.call("ZREM", priority_key, job_id)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZREM", running_key, job_id)
redis.call("DEL", job_key)
return { "released" }
"""


HEARTBEAT_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]

local job_prefix = ARGV[1]
local job_id = ARGV[2]
local queued_lease_ms = tonumber(ARGV[3])
local running_lease_ms = tonumber(ARGV[4])
local idle_ttl_ms = tonumber(ARGV[5])

local job_key = job_prefix .. job_id
local state = redis.call("HGET", job_key, "state")
if not state then
    return { "missing" }
end

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)

local function refresh_model_ttls()
    if idle_ttl_ms <= 0 then
        return
    end
    redis.call("PEXPIRE", state_key, idle_ttl_ms)
    redis.call("PEXPIRE", priority_key, idle_ttl_ms)
    redis.call("PEXPIRE", standard_key, idle_ttl_ms)
    redis.call("PEXPIRE", queued_lease_key, idle_ttl_ms)
    redis.call("PEXPIRE", running_key, idle_ttl_ms)
end

if state == "queued" then
    redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
    redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
    refresh_model_ttls()
    return { "renewed" }
end

if state == "running" then
    redis.call("ZADD", running_key, now_ms + running_lease_ms, job_id)
    redis.call("PEXPIRE", job_key, running_lease_ms + 1000)
    refresh_model_ttls()
    return { "renewed" }
end

return { "missing" }
"""


CLEANUP_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]

local job_prefix = ARGV[1]
local idle_ttl_ms = tonumber(ARGV[2])
local reaper_batch_size = tonumber(ARGV[3])

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)

local function refresh_ttl(key)
    if idle_ttl_ms <= 0 then
        return
    end
    local current_ttl_ms = redis.call("PTTL", key)
    if current_ttl_ms == -2 then
        return
    end
    if current_ttl_ms == -1 or current_ttl_ms < idle_ttl_ms then
        redis.call("PEXPIRE", key, idle_ttl_ms)
    end
end

local function remove_from_queued(candidate_job_id)
    local candidate_job_key = job_prefix .. candidate_job_id
    redis.call("ZREM", priority_key, candidate_job_id)
    redis.call("ZREM", standard_key, candidate_job_id)
    redis.call("ZREM", queued_lease_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "running" then
        redis.call("DEL", candidate_job_key)
    end
end

local function remove_from_running(candidate_job_id)
    local candidate_job_key = job_prefix .. candidate_job_id
    redis.call("ZREM", running_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "queued" then
        redis.call("DEL", candidate_job_key)
    end
end

local removed_queued = 0
while true do
    local expired_queued = redis.call("ZRANGEBYSCORE", queued_lease_key, "-inf", now_ms, "LIMIT", 0, reaper_batch_size)
    if #expired_queued == 0 then
        break
    end
    for _, expired_job_id in ipairs(expired_queued) do
        remove_from_queued(expired_job_id)
        removed_queued = removed_queued + 1
    end
    if #expired_queued < reaper_batch_size then
        break
    end
end

local removed_running = 0
while true do
    local expired_running = redis.call("ZRANGEBYSCORE", running_key, "-inf", now_ms, "LIMIT", 0, reaper_batch_size)
    if #expired_running == 0 then
        break
    end
    for _, expired_job_id in ipairs(expired_running) do
        remove_from_running(expired_job_id)
        removed_running = removed_running + 1
    end
    if #expired_running < reaper_batch_size then
        break
    end
end

refresh_ttl(state_key)
refresh_ttl(priority_key)
refresh_ttl(standard_key)
refresh_ttl(queued_lease_key)
refresh_ttl(running_key)

return { "ok", removed_queued, removed_running, redis.call("ZCARD", priority_key), redis.call("ZCARD", standard_key), redis.call("ZCARD", running_key) }
"""


def _milliseconds(seconds: float) -> int:
    return max(1, int(seconds * 1000))


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _decode_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    text = _decode_text(value)
    if text == "":
        return None
    return int(text)


def _decode_int(value: Any) -> int:
    decoded = _decode_optional_int(value)
    if decoded is None:
        raise RateLimiterError("unexpected empty integer value from Redis")
    return decoded


@dataclass(slots=True)
class RedisLease:
    backend: RedisBackend
    info: LeaseInfo
    _released: bool = False
    _lost: bool = False
    _heartbeat_task: asyncio.Task[None] | None = None
    _release_task: asyncio.Task[bool] | None = None
    _release_task_observed: bool = False
    _release_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _stop_heartbeat: asyncio.Event = field(default_factory=asyncio.Event)

    def _cleanup_retry_delays(self) -> tuple[float, ...]:
        max_retry_window_seconds = min(2.0, self.backend.settings.running_lease_seconds / 2)
        delays: list[float] = []
        delay_seconds = 0.05
        elapsed_seconds = 0.0
        while elapsed_seconds + delay_seconds <= max_retry_window_seconds:
            delays.append(delay_seconds)
            elapsed_seconds += delay_seconds
            delay_seconds = min(delay_seconds * 2, 0.5)
        return tuple(delays)

    def start_heartbeat(self) -> None:
        if self._heartbeat_task is not None or self._released or self._lost:
            return
        self._stop_heartbeat = asyncio.Event()
        self._heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(),
            name=f"essential-rate-limiter-heartbeat-{self.info.job_id}",
        )

    async def _heartbeat_loop(self) -> None:
        try:
            while not self._stop_heartbeat.is_set():
                try:
                    await asyncio.wait_for(
                        self._stop_heartbeat.wait(),
                        timeout=self.backend.settings.heartbeat_interval_seconds,
                    )
                    break
                except asyncio.TimeoutError:
                    pass

                try:
                    renewed = await self.backend.heartbeat(
                        self.info.job_id,
                        model=self.info.model,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if self._stop_heartbeat.is_set() or self._released:
                        return
                    LOGGER.warning(
                        "heartbeat failed",
                        extra={"job_id": self.info.job_id},
                        exc_info=True,
                    )
                    continue

                if self._stop_heartbeat.is_set() or self._released:
                    return
                if not renewed:
                    self._lost = True
                    LOGGER.warning("lost running lease", extra={"job_id": self.info.job_id})
                    return
        except asyncio.CancelledError:
            raise

    async def _stop_heartbeat_task(self) -> None:
        self._stop_heartbeat.set()
        task = self._heartbeat_task
        if task is None:
            return
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._heartbeat_task = None

    async def _release_once(self) -> bool:
        released = await self.backend.release(self.info.job_id, model=self.info.model)
        if not released:
            self._lost = True
            self._released = True
            raise self._lease_lost_error()

        self._released = True
        return True

    def _lease_lost_error(self) -> LeaseLostError:
        return LeaseLostError(job_id=self.info.job_id, model=self.info.model)

    def _track_release_task(self, release_task: asyncio.Task[bool]) -> asyncio.Task[bool]:
        self._release_task = release_task
        self._release_task_observed = False

        def _clear_release_task(completed_task: asyncio.Task[bool]) -> None:
            if self._release_task is completed_task:
                self._release_task = None
                self._release_task_observed = False

        release_task.add_done_callback(_clear_release_task)
        return release_task

    def _observe_release_task_after_cancellation(
        self,
        release_task: asyncio.Task[bool],
    ) -> None:
        if self._release_task_observed:
            return
        self._release_task_observed = True
        _observe_background_task(
            release_task,
            failure_message="lease release failed after caller cancellation",
            extra={"job_id": self.info.job_id, "model": self.info.model},
        )

    @property
    def job_id(self) -> str:
        return self.info.job_id

    @property
    def model(self) -> str:
        return self.info.model

    @property
    def waited_seconds(self) -> float:
        return self.info.waited_seconds

    @property
    def priority(self) -> QueuePriority:
        return self.info.priority

    @property
    def lost(self) -> bool:
        return self._lost

    async def release(self) -> bool:
        async with self._release_lock:
            if self._released:
                return False

            release_task = self._release_task
            if release_task is not None and release_task.done():
                self._release_task = None
                self._release_task_observed = False
                release_task = None

            if self._lost:
                self._released = True
                await self._stop_heartbeat_task()
                raise self._lease_lost_error()

            if release_task is None:
                await self._stop_heartbeat_task()
                release_task = self._track_release_task(
                    asyncio.create_task(
                        self._release_once(),
                        name=f"essential-rate-limiter-release-{self.info.job_id}",
                    )
                )

            try:
                return await asyncio.shield(release_task)
            except asyncio.CancelledError:
                if release_task.done() and release_task.cancelled():
                    self._release_task = None
                    self._release_task_observed = False
                    if not self._released and not self._lost:
                        self.start_heartbeat()
                else:
                    self._observe_release_task_after_cancellation(release_task)
                raise
            except BaseException:
                if not self._released and not self._lost:
                    self.start_heartbeat()
                raise

    async def cleanup_release(self) -> bool:
        async with self._release_lock:
            if self._released:
                return False
            if self._lost:
                self._released = True
                await self._stop_heartbeat_task()
                raise self._lease_lost_error()

            await self._stop_heartbeat_task()
            last_error: Exception | None = None
            for delay_seconds in (0.0, *self._cleanup_retry_delays()):
                if delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)
                try:
                    return await self._release_once()
                except LeaseLostError:
                    raise
                except Exception as exc:
                    last_error = exc
                    continue

            if last_error is None:
                raise RateLimiterError("cleanup release failed without an exception")
            raise last_error


class RedisBackend:
    def __init__(
        self,
        client: Redis,
        *,
        settings: RedisLimiterSettings | None = None,
        owns_client: bool = False,
    ) -> None:
        self._client = client
        self._owns_client = owns_client
        self.settings = settings or RedisLimiterSettings()
        self._job_prefix = f"{self.settings.namespace}:job:"
        self._acquire_script = self._client.register_script(ACQUIRE_LUA)
        self._estimate_script = self._client.register_script(ESTIMATE_LUA)
        self._cancel_script = self._client.register_script(CANCEL_LUA)
        self._release_script = self._client.register_script(RELEASE_LUA)
        self._heartbeat_script = self._client.register_script(HEARTBEAT_LUA)
        self._cleanup_script = self._client.register_script(CLEANUP_LUA)

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        settings: RedisLimiterSettings | None = None,
        **kwargs: Any,
    ) -> RedisBackend:
        from redis import asyncio as redis_asyncio

        client_factory = cast(Any, redis_asyncio.from_url)
        client = cast(Redis, client_factory(url, decode_responses=True, **kwargs))
        return cls(client, settings=settings, owns_client=True)

    def _model_digest(self, model: str) -> str:
        return hashlib.blake2b(model.encode("utf-8"), digest_size=12).hexdigest()

    def _keys(self, model: str) -> tuple[str, str, str, str, str]:
        digest = self._model_digest(model)
        base = f"{self.settings.namespace}:model:{{{digest}}}"
        return (
            f"{base}:state",
            f"{base}:queue:priority",
            f"{base}:queue:standard",
            f"{base}:queue_lease",
            f"{base}:running",
        )

    def _acquire_args(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float,
        job_id: str,
    ) -> tuple[list[str], list[str]]:
        return (
            list(self._keys(model)),
            [
                self._job_prefix,
                model,
                job_id,
                str(estimated_tokens),
                "1" if priority else "0",
                limits.config_signature,
                "" if limits.rpm is None else format(limits.rpm, ".17g"),
                "" if limits.tpm is None else format(limits.tpm, ".17g"),
                "" if limits.rpd is None else str(limits.rpd),
                str(_milliseconds(limits.idle_ttl_seconds)),
                str(_milliseconds(self.settings.queued_lease_seconds)),
                str(_milliseconds(self.settings.running_lease_seconds)),
                str(_milliseconds(busy_threshold_seconds)),
                str(_milliseconds(self.settings.min_poll_seconds)),
                str(_milliseconds(self.settings.max_poll_seconds)),
                str(self.settings.reaper_batch_size),
            ],
        )

    def _estimate_args(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float,
    ) -> tuple[list[str], list[str]]:
        return (
            list(self._keys(model)),
            [
                self._job_prefix,
                model,
                str(estimated_tokens),
                "1" if priority else "0",
                limits.config_signature,
                "" if limits.rpm is None else format(limits.rpm, ".17g"),
                "" if limits.tpm is None else format(limits.tpm, ".17g"),
                "" if limits.rpd is None else str(limits.rpd),
                str(_milliseconds(busy_threshold_seconds)),
            ],
        )

    async def _acquire_once(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float,
        job_id: str,
    ) -> list[Any]:
        keys, args = self._acquire_args(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
            job_id=job_id,
        )
        return self._require_list(
            await self._acquire_script(keys=keys, args=args, client=self._client)
        )

    async def _estimate_once(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float,
    ) -> list[Any]:
        keys, args = self._estimate_args(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
        )
        return self._require_list(
            await self._estimate_script(keys=keys, args=args, client=self._client)
        )

    def _validate_limits(self, *, limits: ModelLimits) -> None:
        minimum_idle_ttl = max(
            self.settings.max_poll_seconds,
            self.settings.heartbeat_interval_seconds,
            self.settings.queued_lease_seconds,
            self.settings.running_lease_seconds,
        )
        if limits.idle_ttl_seconds <= minimum_idle_ttl:
            raise ValueError(
                "limits.idle_ttl_seconds must be greater than "
                "max(max_poll_seconds, heartbeat_interval_seconds, "
                "queued_lease_seconds, running_lease_seconds)"
            )

    async def acquire(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float | None,
        timeout: float | None,
        job_id: str | None,
    ) -> RedisLease:
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be > 0")
        self._validate_limits(limits=limits)

        effective_job_id = job_id or uuid.uuid4().hex
        busy_threshold = (
            self.settings.busy_threshold_seconds
            if busy_threshold_seconds is None
            else busy_threshold_seconds
        )
        if busy_threshold <= 0:
            raise ValueError("busy_threshold_seconds must be > 0")

        started = time.monotonic()
        deadline = None if timeout is None else started + timeout

        while True:
            if deadline is not None and time.monotonic() >= deadline:
                await self._cancel_after_timeout(model=model, job_id=effective_job_id)
                timeout_seconds = 0.0 if timeout is None else timeout
                raise AcquireTimeoutError(model=model, timeout_seconds=timeout_seconds)

            try:
                payload = await self._acquire_once(
                    model=model,
                    limits=limits,
                    estimated_tokens=estimated_tokens,
                    priority=priority,
                    busy_threshold_seconds=busy_threshold,
                    job_id=effective_job_id,
                )
            except asyncio.CancelledError:
                self._cancel_in_background(model=model, job_id=effective_job_id)
                raise

            action = _decode_text(payload[0])
            if action == "admitted":
                lease = RedisLease(
                    backend=self,
                    info=LeaseInfo(
                        job_id=effective_job_id,
                        model=model,
                        estimated_tokens=estimated_tokens,
                        priority=(
                            QueuePriority.PRIORITY if priority else QueuePriority.STANDARD
                        ),
                        waited_seconds=_decode_int(payload[1]) / 1000,
                    ),
                )
                lease.start_heartbeat()
                return lease
            if action == "wait":
                sleep_seconds = _decode_int(payload[1]) / 1000
                if deadline is not None:
                    sleep_seconds = min(sleep_seconds, max(0.0, deadline - time.monotonic()))
                try:
                    await asyncio.sleep(max(0.0, sleep_seconds))
                except asyncio.CancelledError:
                    self._cancel_in_background(model=model, job_id=effective_job_id)
                    raise
                continue
            if action == "busy":
                raise ModelBusyError(
                    model=model,
                    eta_seconds=_decode_int(payload[1]) / 1000,
                    queue_position=_decode_optional_int(payload[2]),
                )
            if action == "error":
                self._raise_script_error(
                    code=_decode_text(payload[1]),
                    model=model,
                    job_id=effective_job_id,
                )
            raise RateLimiterError(f"unexpected acquire response: {payload!r}")

    async def cancel(self, *, model: str, job_id: str) -> bool:
        model_name = await self._find_model_for_job(job_id)
        if model_name is None:
            return False
        _, priority_key, standard_key, queued_lease_key, running_key = self._keys(model_name)
        payload = self._require_list(
            await self._cancel_script(
                keys=[priority_key, standard_key, queued_lease_key, running_key],
                args=[self._job_prefix, job_id],
                client=self._client,
            )
        )
        action = _decode_text(payload[0])
        if action == "cancelled":
            return True
        if action == "missing":
            return False
        raise RateLimiterError(f"unexpected cancel response: {payload!r}")

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del model
        model_name = await self._find_model_for_job(job_id)
        if model_name is None:
            return False
        payload = self._require_list(
            await self._release_script(
                keys=list(self._keys(model_name)[1:]),
                args=[self._job_prefix, job_id],
                client=self._client,
            )
        )
        action = _decode_text(payload[0])
        if action == "released":
            return True
        if action == "missing":
            return False
        raise RateLimiterError(f"unexpected release response: {payload!r}")

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del model
        model_name = await self._find_model_for_job(job_id)
        if model_name is None:
            return False
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(
            model_name
        )
        idle_ttl_ms = await self._model_idle_ttl_ms(model_name)
        payload = self._require_list(
            await self._heartbeat_script(
                keys=[state_key, priority_key, standard_key, queued_lease_key, running_key],
                args=[
                    self._job_prefix,
                    job_id,
                    str(_milliseconds(self.settings.queued_lease_seconds)),
                    str(_milliseconds(self.settings.running_lease_seconds)),
                    str(idle_ttl_ms),
                ],
                client=self._client,
            )
        )
        action = _decode_text(payload[0])
        if action == "renewed":
            return True
        if action == "missing":
            return False
        raise RateLimiterError(f"unexpected heartbeat response: {payload!r}")

    async def cleanup_model(self, *, model: str, limits: ModelLimits) -> ModelSnapshot:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        idle_ttl_ms = await self._model_idle_ttl_ms(
            model,
            default_ms=_milliseconds(limits.idle_ttl_seconds),
        )
        payload = self._require_list(
            await self._cleanup_script(
                keys=[state_key, priority_key, standard_key, queued_lease_key, running_key],
                args=[
                    self._job_prefix,
                    str(idle_ttl_ms),
                    str(self.settings.reaper_batch_size),
                ],
                client=self._client,
            )
        )
        if _decode_text(payload[0]) != "ok":
            raise RateLimiterError(f"unexpected cleanup response: {payload!r}")
        return await self.snapshot(model=model)

    async def snapshot(self, *, model: str) -> ModelSnapshot:
        await self._reap_before_snapshot(model=model)
        now_ms = await self._redis_time_ms()
        state_key, priority_key, standard_key, _, running_key = self._keys(model)
        pipeline = cast(Any, self._client).pipeline(transaction=False)
        pipeline.zcard(priority_key)
        pipeline.zcard(standard_key)
        pipeline.zcard(running_key)
        pipeline.hgetall(state_key)
        results = await pipeline.execute()
        priority_depth = int(results[0])
        standard_depth = int(results[1])
        running_count = int(results[2])
        raw_state = cast(dict[str, Any], results[3])
        if not raw_state and (priority_depth > 0 or standard_depth > 0 or running_count > 0):
            raise CoordinationStateLostError(model=model)
        request_next_free_ms = float(raw_state.get("request_next_free_ms", 0) or 0)
        token_next_free_ms = float(raw_state.get("token_next_free_ms", 0) or 0)
        day_next_free_ms = float(raw_state.get("day_next_free_ms", 0) or 0)
        return ModelSnapshot(
            model=model,
            priority_depth=priority_depth,
            standard_depth=standard_depth,
            running_count=running_count,
            next_request_free_in_seconds=max(0.0, (request_next_free_ms - now_ms) / 1000),
            next_token_free_in_seconds=max(0.0, (token_next_free_ms - now_ms) / 1000),
            next_day_free_in_seconds=max(0.0, (day_next_free_ms - now_ms) / 1000),
        )

    async def estimate(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float | None = None,
    ) -> QueueEstimate:
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be > 0")
        self._validate_limits(limits=limits)

        busy_threshold = (
            self.settings.busy_threshold_seconds
            if busy_threshold_seconds is None
            else busy_threshold_seconds
        )
        if busy_threshold <= 0:
            raise ValueError("busy_threshold_seconds must be > 0")

        payload = await self._estimate_once(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold,
        )
        action = _decode_text(payload[0])
        if action == "estimate":
            return QueueEstimate(
                eta_seconds=_decode_int(payload[1]) / 1000,
                queue_position=_decode_optional_int(payload[2]),
                priority_depth=_decode_int(payload[3]),
                standard_depth=_decode_int(payload[4]),
            )
        if action == "busy":
            return QueueEstimate(
                eta_seconds=_decode_int(payload[1]) / 1000,
                queue_position=_decode_optional_int(payload[2]),
                priority_depth=_decode_int(payload[3]),
                standard_depth=_decode_int(payload[4]),
            )
        if action == "error":
            self._raise_script_error(
                code=_decode_text(payload[1]),
                model=model,
                job_id=f"estimate:{uuid.uuid4().hex}",
            )
        raise RateLimiterError(f"unexpected estimate response: {payload!r}")

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _find_model_for_job(self, job_id: str) -> str | None:
        model = await cast(
            Any,
            self._client.hget(f"{self._job_prefix}{job_id}", "model"),
        )
        if model is None:
            return None
        return _decode_text(model)

    async def _model_idle_ttl_ms(self, model: str, *, default_ms: int | None = None) -> int:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        pipeline = cast(Any, self._client).pipeline(transaction=False)
        pipeline.hgetall(state_key)
        pipeline.pttl(state_key)
        pipeline.pttl(priority_key)
        pipeline.pttl(standard_key)
        pipeline.pttl(queued_lease_key)
        pipeline.pttl(running_key)
        results = await pipeline.execute()
        state = cast(dict[str, Any], results[0])
        value = state.get("idle_ttl_ms")
        if value is not None:
            return _decode_int(value)
        existing_ttls = [int(result) for result in results[1:] if int(result) > 0]
        if existing_ttls:
            return max(existing_ttls)
        if default_ms is not None:
            return default_ms
        return _milliseconds(self.settings.running_lease_seconds)

    async def _redis_time_ms(self) -> float:
        raw_time = cast(Any, await self._client.time())
        seconds = int(raw_time[0])
        microseconds = int(raw_time[1])
        return float((seconds * 1000) + (microseconds // 1000))

    async def _cancel_after_timeout(self, *, model: str, job_id: str) -> None:
        try:
            await self.cancel(model=model, job_id=job_id)
        except Exception:
            LOGGER.warning(
                "queued job cancellation failed after acquire timeout",
                extra={"job_id": job_id, "model": model},
                exc_info=True,
            )

    def _cancel_in_background(self, *, model: str, job_id: str) -> None:
        _start_background_task(
            self.cancel(model=model, job_id=job_id),
            name=f"essential-rate-limiter-cancel-{job_id}",
            failure_message="queued job cancellation failed after acquire cancellation",
            extra={"job_id": job_id, "model": model},
        )

    async def _reap_before_snapshot(self, *, model: str) -> None:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        await self._cleanup_script(
            keys=[state_key, priority_key, standard_key, queued_lease_key, running_key],
            args=[self._job_prefix, "0", str(self.settings.reaper_batch_size)],
            client=self._client,
        )

    def _require_list(self, value: Any) -> list[Any]:
        if not isinstance(value, list):
            raise RateLimiterError(f"unexpected Redis response: {value!r}")
        return value

    def _raise_script_error(self, *, code: str, model: str, job_id: str) -> None:
        if code == "config_mismatch":
            raise ConfigurationMismatchError(model=model)
        if code == "state_missing":
            raise CoordinationStateLostError(model=model)
        if code == "duplicate_job":
            raise DuplicateJobError(job_id=job_id)
        raise RateLimiterError(f"unexpected Redis script error: {code}")
