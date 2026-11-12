from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote, urlsplit, urlunsplit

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
    ModelBusyError,
    RateLimiterError,
)
from .types import (
    CompletionFeedback,
    LeaseInfo,
    ModelSnapshot,
    QueueEstimate,
    QueuePriority,
)

if TYPE_CHECKING:
    from redis.asyncio.client import Redis
else:  # pragma: no cover
    Redis = Any


LOGGER = logging.getLogger("essential_rate_limiter")

DEFAULT_ADAPTIVE_POLICY = AdaptivePolicySettings()
DEFAULT_RATE_LIMIT_BACKOFF = RateLimitBackoffSettings()
ADAPTIVE_INITIAL_RPM = DEFAULT_ADAPTIVE_POLICY.initial_rpm
ADAPTIVE_MIN_RPM = DEFAULT_ADAPTIVE_POLICY.min_rpm
ADAPTIVE_MAX_RPM = DEFAULT_ADAPTIVE_POLICY.max_rpm
ADAPTIVE_DEFAULT_MS_PER_TOKEN = DEFAULT_ADAPTIVE_POLICY.default_ms_per_token
ADAPTIVE_DEFAULT_SERVICE_TOKENS = DEFAULT_ADAPTIVE_POLICY.default_service_tokens
ADAPTIVE_MIN_SERVICE_SECONDS = DEFAULT_ADAPTIVE_POLICY.min_service_seconds


def _normalize_redis_url(url: str) -> str:
    if os.name != "nt":
        return url

    split_url = urlsplit(url)
    if split_url.hostname is None or split_url.hostname.lower() != "localhost":
        return url

    if split_url.scheme not in {"redis", "rediss"}:
        return url

    userinfo = ""
    if split_url.username is not None:
        userinfo = quote(split_url.username, safe="")
        if split_url.password is not None:
            userinfo = f"{userinfo}:{quote(split_url.password, safe='')}"
        userinfo = f"{userinfo}@"

    host = "127.0.0.1"
    if split_url.port is not None:
        host = f"{host}:{split_url.port}"

    return urlunsplit(
        (
            split_url.scheme,
            f"{userinfo}{host}",
            split_url.path,
            split_url.query,
            split_url.fragment,
        )
    )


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
local retry_to_front_flag = ARGV[6]
local config_signature = ARGV[7]
local rpm = tonumber(ARGV[8])
local tpm = tonumber(ARGV[9])
local rpd = tonumber(ARGV[10])
local idle_ttl_ms = tonumber(ARGV[11])
local queued_lease_ms = tonumber(ARGV[12])
local running_lease_ms = tonumber(ARGV[13])
local busy_threshold_ms = tonumber(ARGV[14])
local min_poll_ms = tonumber(ARGV[15])
local max_poll_ms = tonumber(ARGV[16])
local reaper_batch_size = tonumber(ARGV[17])
local backoff_enabled = ARGV[18] == "1"
local backoff_base_ms = tonumber(ARGV[19])
local backoff_max_ms = tonumber(ARGV[20])
local backoff_multiplier = tonumber(ARGV[21])
local backoff_decay_step_ms = tonumber(ARGV[22])
local backoff_min_increase_interval_ms = tonumber(ARGV[23])
-- The last argument is the tenant. Using #ARGV keeps the many policy arguments
-- above from shifting this value.
local tenant = ARGV[#ARGV] or ""
-- Score = tag * SCORE_STRIDE + (seq % SCORE_STRIDE). The stride is 2^24, so a
-- live queue may contain fewer than 2^24 enqueues between idle resets. That bound
-- is far above any realistic queue lifetime and the idle TTL discards the state
-- long before it could be reached.
local SCORE_STRIDE = 16777216

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
local effective_idle_ttl_ms = idle_ttl_ms
local DAY_MS = 86400000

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

local function initial_day_bucket()
    return math.floor(now_ms / DAY_MS)
end

local function initial_day_reset_at_ms()
    return (initial_day_bucket() + 1) * DAY_MS
end

local function roll_day_state(day_bucket, day_count, day_reset_at_ms, at_ms)
    while at_ms >= day_reset_at_ms do
        day_bucket = day_bucket + 1
        day_count = 0
        day_reset_at_ms = day_reset_at_ms + DAY_MS
    end
    return day_bucket, day_count, day_reset_at_ms
end

local function normalize_day_state()
    local configured_rpd = 0
    if rpd and rpd > 0 then
        configured_rpd = rpd
    end

    local day_bucket = tonumber(redis.call("HGET", state_key, "day_bucket"))
    local day_count = tonumber(redis.call("HGET", state_key, "day_count")) or 0
    local day_reset_at_ms = tonumber(redis.call("HGET", state_key, "day_reset_at_ms"))
    if not day_bucket or not day_reset_at_ms then
        day_bucket = initial_day_bucket()
        day_count = 0
        day_reset_at_ms = initial_day_reset_at_ms()
    end

    if configured_rpd <= 0 then
        redis.call(
            "HSET",
            state_key,
            "rpd", 0,
            "day_bucket", day_bucket,
            "day_count", 0,
            "day_reset_at_ms", day_reset_at_ms,
            "day_next_free_ms", 0
        )
        return day_bucket, 0, day_reset_at_ms, 0
    end

    day_bucket, day_count, day_reset_at_ms = roll_day_state(
        day_bucket,
        day_count,
        day_reset_at_ms,
        now_ms
    )

    local day_next_free_ms = 0
    if day_count >= configured_rpd then
        day_next_free_ms = day_reset_at_ms
    end

    redis.call(
        "HSET",
        state_key,
        "rpd", configured_rpd,
        "day_bucket", day_bucket,
        "day_count", day_count,
        "day_reset_at_ms", day_reset_at_ms,
        "day_next_free_ms", day_next_free_ms
    )
    return day_bucket, day_count, day_reset_at_ms, day_next_free_ms
end

local function apply_day_limit(start_ms, day_bucket, day_count, day_reset_at_ms)
    if not rpd or rpd <= 0 then
        return start_ms, day_bucket, day_count, day_reset_at_ms, 0
    end

    day_bucket, day_count, day_reset_at_ms = roll_day_state(
        day_bucket,
        day_count,
        day_reset_at_ms,
        start_ms
    )
    if day_count >= rpd then
        start_ms = day_reset_at_ms
        day_bucket, day_count, day_reset_at_ms = roll_day_state(
            day_bucket,
            day_count,
            day_reset_at_ms,
            start_ms
        )
    end

    local day_next_free_ms = 0
    if day_count >= rpd then
        day_next_free_ms = day_reset_at_ms
    end
    return start_ms, day_bucket, day_count, day_reset_at_ms, day_next_free_ms
end

local function lane_for_priority(flag)
    if flag == "1" then
        return "priority"
    end
    return "standard"
end

local function tenant_hash_key(lane)
    return state_key .. ":tenant_tags:" .. lane
end

local function job_score(seq, tag)
    if tag and tag > 0 then
        return tag * SCORE_STRIDE + (seq % SCORE_STRIDE)
    end
    return seq
end

local function allocate_tag(lane)
    local v = tonumber(redis.call("HGET", state_key, "v_" .. lane)) or 0
    local hash = tenant_hash_key(lane)
    local last = tonumber(redis.call("HGET", hash, tenant)) or 0
    local tag = math.max(v, last) + 1
    redis.call("HSET", hash, tenant, tag)
    return tag
end

local function advance_virtual_time(lane, admitted_tag)
    local current = tonumber(redis.call("HGET", state_key, "v_" .. lane)) or 0
    local v = math.max(current, admitted_tag)
    redis.call("HSET", state_key, "v_" .. lane, v)
    -- A tenant whose last tag is not greater than V would be replaced by max(V, ...)
    -- on its next enqueue, so its entry is dead weight. Drop it in bounded batches so
    -- one admission never scans an unbounded hash.
    local hash = tenant_hash_key(lane)
    local cursor = "0"
    local budget = 64
    repeat
        local res = redis.call("HSCAN", hash, cursor, "COUNT", 32)
        cursor = res[1]
        local items = res[2]
        for i = 1, #items, 2 do
            local stored = tonumber(items[i + 1]) or 0
            if stored <= v then
                redis.call("HDEL", hash, items[i])
            end
        end
        budget = budget - 1
    until cursor == "0" or budget <= 0
end

local function refresh_ttls()
    redis.call("PEXPIRE", state_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", priority_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", standard_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", queued_lease_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", running_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", tenant_hash_key("priority"), effective_idle_ttl_ms)
    redis.call("PEXPIRE", tenant_hash_key("standard"), effective_idle_ttl_ms)
end

local function queue_key_for_priority(flag)
    if flag == "1" then
        return priority_key
    end
    return standard_key
end

local function job_key_for(candidate_job_id)
    return job_prefix .. model .. ":" .. candidate_job_id
end

-- A job that is refused or abandoned never consumed its turn, so its tenant must not
-- stay charged for it. Only the most recently assigned tag is rolled back: a later job
-- from the same tenant owns a higher tag and must keep the tenant's credit.
local function release_tenant_tag(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    local tag = tonumber(redis.call("HGET", candidate_job_key, "tag")) or 0
    if tag <= 0 then
        return
    end
    local tenant_name = redis.call("HGET", candidate_job_key, "tenant") or ""
    local lane = lane_for_priority(redis.call("HGET", candidate_job_key, "priority") or "0")
    local hash = tenant_hash_key(lane)
    if tonumber(redis.call("HGET", hash, tenant_name)) == tag then
        redis.call("HDEL", hash, tenant_name)
    end
end

local function job_index_key_for(candidate_job_id)
    return job_prefix .. "index:" .. candidate_job_id
end

local function retain_job_index(candidate_job_id, ttl_ms)
    local index_key = job_index_key_for(candidate_job_id)
    redis.call("SADD", index_key, model)
    redis.call("PEXPIRE", index_key, ttl_ms)
end

local function drop_job_index(candidate_job_id)
    local index_key = job_index_key_for(candidate_job_id)
    redis.call("SREM", index_key, model)
    if redis.call("SCARD", index_key) == 0 then
        redis.call("DEL", index_key)
        return
    end
    redis.call("PEXPIRE", index_key, effective_idle_ttl_ms)
end

local function remove_from_queued(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    redis.call("ZREM", priority_key, candidate_job_id)
    redis.call("ZREM", standard_key, candidate_job_id)
    redis.call("ZREM", queued_lease_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "running" then
        release_tenant_tag(candidate_job_id)
        redis.call("DEL", candidate_job_key)
        drop_job_index(candidate_job_id)
    end
end

local function remove_from_running(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    redis.call("ZREM", running_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "queued" then
        redis.call("DEL", candidate_job_key)
        drop_job_index(candidate_job_id)
    end
end

local function queued_job_is_live(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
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
        -- A fresh queue has no history, so any surviving per-owner tag would place a
        -- returning owner behind owners that arrive after the reset.
        redis.call("DEL", tenant_hash_key("priority"), tenant_hash_key("standard"))
        redis.call(
            "HSET",
            state_key,
            "model", model,
            "mode", "fixed",
            "config_signature", config_signature,
            "idle_ttl_ms", effective_idle_ttl_ms,
            "fixed_rpm", "" .. (rpm or ""),
            "fixed_tpm", "" .. (tpm or ""),
            "rpd", 0,
            "request_next_free_ms", 0,
            "token_next_free_ms", 0,
            "day_bucket", initial_day_bucket(),
            "day_count", 0,
            "day_reset_at_ms", initial_day_reset_at_ms(),
            "day_next_free_ms", 0,
            "queue_seq", 0,
            "retry_queue_seq", 0,
            "v_priority", 0,
            "v_standard", 0,
            "rate_limit_backoff_level", 0,
            "rate_limit_backoff_until_ms", 0,
            "rate_limit_backoff_last_event_ms", 0,
            "rate_limit_backoff_last_penalty_ms", 0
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

-- FIXED_FAIR_QUEUE
local function ensure_queued()
    local job_key = job_key_for(job_id)
    local lane = lane_for_priority(priority_flag)
    local state = redis.call("HGET", job_key, "state")
    if not state then
        local seq
        local tag = 0
        if retry_to_front_flag == "1" then
            -- A retry keeps the original priority of jumping ahead of normal work.
            -- It carries no fair-queue tag, so its score stays negative and sorts
            -- before every tagged job.
            seq = redis.call("HINCRBY", state_key, "retry_queue_seq", -1)
        else
            seq = redis.call("HINCRBY", state_key, "queue_seq", 1)
            tag = allocate_tag(lane)
        end
        redis.call(
            "HSET",
            job_key,
            "model", model,
            "estimated_tokens", estimated_tokens,
            "priority", priority_flag,
            "submitted_at_ms", now_ms,
            "state", "queued",
            "seq", seq,
            "tag", tag,
            "tenant", tenant
        )
        redis.call("ZADD", queue_key_for_priority(priority_flag), job_score(seq, tag), job_id)
        redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
        redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
        retain_job_index(job_id, queued_lease_ms + 1000)
        return seq
    end

    local stored_model = redis.call("HGET", job_key, "model")
    local stored_tokens = tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 0
    local stored_priority = redis.call("HGET", job_key, "priority")
    local stored_tenant = redis.call("HGET", job_key, "tenant") or ""
    if stored_model ~= model or stored_tokens ~= estimated_tokens
            or stored_priority ~= priority_flag or stored_tenant ~= tenant then
        return "duplicate"
    end
    if state == "running" then
        return "duplicate"
    end

    -- A re-enqueue of a queued job (the heartbeat/poll path) keeps its tag and its
    -- position; only a job that somehow lost its sequence is given a new one.
    local seq = tonumber(redis.call("HGET", job_key, "seq"))
    local tag = tonumber(redis.call("HGET", job_key, "tag")) or 0
    if not seq then
        if retry_to_front_flag == "1" then
            seq = redis.call("HINCRBY", state_key, "retry_queue_seq", -1)
            tag = 0
        else
            seq = redis.call("HINCRBY", state_key, "queue_seq", 1)
            tag = allocate_tag(lane)
        end
    end
    redis.call("HSET", job_key, "seq", seq, "tag", tag, "state", "queued")
    redis.call("ZADD", queue_key_for_priority(priority_flag), job_score(seq, tag), job_id)
    redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
    redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
    retain_job_index(job_id, queued_lease_ms + 1000)
    return seq
end

local function get_ahead_jobs()
    local ahead_ids = {}
    if priority_flag == "1" then
        local rank = redis.call("ZRANK", priority_key, job_id)
        if not rank then
            return nil
        end
        if rank > 0 then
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
    if rank > 0 then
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

local function simulate_eta(ahead_ids, initial_day_bucket, initial_day_count, initial_day_reset_at_ms)
    local request_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
    local token_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
    local request_interval = req_interval_ms()
    local day_bucket = initial_day_bucket
    local day_count = initial_day_count
    local day_reset_at_ms = initial_day_reset_at_ms

    for _, ahead_job_id in ipairs(ahead_ids) do
        local ahead_job_key = job_key_for(ahead_job_id)
        if not queued_job_is_live(ahead_job_id) then
            remove_from_queued(ahead_job_id)
        else
            local ahead_tokens = tonumber(redis.call("HGET", ahead_job_key, "estimated_tokens")) or 0
            local start_ms = math.max(request_at, token_at, now_ms)
            start_ms, day_bucket, day_count, day_reset_at_ms = apply_day_limit(
                start_ms,
                day_bucket,
                day_count,
                day_reset_at_ms
            )
            if request_interval > 0 then
                request_at = start_ms + request_interval
            else
                request_at = start_ms
            end
            local ahead_token_cost = token_cost_ms(ahead_tokens)
            if ahead_token_cost > 0 then
                token_at = start_ms + ahead_token_cost
            else
                token_at = start_ms
            end
            if rpd and rpd > 0 then
                day_count = day_count + 1
            end
            local preview_day_bucket = day_bucket
            local preview_day_count = day_count
            local preview_day_reset_at_ms = day_reset_at_ms
            local next_start_ms = math.max(request_at, token_at, now_ms)
            next_start_ms, preview_day_bucket, preview_day_count, preview_day_reset_at_ms = apply_day_limit(
                next_start_ms,
                preview_day_bucket,
                preview_day_count,
                preview_day_reset_at_ms
            )
            if busy_threshold_ms > 0 and next_start_ms - now_ms > busy_threshold_ms then
                break
            end
        end
    end

    local caller_start_ms = math.max(request_at, token_at, now_ms)
    caller_start_ms, day_bucket, day_count, day_reset_at_ms = apply_day_limit(
        caller_start_ms,
        day_bucket,
        day_count,
        day_reset_at_ms
    )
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

local day_bucket, day_count, day_reset_at_ms, day_next_free_ms = normalize_day_state()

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
local caller_eta_ms = simulate_eta(ahead_ids or {}, day_bucket, day_count, day_reset_at_ms)

if busy_threshold_ms > 0 and caller_eta_ms > busy_threshold_ms then
    local job_key = job_key_for(job_id)
    redis.call("ZREM", priority_key, job_id)
    redis.call("ZREM", standard_key, job_id)
    redis.call("ZREM", queued_lease_key, job_id)
    release_tenant_tag(job_id)
    redis.call("DEL", job_key)
    drop_job_index(job_id)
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

local job_key = job_key_for(job_id)
local request_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
local token_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
local start_ms = math.max(request_at, token_at, now_ms)
start_ms, day_bucket, day_count, day_reset_at_ms = apply_day_limit(
    start_ms,
    day_bucket,
    day_count,
    day_reset_at_ms
)
local request_interval = req_interval_ms()
if request_interval > 0 then
    redis.call("HSET", state_key, "request_next_free_ms", start_ms + request_interval)
end
local caller_token_cost = token_cost_ms(estimated_tokens)
if caller_token_cost > 0 then
    redis.call("HSET", state_key, "token_next_free_ms", start_ms + caller_token_cost)
end
if rpd and rpd > 0 then
    day_count = day_count + 1
    day_next_free_ms = 0
    if day_count >= rpd then
        day_next_free_ms = day_reset_at_ms
    end
    redis.call(
        "HSET",
        state_key,
        "rpd", rpd,
        "day_bucket", day_bucket,
        "day_count", day_count,
        "day_reset_at_ms", day_reset_at_ms,
        "day_next_free_ms", day_next_free_ms
    )
else
    redis.call("HSET", state_key, "day_next_free_ms", 0)
end

redis.call("ZREM", priority_key, job_id)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZADD", running_key, now_ms + running_lease_ms, job_id)
redis.call("HSET", job_key, "state", "running", "started_at_ms", now_ms)
redis.call("PEXPIRE", job_key, running_lease_ms + 1000)
local admitted_tag = tonumber(redis.call("HGET", job_key, "tag")) or 0
if admitted_tag > 0 then
    advance_virtual_time(lane_for_priority(priority_flag), admitted_tag)
end
refresh_ttls()

local submitted_at_ms = tonumber(redis.call("HGET", job_key, "submitted_at_ms")) or now_ms
local admitted_priority_depth = priority_depth
local admitted_standard_depth = standard_depth
if priority_flag == "1" then
    admitted_priority_depth = math.max(0, admitted_priority_depth - 1)
else
    admitted_standard_depth = math.max(0, admitted_standard_depth - 1)
end
redis.call("INCR", state_key .. ":admitted_total")
return { "admitted", math.max(0, now_ms - submitted_at_ms), admitted_priority_depth, admitted_standard_depth, effective_idle_ttl_ms }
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
local tenant = ARGV[#ARGV] or ""
local SCORE_STRIDE = 16777216

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
local DAY_MS = 86400000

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

local function initial_day_bucket()
    return math.floor(now_ms / DAY_MS)
end

local function initial_day_reset_at_ms()
    return (initial_day_bucket() + 1) * DAY_MS
end

local function roll_day_state(day_bucket, day_count, day_reset_at_ms, at_ms)
    while at_ms >= day_reset_at_ms do
        day_bucket = day_bucket + 1
        day_count = 0
        day_reset_at_ms = day_reset_at_ms + DAY_MS
    end
    return day_bucket, day_count, day_reset_at_ms
end

local function normalize_day_state(ignore_state)
    local configured_rpd = 0
    if rpd and rpd > 0 then
        configured_rpd = rpd
    end

    local day_bucket = initial_day_bucket()
    local day_count = 0
    local day_reset_at_ms = initial_day_reset_at_ms()
    if not ignore_state then
        local stored_day_bucket = tonumber(redis.call("HGET", state_key, "day_bucket"))
        local stored_day_count = tonumber(redis.call("HGET", state_key, "day_count")) or 0
        local stored_day_reset_at_ms = tonumber(redis.call("HGET", state_key, "day_reset_at_ms"))
        if stored_day_bucket and stored_day_reset_at_ms then
            day_bucket = stored_day_bucket
            day_count = stored_day_count
            day_reset_at_ms = stored_day_reset_at_ms
        end
    end

    if configured_rpd <= 0 then
        if not ignore_state then
            redis.call(
                "HSET",
                state_key,
                "rpd", 0,
                "day_bucket", day_bucket,
                "day_count", 0,
                "day_reset_at_ms", day_reset_at_ms,
                "day_next_free_ms", 0
            )
        end
        return day_bucket, 0, day_reset_at_ms, 0
    end

    day_bucket, day_count, day_reset_at_ms = roll_day_state(
        day_bucket,
        day_count,
        day_reset_at_ms,
        now_ms
    )
    local day_next_free_ms = 0
    if day_count >= configured_rpd then
        day_next_free_ms = day_reset_at_ms
    end

    if not ignore_state then
        redis.call(
            "HSET",
            state_key,
            "rpd", configured_rpd,
            "day_bucket", day_bucket,
            "day_count", day_count,
            "day_reset_at_ms", day_reset_at_ms,
            "day_next_free_ms", day_next_free_ms
        )
    end
    return day_bucket, day_count, day_reset_at_ms, day_next_free_ms
end

local function apply_day_limit(start_ms, day_bucket, day_count, day_reset_at_ms)
    if not rpd or rpd <= 0 then
        return start_ms, day_bucket, day_count, day_reset_at_ms, 0
    end

    day_bucket, day_count, day_reset_at_ms = roll_day_state(
        day_bucket,
        day_count,
        day_reset_at_ms,
        start_ms
    )
    if day_count >= rpd then
        start_ms = day_reset_at_ms
        day_bucket, day_count, day_reset_at_ms = roll_day_state(
            day_bucket,
            day_count,
            day_reset_at_ms,
            start_ms
        )
    end

    local day_next_free_ms = 0
    if day_count >= rpd then
        day_next_free_ms = day_reset_at_ms
    end
    return start_ms, day_bucket, day_count, day_reset_at_ms, day_next_free_ms
end

local function job_key_for(candidate_job_id)
    return job_prefix .. model .. ":" .. candidate_job_id
end

local function queued_job_is_live(job_id)
    local job_key = job_key_for(job_id)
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
    local job_key = job_key_for(job_id)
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

local function count_live_running_jobs()
    local count = 0
    local members = redis.call("ZRANGE", running_key, 0, -1)
    for _, member in ipairs(members) do
        if running_job_is_live(member) then
            count = count + 1
        end
    end
    return count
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
            local state = redis.call("HGET", job_key_for(member), "state")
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
            local state = redis.call("HGET", job_key_for(member), "state")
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

local function simulate_eta(ahead_ids, ignore_state_clocks, initial_day_bucket, initial_day_count, initial_day_reset_at_ms)
    local request_at = now_ms
    local token_at = now_ms
    if not ignore_state_clocks then
        request_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
        token_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
    end
    local request_interval = req_interval_ms()
    local day_bucket = initial_day_bucket
    local day_count = initial_day_count
    local day_reset_at_ms = initial_day_reset_at_ms

    for _, ahead_job_id in ipairs(ahead_ids) do
        local ahead_job_key = job_key_for(ahead_job_id)
        local ahead_tokens = tonumber(redis.call("HGET", ahead_job_key, "estimated_tokens")) or 0
        local start_ms = math.max(request_at, token_at, now_ms)
        start_ms, day_bucket, day_count, day_reset_at_ms = apply_day_limit(
            start_ms,
            day_bucket,
            day_count,
            day_reset_at_ms
        )
        if request_interval > 0 then
            request_at = start_ms + request_interval
        else
            request_at = start_ms
        end
        local ahead_token_cost = token_cost_ms(ahead_tokens)
        if ahead_token_cost > 0 then
            token_at = start_ms + ahead_token_cost
        else
            token_at = start_ms
        end
        if rpd and rpd > 0 then
            day_count = day_count + 1
        end
        local preview_day_bucket = day_bucket
        local preview_day_count = day_count
        local preview_day_reset_at_ms = day_reset_at_ms
        local next_start_ms = math.max(request_at, token_at, now_ms)
        next_start_ms, preview_day_bucket, preview_day_count, preview_day_reset_at_ms = apply_day_limit(
            next_start_ms,
            preview_day_bucket,
            preview_day_count,
            preview_day_reset_at_ms
        )
        if busy_threshold_ms > 0 and next_start_ms - now_ms > busy_threshold_ms then
            break
        end
    end

    local caller_start_ms = math.max(request_at, token_at, now_ms)
    caller_start_ms, day_bucket, day_count, day_reset_at_ms = apply_day_limit(
        caller_start_ms,
        day_bucket,
        day_count,
        day_reset_at_ms
    )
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

-- Position and ETA follow the fair order, not arrival order: the caller's
-- hypothetical tag is what decides which queued jobs are actually ahead of it.
local function hypothetical_score(flag)
    local lane = "standard"
    if flag == "1" then
        lane = "priority"
    end
    local v = tonumber(redis.call("HGET", state_key, "v_" .. lane)) or 0
    local last = tonumber(redis.call("HGET", state_key .. ":tenant_tags:" .. lane, tenant)) or 0
    local tag = math.max(v, last) + 1
    local seq = (tonumber(redis.call("HGET", state_key, "queue_seq")) or 0) + 1
    return tag * SCORE_STRIDE + (seq % SCORE_STRIDE)
end

local function live_before(queue_key, limit_score)
    local result = {}
    local members = redis.call("ZRANGE", queue_key, 0, -1, "WITHSCORES")
    for i = 1, #members, 2 do
        local member = members[i]
        local score = tonumber(members[i + 1]) or 0
        if score < limit_score and queued_job_is_live(member) then
            table.insert(result, member)
        end
    end
    return result
end

local caller_score = hypothetical_score(priority_flag)
local ahead_ids = {}
for _, member in ipairs(live_before(priority_key, caller_score)) do
    table.insert(ahead_ids, member)
end
if priority_flag ~= "1" then
    for _, member in ipairs(live_before(standard_key, caller_score)) do
        table.insert(ahead_ids, member)
    end
end

local priority_depth = #live_priority
local standard_depth = #live_standard
local running_count = count_live_running_jobs()
local position = #ahead_ids + 1

local day_bucket, day_count, day_reset_at_ms, day_next_free_ms = normalize_day_state(ignore_state_clocks)
local caller_eta_ms = simulate_eta(
    ahead_ids,
    ignore_state_clocks,
    day_bucket,
    day_count,
    day_reset_at_ms
)
local request_next_free_ms = 0
local token_next_free_ms = 0
if not ignore_state_clocks then
    request_next_free_ms = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
    token_next_free_ms = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
end
if busy_threshold_ms > 0 and caller_eta_ms > busy_threshold_ms then
    return {
        "busy",
        caller_eta_ms,
        position,
        priority_depth,
        standard_depth,
        running_count,
        request_next_free_ms,
        token_next_free_ms,
        day_next_free_ms,
        now_ms
    }
end

return {
    "estimate",
    caller_eta_ms,
    position,
    priority_depth,
    standard_depth,
    running_count,
    request_next_free_ms,
    token_next_free_ms,
    day_next_free_ms,
    now_ms,
    tonumber(redis.call("GET", state_key .. ":admitted_total")) or 0
}
"""


ADAPTIVE_ACQUIRE_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]
local running_expected_key = KEYS[6]

local job_prefix = ARGV[1]
local model = ARGV[2]
local job_id = ARGV[3]
local estimated_tokens = tonumber(ARGV[4])
local priority_flag = ARGV[5]
local retry_to_front_flag = ARGV[6]
local config_signature = ARGV[7]
local idle_ttl_ms = tonumber(ARGV[8])
local queued_lease_ms = tonumber(ARGV[9])
local running_lease_ms = tonumber(ARGV[10])
local busy_threshold_ms = tonumber(ARGV[11])
local min_poll_ms = tonumber(ARGV[12])
local max_poll_ms = tonumber(ARGV[13])
local reaper_batch_size = tonumber(ARGV[14])
local initial_rpm = tonumber(ARGV[15])
local min_rpm = tonumber(ARGV[16])
local max_rpm = tonumber(ARGV[17])
local default_ms_per_token = tonumber(ARGV[18])
local default_avg_service_tokens = tonumber(ARGV[19])
local min_service_ms = tonumber(ARGV[20])
local cooldown_after_rate_limit_ms = tonumber(ARGV[21])
local increase_interval_ms = tonumber(ARGV[22])
local increase_factor_per_window = tonumber(ARGV[23])
local min_successes_per_window = tonumber(ARGV[24])
local min_window_tokens = tonumber(ARGV[25])
local slowdown_tolerance = tonumber(ARGV[26])
local slowdown_decrease_factor = tonumber(ARGV[27])
local rate_limit_decrease_factor = tonumber(ARGV[28])
local min_decrease_interval_ms = tonumber(ARGV[29])
local fast_ms_per_token_ewma_weight = tonumber(ARGV[30])
local slow_ms_per_token_ewma_weight = tonumber(ARGV[31])
local max_upward_step_fraction_per_interval = tonumber(ARGV[32])
local min_upward_step_rpm = tonumber(ARGV[33])
local backoff_enabled = ARGV[34] == "1"
local backoff_base_ms = tonumber(ARGV[35])
local backoff_max_ms = tonumber(ARGV[36])
local backoff_multiplier = tonumber(ARGV[37])
local backoff_decay_step_ms = tonumber(ARGV[38])
local backoff_min_increase_interval_ms = tonumber(ARGV[39])
local tenant = ARGV[#ARGV] or ""
local SCORE_STRIDE = 16777216

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
local effective_idle_ttl_ms = idle_ttl_ms

local function lane_for_priority(flag)
    if flag == "1" then
        return "priority"
    end
    return "standard"
end

local function tenant_hash_key(lane)
    return state_key .. ":tenant_tags:" .. lane
end

local function job_score(seq, tag)
    if tag and tag > 0 then
        return tag * SCORE_STRIDE + (seq % SCORE_STRIDE)
    end
    return seq
end

local function allocate_tag(lane)
    local v = tonumber(redis.call("HGET", state_key, "v_" .. lane)) or 0
    local hash = tenant_hash_key(lane)
    local last = tonumber(redis.call("HGET", hash, tenant)) or 0
    local tag = math.max(v, last) + 1
    redis.call("HSET", hash, tenant, tag)
    return tag
end

local function advance_virtual_time(lane, admitted_tag)
    local current = tonumber(redis.call("HGET", state_key, "v_" .. lane)) or 0
    local v = math.max(current, admitted_tag)
    redis.call("HSET", state_key, "v_" .. lane, v)
    local hash = tenant_hash_key(lane)
    local cursor = "0"
    local budget = 64
    repeat
        local res = redis.call("HSCAN", hash, cursor, "COUNT", 32)
        cursor = res[1]
        local items = res[2]
        for i = 1, #items, 2 do
            local stored = tonumber(items[i + 1]) or 0
            if stored <= v then
                redis.call("HDEL", hash, items[i])
            end
        end
        budget = budget - 1
    until cursor == "0" or budget <= 0
end

local function refresh_ttls()
    redis.call("PEXPIRE", state_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", priority_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", standard_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", queued_lease_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", running_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", running_expected_key, effective_idle_ttl_ms)
    redis.call("PEXPIRE", tenant_hash_key("priority"), effective_idle_ttl_ms)
    redis.call("PEXPIRE", tenant_hash_key("standard"), effective_idle_ttl_ms)
end

local function job_key_for(candidate_job_id)
    return job_prefix .. model .. ":" .. candidate_job_id
end

-- A job that is refused or abandoned never consumed its turn, so its tenant must not
-- stay charged for it. Only the most recently assigned tag is rolled back: a later job
-- from the same tenant owns a higher tag and must keep the tenant's credit.
local function release_tenant_tag(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    local tag = tonumber(redis.call("HGET", candidate_job_key, "tag")) or 0
    if tag <= 0 then
        return
    end
    local tenant_name = redis.call("HGET", candidate_job_key, "tenant") or ""
    local lane = lane_for_priority(redis.call("HGET", candidate_job_key, "priority") or "0")
    local hash = tenant_hash_key(lane)
    if tonumber(redis.call("HGET", hash, tenant_name)) == tag then
        redis.call("HDEL", hash, tenant_name)
    end
end

local function job_index_key_for(candidate_job_id)
    return job_prefix .. "index:" .. candidate_job_id
end

local function retain_job_index(candidate_job_id, ttl_ms)
    local index_key = job_index_key_for(candidate_job_id)
    redis.call("SADD", index_key, model)
    redis.call("PEXPIRE", index_key, ttl_ms)
end

local function drop_job_index(candidate_job_id)
    local index_key = job_index_key_for(candidate_job_id)
    redis.call("SREM", index_key, model)
    if redis.call("SCARD", index_key) == 0 then
        redis.call("DEL", index_key)
        return
    end
    redis.call("PEXPIRE", index_key, effective_idle_ttl_ms)
end

local function queue_key_for_priority(flag)
    if flag == "1" then
        return priority_key
    end
    return standard_key
end

local function remove_from_queued(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    redis.call("ZREM", priority_key, candidate_job_id)
    redis.call("ZREM", standard_key, candidate_job_id)
    redis.call("ZREM", queued_lease_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "running" then
        release_tenant_tag(candidate_job_id)
        redis.call("DEL", candidate_job_key)
        drop_job_index(candidate_job_id)
    end
end

local function remove_from_running(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    redis.call("ZREM", running_key, candidate_job_id)
    redis.call("ZREM", running_expected_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "queued" then
        redis.call("DEL", candidate_job_key)
        drop_job_index(candidate_job_id)
    end
end

local function queued_job_is_live(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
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

local function running_job_is_live(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "running" then
        return false
    end
    local lease_deadline = tonumber(redis.call("ZSCORE", running_key, candidate_job_id))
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

local function clamp(value, lower, upper)
    if not value then
        return lower
    end
    if value < lower then
        return lower
    end
    if value > upper then
        return upper
    end
    return value
end

local function reset_adaptive_window(window_started_ms)
    redis.call(
        "HSET",
        state_key,
        "adaptive_window_started_ms", window_started_ms,
        "adaptive_window_successes", 0,
        "adaptive_window_rate_limits", 0,
        "adaptive_window_slowdowns", 0,
        "adaptive_window_total_tokens", 0,
        "adaptive_window_total_elapsed_ms", 0
    )
end

local function ensure_adaptive_fields(seed_rpm)
    local seeded_rpm = seed_rpm
    if not seeded_rpm or seeded_rpm <= 0 then
        seeded_rpm = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or initial_rpm
    end
    local seeded_target_rpm = tonumber(redis.call("HGET", state_key, "adaptive_target_rpm")) or seeded_rpm
    local seeded_effective_rpm = tonumber(redis.call("HGET", state_key, "adaptive_effective_rpm")) or seeded_rpm
    local normalized_target_rpm = clamp(seeded_target_rpm, min_rpm, max_rpm)
    local normalized_effective_rpm = clamp(math.min(seeded_effective_rpm, normalized_target_rpm), min_rpm, max_rpm)
    local adaptive_window_started_ms = tonumber(redis.call("HGET", state_key, "adaptive_window_started_ms")) or now_ms
    redis.call(
        "HSET",
        state_key,
        "adaptive_target_rpm", normalized_target_rpm,
        "adaptive_effective_rpm", normalized_effective_rpm,
        "adaptive_rpm", normalized_effective_rpm,
        "adaptive_avg_ms_per_token", tonumber(redis.call("HGET", state_key, "adaptive_avg_ms_per_token")) or default_ms_per_token,
        "adaptive_avg_service_tokens", tonumber(redis.call("HGET", state_key, "adaptive_avg_service_tokens")) or default_avg_service_tokens,
        "adaptive_last_transition_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_transition_ms")) or now_ms,
        "adaptive_last_increase_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_increase_ms")) or 0,
        "adaptive_last_decrease_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_decrease_ms")) or 0,
        "adaptive_cooldown_until_ms", tonumber(redis.call("HGET", state_key, "adaptive_cooldown_until_ms")) or 0,
        "adaptive_window_started_ms", adaptive_window_started_ms,
        "adaptive_window_successes", tonumber(redis.call("HGET", state_key, "adaptive_window_successes")) or 0,
        "adaptive_window_constrained_successes", tonumber(redis.call("HGET", state_key, "adaptive_window_constrained_successes")) or 0,
        "adaptive_window_rate_limits", tonumber(redis.call("HGET", state_key, "adaptive_window_rate_limits")) or 0,
        "adaptive_window_slowdowns", tonumber(redis.call("HGET", state_key, "adaptive_window_slowdowns")) or 0,
        "adaptive_window_total_tokens", tonumber(redis.call("HGET", state_key, "adaptive_window_total_tokens")) or 0,
        "adaptive_window_total_elapsed_ms", tonumber(redis.call("HGET", state_key, "adaptive_window_total_elapsed_ms")) or 0,
        "adaptive_last_transition_reason", redis.call("HGET", state_key, "adaptive_last_transition_reason") or "init"
    )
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
        -- A fresh queue has no history, so any surviving per-owner tag would place a
        -- returning owner behind owners that arrive after the reset.
        redis.call("DEL", tenant_hash_key("priority"), tenant_hash_key("standard"))
        redis.call(
            "HSET",
            state_key,
            "model", model,
            "mode", "adaptive",
            "config_signature", config_signature,
            "idle_ttl_ms", effective_idle_ttl_ms,
            "request_next_free_ms", 0,
            "token_next_free_ms", 0,
            "day_next_free_ms", 0,
            "queue_seq", 0,
            "retry_queue_seq", 0,
            "v_priority", 0,
            "v_standard", 0,
            "rate_limit_backoff_level", 0,
            "rate_limit_backoff_until_ms", 0,
            "rate_limit_backoff_last_event_ms", 0,
            "rate_limit_backoff_last_penalty_ms", 0
        )
        ensure_adaptive_fields(initial_rpm)
    else
        if active_entries then
            effective_idle_ttl_ms = stored_idle_ttl_ms()
        else
            effective_idle_ttl_ms = idle_ttl_ms
            redis.call("HSET", state_key, "idle_ttl_ms", effective_idle_ttl_ms)
        end
        redis.call(
            "HSET",
            state_key,
            "mode", "adaptive",
            "config_signature", config_signature
        )
        ensure_adaptive_fields()
    end
    return "ok"
end

-- ADAPTIVE_FAIR_QUEUE
local function ensure_queued()
    local job_key = job_key_for(job_id)
    local lane = lane_for_priority(priority_flag)
    local state = redis.call("HGET", job_key, "state")
    if not state then
        local seq
        local tag = 0
        if retry_to_front_flag == "1" then
            seq = redis.call("HINCRBY", state_key, "retry_queue_seq", -1)
        else
            seq = redis.call("HINCRBY", state_key, "queue_seq", 1)
            tag = allocate_tag(lane)
        end
        redis.call(
            "HSET",
            job_key,
            "model", model,
            "estimated_tokens", estimated_tokens,
            "priority", priority_flag,
            "submitted_at_ms", now_ms,
            "state", "queued",
            "seq", seq,
            "tag", tag,
            "tenant", tenant
        )
        redis.call("ZADD", queue_key_for_priority(priority_flag), job_score(seq, tag), job_id)
        redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
        redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
        retain_job_index(job_id, queued_lease_ms + 1000)
        return seq
    end

    local stored_model = redis.call("HGET", job_key, "model")
    local stored_tokens = tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 0
    local stored_priority = redis.call("HGET", job_key, "priority")
    local stored_tenant = redis.call("HGET", job_key, "tenant") or ""
    if stored_model ~= model or stored_tokens ~= estimated_tokens
            or stored_priority ~= priority_flag or stored_tenant ~= tenant then
        return "duplicate"
    end
    if state == "running" then
        return "duplicate"
    end

    local seq = tonumber(redis.call("HGET", job_key, "seq"))
    local tag = tonumber(redis.call("HGET", job_key, "tag")) or 0
    if not seq then
        if retry_to_front_flag == "1" then
            seq = redis.call("HINCRBY", state_key, "retry_queue_seq", -1)
            tag = 0
        else
            seq = redis.call("HINCRBY", state_key, "queue_seq", 1)
            tag = allocate_tag(lane)
        end
    end
    redis.call("HSET", job_key, "seq", seq, "tag", tag, "state", "queued")
    redis.call("ZADD", queue_key_for_priority(priority_flag), job_score(seq, tag), job_id)
    redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
    redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
    retain_job_index(job_id, queued_lease_ms + 1000)
    return seq
end

local function get_ahead_jobs()
    local ahead_ids = {}
    if priority_flag == "1" then
        local rank = redis.call("ZRANK", priority_key, job_id)
        if not rank then
            return nil
        end
        if rank > 0 then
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
    if rank > 0 then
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

local function adaptive_target_rpm()
    local value = tonumber(redis.call("HGET", state_key, "adaptive_target_rpm"))
    if not value or value <= 0 then
        value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or initial_rpm
    end
    return math.max(min_rpm, math.min(max_rpm, value))
end

local function adaptive_rpm()
    local value = tonumber(redis.call("HGET", state_key, "adaptive_effective_rpm"))
    if not value or value <= 0 then
        value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or adaptive_target_rpm()
    end
    return math.max(min_rpm, math.min(max_rpm, value))
end

local function average_ms_per_token()
    local value = tonumber(redis.call("HGET", state_key, "adaptive_avg_ms_per_token"))
    if not value or value <= 0 then
        return default_ms_per_token
    end
    return value
end

local function average_service_tokens()
    local value = tonumber(redis.call("HGET", state_key, "adaptive_avg_service_tokens"))
    if not value or value <= 0 then
        return default_avg_service_tokens
    end
    return value
end

local function advance_effective_rpm()
    local target_rpm = adaptive_target_rpm()
    local effective_rpm = adaptive_rpm()
    local last_transition_ms = tonumber(redis.call("HGET", state_key, "adaptive_last_transition_ms")) or now_ms
    local transition_reason = nil

    if target_rpm < effective_rpm then
        effective_rpm = target_rpm
        last_transition_ms = now_ms
        transition_reason = "target_clamp"
    elseif target_rpm > effective_rpm then
        local stepped = false
        while target_rpm > effective_rpm and (last_transition_ms + increase_interval_ms) <= now_ms do
            local upward_step = math.max(
                min_upward_step_rpm,
                effective_rpm * max_upward_step_fraction_per_interval
            )
            effective_rpm = math.min(target_rpm, effective_rpm + upward_step)
            last_transition_ms = last_transition_ms + increase_interval_ms
            stepped = true
        end
        if stepped then
            transition_reason = "increase_step"
        end
    end

    if transition_reason then
        redis.call(
            "HSET",
            state_key,
            "adaptive_effective_rpm", effective_rpm,
            "adaptive_rpm", effective_rpm,
            "adaptive_last_transition_ms", last_transition_ms,
            "adaptive_last_transition_reason", transition_reason
        )
    end

    return effective_rpm
end





local function request_interval_ms()
    return math.max(1, math.ceil(60000 / adaptive_rpm()))
end

local function service_tokens_for_duration_estimate(tokens)
    local normalized_tokens = math.max(1, tokens or 0)
    local learned_service_tokens = math.max(1, math.ceil(average_service_tokens()))
    return math.min(normalized_tokens, learned_service_tokens)
end

local function expected_service_ms(tokens)
    return math.max(
        min_service_ms,
        math.ceil(average_ms_per_token() * service_tokens_for_duration_estimate(tokens))
    )
end

local function average_job_duration_ms()
    return math.max(min_service_ms, math.ceil(average_ms_per_token() * average_service_tokens()))
end

local function slot_limit()
    return math.max(1, math.ceil((adaptive_rpm() * average_job_duration_ms()) / 60000))
end

local function predicted_running_release(job_id_to_check)
    local job_key = job_key_for(job_id_to_check)
    local expected_duration_ms = tonumber(redis.call("HGET", job_key, "expected_duration_ms"))
    if not expected_duration_ms or expected_duration_ms <= 0 then
        expected_duration_ms = expected_service_ms(tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 0)
    end
    local started_at_ms = tonumber(redis.call("HGET", job_key, "started_at_ms")) or now_ms
    local expected_finish_ms = tonumber(redis.call("HGET", job_key, "expected_finish_ms")) or (started_at_ms + expected_duration_ms)
    if expected_finish_ms > now_ms then
        return expected_finish_ms
    end
    local overtime_ms = now_ms - expected_finish_ms
    local extension_ms = math.max(min_service_ms, math.min(expected_duration_ms, overtime_ms))
    return now_ms + extension_ms
end

local function build_slot_times()
    local releases = {}
    local expected_count = redis.call("ZCARD", running_expected_key)
    local running_count = redis.call("ZCARD", running_key)

    if expected_count > 0 and expected_count == running_count then
        local expected_members = redis.call("ZRANGE", running_expected_key, 0, -1, "WITHSCORES")
        for index = 1, #expected_members, 2 do
            local member = expected_members[index]
            local expected_release_ms = tonumber(expected_members[index + 1]) or now_ms
            if running_job_is_live(member) then
                table.insert(releases, expected_release_ms)
            else
                remove_from_running(member)
            end
        end
    else
        redis.call("DEL", running_expected_key)
        local members = redis.call("ZRANGE", running_key, 0, -1)
        for _, member in ipairs(members) do
            if running_job_is_live(member) then
                local expected_release_ms = predicted_running_release(member)
                table.insert(releases, expected_release_ms)
                redis.call("ZADD", running_expected_key, expected_release_ms, member)
            else
                remove_from_running(member)
            end
        end
        table.sort(releases)
    end

    local limit = slot_limit()
    local slot_times = {}
    if #releases >= limit then
        local start_index = (#releases - limit) + 1
        for i = start_index, #releases do
            table.insert(slot_times, releases[i])
        end
        return slot_times
    end

    for _, release_ms in ipairs(releases) do
        table.insert(slot_times, release_ms)
    end
    while #slot_times < limit do
        table.insert(slot_times, now_ms)
    end
    table.sort(slot_times)
    return slot_times
end

local function next_slot_index(slot_times)
    local best_index = 1
    local best_time = slot_times[1]
    for i = 2, #slot_times do
        if slot_times[i] < best_time then
            best_time = slot_times[i]
            best_index = i
        end
    end
    return best_index, best_time
end

local function simulate_eta(ahead_ids)
    local request_at = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
    local request_interval = request_interval_ms()
    local slot_times = build_slot_times()

    for _, ahead_job_id in ipairs(ahead_ids) do
        if not queued_job_is_live(ahead_job_id) then
            remove_from_queued(ahead_job_id)
        else
            local slot_index, slot_ready_at = next_slot_index(slot_times)
            local ahead_tokens = tonumber(redis.call("HGET", job_key_for(ahead_job_id), "estimated_tokens")) or 0
            local start_ms = math.max(now_ms, request_at, slot_ready_at)
            request_at = start_ms + request_interval
            slot_times[slot_index] = start_ms + expected_service_ms(ahead_tokens)
            local _, next_slot_ready_at = next_slot_index(slot_times)
            local next_start_ms = math.max(now_ms, request_at, next_slot_ready_at)
            if busy_threshold_ms > 0 and next_start_ms - now_ms > busy_threshold_ms then
                break
            end
        end
    end

    local slot_index, slot_ready_at = next_slot_index(slot_times)
    local caller_service_ms = expected_service_ms(estimated_tokens)
    local caller_start_ms = math.max(now_ms, request_at, slot_ready_at)
    local caller_eta_ms = math.max(0, caller_start_ms - now_ms)
    return caller_eta_ms, request_at, slot_index, slot_ready_at, caller_service_ms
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

advance_effective_rpm()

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
local caller_eta_ms, request_at, slot_index, slot_ready_at, caller_service_ms = simulate_eta(ahead_ids or {})

if busy_threshold_ms > 0 and caller_eta_ms > busy_threshold_ms then
    local job_key = job_key_for(job_id)
    redis.call("ZREM", priority_key, job_id)
    redis.call("ZREM", standard_key, job_id)
    redis.call("ZREM", queued_lease_key, job_id)
    release_tenant_tag(job_id)
    redis.call("DEL", job_key)
    drop_job_index(job_id)
    refresh_ttls()
    return { "busy", caller_eta_ms, position or "", priority_depth, standard_depth }
end

local effective_head = redis.call("ZRANGE", priority_key, 0, 0)[1]
if not effective_head then
    effective_head = redis.call("ZRANGE", standard_key, 0, 0)[1]
end

if effective_head ~= job_id or caller_eta_ms > 0 then
    refresh_ttls()
    local sleep_ms = math.min(max_poll_ms, math.max(min_poll_ms, math.min(math.max(caller_eta_ms, min_poll_ms), math.floor(queued_lease_ms / 2))))
    return { "wait", sleep_ms, caller_eta_ms, position or "", priority_depth, standard_depth }
end

local job_key = job_key_for(job_id)
local start_ms = math.max(now_ms, request_at, slot_ready_at)
redis.call("HSET", state_key, "request_next_free_ms", start_ms + request_interval_ms())

redis.call("ZREM", priority_key, job_id)
retain_job_index(job_id, running_lease_ms + 1000)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZADD", running_key, now_ms + running_lease_ms, job_id)
redis.call("ZADD", running_expected_key, start_ms + caller_service_ms, job_id)
redis.call(
    "HSET",
    job_key,
    "state", "running",
    "started_at_ms", now_ms,
    "expected_duration_ms", caller_service_ms,
    "expected_finish_ms", start_ms + caller_service_ms
)
redis.call("PEXPIRE", job_key, running_lease_ms + 1000)
retain_job_index(job_id, running_lease_ms + 1000)
local admitted_tag = tonumber(redis.call("HGET", job_key, "tag")) or 0
if admitted_tag > 0 then
    advance_virtual_time(lane_for_priority(priority_flag), admitted_tag)
end
refresh_ttls()

local submitted_at_ms = tonumber(redis.call("HGET", job_key, "submitted_at_ms")) or now_ms
local admitted_priority_depth = priority_depth
local admitted_standard_depth = standard_depth
if priority_flag == "1" then
    admitted_priority_depth = math.max(0, admitted_priority_depth - 1)
else
    admitted_standard_depth = math.max(0, admitted_standard_depth - 1)
end
redis.call("INCR", state_key .. ":admitted_total")
return { "admitted", math.max(0, now_ms - submitted_at_ms), admitted_priority_depth, admitted_standard_depth, effective_idle_ttl_ms }
"""


ADAPTIVE_ESTIMATE_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]
local running_expected_key = KEYS[6]

local job_prefix = ARGV[1]
local model = ARGV[2]
local estimated_tokens = tonumber(ARGV[3])
local priority_flag = ARGV[4]
local config_signature = ARGV[5]
local busy_threshold_ms = tonumber(ARGV[6])
local initial_rpm = tonumber(ARGV[7])
local min_rpm = tonumber(ARGV[8])
local max_rpm = tonumber(ARGV[9])
local default_ms_per_token = tonumber(ARGV[10])
local default_avg_service_tokens = tonumber(ARGV[11])
local min_service_ms = tonumber(ARGV[12])
local cooldown_after_rate_limit_ms = tonumber(ARGV[13])
local increase_interval_ms = tonumber(ARGV[14])
local increase_factor_per_window = tonumber(ARGV[15])
local min_successes_per_window = tonumber(ARGV[16])
local min_window_tokens = tonumber(ARGV[17])
local slowdown_tolerance = tonumber(ARGV[18])
local slowdown_decrease_factor = tonumber(ARGV[19])
local rate_limit_decrease_factor = tonumber(ARGV[20])
local min_decrease_interval_ms = tonumber(ARGV[21])
local fast_ms_per_token_ewma_weight = tonumber(ARGV[22])
local slow_ms_per_token_ewma_weight = tonumber(ARGV[23])
local max_upward_step_fraction_per_interval = tonumber(ARGV[24])
local min_upward_step_rpm = tonumber(ARGV[25])

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)

local function job_key_for(candidate_job_id)
    return job_prefix .. model .. ":" .. candidate_job_id
end

local function queued_job_is_live(job_id)
    local job_key = job_key_for(job_id)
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
    local job_key = job_key_for(job_id)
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
        if running_job_is_live(member) then
            return true
        end
    end
    return false
end

local function count_live_running_jobs()
    local count = 0
    local members = redis.call("ZRANGE", running_key, 0, -1)
    for _, member in ipairs(members) do
        if running_job_is_live(member) then
            count = count + 1
        end
    end
    return count
end

local function clamp(value, lower, upper)
    if not value then
        return lower
    end
    if value < lower then
        return lower
    end
    if value > upper then
        return upper
    end
    return value
end

local function ensure_adaptive_fields()
    local seeded_rpm = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or initial_rpm
    local seeded_target_rpm = tonumber(redis.call("HGET", state_key, "adaptive_target_rpm")) or seeded_rpm
    local seeded_effective_rpm = tonumber(redis.call("HGET", state_key, "adaptive_effective_rpm")) or seeded_rpm
    local normalized_target_rpm = clamp(seeded_target_rpm, min_rpm, max_rpm)
    local normalized_effective_rpm = clamp(math.min(seeded_effective_rpm, normalized_target_rpm), min_rpm, max_rpm)
    local adaptive_window_started_ms = tonumber(redis.call("HGET", state_key, "adaptive_window_started_ms")) or now_ms
    redis.call(
        "HSET",
        state_key,
        "mode", "adaptive",
        "adaptive_target_rpm", normalized_target_rpm,
        "adaptive_effective_rpm", normalized_effective_rpm,
        "adaptive_rpm", normalized_effective_rpm,
        "adaptive_avg_ms_per_token", tonumber(redis.call("HGET", state_key, "adaptive_avg_ms_per_token")) or default_ms_per_token,
        "adaptive_avg_service_tokens", tonumber(redis.call("HGET", state_key, "adaptive_avg_service_tokens")) or default_avg_service_tokens,
        "adaptive_last_transition_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_transition_ms")) or now_ms,
        "adaptive_last_increase_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_increase_ms")) or 0,
        "adaptive_last_decrease_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_decrease_ms")) or 0,
        "adaptive_cooldown_until_ms", tonumber(redis.call("HGET", state_key, "adaptive_cooldown_until_ms")) or 0,
        "adaptive_window_started_ms", adaptive_window_started_ms,
        "adaptive_window_successes", tonumber(redis.call("HGET", state_key, "adaptive_window_successes")) or 0,
        "adaptive_window_constrained_successes", tonumber(redis.call("HGET", state_key, "adaptive_window_constrained_successes")) or 0,
        "adaptive_window_rate_limits", tonumber(redis.call("HGET", state_key, "adaptive_window_rate_limits")) or 0,
        "adaptive_window_slowdowns", tonumber(redis.call("HGET", state_key, "adaptive_window_slowdowns")) or 0,
        "adaptive_window_total_tokens", tonumber(redis.call("HGET", state_key, "adaptive_window_total_tokens")) or 0,
        "adaptive_window_total_elapsed_ms", tonumber(redis.call("HGET", state_key, "adaptive_window_total_elapsed_ms")) or 0,
        "adaptive_last_transition_reason", redis.call("HGET", state_key, "adaptive_last_transition_reason") or "init"
    )
end

local function adaptive_target_rpm(ignore_state)
    if ignore_state then
        return initial_rpm
    end
    local value = tonumber(redis.call("HGET", state_key, "adaptive_target_rpm"))
    if not value or value <= 0 then
        value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or initial_rpm
    end
    return math.max(min_rpm, math.min(max_rpm, value))
end

local function adaptive_rpm(ignore_state)
    if ignore_state then
        return initial_rpm
    end
    local value = tonumber(redis.call("HGET", state_key, "adaptive_effective_rpm"))
    if not value or value <= 0 then
        value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or adaptive_target_rpm(ignore_state)
    end
    return math.max(min_rpm, math.min(max_rpm, value))
end

local function average_ms_per_token(ignore_state)
    if ignore_state then
        return default_ms_per_token
    end
    local value = tonumber(redis.call("HGET", state_key, "adaptive_avg_ms_per_token"))
    if not value or value <= 0 then
        return default_ms_per_token
    end
    return value
end

local function average_service_tokens(ignore_state)
    if ignore_state then
        return default_avg_service_tokens
    end
    local value = tonumber(redis.call("HGET", state_key, "adaptive_avg_service_tokens"))
    if not value or value <= 0 then
        return default_avg_service_tokens
    end
    return value
end

local function advance_effective_rpm()
    local target_rpm = adaptive_target_rpm(false)
    local effective_rpm = adaptive_rpm(false)
    local last_transition_ms = tonumber(redis.call("HGET", state_key, "adaptive_last_transition_ms")) or now_ms
    local transition_reason = nil

    if target_rpm < effective_rpm then
        effective_rpm = target_rpm
        last_transition_ms = now_ms
        transition_reason = "target_clamp"
    elseif target_rpm > effective_rpm then
        local stepped = false
        while target_rpm > effective_rpm and (last_transition_ms + increase_interval_ms) <= now_ms do
            local upward_step = math.max(
                min_upward_step_rpm,
                effective_rpm * max_upward_step_fraction_per_interval
            )
            effective_rpm = math.min(target_rpm, effective_rpm + upward_step)
            last_transition_ms = last_transition_ms + increase_interval_ms
            stepped = true
        end
        if stepped then
            transition_reason = "increase_step"
        end
    end

    if transition_reason then
        redis.call(
            "HSET",
            state_key,
            "adaptive_effective_rpm", effective_rpm,
            "adaptive_rpm", effective_rpm,
            "adaptive_last_transition_ms", last_transition_ms,
            "adaptive_last_transition_reason", transition_reason
        )
    end

    return effective_rpm
end

local function request_interval_ms(ignore_state)
    return math.max(1, math.ceil(60000 / adaptive_rpm(ignore_state)))
end

local function service_tokens_for_duration_estimate(tokens, ignore_state)
    local normalized_tokens = math.max(1, tokens or 0)
    local learned_service_tokens = math.max(1, math.ceil(average_service_tokens(ignore_state)))
    return math.min(normalized_tokens, learned_service_tokens)
end

local function expected_service_ms(tokens, ignore_state)
    return math.max(
        min_service_ms,
        math.ceil(
            average_ms_per_token(ignore_state)
            * service_tokens_for_duration_estimate(tokens, ignore_state)
        )
    )
end

local function average_job_duration_ms(ignore_state)
    return math.max(min_service_ms, math.ceil(average_ms_per_token(ignore_state) * average_service_tokens(ignore_state)))
end

local function slot_limit(ignore_state)
    return math.max(1, math.ceil((adaptive_rpm(ignore_state) * average_job_duration_ms(ignore_state)) / 60000))
end

local function predicted_running_release(job_id_to_check, ignore_state)
    local job_key = job_key_for(job_id_to_check)
    local expected_duration_ms = tonumber(redis.call("HGET", job_key, "expected_duration_ms"))
    if not expected_duration_ms or expected_duration_ms <= 0 then
        expected_duration_ms = expected_service_ms(tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 0, ignore_state)
    end
    local started_at_ms = tonumber(redis.call("HGET", job_key, "started_at_ms")) or now_ms
    local expected_finish_ms = tonumber(redis.call("HGET", job_key, "expected_finish_ms")) or (started_at_ms + expected_duration_ms)
    if expected_finish_ms > now_ms then
        return expected_finish_ms
    end
    local overtime_ms = now_ms - expected_finish_ms
    local extension_ms = math.max(min_service_ms, math.min(expected_duration_ms, overtime_ms))
    return now_ms + extension_ms
end

local function build_slot_times(ignore_state)
    local releases = {}
    local expected_count = redis.call("ZCARD", running_expected_key)
    local running_count = redis.call("ZCARD", running_key)

    if expected_count > 0 and expected_count == running_count then
        local expected_members = redis.call("ZRANGE", running_expected_key, 0, -1, "WITHSCORES")
        for index = 1, #expected_members, 2 do
            local member = expected_members[index]
            local expected_release_ms = tonumber(expected_members[index + 1]) or now_ms
            if running_job_is_live(member) then
                table.insert(releases, expected_release_ms)
            end
        end
    else
        local members = redis.call("ZRANGE", running_key, 0, -1)
        for _, member in ipairs(members) do
            if running_job_is_live(member) then
                table.insert(releases, predicted_running_release(member, ignore_state))
            end
        end
        table.sort(releases)
    end

    local limit = slot_limit(ignore_state)
    local slot_times = {}
    if #releases >= limit then
        local start_index = (#releases - limit) + 1
        for i = start_index, #releases do
            table.insert(slot_times, releases[i])
        end
        return slot_times
    end

    for _, release_ms in ipairs(releases) do
        table.insert(slot_times, release_ms)
    end
    while #slot_times < limit do
        table.insert(slot_times, now_ms)
    end
    table.sort(slot_times)
    return slot_times
end

local function next_slot_index(slot_times)
    local best_index = 1
    local best_time = slot_times[1]
    for i = 2, #slot_times do
        if slot_times[i] < best_time then
            best_time = slot_times[i]
            best_index = i
        end
    end
    return best_index, best_time
end

local live_priority = collect_live_members(priority_key)
local live_standard = collect_live_members(standard_key)
local existing_signature = redis.call("HGET", state_key, "config_signature")
local ignore_state = false
local state_exists = redis.call("EXISTS", state_key) == 1

if not state_exists then
    if #live_priority > 0 or #live_standard > 0 or has_live_running_jobs() then
        return { "error", "state_missing" }
    end
    ignore_state = true
end

if existing_signature and existing_signature ~= config_signature then
    if #live_priority > 0 or #live_standard > 0 or has_live_running_jobs() then
        return { "error", "config_mismatch" }
    end
    ignore_state = true
end

if not ignore_state then
    ensure_adaptive_fields()
    advance_effective_rpm()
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
local running_count = count_live_running_jobs()
local position = priority_depth + 1
if priority_flag ~= "1" then
    position = priority_depth + standard_depth + 1
end

local request_at = now_ms
local request_next_free_ms = 0
local token_next_free_ms = 0
local day_next_free_ms = 0
if not ignore_state then
    request_next_free_ms = math.max(now_ms, tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0)
    token_next_free_ms = math.max(now_ms, tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0)
    day_next_free_ms = math.max(now_ms, tonumber(redis.call("HGET", state_key, "day_next_free_ms")) or 0)
    request_at = request_next_free_ms
end
local request_interval = request_interval_ms(ignore_state)
local slot_times = build_slot_times(ignore_state)
for _, ahead_job_id in ipairs(ahead_ids) do
    local slot_index, slot_ready_at = next_slot_index(slot_times)
    local ahead_tokens = tonumber(redis.call("HGET", job_key_for(ahead_job_id), "estimated_tokens")) or 0
    local start_ms = math.max(now_ms, request_at, slot_ready_at)
    request_at = start_ms + request_interval
    slot_times[slot_index] = start_ms + expected_service_ms(ahead_tokens, ignore_state)
    local _, next_slot_ready_at = next_slot_index(slot_times)
    local next_start_ms = math.max(now_ms, request_at, next_slot_ready_at)
    if busy_threshold_ms > 0 and next_start_ms - now_ms > busy_threshold_ms then
        break
    end
end

local _, slot_ready_at = next_slot_index(slot_times)
local caller_start_ms = math.max(now_ms, request_at, slot_ready_at)
local caller_eta_ms = math.max(0, caller_start_ms - now_ms)
if busy_threshold_ms > 0 and caller_eta_ms > busy_threshold_ms then
    return {
        "busy",
        caller_eta_ms,
        position,
        priority_depth,
        standard_depth,
        running_count,
        request_next_free_ms,
        token_next_free_ms,
        day_next_free_ms,
        now_ms
    }
end

return {
    "estimate",
    caller_eta_ms,
    position,
    priority_depth,
    standard_depth,
    running_count,
    request_next_free_ms,
    token_next_free_ms,
    day_next_free_ms,
    now_ms,
    tonumber(redis.call("GET", state_key .. ":admitted_total")) or 0
}
"""


COMPLETE_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]
local running_expected_key = KEYS[6]

local job_prefix = ARGV[1]
local job_id = ARGV[2]
local expected_model = ARGV[3]
local status = ARGV[4]
local output_tokens = tonumber(ARGV[5])
local total_tokens = tonumber(ARGV[6])
local elapsed_ms = tonumber(ARGV[7])
local error_classification = ARGV[8] or ""
local min_rpm = tonumber(ARGV[9])
local max_rpm = tonumber(ARGV[10])
local cooldown_after_rate_limit_ms = tonumber(ARGV[11])
local provider_rate_limit_retry_after_ms = tonumber(ARGV[12]) or 0
local increase_interval_ms = tonumber(ARGV[13])
local increase_factor_per_window = tonumber(ARGV[14])
local min_successes_per_window = tonumber(ARGV[15])
local min_window_tokens = tonumber(ARGV[16])
local slowdown_tolerance = tonumber(ARGV[17])
local slowdown_decrease_factor = tonumber(ARGV[18])
local rate_limit_decrease_factor = tonumber(ARGV[19])
local min_decrease_interval_ms = tonumber(ARGV[20])
local fast_ms_per_token_ewma_weight = tonumber(ARGV[21])
local slow_ms_per_token_ewma_weight = tonumber(ARGV[22])
local max_upward_step_fraction_per_interval = tonumber(ARGV[23])
local min_upward_step_rpm = tonumber(ARGV[24])
local backoff_enabled = ARGV[25] == "1"
local backoff_base_ms = tonumber(ARGV[26])
local backoff_max_ms = tonumber(ARGV[27])
local backoff_multiplier = tonumber(ARGV[28])
local backoff_decay_step_ms = tonumber(ARGV[29])
local backoff_min_increase_interval_ms = tonumber(ARGV[30])

local job_key = job_prefix .. expected_model .. ":" .. job_id
local job_state = redis.call("HGET", job_key, "state")
if not job_state then
    return { "missing" }
end

local job_model = redis.call("HGET", job_key, "model")
if job_model and job_model ~= expected_model then
    return { "model_mismatch" }
end

local function drop_job_index()
    local index_key = job_prefix .. "index:" .. job_id
    redis.call("SREM", index_key, expected_model)
    if redis.call("SCARD", index_key) == 0 then
        redis.call("DEL", index_key)
    end
end

local function state_mode()
    local mode = redis.call("HGET", state_key, "mode")
    if mode then
        return mode
    end
    local signature = redis.call("HGET", state_key, "config_signature")
    if signature and string.sub(signature, 1, 8) == "adaptive" then
        return "adaptive"
    end
    return "fixed"
end

local function decayed_rate_limit_backoff_level(stored_level, last_event_ms, now_ms)
    if not stored_level or stored_level <= 0 then
        return 0
    end
    if not last_event_ms or last_event_ms <= 0 then
        return math.max(0, stored_level)
    end
    if not backoff_decay_step_ms or backoff_decay_step_ms <= 0 then
        return math.max(0, stored_level)
    end
    if now_ms <= last_event_ms then
        return math.max(0, stored_level)
    end
    return math.max(0, stored_level - ((now_ms - last_event_ms) / backoff_decay_step_ms))
end

local function rate_limit_backoff_penalty_ms_for_level(level)
    local normalized_level = math.max(1, level)
    return math.min(
        backoff_max_ms,
        math.max(1, math.ceil(backoff_base_ms * (backoff_multiplier ^ (normalized_level - 1))))
    )
end

local function should_increase_rate_limit_backoff(last_event_ms, now_ms)
    if not backoff_min_increase_interval_ms or backoff_min_increase_interval_ms <= 0 then
        return true
    end
    if not last_event_ms or last_event_ms <= 0 then
        return true
    end
    return (now_ms - last_event_ms) >= backoff_min_increase_interval_ms
end

local function apply_shared_rate_limit_backoff()
    if status ~= "rate_limited" then
        return
    end
    if redis.call("EXISTS", state_key) == 0 then
        return
    end
    if job_state ~= "running" then
        return
    end

    local time_parts = redis.call("TIME")
    local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
    local provider_penalty_ms = math.max(0, provider_rate_limit_retry_after_ms)
    local existing_request_next_free_ms = tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0

    if not backoff_enabled then
        if provider_penalty_ms <= 0 then
            return
        end
        redis.call(
            "HSET",
            state_key,
            "request_next_free_ms", math.max(existing_request_next_free_ms, now_ms + provider_penalty_ms)
        )
        return
    end

    local stored_level = tonumber(redis.call("HGET", state_key, "rate_limit_backoff_level")) or 0
    local stored_until_ms = tonumber(redis.call("HGET", state_key, "rate_limit_backoff_until_ms")) or 0
    local last_event_ms = tonumber(redis.call("HGET", state_key, "rate_limit_backoff_last_event_ms")) or 0
    local stored_penalty_ms = tonumber(redis.call("HGET", state_key, "rate_limit_backoff_last_penalty_ms")) or 0
    if stored_until_ms > now_ms then
        local guarded_until_ms = math.max(stored_until_ms, now_ms + provider_penalty_ms)
        local guarded_penalty_ms = math.max(stored_penalty_ms, provider_penalty_ms)
        redis.call(
            "HSET",
            state_key,
            "rate_limit_backoff_until_ms", guarded_until_ms,
            "rate_limit_backoff_last_penalty_ms", guarded_penalty_ms,
            "request_next_free_ms", math.max(existing_request_next_free_ms, guarded_until_ms)
        )
        return
    end
    local current_level = decayed_rate_limit_backoff_level(stored_level, last_event_ms, now_ms)
    local baseline_level = 0
    if current_level > 0 then
        baseline_level = math.max(1, current_level)
    end
    local next_level = baseline_level
    local next_last_event_ms = last_event_ms
    if baseline_level <= 0 then
        next_level = 1
        next_last_event_ms = now_ms
    elseif should_increase_rate_limit_backoff(last_event_ms, now_ms) then
        next_level = baseline_level + 1
        next_last_event_ms = now_ms
    end
    local penalty_ms = rate_limit_backoff_penalty_ms_for_level(next_level)
    penalty_ms = math.max(penalty_ms, provider_penalty_ms)
    local backoff_until_ms = math.max(stored_until_ms, now_ms + penalty_ms)

    redis.call(
        "HSET",
        state_key,
        "rate_limit_backoff_level", next_level,
        "rate_limit_backoff_until_ms", backoff_until_ms,
        "rate_limit_backoff_last_event_ms", next_last_event_ms,
        "rate_limit_backoff_last_penalty_ms", penalty_ms,
        "request_next_free_ms", math.max(existing_request_next_free_ms, backoff_until_ms)
    )
end

local function apply_provider_wait_hint()
    return
end

local function update_adaptive_state()
    if redis.call("EXISTS", state_key) == 0 then
        return
    end
    if state_mode() ~= "adaptive" then
        return
    end
    if job_state ~= "running" then
        return
    end

    local time_parts = redis.call("TIME")
    local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)

    local function clamp(value, lower, upper)
        if not value then
            return lower
        end
        if value < lower then
            return lower
        end
        if value > upper then
            return upper
        end
        return value
    end

    local function reset_adaptive_window(window_started_ms)
        redis.call(
            "HSET",
            state_key,
            "adaptive_window_started_ms", window_started_ms,
            "adaptive_window_successes", 0,
            "adaptive_window_constrained_successes", 0,
            "adaptive_window_rate_limits", 0,
            "adaptive_window_slowdowns", 0,
            "adaptive_window_total_tokens", 0,
            "adaptive_window_total_elapsed_ms", 0
        )
    end

    local function stale_or_negative_window(
        window_started_ms,
        window_successes,
        window_total_tokens,
        window_rate_limits,
        window_slowdowns,
        effective_rpm,
        fallback_service_tokens
    )
        if not window_started_ms or window_started_ms <= 0 then
            return true
        end
        if now_ms < window_started_ms then
            return true
        end
        local window_average_tokens = math.max(1, fallback_service_tokens or 1)
        if window_successes and window_successes > 0 and window_total_tokens and window_total_tokens > 0 then
            window_average_tokens = math.max(1, window_total_tokens / window_successes)
        end
        local requests_needed_for_tokens = math.max(
            1,
            math.ceil(min_window_tokens / window_average_tokens)
        )
        local requests_needed = math.max(min_successes_per_window, requests_needed_for_tokens)
        local request_interval_ms = math.max(
            1,
            math.ceil(60000 / math.max(min_rpm, effective_rpm or min_rpm))
        )
        local stale_after_ms = math.max(increase_interval_ms, request_interval_ms * requests_needed)
        if (now_ms - window_started_ms) > stale_after_ms then
            return true
        end
        if window_rate_limits > 0 or window_slowdowns > 0 then
            return true
        end
        return false
    end

    local function adaptive_target_rpm()
        local value = tonumber(redis.call("HGET", state_key, "adaptive_target_rpm"))
        if not value or value <= 0 then
            value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or min_rpm
        end
        return math.max(min_rpm, math.min(max_rpm, value))
    end

    local function adaptive_effective_rpm()
        local value = tonumber(redis.call("HGET", state_key, "adaptive_effective_rpm"))
        if not value or value <= 0 then
            value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or adaptive_target_rpm()
        end
        return math.max(min_rpm, math.min(max_rpm, value))
    end

    local function average_service_tokens()
        local value = tonumber(redis.call("HGET", state_key, "adaptive_avg_service_tokens"))
        if not value or value <= 0 then
            local fallback = tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 1
            return math.max(1, fallback)
        end
        return value
    end

    local function average_ms_per_token()
        local value = tonumber(redis.call("HGET", state_key, "adaptive_avg_ms_per_token"))
        if not value or value <= 0 then
            return 1
        end
        return value
    end

    local function asymmetric_ewma(current_value, observed_value)
        local weight = slow_ms_per_token_ewma_weight
        if observed_value >= current_value then
            weight = fast_ms_per_token_ewma_weight
        end
        return (current_value * (1 - weight)) + (observed_value * weight)
    end

    local function symmetric_ewma(current_value, observed_value, weight)
        local normalized_weight = math.max(0, math.min(1, weight or fast_ms_per_token_ewma_weight))
        return (current_value * (1 - normalized_weight)) + (observed_value * normalized_weight)
    end

    local function set_transition(target_rpm, effective_rpm, reason)
        redis.call(
            "HSET",
            state_key,
            "adaptive_target_rpm", target_rpm,
            "adaptive_effective_rpm", effective_rpm,
            "adaptive_rpm", effective_rpm,
            "adaptive_last_transition_ms", now_ms,
            "adaptive_last_transition_reason", reason
        )
    end

    local current_target_rpm = adaptive_target_rpm()
    local current_effective_rpm = adaptive_effective_rpm()
    local expected_duration_ms = tonumber(redis.call("HGET", job_key, "expected_duration_ms")) or 0
    local estimated_tokens = tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 0
    local cooldown_until_ms = tonumber(redis.call("HGET", state_key, "adaptive_cooldown_until_ms")) or 0
    local effective_rate_limit_cooldown_ms = math.max(
        cooldown_after_rate_limit_ms or 0,
        math.max(0, provider_rate_limit_retry_after_ms)
    )
    local last_increase_ms = tonumber(redis.call("HGET", state_key, "adaptive_last_increase_ms")) or 0
    local window_started_ms = tonumber(redis.call("HGET", state_key, "adaptive_window_started_ms")) or now_ms
    local window_successes = tonumber(redis.call("HGET", state_key, "adaptive_window_successes")) or 0
    local window_constrained_successes = tonumber(redis.call("HGET", state_key, "adaptive_window_constrained_successes")) or 0
    local window_rate_limits = tonumber(redis.call("HGET", state_key, "adaptive_window_rate_limits")) or 0
    local window_slowdowns = tonumber(redis.call("HGET", state_key, "adaptive_window_slowdowns")) or 0
    local window_total_tokens = tonumber(redis.call("HGET", state_key, "adaptive_window_total_tokens")) or 0
    local window_total_elapsed_ms = tonumber(redis.call("HGET", state_key, "adaptive_window_total_elapsed_ms")) or 0

    if status == "success" then
        local submitted_at_ms = tonumber(redis.call("HGET", job_key, "submitted_at_ms")) or now_ms
        local started_at_ms = tonumber(redis.call("HGET", job_key, "started_at_ms")) or submitted_at_ms
        local constrained_successes = 0
        if started_at_ms > submitted_at_ms then
            constrained_successes = 1
        end

        local observed_service_tokens = total_tokens
        if not observed_service_tokens or observed_service_tokens <= 0 then
            observed_service_tokens = estimated_tokens
        end
        if (not observed_service_tokens or observed_service_tokens <= 0)
            and output_tokens and output_tokens > 0 then
            observed_service_tokens = output_tokens
        end
        local has_service_feedback = observed_service_tokens and observed_service_tokens > 0

        if has_service_feedback then
            local current_avg_service_tokens = average_service_tokens()
            local next_avg_service_tokens = symmetric_ewma(
                current_avg_service_tokens,
                observed_service_tokens,
                fast_ms_per_token_ewma_weight
            )

            local next_avg_ms_per_token = nil
            if elapsed_ms and elapsed_ms > 0 then
                local observed_ms_per_token = math.max(1, elapsed_ms / observed_service_tokens)
                next_avg_ms_per_token = asymmetric_ewma(
                    average_ms_per_token(),
                    observed_ms_per_token
                )
            end

            if next_avg_ms_per_token then
                redis.call(
                    "HSET",
                    state_key,
                    "adaptive_avg_ms_per_token", next_avg_ms_per_token,
                    "adaptive_avg_service_tokens", next_avg_service_tokens
                )
            else
                redis.call(
                    "HSET",
                    state_key,
                    "adaptive_avg_service_tokens", next_avg_service_tokens
                )
            end
        end

        if expected_duration_ms > 0 and elapsed_ms > (expected_duration_ms * slowdown_tolerance) then
            local reduced_rpm = clamp(
                math.max(current_target_rpm, current_effective_rpm) * slowdown_decrease_factor,
                min_rpm,
                max_rpm
            )
            local reduced_effective_rpm = math.min(current_effective_rpm, reduced_rpm)
            set_transition(reduced_rpm, reduced_effective_rpm, "slowdown")
            redis.call(
                "HSET",
                state_key,
                "adaptive_last_decrease_ms", now_ms,
                "adaptive_cooldown_until_ms", math.max(cooldown_until_ms, now_ms + cooldown_after_rate_limit_ms),
                "adaptive_window_started_ms", now_ms,
                "adaptive_window_successes", 0,
                "adaptive_window_constrained_successes", window_constrained_successes + constrained_successes,
                "adaptive_window_rate_limits", window_rate_limits,
                "adaptive_window_slowdowns", window_slowdowns + 1,
                "adaptive_window_total_tokens", window_total_tokens + math.max(0, observed_service_tokens or 0),
                "adaptive_window_total_elapsed_ms", window_total_elapsed_ms + math.max(0, elapsed_ms or 0)
            )
            return
        end

        if stale_or_negative_window(
            window_started_ms,
            window_successes,
            window_total_tokens,
            window_rate_limits,
            window_slowdowns,
            current_effective_rpm,
            average_service_tokens()
        ) then
            window_started_ms = now_ms
            window_successes = 0
            window_constrained_successes = 0
            window_rate_limits = 0
            window_slowdowns = 0
            window_total_tokens = 0
            window_total_elapsed_ms = 0
        end

        if window_successes <= 0 and window_total_tokens <= 0 and window_total_elapsed_ms <= 0 then
            window_started_ms = now_ms
        end

        local observed_window_tokens = estimated_tokens
        if has_service_feedback then
            observed_window_tokens = observed_service_tokens
        end
        window_successes = window_successes + 1
        window_constrained_successes = window_constrained_successes + constrained_successes
        window_total_tokens = window_total_tokens + math.max(0, observed_window_tokens or 0)
        window_total_elapsed_ms = window_total_elapsed_ms + math.max(0, elapsed_ms or 0)

        if now_ms >= cooldown_until_ms
            and (now_ms - last_increase_ms) >= increase_interval_ms
            and window_successes >= min_successes_per_window
            and window_constrained_successes > 0
            and window_total_tokens >= min_window_tokens
            and window_rate_limits == 0
            and window_slowdowns == 0 then
            local next_target_rpm = math.min(max_rpm, current_target_rpm * increase_factor_per_window)
            if next_target_rpm > current_target_rpm then
                redis.call(
                    "HSET",
                    state_key,
                    "adaptive_target_rpm", next_target_rpm,
                    "adaptive_effective_rpm", current_effective_rpm,
                    "adaptive_rpm", current_effective_rpm,
                    "adaptive_last_increase_ms", now_ms,
                    "adaptive_last_transition_ms", now_ms,
                    "adaptive_last_transition_reason", "stable_window"
                )
                reset_adaptive_window(now_ms)
                return
            end
        end

        redis.call(
            "HSET",
            state_key,
            "adaptive_window_started_ms", window_started_ms,
            "adaptive_window_successes", window_successes,
            "adaptive_window_constrained_successes", window_constrained_successes,
            "adaptive_window_rate_limits", window_rate_limits,
            "adaptive_window_slowdowns", window_slowdowns,
            "adaptive_window_total_tokens", window_total_tokens,
            "adaptive_window_total_elapsed_ms", window_total_elapsed_ms
        )
        return
    end

    if status == "rate_limited" then
        local last_decrease_ms = tonumber(redis.call("HGET", state_key, "adaptive_last_decrease_ms")) or 0
        local can_decrease = last_decrease_ms <= 0
            or min_decrease_interval_ms <= 0
            or (now_ms - last_decrease_ms) >= min_decrease_interval_ms
        local throttled_rpm = current_target_rpm
        local throttled_effective_rpm = current_effective_rpm
        if can_decrease then
            throttled_rpm = clamp(
                math.max(current_target_rpm, current_effective_rpm) * rate_limit_decrease_factor,
                min_rpm,
                max_rpm
            )
            throttled_effective_rpm = math.min(current_effective_rpm, throttled_rpm)
            set_transition(throttled_rpm, throttled_effective_rpm, "rate_limited")
        end
        local request_interval_ms = math.max(1, math.ceil(60000 / throttled_effective_rpm))
        local existing_next_free_ms = tonumber(redis.call("HGET", state_key, "request_next_free_ms")) or 0
        local next_rate_limit_free_ms = now_ms + effective_rate_limit_cooldown_ms
        if can_decrease then
            redis.call(
                "HSET",
                state_key,
                "adaptive_last_decrease_ms", now_ms,
                "adaptive_cooldown_until_ms", math.max(cooldown_until_ms, next_rate_limit_free_ms),
                "adaptive_window_started_ms", now_ms,
                "adaptive_window_successes", 0,
                "adaptive_window_constrained_successes", window_constrained_successes,
                "adaptive_window_rate_limits", window_rate_limits + 1,
                "adaptive_window_slowdowns", window_slowdowns,
                "adaptive_window_total_tokens", window_total_tokens,
                "adaptive_window_total_elapsed_ms", window_total_elapsed_ms,
                "request_next_free_ms",
                math.max(existing_next_free_ms, math.max(now_ms + request_interval_ms, next_rate_limit_free_ms))
            )
            return
        end

        redis.call(
            "HSET",
            state_key,
            "adaptive_cooldown_until_ms", math.max(cooldown_until_ms, next_rate_limit_free_ms),
            "adaptive_window_started_ms", now_ms,
            "adaptive_window_successes", 0,
            "adaptive_window_constrained_successes", window_constrained_successes,
            "adaptive_window_rate_limits", window_rate_limits + 1,
            "adaptive_window_slowdowns", window_slowdowns,
            "adaptive_window_total_tokens", window_total_tokens,
            "adaptive_window_total_elapsed_ms", window_total_elapsed_ms,
            "request_next_free_ms",
            math.max(existing_next_free_ms, math.max(now_ms + request_interval_ms, next_rate_limit_free_ms))
        )
    end

    if status == "error" then
        local provider_caused_error = error_classification == "provider_transient"
            or error_classification == "provider_overloaded"
            or error_classification == "provider_permanent"
        local last_decrease_ms = tonumber(redis.call("HGET", state_key, "adaptive_last_decrease_ms")) or 0
        local can_decrease = last_decrease_ms <= 0
            or min_decrease_interval_ms <= 0
            or (now_ms - last_decrease_ms) >= min_decrease_interval_ms
        if provider_caused_error and can_decrease then
            local reduced_rpm = clamp(
                math.max(current_target_rpm, current_effective_rpm) * slowdown_decrease_factor,
                min_rpm,
                max_rpm
            )
            local reduced_effective_rpm = math.min(current_effective_rpm, reduced_rpm)
            set_transition(reduced_rpm, reduced_effective_rpm, "provider_error")
            redis.call("HSET", state_key, "adaptive_last_decrease_ms", now_ms)
        end
        if provider_caused_error then
            reset_adaptive_window(now_ms)
        end
        return
    end
end

local function update_fixed_state()
    if redis.call("EXISTS", state_key) == 0 then
        return
    end
    if state_mode() ~= "fixed" then
        return
    end
    if job_state ~= "running" then
        return
    end

    local fixed_tpm = tonumber(redis.call("HGET", state_key, "fixed_tpm")) or 0
    if fixed_tpm <= 0 or total_tokens == nil or total_tokens <= 0 then
        return
    end

    local estimated_tokens = tonumber(redis.call("HGET", job_key, "estimated_tokens")) or 0
    local delta_tokens = total_tokens - estimated_tokens
    if delta_tokens == 0 then
        return
    end

    local time_parts = redis.call("TIME")
    local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
    local current_next_free_ms = tonumber(redis.call("HGET", state_key, "token_next_free_ms")) or 0
    current_next_free_ms = math.max(now_ms, current_next_free_ms)
    local delta_ms = math.max(1, math.ceil((math.abs(delta_tokens) * 60000) / fixed_tpm))

    if delta_tokens > 0 then
        redis.call("HSET", state_key, "token_next_free_ms", current_next_free_ms + delta_ms)
        return
    end

    redis.call(
        "HSET",
        state_key,
        "token_next_free_ms",
        math.max(now_ms, current_next_free_ms - delta_ms)
    )
end

apply_provider_wait_hint()
apply_shared_rate_limit_backoff()
update_fixed_state()
update_adaptive_state()

redis.call("ZREM", priority_key, job_id)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZREM", running_key, job_id)
redis.call("ZREM", running_expected_key, job_id)
redis.call("DEL", job_key)
drop_job_index()
return { "completed" }
"""


CANCEL_LUA = r"""
local priority_key = KEYS[1]
local standard_key = KEYS[2]
local queued_lease_key = KEYS[3]
local running_key = KEYS[4]
local running_expected_key = KEYS[5]
local state_key = KEYS[6]

local job_prefix = ARGV[1]
local job_id = ARGV[2]
local model = ARGV[3]

local job_key = job_prefix .. model .. ":" .. job_id
local state = redis.call("HGET", job_key, "state")
if not state then
    return { "missing" }
end

local tag = tonumber(redis.call("HGET", job_key, "tag")) or 0
if tag > 0 then
    local tenant_name = redis.call("HGET", job_key, "tenant") or ""
    local lane = "standard"
    if redis.call("HGET", job_key, "priority") == "1" then
        lane = "priority"
    end
    local hash = state_key .. ":tenant_tags:" .. lane
    if tonumber(redis.call("HGET", hash, tenant_name)) == tag then
        redis.call("HDEL", hash, tenant_name)
    end
end

redis.call("ZREM", priority_key, job_id)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZREM", running_key, job_id)
redis.call("ZREM", running_expected_key, job_id)
redis.call("DEL", job_key)
local index_key = job_prefix .. "index:" .. job_id
redis.call("SREM", index_key, model)
if redis.call("SCARD", index_key) == 0 then
    redis.call("DEL", index_key)
end
return { "cancelled" }
"""


RELEASE_LUA = r"""
local priority_key = KEYS[1]
local standard_key = KEYS[2]
local queued_lease_key = KEYS[3]
local running_key = KEYS[4]
local running_expected_key = KEYS[5]
local state_key = KEYS[6]

local job_prefix = ARGV[1]
local job_id = ARGV[2]
local expected_model = ARGV[3]

local job_key = job_prefix .. expected_model .. ":" .. job_id
local state = redis.call("HGET", job_key, "state")
if not state then
    if redis.call("SCARD", job_prefix .. "index:" .. job_id) > 0 then
        return { "model_mismatch" }
    end
    return { "missing" }
end

local job_model = redis.call("HGET", job_key, "model")
if job_model and job_model ~= expected_model then
    return { "model_mismatch" }
end

local tag = tonumber(redis.call("HGET", job_key, "tag")) or 0
if tag > 0 then
    local tenant_name = redis.call("HGET", job_key, "tenant") or ""
    local lane = "standard"
    if redis.call("HGET", job_key, "priority") == "1" then
        lane = "priority"
    end
    local hash = state_key .. ":tenant_tags:" .. lane
    if tonumber(redis.call("HGET", hash, tenant_name)) == tag then
        redis.call("HDEL", hash, tenant_name)
    end
end

redis.call("ZREM", priority_key, job_id)
redis.call("ZREM", standard_key, job_id)
redis.call("ZREM", queued_lease_key, job_id)
redis.call("ZREM", running_key, job_id)
redis.call("ZREM", running_expected_key, job_id)
redis.call("DEL", job_key)
local index_key = job_prefix .. "index:" .. job_id
redis.call("SREM", index_key, expected_model)
if redis.call("SCARD", index_key) == 0 then
    redis.call("DEL", index_key)
end
return { "released" }
"""


HEARTBEAT_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]
local running_expected_key = KEYS[6]

local job_prefix = ARGV[1]
local job_id = ARGV[2]
local expected_model = ARGV[3]
local queued_lease_ms = tonumber(ARGV[4])
local running_lease_ms = tonumber(ARGV[5])
local idle_ttl_ms = tonumber(ARGV[6])

local job_key = job_prefix .. expected_model .. ":" .. job_id
local state = redis.call("HGET", job_key, "state")
if not state then
    if redis.call("SCARD", job_prefix .. "index:" .. job_id) > 0 then
        return { "model_mismatch" }
    end
    return { "missing" }
end

local job_model = redis.call("HGET", job_key, "model")
if job_model and job_model ~= expected_model then
    return { "model_mismatch" }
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
    redis.call("PEXPIRE", running_expected_key, idle_ttl_ms)
end

local function retain_job_index(ttl_ms)
    local index_key = job_prefix .. "index:" .. job_id
    redis.call("SADD", index_key, expected_model)
    redis.call("PEXPIRE", index_key, ttl_ms)
end

if state == "queued" then
    redis.call("ZADD", queued_lease_key, now_ms + queued_lease_ms, job_id)
    redis.call("PEXPIRE", job_key, queued_lease_ms + 1000)
    retain_job_index(queued_lease_ms + 1000)
    refresh_model_ttls()
    return { "renewed" }
end

if state == "running" then
    redis.call("ZADD", running_key, now_ms + running_lease_ms, job_id)
    local expected_finish_ms = tonumber(redis.call("HGET", job_key, "expected_finish_ms"))
    if expected_finish_ms then
        local next_expected_finish_ms = expected_finish_ms
        if expected_finish_ms <= now_ms then
            local expected_duration_ms = tonumber(redis.call("HGET", job_key, "expected_duration_ms"))
            if not expected_duration_ms or expected_duration_ms <= 0 then
                expected_duration_ms = running_lease_ms
            end
            local overtime_ms = now_ms - expected_finish_ms
            local extension_ms = math.max(1, math.min(expected_duration_ms, overtime_ms))
            next_expected_finish_ms = now_ms + extension_ms
            redis.call("HSET", job_key, "expected_finish_ms", next_expected_finish_ms)
        end
        redis.call("ZADD", running_expected_key, next_expected_finish_ms, job_id)
    end
    redis.call("PEXPIRE", job_key, running_lease_ms + 1000)
    retain_job_index(running_lease_ms + 1000)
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
local running_expected_key = KEYS[6]

local job_prefix = ARGV[1]
local model = ARGV[#ARGV]
local idle_ttl_ms = tonumber(ARGV[2])
local reaper_batch_size = tonumber(ARGV[3])

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
local DAY_MS = 86400000

local function initial_day_bucket()
    return math.floor(now_ms / DAY_MS)
end

local function initial_day_reset_at_ms()
    return (initial_day_bucket() + 1) * DAY_MS
end

local function roll_day_state(day_bucket, day_count, day_reset_at_ms)
    while now_ms >= day_reset_at_ms do
        day_bucket = day_bucket + 1
        day_count = 0
        day_reset_at_ms = day_reset_at_ms + DAY_MS
    end
    return day_bucket, day_count, day_reset_at_ms
end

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

local function job_key_for(candidate_job_id)
    return job_prefix .. model .. ":" .. candidate_job_id
end

-- An expired or cancelled job never consumed its turn; its tenant must not stay
-- charged for a tag nothing will be admitted for.
local function release_tenant_tag(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    local tag = tonumber(redis.call("HGET", candidate_job_key, "tag")) or 0
    if tag <= 0 then
        return
    end
    local tenant_name = redis.call("HGET", candidate_job_key, "tenant") or ""
    local lane = "standard"
    if redis.call("HGET", candidate_job_key, "priority") == "1" then
        lane = "priority"
    end
    local hash = state_key .. ":tenant_tags:" .. lane
    if tonumber(redis.call("HGET", hash, tenant_name)) == tag then
        redis.call("HDEL", hash, tenant_name)
    end
end

local function drop_job_index(candidate_job_id)
    local index_key = job_prefix .. "index:" .. candidate_job_id
    redis.call("SREM", index_key, model)
    if redis.call("SCARD", index_key) == 0 then
        redis.call("DEL", index_key)
        return
    end
    redis.call("PEXPIRE", index_key, idle_ttl_ms)
end

local function remove_from_queued(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    redis.call("ZREM", priority_key, candidate_job_id)
    redis.call("ZREM", standard_key, candidate_job_id)
    redis.call("ZREM", queued_lease_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "running" then
        release_tenant_tag(candidate_job_id)
        redis.call("DEL", candidate_job_key)
        drop_job_index(candidate_job_id)
    end
end

local function remove_from_running(candidate_job_id)
    local candidate_job_key = job_key_for(candidate_job_id)
    redis.call("ZREM", running_key, candidate_job_id)
    redis.call("ZREM", running_expected_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "queued" then
        redis.call("DEL", candidate_job_key)
        drop_job_index(candidate_job_id)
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
refresh_ttl(running_expected_key)

local priority_depth = redis.call("ZCARD", priority_key)
local standard_depth = redis.call("ZCARD", standard_key)
local running_count = redis.call("ZCARD", running_key)
local state_values = redis.call(
    "HMGET",
    state_key,
    "request_next_free_ms",
    "token_next_free_ms",
    "day_next_free_ms",
    "rpd",
    "day_count",
    "day_bucket",
    "day_reset_at_ms"
)
local state_exists = redis.call("EXISTS", state_key)
if state_exists == 0 and (priority_depth > 0 or standard_depth > 0 or running_count > 0) then
    return { "error", "state_missing" }
end
if state_exists == 0 then
    -- Virtual time is gone; keeping per-owner tags would let them outlive the queue
    -- they were measured against.
    redis.call("DEL", state_key .. ":tenant_tags:priority", state_key .. ":tenant_tags:standard")
end

local request_next_free_ms = tonumber(state_values[1]) or 0
local token_next_free_ms = tonumber(state_values[2]) or 0
local day_next_free_ms = tonumber(state_values[3]) or 0
local configured_rpd = tonumber(state_values[4]) or 0
local day_count = tonumber(state_values[5]) or 0
if state_exists == 1 then
    if configured_rpd > 0 then
        local day_bucket = tonumber(state_values[6])
        local day_reset_at_ms = tonumber(state_values[7])
        if not day_bucket or not day_reset_at_ms then
            day_bucket = initial_day_bucket()
            day_count = 0
            day_reset_at_ms = initial_day_reset_at_ms()
        end
        day_bucket, day_count, day_reset_at_ms = roll_day_state(
            day_bucket,
            day_count,
            day_reset_at_ms
        )
        day_next_free_ms = 0
        if day_count >= configured_rpd then
            day_next_free_ms = day_reset_at_ms
        end
        redis.call(
            "HSET",
            state_key,
            "day_bucket", day_bucket,
            "day_count", day_count,
            "day_reset_at_ms", day_reset_at_ms,
            "day_next_free_ms", day_next_free_ms
        )
    else
        day_next_free_ms = 0
        redis.call("HSET", state_key, "day_next_free_ms", 0)
    end
end

return {
    "cleanup_snapshot",
    removed_queued,
    removed_running,
    now_ms,
    priority_depth,
    standard_depth,
    running_count,
    request_next_free_ms,
    token_next_free_ms,
    day_next_free_ms,
    tonumber(redis.call("GET", state_key .. ":admitted_total")) or 0
}
"""


SNAPSHOT_LUA = r"""
local state_key = KEYS[1]
local priority_key = KEYS[2]
local standard_key = KEYS[3]
local queued_lease_key = KEYS[4]
local running_key = KEYS[5]
local running_expected_key = KEYS[6]

local job_prefix = ARGV[1]
local model = ARGV[#ARGV]
local reaper_batch_size = tonumber(ARGV[2])
local initial_rpm = tonumber(ARGV[3])
local min_rpm = tonumber(ARGV[4])
local max_rpm = tonumber(ARGV[5])
local default_ms_per_token = tonumber(ARGV[6])
local default_avg_service_tokens = tonumber(ARGV[7])
local min_service_ms = tonumber(ARGV[8])
local cooldown_after_rate_limit_ms = tonumber(ARGV[9])
local increase_interval_ms = tonumber(ARGV[10])
local increase_factor_per_window = tonumber(ARGV[11])
local min_successes_per_window = tonumber(ARGV[12])
local min_window_tokens = tonumber(ARGV[13])
local slowdown_tolerance = tonumber(ARGV[14])
local slowdown_decrease_factor = tonumber(ARGV[15])
local rate_limit_decrease_factor = tonumber(ARGV[16])
local min_decrease_interval_ms = tonumber(ARGV[17])
local fast_ms_per_token_ewma_weight = tonumber(ARGV[18])
local slow_ms_per_token_ewma_weight = tonumber(ARGV[19])
local max_upward_step_fraction_per_interval = tonumber(ARGV[20])
local min_upward_step_rpm = tonumber(ARGV[21])
local backoff_enabled = ARGV[22] == "1"
local backoff_base_ms = tonumber(ARGV[23])
local backoff_max_ms = tonumber(ARGV[24])
local backoff_multiplier = tonumber(ARGV[25])
local backoff_decay_step_ms = tonumber(ARGV[26])
local backoff_min_increase_interval_ms = tonumber(ARGV[27])

local time_parts = redis.call("TIME")
local now_ms = (tonumber(time_parts[1]) * 1000) + math.floor(tonumber(time_parts[2]) / 1000)
local DAY_MS = 86400000

local function initial_day_bucket()
    return math.floor(now_ms / DAY_MS)
end

local function initial_day_reset_at_ms()
    return (initial_day_bucket() + 1) * DAY_MS
end

local function roll_day_state(day_bucket, day_count, day_reset_at_ms)
    while now_ms >= day_reset_at_ms do
        day_bucket = day_bucket + 1
        day_count = 0
        day_reset_at_ms = day_reset_at_ms + DAY_MS
    end
    return day_bucket, day_count, day_reset_at_ms
end

local function clamp(value, lower, upper)
    if not value then
        return lower
    end
    if value < lower then
        return lower
    end
    if value > upper then
        return upper
    end
    return value
end

local function current_rate_limit_backoff_level(stored_level, last_event_ms)
    if not stored_level or stored_level <= 0 then
        return 0
    end
    if not last_event_ms or last_event_ms <= 0 then
        return math.max(0, stored_level)
    end
    if not backoff_decay_step_ms or backoff_decay_step_ms <= 0 then
        return math.max(0, stored_level)
    end
    if now_ms <= last_event_ms then
        return math.max(0, stored_level)
    end
    return math.max(0, stored_level - ((now_ms - last_event_ms) / backoff_decay_step_ms))
end

local function detected_state_mode()
    local mode = redis.call("HGET", state_key, "mode")
    if mode then
        return mode
    end
    local signature = redis.call("HGET", state_key, "config_signature")
    if signature and string.sub(signature, 1, 8) == "adaptive" then
        return "adaptive"
    end
    return ""
end

local function ensure_adaptive_fields()
    local seeded_rpm = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or initial_rpm
    local seeded_target_rpm = tonumber(redis.call("HGET", state_key, "adaptive_target_rpm")) or seeded_rpm
    local seeded_effective_rpm = tonumber(redis.call("HGET", state_key, "adaptive_effective_rpm")) or seeded_rpm
    local normalized_target_rpm = clamp(seeded_target_rpm, min_rpm, max_rpm)
    local normalized_effective_rpm = clamp(math.min(seeded_effective_rpm, normalized_target_rpm), min_rpm, max_rpm)
    local adaptive_window_started_ms = tonumber(redis.call("HGET", state_key, "adaptive_window_started_ms")) or now_ms
    redis.call(
        "HSET",
        state_key,
        "mode", "adaptive",
        "adaptive_target_rpm", normalized_target_rpm,
        "adaptive_effective_rpm", normalized_effective_rpm,
        "adaptive_rpm", normalized_effective_rpm,
        "adaptive_avg_ms_per_token", tonumber(redis.call("HGET", state_key, "adaptive_avg_ms_per_token")) or default_ms_per_token,
        "adaptive_avg_service_tokens", tonumber(redis.call("HGET", state_key, "adaptive_avg_service_tokens")) or default_avg_service_tokens,
        "adaptive_last_transition_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_transition_ms")) or now_ms,
        "adaptive_last_increase_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_increase_ms")) or 0,
        "adaptive_last_decrease_ms", tonumber(redis.call("HGET", state_key, "adaptive_last_decrease_ms")) or 0,
        "adaptive_cooldown_until_ms", tonumber(redis.call("HGET", state_key, "adaptive_cooldown_until_ms")) or 0,
        "adaptive_window_started_ms", adaptive_window_started_ms,
        "adaptive_window_successes", tonumber(redis.call("HGET", state_key, "adaptive_window_successes")) or 0,
        "adaptive_window_constrained_successes", tonumber(redis.call("HGET", state_key, "adaptive_window_constrained_successes")) or 0,
        "adaptive_window_rate_limits", tonumber(redis.call("HGET", state_key, "adaptive_window_rate_limits")) or 0,
        "adaptive_window_slowdowns", tonumber(redis.call("HGET", state_key, "adaptive_window_slowdowns")) or 0,
        "adaptive_window_total_tokens", tonumber(redis.call("HGET", state_key, "adaptive_window_total_tokens")) or 0,
        "adaptive_window_total_elapsed_ms", tonumber(redis.call("HGET", state_key, "adaptive_window_total_elapsed_ms")) or 0,
        "adaptive_last_transition_reason", redis.call("HGET", state_key, "adaptive_last_transition_reason") or "init"
    )
end

local function adaptive_target_rpm()
    local value = tonumber(redis.call("HGET", state_key, "adaptive_target_rpm"))
    if not value or value <= 0 then
        value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or initial_rpm
    end
    return math.max(min_rpm, math.min(max_rpm, value))
end

local function adaptive_effective_rpm()
    local value = tonumber(redis.call("HGET", state_key, "adaptive_effective_rpm"))
    if not value or value <= 0 then
        value = tonumber(redis.call("HGET", state_key, "adaptive_rpm")) or adaptive_target_rpm()
    end
    return math.max(min_rpm, math.min(max_rpm, value))
end

local function advance_effective_rpm()
    local target_rpm = adaptive_target_rpm()
    local effective_rpm = adaptive_effective_rpm()
    local last_transition_ms = tonumber(redis.call("HGET", state_key, "adaptive_last_transition_ms")) or now_ms
    local transition_reason = nil

    if target_rpm < effective_rpm then
        effective_rpm = target_rpm
        last_transition_ms = now_ms
        transition_reason = "target_clamp"
    elseif target_rpm > effective_rpm then
        local stepped = false
        while target_rpm > effective_rpm and (last_transition_ms + increase_interval_ms) <= now_ms do
            local upward_step = math.max(
                min_upward_step_rpm,
                effective_rpm * max_upward_step_fraction_per_interval
            )
            effective_rpm = math.min(target_rpm, effective_rpm + upward_step)
            last_transition_ms = last_transition_ms + increase_interval_ms
            stepped = true
        end
        if stepped then
            transition_reason = "increase_step"
        end
    end

    if transition_reason then
        redis.call(
            "HSET",
            state_key,
            "adaptive_effective_rpm", effective_rpm,
            "adaptive_rpm", effective_rpm,
            "adaptive_last_transition_ms", last_transition_ms,
            "adaptive_last_transition_reason", transition_reason
        )
    end
end

local function release_tenant_tag(candidate_job_id)
    local candidate_job_key = job_prefix .. model .. ":" .. candidate_job_id
    local tag = tonumber(redis.call("HGET", candidate_job_key, "tag")) or 0
    if tag <= 0 then
        return
    end
    local tenant_name = redis.call("HGET", candidate_job_key, "tenant") or ""
    local lane = "standard"
    if redis.call("HGET", candidate_job_key, "priority") == "1" then
        lane = "priority"
    end
    local hash = state_key .. ":tenant_tags:" .. lane
    if tonumber(redis.call("HGET", hash, tenant_name)) == tag then
        redis.call("HDEL", hash, tenant_name)
    end
end

local function remove_from_queued(candidate_job_id)
    local candidate_job_key = job_prefix .. model .. ":" .. candidate_job_id
    redis.call("ZREM", priority_key, candidate_job_id)
    redis.call("ZREM", standard_key, candidate_job_id)
    redis.call("ZREM", queued_lease_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "running" then
        release_tenant_tag(candidate_job_id)
        redis.call("DEL", candidate_job_key)
        local index_key = job_prefix .. "index:" .. candidate_job_id
        redis.call("SREM", index_key, model)
        if redis.call("SCARD", index_key) == 0 then
            redis.call("DEL", index_key)
        else
            redis.call("PEXPIRE", index_key, idle_ttl_ms)
        end
    end
end

local function remove_from_running(candidate_job_id)
    local candidate_job_key = job_prefix .. model .. ":" .. candidate_job_id
    redis.call("ZREM", running_key, candidate_job_id)
    redis.call("ZREM", running_expected_key, candidate_job_id)
    local state = redis.call("HGET", candidate_job_key, "state")
    if state ~= "queued" then
        redis.call("DEL", candidate_job_key)
        local index_key = job_prefix .. "index:" .. candidate_job_id
        redis.call("SREM", index_key, model)
        if redis.call("SCARD", index_key) == 0 then
            redis.call("DEL", index_key)
        else
            redis.call("PEXPIRE", index_key, idle_ttl_ms)
        end
    end
end

while true do
    local expired_queued = redis.call("ZRANGEBYSCORE", queued_lease_key, "-inf", now_ms, "LIMIT", 0, reaper_batch_size)
    if #expired_queued == 0 then
        break
    end
    for _, expired_job_id in ipairs(expired_queued) do
        remove_from_queued(expired_job_id)
    end
    if #expired_queued < reaper_batch_size then
        break
    end
end

while true do
    local expired_running = redis.call("ZRANGEBYSCORE", running_key, "-inf", now_ms, "LIMIT", 0, reaper_batch_size)
    if #expired_running == 0 then
        break
    end
    for _, expired_job_id in ipairs(expired_running) do
        remove_from_running(expired_job_id)
    end
    if #expired_running < reaper_batch_size then
        break
    end
end

local priority_depth = redis.call("ZCARD", priority_key)
local standard_depth = redis.call("ZCARD", standard_key)
local running_count = redis.call("ZCARD", running_key)
local state_exists = redis.call("EXISTS", state_key)
if state_exists == 0 and (priority_depth > 0 or standard_depth > 0 or running_count > 0) then
    return { "error", "state_missing" }
end

if state_exists == 1 and detected_state_mode() == "adaptive" then
    ensure_adaptive_fields()
    advance_effective_rpm()
end

local state_values = redis.call(
    "HMGET",
    state_key,
    "request_next_free_ms",
    "token_next_free_ms",
    "day_next_free_ms",
    "mode",
    "rpd",
    "day_count",
    "day_bucket",
    "day_reset_at_ms",
    "adaptive_target_rpm",
    "adaptive_effective_rpm",
    "adaptive_avg_ms_per_token",
    "adaptive_avg_service_tokens",
    "adaptive_cooldown_until_ms",
    "adaptive_window_started_ms",
    "adaptive_window_successes",
    "adaptive_window_constrained_successes",
    "adaptive_window_rate_limits",
    "adaptive_window_slowdowns",
    "adaptive_window_total_tokens",
    "adaptive_window_total_elapsed_ms",
    "adaptive_last_transition_ms",
    "adaptive_last_increase_ms",
    "adaptive_last_decrease_ms",
    "adaptive_last_transition_reason",
    "rate_limit_backoff_level",
    "rate_limit_backoff_until_ms",
    "rate_limit_backoff_last_event_ms",
    "rate_limit_backoff_last_penalty_ms"
)

local request_next_free_ms = tonumber(state_values[1]) or 0
local token_next_free_ms = tonumber(state_values[2]) or 0
local day_next_free_ms = tonumber(state_values[3]) or 0
local state_mode = state_values[4] or ""
local configured_rpd = tonumber(state_values[5]) or 0
local day_count = tonumber(state_values[6]) or 0
if state_exists == 1 then
    if configured_rpd > 0 then
        local day_bucket = tonumber(state_values[7])
        local day_reset_at_ms = tonumber(state_values[8])
        if not day_bucket or not day_reset_at_ms then
            day_bucket = initial_day_bucket()
            day_count = 0
            day_reset_at_ms = initial_day_reset_at_ms()
        end
        day_bucket, day_count, day_reset_at_ms = roll_day_state(
            day_bucket,
            day_count,
            day_reset_at_ms
        )
        day_next_free_ms = 0
        if day_count >= configured_rpd then
            day_next_free_ms = day_reset_at_ms
        end
        redis.call(
            "HSET",
            state_key,
            "day_bucket", day_bucket,
            "day_count", day_count,
            "day_reset_at_ms", day_reset_at_ms,
            "day_next_free_ms", day_next_free_ms
        )
    else
        day_next_free_ms = 0
        redis.call("HSET", state_key, "day_next_free_ms", 0)
    end
end

local rate_limit_backoff_level = nil
local rate_limit_backoff_until_ms = nil
local rate_limit_backoff_last_penalty_ms = nil
if state_exists == 1 and backoff_enabled then
    rate_limit_backoff_level = current_rate_limit_backoff_level(
        tonumber(state_values[25]),
        tonumber(state_values[27])
    )
    rate_limit_backoff_until_ms = tonumber(state_values[26]) or 0
    rate_limit_backoff_last_penalty_ms = tonumber(state_values[28]) or 0
end

return {
    "snapshot",
    now_ms,
    priority_depth,
    standard_depth,
    running_count,
    request_next_free_ms,
    token_next_free_ms,
    day_next_free_ms,
    state_mode,
    configured_rpd,
    day_count,
    state_values[9] or "",
    state_values[10] or "",
    state_values[11] or "",
    state_values[12] or "",
    state_values[8] or "",
    state_values[13] or "",
    state_values[14] or "",
    state_values[15] or "",
    state_values[16] or "",
    state_values[17] or "",
    state_values[18] or "",
    state_values[19] or "",
    state_values[20] or "",
    state_values[21] or "",
    state_values[22] or "",
    state_values[23] or "",
    state_values[24] or "",
    (
        state_exists == 1 and backoff_enabled and rate_limit_backoff_level ~= nil
        and string.format("%.17g", rate_limit_backoff_level)
    ) or "",
    state_exists == 1 and backoff_enabled and rate_limit_backoff_until_ms or "",
    state_exists == 1 and backoff_enabled and rate_limit_backoff_last_penalty_ms or "",
    tonumber(redis.call("GET", state_key .. ":admitted_total")) or 0
}
"""


def _milliseconds(seconds: float) -> int:
    return max(1, int(seconds * 1000))


def _nonnegative_milliseconds(seconds: float) -> int:
    return max(0, int(seconds * 1000))


def _validate_finite_delay(
    value: float | None,
    *,
    field_name: str,
    allow_zero: bool = False,
) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{field_name} must be >= 0")
        return
    if value <= 0:
        raise ValueError(f"{field_name} must be > 0")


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


def _decode_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = _decode_text(value)
    if text == "":
        return None
    return float(text)


def _decode_int(value: Any, *, context: str = "value") -> int:
    decoded = _decode_optional_int(value)
    if decoded is None:
        raise RateLimiterError(f"unexpected empty integer value from Redis for {context}")
    return decoded


@dataclass(slots=True)
class RedisLease:
    backend: RedisBackend
    info: LeaseInfo
    _idle_ttl_ms: int | None = None
    _released: bool = False
    _lost: bool = False
    _heartbeat_task: asyncio.Task[None] | None = None
    _last_heartbeat_success_monotonic: float | None = None
    _complete_task: asyncio.Task[bool] | None = None
    _complete_task_observed: bool = False
    _release_task: asyncio.Task[bool] | None = None
    _release_task_observed: bool = False
    _release_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _stop_heartbeat: asyncio.Event = field(default_factory=asyncio.Event)
    _started_monotonic: float = field(default_factory=time.monotonic)
    _heartbeat_accepts_idle_ttl_ms: bool | None = None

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
        self._last_heartbeat_success_monotonic = time.monotonic()
        self._heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(),
            name=f"essential-rate-limiter-heartbeat-{self.info.job_id}",
        )

    def _backend_heartbeat_accepts_idle_ttl_ms(self) -> bool:
        if self._heartbeat_accepts_idle_ttl_ms is None:
            parameters = inspect.signature(self.backend.heartbeat).parameters
            self._heartbeat_accepts_idle_ttl_ms = "idle_ttl_ms" in parameters
        return self._heartbeat_accepts_idle_ttl_ms

    def _heartbeat_wait_seconds(self, consecutive_failures: int) -> float:
        interval_seconds = self.backend.settings.heartbeat_interval_seconds
        if consecutive_failures <= 0:
            return interval_seconds
        last_success = self._last_heartbeat_success_monotonic
        if last_success is None:
            return interval_seconds
        elapsed_since_success = max(0.0, time.monotonic() - last_success)
        remaining_lease_seconds = max(
            0.0,
            self.backend.settings.running_lease_seconds - elapsed_since_success,
        )
        return max(
            interval_seconds / 2,
            min(interval_seconds * 2, remaining_lease_seconds / 2),
        )

    def _heartbeat_lease_expired(self) -> bool:
        last_success = self._last_heartbeat_success_monotonic
        if last_success is None:
            return False
        elapsed_since_success = max(0.0, time.monotonic() - last_success)
        return elapsed_since_success >= self.backend.settings.running_lease_seconds

    async def _heartbeat_loop(self) -> None:
        try:
            consecutive_failures = 0
            while not self._stop_heartbeat.is_set():
                try:
                    await asyncio.wait_for(
                        self._stop_heartbeat.wait(),
                        timeout=self._heartbeat_wait_seconds(consecutive_failures),
                    )
                    break
                except asyncio.TimeoutError:
                    pass

                try:
                    if self._backend_heartbeat_accepts_idle_ttl_ms():
                        renewed = await self.backend.heartbeat(
                            self.info.job_id,
                            model=self.info.model,
                            idle_ttl_ms=self._idle_ttl_ms,
                        )
                    else:
                        renewed = await self.backend.heartbeat(
                            self.info.job_id,
                            model=self.info.model,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if self._stop_heartbeat.is_set() or self._released:
                        return
                    consecutive_failures += 1
                    if self._heartbeat_lease_expired():
                        self._lost = True
                        LOGGER.warning(
                            "lost running lease after heartbeat failures",
                            extra={"job_id": self.info.job_id},
                            exc_info=True,
                        )
                        return
                    LOGGER.warning(
                        "heartbeat failed",
                        extra={"job_id": self.info.job_id},
                        exc_info=True,
                    )
                    continue

                consecutive_failures = 0
                self._last_heartbeat_success_monotonic = time.monotonic()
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

    def _feedback_with_elapsed(
        self,
        feedback: CompletionFeedback | None,
    ) -> CompletionFeedback:
        if feedback is not None and feedback.elapsed_seconds is not None:
            return feedback
        elapsed_seconds = max(0.0, time.monotonic() - self._started_monotonic)
        if feedback is None:
            return CompletionFeedback(elapsed_seconds=elapsed_seconds)
        return CompletionFeedback(
            status=feedback.status,
            output_tokens=feedback.output_tokens,
            total_tokens=feedback.total_tokens,
            elapsed_seconds=elapsed_seconds,
            rate_limit_retry_after_seconds=feedback.rate_limit_retry_after_seconds,
            error_classification=feedback.error_classification,
        )

    async def _complete_once(self, feedback: CompletionFeedback | None) -> bool:
        complete_method = getattr(self.backend, "complete", None)
        if complete_method is None:
            completed = await self.backend.release(self.info.job_id, model=self.info.model)
        else:
            completed = await complete_method(
                self.info.job_id,
                model=self.info.model,
                feedback=self._feedback_with_elapsed(feedback),
            )
        if not completed:
            self._lost = True
            self._released = True
            raise self._lease_lost_error()

        self._released = True
        return True

    async def _cleanup_complete_with_retries(
        self,
        feedback: CompletionFeedback | None,
    ) -> bool:
        last_error: Exception | None = None
        for delay_seconds in (0.0, *self._cleanup_retry_delays()):
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            try:
                return await self._complete_once(feedback)
            except LeaseLostError:
                raise
            except Exception as exc:
                last_error = exc
                continue

        if last_error is None:
            raise RateLimiterError("cleanup completion failed without an exception")
        raise last_error

    async def _cleanup_release_with_retries(self) -> bool:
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

    def _track_complete_task(self, complete_task: asyncio.Task[bool]) -> asyncio.Task[bool]:
        self._complete_task = complete_task
        self._complete_task_observed = False

        def _clear_complete_task(completed_task: asyncio.Task[bool]) -> None:
            if self._complete_task is completed_task:
                self._complete_task = None
                self._complete_task_observed = False

        complete_task.add_done_callback(_clear_complete_task)
        return complete_task

    def _observe_complete_task_after_cancellation(
        self,
        complete_task: asyncio.Task[bool],
    ) -> None:
        if self._complete_task_observed:
            return
        self._complete_task_observed = True
        _observe_background_task(
            complete_task,
            failure_message="lease completion failed after caller cancellation",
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

    async def complete(self, feedback: CompletionFeedback | None = None) -> bool:
        async with self._release_lock:
            if self._released:
                return False

            complete_task = self._complete_task
            if complete_task is not None and complete_task.done():
                self._complete_task = None
                self._complete_task_observed = False
                complete_task = None

            if self._lost:
                self._released = True
                await self._stop_heartbeat_task()
                raise self._lease_lost_error()

            if complete_task is None:
                await self._stop_heartbeat_task()
                complete_task = self._track_complete_task(
                    asyncio.create_task(
                        self._complete_once(feedback),
                        name=f"essential-rate-limiter-complete-{self.info.job_id}",
                    )
                )

            try:
                return await asyncio.shield(complete_task)
            except asyncio.CancelledError:
                if complete_task.done() and complete_task.cancelled():
                    self._complete_task = None
                    self._complete_task_observed = False
                    if not self._released and not self._lost:
                        self.start_heartbeat()
                else:
                    self._observe_complete_task_after_cancellation(complete_task)
                raise
            except BaseException:
                if not self._released and not self._lost:
                    self.start_heartbeat()
                raise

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

    async def cleanup_complete(self, feedback: CompletionFeedback | None = None) -> bool:
        async with self._release_lock:
            if self._released:
                return False
            if self._lost:
                self._released = True
                await self._stop_heartbeat_task()
                raise self._lease_lost_error()

            await self._stop_heartbeat_task()
            complete_task = self._complete_task
            if complete_task is not None and complete_task.done():
                self._complete_task = None
                self._complete_task_observed = False
                complete_task = None

            if complete_task is None:
                complete_task = self._track_complete_task(
                    asyncio.create_task(
                        self._cleanup_complete_with_retries(feedback),
                        name=f"essential-rate-limiter-cleanup-complete-{self.info.job_id}",
                    )
                )

            try:
                return await asyncio.shield(complete_task)
            except asyncio.CancelledError:
                self._observe_complete_task_after_cancellation(complete_task)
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
            release_task = self._release_task
            if release_task is not None and release_task.done():
                self._release_task = None
                self._release_task_observed = False
                release_task = None

            if release_task is None:
                release_task = self._track_release_task(
                    asyncio.create_task(
                        self._cleanup_release_with_retries(),
                        name=f"essential-rate-limiter-cleanup-release-{self.info.job_id}",
                    )
                )

            try:
                return await asyncio.shield(release_task)
            except asyncio.CancelledError:
                self._observe_release_task_after_cancellation(release_task)
                raise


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
        self._adaptive_acquire_script = self._client.register_script(ADAPTIVE_ACQUIRE_LUA)
        self._adaptive_estimate_script = self._client.register_script(ADAPTIVE_ESTIMATE_LUA)
        self._cancel_script = self._client.register_script(CANCEL_LUA)
        self._release_script = self._client.register_script(RELEASE_LUA)
        self._complete_script = self._client.register_script(COMPLETE_LUA)
        self._heartbeat_script = self._client.register_script(HEARTBEAT_LUA)
        self._cleanup_script = self._client.register_script(CLEANUP_LUA)
        self._snapshot_script = self._client.register_script(SNAPSHOT_LUA)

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
        normalized_url = _normalize_redis_url(url)
        client = cast(Redis, client_factory(normalized_url, decode_responses=True, **kwargs))
        return cls(client, settings=settings, owns_client=True)

    def _model_digest(self, model: str) -> str:
        return hashlib.blake2b(model.encode("utf-8"), digest_size=12).hexdigest()

    def _model_key_base(self, model: str) -> str:
        digest = self._model_digest(model)
        return f"{self.settings.namespace}:model:{{{digest}}}"

    def _keys(self, model: str) -> tuple[str, str, str, str, str]:
        base = self._model_key_base(model)
        return (
            f"{base}:state",
            f"{base}:queue:priority",
            f"{base}:queue:standard",
            f"{base}:queue_lease",
            f"{base}:running",
        )

    def _running_expected_key(self, model: str) -> str:
        return f"{self._model_key_base(model)}:running_expected"

    def _adaptive_policy(self) -> AdaptivePolicySettings:
        return self.settings.adaptive_policy

    def _rate_limit_backoff(self) -> RateLimitBackoffSettings:
        return self.settings.rate_limit_backoff

    def _rate_limit_backoff_signature(self) -> str:
        return self._rate_limit_backoff().config_signature

    def _adaptive_config_signature(self) -> str:
        return "|".join(
            [
                self._adaptive_policy().config_signature,
                self._rate_limit_backoff_signature(),
            ]
        )

    def _config_signature(self, limits: ModelLimits) -> str:
        if limits.is_adaptive:
            return self._adaptive_config_signature()
        return "|".join([limits.config_signature, self._rate_limit_backoff_signature()])

    def _adaptive_policy_args(self) -> list[str]:
        policy = self._adaptive_policy()
        return [
            format(policy.initial_rpm, ".17g"),
            format(policy.min_rpm, ".17g"),
            format(policy.max_rpm, ".17g"),
            format(policy.default_ms_per_token, ".17g"),
            format(policy.default_service_tokens, ".17g"),
            str(_milliseconds(policy.min_service_seconds)),
            str(_milliseconds(policy.cooldown_after_rate_limit_seconds)),
            str(_milliseconds(policy.increase_interval_seconds)),
            format(policy.increase_factor_per_window, ".17g"),
            str(policy.min_successes_per_window),
            str(policy.min_window_tokens),
            format(policy.slowdown_tolerance, ".17g"),
            format(policy.slowdown_decrease_factor, ".17g"),
            format(policy.rate_limit_decrease_factor, ".17g"),
            str(_milliseconds(policy.min_decrease_interval_seconds)),
            format(policy.fast_ms_per_token_ewma_weight, ".17g"),
            format(policy.slow_ms_per_token_ewma_weight, ".17g"),
            format(policy.max_upward_step_fraction_per_interval, ".17g"),
            format(policy.min_upward_step_rpm, ".17g"),
        ]

    def _rate_limit_backoff_args(self) -> list[str]:
        backoff = self._rate_limit_backoff()
        return [
            "1" if backoff.enabled else "0",
            str(_milliseconds(backoff.base_seconds)),
            str(_milliseconds(backoff.max_seconds)),
            format(backoff.multiplier, ".17g"),
            str(_milliseconds(backoff.decay_step_seconds)),
            str(_nonnegative_milliseconds(backoff.min_increase_interval_seconds)),
        ]

    def _acquire_args(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        retry_to_front: bool,
        busy_threshold_seconds: float,
        job_id: str,
        tenant: str | None = None,
    ) -> tuple[list[str], list[str]]:
        return (
            list(self._keys(model)),
            [
                self._job_prefix,
                model,
                job_id,
                str(estimated_tokens),
                "1" if priority else "0",
                "1" if retry_to_front else "0",
                self._config_signature(limits),
                "" if limits.rpm is None else format(limits.rpm, ".17g"),
                "" if limits.tpm is None else format(limits.tpm, ".17g"),
                "" if limits.rpd is None else str(limits.rpd),
                str(_milliseconds(limits.idle_ttl_seconds)),
                str(_milliseconds(self.settings.queued_lease_seconds)),
                str(_milliseconds(self.settings.running_lease_seconds)),
                str(_nonnegative_milliseconds(busy_threshold_seconds)),
                str(_milliseconds(self.settings.min_poll_seconds)),
                str(_milliseconds(self.settings.max_poll_seconds)),
                str(self.settings.reaper_batch_size),
                *self._rate_limit_backoff_args(),
                tenant or "",
            ],
        )

    def _adaptive_acquire_args(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        retry_to_front: bool,
        busy_threshold_seconds: float,
        job_id: str,
        tenant: str | None = None,
    ) -> tuple[list[str], list[str]]:
        return (
            [*self._keys(model), self._running_expected_key(model)],
            [
                self._job_prefix,
                model,
                job_id,
                str(estimated_tokens),
                "1" if priority else "0",
                "1" if retry_to_front else "0",
                self._adaptive_config_signature(),
                str(_milliseconds(limits.idle_ttl_seconds)),
                str(_milliseconds(self.settings.queued_lease_seconds)),
                str(_milliseconds(self.settings.running_lease_seconds)),
                str(_nonnegative_milliseconds(busy_threshold_seconds)),
                str(_milliseconds(self.settings.min_poll_seconds)),
                str(_milliseconds(self.settings.max_poll_seconds)),
                str(self.settings.reaper_batch_size),
                *self._adaptive_policy_args(),
                *self._rate_limit_backoff_args(),
                tenant or "",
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
        tenant: str | None = None,
    ) -> tuple[list[str], list[str]]:
        return (
            list(self._keys(model)),
            [
                self._job_prefix,
                model,
                str(estimated_tokens),
                "1" if priority else "0",
                self._config_signature(limits),
                "" if limits.rpm is None else format(limits.rpm, ".17g"),
                "" if limits.tpm is None else format(limits.tpm, ".17g"),
                "" if limits.rpd is None else str(limits.rpd),
                str(_nonnegative_milliseconds(busy_threshold_seconds)),
                tenant or "",
            ],
        )

    def _adaptive_estimate_args(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float,
        tenant: str | None = None,
    ) -> tuple[list[str], list[str]]:
        return (
            [*self._keys(model), self._running_expected_key(model)],
            [
                self._job_prefix,
                model,
                str(estimated_tokens),
                "1" if priority else "0",
                self._adaptive_config_signature(),
                str(_nonnegative_milliseconds(busy_threshold_seconds)),
                *self._adaptive_policy_args(),
                tenant or "",
            ],
        )

    def _complete_args(
        self,
        *,
        job_id: str,
        model: str,
        feedback: CompletionFeedback | None,
    ) -> list[str]:
        effective_feedback = feedback or CompletionFeedback()
        policy = self._adaptive_policy()
        elapsed_seconds = (
            0.0
            if effective_feedback.elapsed_seconds is None
            else effective_feedback.elapsed_seconds
        )
        output_tokens = (
            ""
            if effective_feedback.output_tokens is None
            else str(effective_feedback.output_tokens)
        )
        total_tokens = (
            "" if effective_feedback.total_tokens is None else str(effective_feedback.total_tokens)
        )
        rate_limit_retry_after_seconds = (
            0.0
            if effective_feedback.rate_limit_retry_after_seconds is None
            else effective_feedback.rate_limit_retry_after_seconds
        )
        error_classification = (
            ""
            if effective_feedback.error_classification is None
            else effective_feedback.error_classification.value
        )
        return [
            self._job_prefix,
            job_id,
            model,
            effective_feedback.status.value,
            output_tokens,
            total_tokens,
            str(_nonnegative_milliseconds(max(0.0, elapsed_seconds))),
            error_classification,
            format(policy.min_rpm, ".17g"),
            format(policy.max_rpm, ".17g"),
            str(_milliseconds(policy.cooldown_after_rate_limit_seconds)),
            str(_nonnegative_milliseconds(max(0.0, rate_limit_retry_after_seconds))),
            str(_milliseconds(policy.increase_interval_seconds)),
            format(policy.increase_factor_per_window, ".17g"),
            str(policy.min_successes_per_window),
            str(policy.min_window_tokens),
            format(policy.slowdown_tolerance, ".17g"),
            format(policy.slowdown_decrease_factor, ".17g"),
            format(policy.rate_limit_decrease_factor, ".17g"),
            str(_milliseconds(policy.min_decrease_interval_seconds)),
            format(policy.fast_ms_per_token_ewma_weight, ".17g"),
            format(policy.slow_ms_per_token_ewma_weight, ".17g"),
            format(policy.max_upward_step_fraction_per_interval, ".17g"),
            format(policy.min_upward_step_rpm, ".17g"),
            *self._rate_limit_backoff_args(),
        ]

    async def _acquire_once(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        retry_to_front: bool,
        busy_threshold_seconds: float,
        job_id: str,
        tenant: str | None = None,
    ) -> list[Any]:
        if limits.is_adaptive:
            keys, args = self._adaptive_acquire_args(
                model=model,
                limits=limits,
                estimated_tokens=estimated_tokens,
                priority=priority,
                retry_to_front=retry_to_front,
                busy_threshold_seconds=busy_threshold_seconds,
                job_id=job_id,
                tenant=tenant,
            )
            script = self._adaptive_acquire_script
        else:
            keys, args = self._acquire_args(
                model=model,
                limits=limits,
                estimated_tokens=estimated_tokens,
                priority=priority,
                retry_to_front=retry_to_front,
                busy_threshold_seconds=busy_threshold_seconds,
                job_id=job_id,
                tenant=tenant,
            )
            script = self._acquire_script
        return self._require_list(await script(keys=keys, args=args, client=self._client))

    async def _estimate_once(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float,
        tenant: str | None = None,
    ) -> list[Any]:
        if limits.is_adaptive:
            keys, args = self._adaptive_estimate_args(
                model=model,
                limits=limits,
                estimated_tokens=estimated_tokens,
                priority=priority,
                busy_threshold_seconds=busy_threshold_seconds,
                tenant=tenant,
            )
            script = self._adaptive_estimate_script
        else:
            keys, args = self._estimate_args(
                model=model,
                limits=limits,
                estimated_tokens=estimated_tokens,
                priority=priority,
                busy_threshold_seconds=busy_threshold_seconds,
                tenant=tenant,
            )
            script = self._estimate_script
        return self._require_list(await script(keys=keys, args=args, client=self._client))

    def _estimate_from_payload(self, payload: list[Any]) -> QueueEstimate:
        return QueueEstimate(
            eta_seconds=_decode_int(payload[1], context="estimate eta_ms") / 1000,
            queue_position=_decode_optional_int(payload[2]),
            priority_depth=_decode_int(payload[3], context="estimate priority_depth"),
            standard_depth=_decode_int(payload[4], context="estimate standard_depth"),
        )

    def _snapshot_from_estimate_payload(
        self,
        *,
        model: str,
        payload: list[Any],
    ) -> ModelSnapshot:
        now_ms = float(_decode_int(payload[9], context="estimate snapshot now_ms"))
        return ModelSnapshot(
            admitted_total=_decode_int(payload[10], context="snapshot admitted_total"),
            model=model,
            priority_depth=_decode_int(payload[3], context="estimate snapshot priority_depth"),
            standard_depth=_decode_int(payload[4], context="estimate snapshot standard_depth"),
            running_count=_decode_int(payload[5], context="estimate snapshot running_count"),
            next_request_free_in_seconds=max(
                0.0,
                (_decode_int(payload[6], context="estimate snapshot request_next_free_ms") - now_ms)
                / 1000,
            ),
            next_token_free_in_seconds=max(
                0.0,
                (_decode_int(payload[7], context="estimate snapshot token_next_free_ms") - now_ms)
                / 1000,
            ),
            next_day_free_in_seconds=max(
                0.0,
                (_decode_int(payload[8], context="estimate snapshot day_next_free_ms") - now_ms)
                / 1000,
            ),
        )

    async def _complete_once(
        self,
        *,
        job_id: str,
        model: str,
        feedback: CompletionFeedback | None,
    ) -> list[Any]:
        return self._require_list(
            await self._complete_script(
                keys=[*self._keys(model), self._running_expected_key(model)],
                args=self._complete_args(job_id=job_id, model=model, feedback=feedback),
                client=self._client,
            )
        )

    async def _snapshot_once(self, *, model: str) -> list[Any]:
        return self._require_list(
            await self._snapshot_script(
                keys=[*self._keys(model), self._running_expected_key(model)],
                args=[
                    self._job_prefix,
                    str(self.settings.reaper_batch_size),
                    *self._adaptive_policy_args(),
                    *self._rate_limit_backoff_args(),
                    model,
                ],
                client=self._client,
            )
        )

    def _snapshot_from_payload(self, *, model: str, payload: list[Any]) -> ModelSnapshot:
        action = _decode_text(payload[0])
        if action == "error":
            self._raise_script_error(
                code=_decode_text(payload[1]),
                model=model,
                job_id=f"snapshot:{uuid.uuid4().hex}",
            )
        if action != "snapshot":
            raise RateLimiterError(f"unexpected snapshot response: {payload!r}")

        now_ms = float(_decode_int(payload[1], context="snapshot now_ms"))
        priority_depth = _decode_int(payload[2], context="snapshot priority_depth")
        standard_depth = _decode_int(payload[3], context="snapshot standard_depth")
        running_count = _decode_int(payload[4], context="snapshot running_count")
        request_next_free_ms = float(
            _decode_int(payload[5], context="snapshot request_next_free_ms")
        )
        token_next_free_ms = float(_decode_int(payload[6], context="snapshot token_next_free_ms"))
        day_next_free_ms = float(_decode_int(payload[7], context="snapshot day_next_free_ms"))
        state = self._state_from_snapshot_payload(payload)
        adaptive_cooldown_remaining_seconds = None
        adaptive_cooldown_until_ms = state.get("adaptive_cooldown_until_ms")
        if adaptive_cooldown_until_ms is not None:
            adaptive_cooldown_remaining_seconds = max(
                0.0,
                (float(adaptive_cooldown_until_ms) - now_ms) / 1000,
            )
        rate_limit_backoff_remaining_seconds = None
        rate_limit_backoff_until_ms = state.get("rate_limit_backoff_until_ms")
        if rate_limit_backoff_until_ms is not None:
            rate_limit_backoff_remaining_seconds = max(
                0.0,
                (float(rate_limit_backoff_until_ms) - now_ms) / 1000,
            )
        return ModelSnapshot(
            admitted_total=_decode_int(payload[31], context="snapshot admitted_total"),
            model=model,
            priority_depth=priority_depth,
            standard_depth=standard_depth,
            running_count=running_count,
            next_request_free_in_seconds=max(0.0, (request_next_free_ms - now_ms) / 1000),
            next_token_free_in_seconds=max(0.0, (token_next_free_ms - now_ms) / 1000),
            next_day_free_in_seconds=max(0.0, (day_next_free_ms - now_ms) / 1000),
            adaptive_target_rpm=state.get("adaptive_target_rpm"),
            adaptive_effective_rpm=state.get("adaptive_effective_rpm"),
            adaptive_cooldown_remaining_seconds=adaptive_cooldown_remaining_seconds,
            adaptive_window_successes=state.get("adaptive_window_successes"),
            adaptive_window_constrained_successes=state.get(
                "adaptive_window_constrained_successes"
            ),
            adaptive_window_rate_limits=state.get("adaptive_window_rate_limits"),
            adaptive_window_slowdowns=state.get("adaptive_window_slowdowns"),
            adaptive_last_transition_reason=state.get("adaptive_last_transition_reason"),
            rate_limit_backoff_remaining_seconds=rate_limit_backoff_remaining_seconds,
            rate_limit_backoff_level=state.get("rate_limit_backoff_level"),
            rate_limit_backoff_last_penalty_seconds=(
                None
                if state.get("rate_limit_backoff_last_penalty_ms") is None
                else float(state["rate_limit_backoff_last_penalty_ms"]) / 1000
            ),
        )

    def _snapshot_from_cleanup_payload(self, *, model: str, payload: list[Any]) -> ModelSnapshot:
        action = _decode_text(payload[0])
        if action == "error":
            self._raise_script_error(
                code=_decode_text(payload[1]),
                model=model,
                job_id=f"cleanup:{uuid.uuid4().hex}",
            )
        if action != "cleanup_snapshot":
            raise RateLimiterError(f"unexpected cleanup response: {payload!r}")

        now_ms = float(_decode_int(payload[3], context="cleanup snapshot now_ms"))
        priority_depth = _decode_int(payload[4], context="cleanup snapshot priority_depth")
        standard_depth = _decode_int(payload[5], context="cleanup snapshot standard_depth")
        running_count = _decode_int(payload[6], context="cleanup snapshot running_count")
        request_next_free_ms = float(
            _decode_int(payload[7], context="cleanup snapshot request_next_free_ms")
        )
        token_next_free_ms = float(
            _decode_int(payload[8], context="cleanup snapshot token_next_free_ms")
        )
        day_next_free_ms = float(
            _decode_int(payload[9], context="cleanup snapshot day_next_free_ms")
        )
        return ModelSnapshot(
            admitted_total=_decode_int(payload[10], context="snapshot admitted_total"),
            model=model,
            priority_depth=priority_depth,
            standard_depth=standard_depth,
            running_count=running_count,
            next_request_free_in_seconds=max(0.0, (request_next_free_ms - now_ms) / 1000),
            next_token_free_in_seconds=max(0.0, (token_next_free_ms - now_ms) / 1000),
            next_day_free_in_seconds=max(0.0, (day_next_free_ms - now_ms) / 1000),
        )

    def _state_from_snapshot_payload(self, payload: list[Any]) -> dict[str, Any]:
        now_ms = float(_decode_int(payload[1], context="snapshot state now_ms"))
        day_reset_at_ms = None
        if len(payload) > 15:
            day_reset_at_ms = _decode_optional_int(payload[15])
        elif len(payload) > 14:
            day_reset_at_ms = _decode_optional_int(payload[14])
        day_reset_in_seconds = None
        if day_reset_at_ms is not None:
            day_reset_in_seconds = max(0.0, (day_reset_at_ms - now_ms) / 1000)
        adaptive_target_rpm = None
        adaptive_effective_rpm = None
        adaptive_avg_ms_per_token = None
        adaptive_avg_service_tokens = None
        adaptive_cooldown_until_ms = None
        adaptive_window_started_ms = None
        adaptive_window_successes = None
        adaptive_window_constrained_successes = None
        adaptive_window_rate_limits = None
        adaptive_window_slowdowns = None
        adaptive_window_total_tokens = None
        adaptive_window_total_elapsed_ms = None
        adaptive_last_transition_ms = None
        adaptive_last_increase_ms = None
        adaptive_last_decrease_ms = None
        adaptive_last_transition_reason = None
        rate_limit_backoff_level = None
        rate_limit_backoff_until_ms = None
        rate_limit_backoff_last_penalty_ms = None

        if len(payload) > 27:
            adaptive_target_rpm = _decode_optional_float(payload[11])
            adaptive_effective_rpm = _decode_optional_float(payload[12])
            adaptive_avg_ms_per_token = _decode_optional_float(payload[13])
            adaptive_avg_service_tokens = _decode_optional_float(payload[14])
            adaptive_cooldown_until_ms = _decode_optional_int(payload[16])
            adaptive_window_started_ms = _decode_optional_int(payload[17])
            adaptive_window_successes = _decode_optional_int(payload[18])
            adaptive_window_constrained_successes = _decode_optional_int(payload[19])
            adaptive_window_rate_limits = _decode_optional_int(payload[20])
            adaptive_window_slowdowns = _decode_optional_int(payload[21])
            adaptive_window_total_tokens = _decode_optional_int(payload[22])
            adaptive_window_total_elapsed_ms = _decode_optional_int(payload[23])
            adaptive_last_transition_ms = _decode_optional_int(payload[24])
            adaptive_last_increase_ms = _decode_optional_int(payload[25])
            adaptive_last_decrease_ms = _decode_optional_int(payload[26])
            adaptive_last_transition_reason_text = _decode_text(payload[27])
            adaptive_last_transition_reason = (
                None
                if adaptive_last_transition_reason_text == ""
                else adaptive_last_transition_reason_text
            )
            if len(payload) > 30:
                rate_limit_backoff_level = _decode_optional_float(payload[28])
                rate_limit_backoff_until_ms = _decode_optional_int(payload[29])
                rate_limit_backoff_last_penalty_ms = _decode_optional_int(payload[30])
        else:
            adaptive_effective_rpm = _decode_optional_float(payload[11])
            adaptive_target_rpm = adaptive_effective_rpm
            adaptive_avg_ms_per_token = _decode_optional_float(payload[12])
            adaptive_avg_service_tokens = _decode_optional_float(payload[13])
        return {
            "mode": _decode_text(payload[8]),
            "rpd": _decode_optional_int(payload[9]),
            "day_count": _decode_optional_int(payload[10]),
            "adaptive_rpm": adaptive_effective_rpm,
            "adaptive_target_rpm": adaptive_target_rpm,
            "adaptive_effective_rpm": adaptive_effective_rpm,
            "adaptive_avg_ms_per_token": adaptive_avg_ms_per_token,
            "adaptive_avg_service_tokens": adaptive_avg_service_tokens,
            "adaptive_cooldown_until_ms": adaptive_cooldown_until_ms,
            "adaptive_window_started_ms": adaptive_window_started_ms,
            "adaptive_window_successes": adaptive_window_successes,
            "adaptive_window_constrained_successes": adaptive_window_constrained_successes,
            "adaptive_window_rate_limits": adaptive_window_rate_limits,
            "adaptive_window_slowdowns": adaptive_window_slowdowns,
            "adaptive_window_total_tokens": adaptive_window_total_tokens,
            "adaptive_window_total_elapsed_ms": adaptive_window_total_elapsed_ms,
            "adaptive_last_transition_ms": adaptive_last_transition_ms,
            "adaptive_last_increase_ms": adaptive_last_increase_ms,
            "adaptive_last_decrease_ms": adaptive_last_decrease_ms,
            "adaptive_last_transition_reason": adaptive_last_transition_reason,
            "rate_limit_backoff_level": rate_limit_backoff_level,
            "rate_limit_backoff_until_ms": rate_limit_backoff_until_ms,
            "rate_limit_backoff_last_penalty_ms": rate_limit_backoff_last_penalty_ms,
            "day_reset_in_seconds": day_reset_in_seconds,
        }

    def _approximate_fixed_queue_eta(
        self,
        *,
        limits: ModelLimits,
        estimated_tokens: int,
        queue_ahead: int,
        snapshot: ModelSnapshot,
        state: dict[str, Any],
    ) -> float:
        request_at_seconds = snapshot.next_request_free_in_seconds
        token_at_seconds = snapshot.next_token_free_in_seconds
        request_interval_seconds = 0.0 if limits.rpm is None else 60.0 / limits.rpm
        token_interval_seconds = (
            0.0 if limits.tpm is None else (estimated_tokens * 60.0) / limits.tpm
        )

        if limits.rpd is None:
            caller_start_seconds = max(
                0.0,
                request_at_seconds,
                token_at_seconds,
            )
            per_job_wait_seconds = max(request_interval_seconds, token_interval_seconds)
            return caller_start_seconds + (queue_ahead * per_job_wait_seconds)

        daily_limit = limits.rpd
        day_count = max(0, int(state.get("day_count") or 0))
        day_reset_in_seconds = float(state.get("day_reset_in_seconds") or 0.0)
        day_interval_seconds = 86_400.0

        def apply_day_limit(
            start_seconds: float,
            current_day_count: int,
            current_day_reset_in_seconds: float,
        ) -> tuple[float, int, float]:
            while (
                current_day_reset_in_seconds > 0.0 and start_seconds >= current_day_reset_in_seconds
            ):
                current_day_count = 0
                current_day_reset_in_seconds += day_interval_seconds

            if current_day_count >= daily_limit:
                start_seconds = max(start_seconds, current_day_reset_in_seconds)
                while start_seconds >= current_day_reset_in_seconds:
                    current_day_count = 0
                    current_day_reset_in_seconds += day_interval_seconds

            return start_seconds, current_day_count, current_day_reset_in_seconds

        for _ in range(queue_ahead):
            start_seconds = max(0.0, request_at_seconds, token_at_seconds)
            start_seconds, day_count, day_reset_in_seconds = apply_day_limit(
                start_seconds,
                day_count,
                day_reset_in_seconds,
            )
            request_at_seconds = (
                start_seconds
                if request_interval_seconds == 0.0
                else start_seconds + request_interval_seconds
            )
            token_at_seconds = (
                start_seconds
                if token_interval_seconds == 0.0
                else start_seconds + token_interval_seconds
            )
            day_count += 1

        caller_start_seconds = max(0.0, request_at_seconds, token_at_seconds)
        caller_start_seconds, _, _ = apply_day_limit(
            caller_start_seconds,
            day_count,
            day_reset_in_seconds,
        )
        return caller_start_seconds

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

    def _approximate_queue_estimate(
        self,
        *,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        retry_to_front: bool,
        snapshot: ModelSnapshot,
        state: dict[str, Any],
    ) -> QueueEstimate:
        priority_depth = snapshot.priority_depth
        standard_depth = snapshot.standard_depth
        if priority:
            queue_position = 1 if retry_to_front else priority_depth + 1
        else:
            queue_position = (
                priority_depth + 1 if retry_to_front else priority_depth + standard_depth + 1
            )

        queue_ahead = max(0, queue_position - 1)

        if limits.is_adaptive:
            policy = self._adaptive_policy()
            base_wait_seconds = max(
                snapshot.next_request_free_in_seconds,
                snapshot.next_token_free_in_seconds,
                snapshot.next_day_free_in_seconds,
            )
            adaptive_rpm = float(
                state.get("adaptive_effective_rpm")
                or state.get("adaptive_rpm")
                or policy.initial_rpm
            )
            adaptive_rpm = max(policy.min_rpm, min(policy.max_rpm, adaptive_rpm))
            avg_ms_per_token = float(
                state.get("adaptive_avg_ms_per_token") or policy.default_ms_per_token
            )
            avg_service_tokens = float(
                state.get("adaptive_avg_service_tokens") or policy.default_service_tokens
            )
            avg_job_duration_seconds = max(
                policy.min_service_seconds,
                (avg_ms_per_token * avg_service_tokens) / 1000,
            )
            slot_limit = max(1, math.ceil((adaptive_rpm * avg_job_duration_seconds) / 60.0))
            request_interval_seconds = 60.0 / adaptive_rpm
            slot_interval_seconds = avg_job_duration_seconds / slot_limit
            base_wait_seconds = max(
                base_wait_seconds,
                0.0 if snapshot.running_count < slot_limit else slot_interval_seconds,
            )
            per_job_wait_seconds = max(request_interval_seconds, slot_interval_seconds)
            eta_seconds = max(
                0.0,
                base_wait_seconds + (queue_ahead * per_job_wait_seconds),
            )
        else:
            eta_seconds = self._approximate_fixed_queue_eta(
                limits=limits,
                estimated_tokens=estimated_tokens,
                queue_ahead=queue_ahead,
                snapshot=snapshot,
                state=state,
            )
        return QueueEstimate(
            eta_seconds=eta_seconds,
            queue_position=queue_position,
            priority_depth=priority_depth,
            standard_depth=standard_depth,
        )

    async def acquire(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        retry_to_front: bool = False,
        busy_threshold_seconds: float | None,
        timeout: float | None,
        job_id: str | None,
        on_wait: Callable[[QueueEstimate], None] | None = None,
        tenant: str | None = None,
    ) -> RedisLease:
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be > 0")
        self._validate_limits(limits=limits)
        _validate_finite_delay(timeout, field_name="timeout", allow_zero=True)

        effective_job_id = job_id or uuid.uuid4().hex
        busy_threshold = (
            self.settings.busy_threshold_seconds
            if busy_threshold_seconds is None
            else busy_threshold_seconds
        )
        _validate_finite_delay(
            busy_threshold,
            field_name="busy_threshold_seconds",
            allow_zero=True,
        )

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
                    retry_to_front=retry_to_front,
                    busy_threshold_seconds=busy_threshold,
                    job_id=effective_job_id,
                    tenant=tenant,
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
                        priority=(QueuePriority.PRIORITY if priority else QueuePriority.STANDARD),
                        waited_seconds=_decode_int(payload[1], context="acquire waited_ms") / 1000,
                    ),
                    _idle_ttl_ms=_decode_int(payload[4], context="acquire idle_ttl_ms"),
                )
                lease.start_heartbeat()
                return lease
            if action == "wait":
                if on_wait is not None:
                    estimate = QueueEstimate(
                        eta_seconds=_decode_int(payload[2], context="wait eta_ms") / 1000,
                        queue_position=_decode_optional_int(payload[3]),
                        priority_depth=_decode_int(payload[4], context="wait priority_depth"),
                        standard_depth=_decode_int(payload[5], context="wait standard_depth"),
                    )
                    try:
                        on_wait(estimate)
                    except Exception as exc:
                        LOGGER.warning(
                            "queue_wait_callback_failed", extra={"error_type": type(exc).__name__}
                        )
                sleep_seconds = _decode_int(payload[1], context="acquire sleep_ms") / 1000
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
                    eta_seconds=_decode_int(payload[1], context="busy eta_ms") / 1000,
                    queue_position=_decode_optional_int(payload[2]),
                )
            if action == "error":
                self._raise_script_error(
                    code=_decode_text(payload[1]),
                    model=model,
                    job_id=effective_job_id,
                )
            raise RateLimiterError(f"unexpected acquire response: {payload!r}")

    async def _cancel_for_model(self, *, job_id: str, model: str) -> list[Any]:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        return self._require_list(
            await self._cancel_script(
                keys=[
                    priority_key,
                    standard_key,
                    queued_lease_key,
                    running_key,
                    self._running_expected_key(model),
                    state_key,
                ],
                args=[self._job_prefix, job_id, model],
                client=self._client,
            )
        )

    async def _release_for_model(self, *, job_id: str, model: str) -> list[Any]:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        return self._require_list(
            await self._release_script(
                keys=[priority_key, standard_key, queued_lease_key, running_key,
                      self._running_expected_key(model), state_key],
                args=[self._job_prefix, job_id, model],
                client=self._client,
            )
        )

    async def _complete_for_model(
        self,
        *,
        job_id: str,
        model: str,
        feedback: CompletionFeedback | None,
    ) -> list[Any]:
        return await self._complete_once(job_id=job_id, model=model, feedback=feedback)

    async def _heartbeat_for_model(
        self,
        *,
        job_id: str,
        model: str,
        idle_ttl_ms: int,
    ) -> list[Any]:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        return self._require_list(
            await self._heartbeat_script(
                keys=[
                    state_key,
                    priority_key,
                    standard_key,
                    queued_lease_key,
                    running_key,
                    self._running_expected_key(model),
                ],
                args=[
                    self._job_prefix,
                    job_id,
                    model,
                    str(_milliseconds(self.settings.queued_lease_seconds)),
                    str(_milliseconds(self.settings.running_lease_seconds)),
                    str(idle_ttl_ms),
                ],
                client=self._client,
            )
        )

    async def _resolve_model_name(
        self,
        *,
        job_id: str,
        model: str | None,
        operation: str,
    ) -> str | None:
        if model is not None:
            return model
        try:
            models = await self._find_models_for_job(job_id)
        except Exception as exc:
            raise JobResolutionError(job_id=job_id, operation=operation) from exc
        if not models:
            return None
        if len(models) == 1:
            return models[0]
        raise JobResolutionError(job_id=job_id, operation=operation)

    async def _resolve_model_after_mismatch(
        self,
        *,
        job_id: str,
        provided_model: str,
        operation: str,
    ) -> str:
        try:
            models = await self._find_models_for_job(job_id)
        except Exception as exc:
            raise JobResolutionError(
                job_id=job_id,
                operation=operation,
                provided_model=provided_model,
            ) from exc
        resolved_models = tuple(
            candidate_model for candidate_model in models if candidate_model != provided_model
        )
        if len(resolved_models) != 1:
            raise JobResolutionError(
                job_id=job_id,
                operation=operation,
                provided_model=provided_model,
                resolved_model=resolved_models[0] if len(resolved_models) == 1 else None,
            )
        return resolved_models[0]

    async def cancel(self, *, model: str, job_id: str) -> bool:
        payload = await self._cancel_for_model(job_id=job_id, model=model)
        action = _decode_text(payload[0])
        if action == "cancelled":
            return True
        if action == "missing":
            models = await self._find_models_for_job(job_id)
            fallback_models = tuple(
                candidate_model for candidate_model in models if candidate_model != model
            )
            if len(fallback_models) != 1:
                return False
            model_name = fallback_models[0]
            payload = await self._cancel_for_model(job_id=job_id, model=model_name)
            action = _decode_text(payload[0])
            if action == "cancelled":
                return True
            if action == "missing":
                return False
            return False
        raise RateLimiterError(f"unexpected cancel response: {payload!r}")

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        model_name = await self._resolve_model_name(
            job_id=job_id,
            model=model,
            operation="release",
        )
        if model_name is None:
            return False
        payload = await self._release_for_model(job_id=job_id, model=model_name)
        action = _decode_text(payload[0])
        if action == "released":
            return True
        if action == "missing":
            return False
        if action == "model_mismatch":
            resolved_model_name = await self._resolve_model_after_mismatch(
                job_id=job_id,
                provided_model=model_name,
                operation="release",
            )
            payload = await self._release_for_model(
                job_id=job_id,
                model=resolved_model_name,
            )
            action = _decode_text(payload[0])
            if action == "released":
                return True
            if action in {"missing", "model_mismatch"}:
                raise JobResolutionError(
                    job_id=job_id,
                    operation="release",
                    provided_model=model_name,
                    resolved_model=resolved_model_name,
                )
        raise RateLimiterError(f"unexpected release response: {payload!r}")

    async def complete(
        self,
        job_id: str,
        *,
        model: str | None = None,
        feedback: CompletionFeedback | None = None,
    ) -> bool:
        model_name = await self._resolve_model_name(
            job_id=job_id,
            model=model,
            operation="complete",
        )
        if model_name is None:
            return False
        payload = await self._complete_for_model(
            job_id=job_id,
            model=model_name,
            feedback=feedback,
        )
        action = _decode_text(payload[0])
        if action == "completed":
            return True
        if action == "missing":
            return False
        if action == "model_mismatch":
            resolved_model_name = await self._resolve_model_after_mismatch(
                job_id=job_id,
                provided_model=model_name,
                operation="complete",
            )
            payload = await self._complete_for_model(
                job_id=job_id,
                model=resolved_model_name,
                feedback=feedback,
            )
            action = _decode_text(payload[0])
            if action == "completed":
                return True
            if action in {"missing", "model_mismatch"}:
                raise JobResolutionError(
                    job_id=job_id,
                    operation="complete",
                    provided_model=model_name,
                    resolved_model=resolved_model_name,
                )
        raise RateLimiterError(f"unexpected complete response: {payload!r}")

    async def heartbeat(
        self,
        job_id: str,
        *,
        model: str | None = None,
        idle_ttl_ms: int | None = None,
    ) -> bool:
        model_name = await self._resolve_model_name(
            job_id=job_id,
            model=model,
            operation="heartbeat",
        )
        if model_name is None:
            return False
        effective_idle_ttl_ms = idle_ttl_ms
        if effective_idle_ttl_ms is None:
            effective_idle_ttl_ms = await self._model_idle_ttl_ms(model_name)
        payload = await self._heartbeat_for_model(
            job_id=job_id,
            model=model_name,
            idle_ttl_ms=effective_idle_ttl_ms,
        )
        action = _decode_text(payload[0])
        if action == "renewed":
            return True
        if action == "missing":
            return False
        if action == "model_mismatch":
            resolved_model_name = await self._resolve_model_after_mismatch(
                job_id=job_id,
                provided_model=model_name,
                operation="heartbeat",
            )
            effective_idle_ttl_ms = await self._model_idle_ttl_ms(resolved_model_name)
            payload = await self._heartbeat_for_model(
                job_id=job_id,
                model=resolved_model_name,
                idle_ttl_ms=effective_idle_ttl_ms,
            )
            action = _decode_text(payload[0])
            if action == "renewed":
                return True
            if action in {"missing", "model_mismatch"}:
                raise JobResolutionError(
                    job_id=job_id,
                    operation="heartbeat",
                    provided_model=model_name,
                    resolved_model=resolved_model_name,
                )
        raise RateLimiterError(f"unexpected heartbeat response: {payload!r}")

    async def cleanup_model(self, *, model: str, limits: ModelLimits) -> ModelSnapshot:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        idle_ttl_ms = await self._model_idle_ttl_ms(
            model,
            default_ms=_milliseconds(limits.idle_ttl_seconds),
        )
        payload = self._require_list(
            await self._cleanup_script(
                keys=[
                    state_key,
                    priority_key,
                    standard_key,
                    queued_lease_key,
                    running_key,
                    self._running_expected_key(model),
                ],
                args=[
                    self._job_prefix,
                    str(idle_ttl_ms),
                    str(self.settings.reaper_batch_size),
                    model,
                ],
                client=self._client,
            )
        )
        return self._snapshot_from_cleanup_payload(model=model, payload=payload)

    async def snapshot(self, *, model: str) -> ModelSnapshot:
        return self._snapshot_from_payload(
            model=model,
            payload=await self._snapshot_once(model=model),
        )

    async def stats(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        retry_to_front: bool = False,
        busy_threshold_seconds: float | None = None,
        tenant: str | None = None,
    ) -> tuple[QueueEstimate, ModelSnapshot]:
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
        _validate_finite_delay(
            busy_threshold,
            field_name="busy_threshold_seconds",
            allow_zero=True,
        )

        payload = await self._snapshot_once(model=model)
        snapshot = self._snapshot_from_payload(model=model, payload=payload)
        state = self._state_from_snapshot_payload(payload)
        return (
            self._approximate_queue_estimate(
                limits=limits,
                estimated_tokens=estimated_tokens,
                priority=priority,
                retry_to_front=retry_to_front,
                snapshot=snapshot,
                state=state,
            ),
            snapshot,
        )

    async def estimate(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float | None = None,
        tenant: str | None = None,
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
        _validate_finite_delay(
            busy_threshold,
            field_name="busy_threshold_seconds",
            allow_zero=True,
        )

        payload = await self._estimate_once(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold,
            tenant=tenant,
        )
        action = _decode_text(payload[0])
        if action == "estimate":
            return self._estimate_from_payload(payload)
        if action == "busy":
            return self._estimate_from_payload(payload)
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

    def _job_key(self, *, model: str, job_id: str) -> str:
        return f"{self._job_prefix}{model}:{job_id}"

    def _job_index_key(self, job_id: str) -> str:
        return f"{self._job_prefix}index:{job_id}"

    async def _find_models_for_job(self, job_id: str) -> tuple[str, ...]:
        index_key = self._job_index_key(job_id)
        members = await cast(Any, self._client.smembers(index_key))
        if not members:
            return ()

        active_models: list[str] = []
        stale_models: list[str] = []
        for member in members:
            model = _decode_text(member)
            exists = await cast(
                Any,
                self._client.exists(self._job_key(model=model, job_id=job_id)),
            )
            if exists:
                active_models.append(model)
            else:
                stale_models.append(model)

        if stale_models:
            await cast(Any, self._client.srem(index_key, *stale_models))
            if active_models:
                await cast(
                    Any,
                    self._client.pexpire(
                        index_key,
                        await self._model_idle_ttl_ms(active_models[0]),
                    ),
                )
            else:
                await cast(Any, self._client.delete(index_key))

        active_models.sort()
        return tuple(active_models)

    async def _find_model_for_job(self, job_id: str) -> str | None:
        models = await self._find_models_for_job(job_id)
        if len(models) == 1:
            return models[0]
        return None

    async def _model_idle_ttl_ms(self, model: str, *, default_ms: int | None = None) -> int:
        state_key, priority_key, standard_key, queued_lease_key, running_key = self._keys(model)
        running_expected_key = self._running_expected_key(model)
        pipeline = cast(Any, self._client).pipeline(transaction=False)
        pipeline.hgetall(state_key)
        pipeline.pttl(state_key)
        pipeline.pttl(priority_key)
        pipeline.pttl(standard_key)
        pipeline.pttl(queued_lease_key)
        pipeline.pttl(running_key)
        pipeline.pttl(running_expected_key)
        results = await pipeline.execute()
        state = cast(dict[str, Any], results[0])
        value = state.get("idle_ttl_ms")
        if value is not None:
            return _decode_int(value, context="model idle_ttl_ms")
        existing_ttls = [int(result) for result in results[1:] if int(result) > 0]
        if existing_ttls:
            return max(existing_ttls)
        if default_ms is not None:
            return default_ms
        return _milliseconds(self.settings.running_lease_seconds)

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
