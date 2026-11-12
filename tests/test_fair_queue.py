"""Per-owner fair ordering: round-robin between tenants, FIFO within one.

These tests need a real Redis (the module-level fixture skips otherwise); the ordering
lives in the Lua admission scripts, so an in-memory double cannot exercise it.

Enqueue order is made deterministic by waiting for each acquire's first ``on_wait``
callback before starting the next one. A running base lease makes every job report a
wait, which is what fires that callback, so timing sleeps are never used for ordering.
"""
from __future__ import annotations

import asyncio

import pytest

from essential_rate_limiter import ModelBusyError, ModelLimits


async def _enqueue(limiter, limits, tenant, job_id, order, priority=False):
    """Acquire in the background, signalling the first time the job reports a wait."""
    waiting = asyncio.Event()

    def on_wait(_estimate):
        waiting.set()

    async def run():
        lease = await limiter.acquire(
            model="fair-model", limits=limits, estimated_tokens=1, priority=priority,
            tenant=tenant, job_id=job_id, on_wait=on_wait)
        order.append(job_id)
        return lease

    task = asyncio.create_task(run())
    await asyncio.wait_for(waiting.wait(), 5)
    return task


async def _base(limiter, limits):
    return await limiter.acquire(model="fair-model", limits=limits, estimated_tokens=1,
                                 tenant="bootstrap", job_id="base")


async def _drain(leases):
    for lease in leases:
        await lease.release()


async def test_one_tenant_is_first_in_first_out(redis_limiters):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=120)
    order: list[str] = []
    base = await _base(limiter, limits)
    tasks = [await _enqueue(limiter, limits, "owner-a", f"a{i}", order, priority=True)
             for i in range(1, 4)]
    await base.release()
    leases = await asyncio.gather(*[asyncio.wait_for(task, 20) for task in tasks])
    assert order == ["a1", "a2", "a3"]
    await _drain(leases)


async def test_a_busy_owner_does_not_starve_a_new_owner(redis_limiters):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=120)
    order: list[str] = []
    base = await _base(limiter, limits)
    a_tasks = [await _enqueue(limiter, limits, "owner-a", f"a{i}", order, priority=True)
               for i in range(1, 11)]
    b_task = await _enqueue(limiter, limits, "owner-b", "b", order, priority=True)
    await base.release()
    b_lease = await asyncio.wait_for(b_task, 20)
    assert order[0] == "a1"
    assert order[1] == "b"
    a_leases = [task.result() for task in a_tasks if task.done()]
    for task in a_tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*a_tasks, return_exceptions=True)
    await b_lease.release()
    await _drain(a_leases)


async def test_three_tenants_are_admitted_in_rotation(redis_limiters):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=120)
    order: list[str] = []
    base = await _base(limiter, limits)
    tasks = []
    for round_index in range(3):
        for tenant in ("owner-a", "owner-b", "owner-c"):
            tasks.append(await _enqueue(
                limiter, limits, tenant, f"{tenant}-{round_index}", order, priority=True))
    await base.release()
    leases = await asyncio.gather(*[asyncio.wait_for(task, 30) for task in tasks])
    owners = [job.rsplit("-", 1)[0] for job in order]
    assert owners == [
        "owner-a", "owner-b", "owner-c",
        "owner-a", "owner-b", "owner-c",
        "owner-a", "owner-b", "owner-c",
    ]
    await _drain(leases)


async def test_estimate_reflects_the_fair_position(redis_limiters):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=120)
    order: list[str] = []
    base = await _base(limiter, limits)
    tasks = [await _enqueue(limiter, limits, "owner-a", f"a{i}", order, priority=True)
             for i in range(1, 6)]
    estimate = await limiter.estimate(model="fair-model", limits=limits,
                                      estimated_tokens=1, priority=True,
                                      tenant="owner-b")
    assert estimate.queue_position == 2
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await base.release()


async def test_retry_to_front_still_precedes_everything(redis_limiters):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=120)
    order: list[str] = []
    base = await _base(limiter, limits)
    first = await _enqueue(limiter, limits, "owner-a", "a1", order, priority=True)
    retry_waiting = asyncio.Event()

    def on_wait(_estimate):
        retry_waiting.set()

    async def run_retry():
        lease = await limiter.acquire(
            model="fair-model", limits=limits, estimated_tokens=1, priority=True,
            retry_to_front=True, tenant="owner-b", job_id="retry", on_wait=on_wait)
        order.append("retry")
        return lease

    retry = asyncio.create_task(run_retry())
    await asyncio.wait_for(retry_waiting.wait(), 5)
    await base.release()
    lease = await asyncio.wait_for(retry, 20)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    assert order == ["retry"]
    await lease.release()


async def test_priority_lane_still_precedes_standard_lane(redis_limiters):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=120)
    base = await _base(limiter, limits)
    order: list[str] = []
    standard = await _enqueue(limiter, limits, "owner-a", "standard", order)
    priority = await _enqueue(limiter, limits, "owner-b", "priority", order, priority=True)
    await base.release()
    p_lease = await asyncio.wait_for(priority, 20)
    assert order == ["priority"]
    standard.cancel()
    await asyncio.gather(standard, return_exceptions=True)
    await p_lease.release()


async def test_busy_refusals_do_not_advance_the_owner_tag(redis_limiters):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=6)
    base = await limiter.acquire(model="fair-model", limits=limits, estimated_tokens=1,
                                 tenant="bootstrap", job_id="base")
    for index in range(5):
        with pytest.raises(ModelBusyError):
            await limiter.acquire(
                model="fair-model", limits=limits, estimated_tokens=1,
                tenant="owner-a", job_id=f"refused-{index}",
                busy_threshold_seconds=1)
    order: list[str] = []
    a_task = await _enqueue(limiter, limits, "owner-a", "a-next", order, priority=True)
    b_task = await _enqueue(limiter, limits, "owner-b", "b", order, priority=True)
    await base.release()
    leases = await asyncio.gather(
        asyncio.wait_for(a_task, 30), asyncio.wait_for(b_task, 30))
    # Refused attempts left no credit: A queued first and is admitted first.
    assert order == ["a-next", "b"]
    await _drain(leases)


async def test_a_limits_change_discards_stale_owner_tags(redis_limiters):
    limiter, _, _, redis_client = redis_limiters
    first_limits = ModelLimits(rpm=120)
    lease = await limiter.acquire(model="fair-model", limits=first_limits,
                                  estimated_tokens=1, tenant="owner-a", job_id="old")
    await lease.release()
    state_key = limiter._backend._keys("fair-model")[0]
    tags_key = state_key + ":tenant_tags:standard"
    # Simulate a tag that survived the old queue generation.
    await redis_client.hset(tags_key, "owner-a", "99")

    changed = ModelLimits(rpm=120, tpm=1_000_000)
    base = await limiter.acquire(model="fair-model", limits=changed, estimated_tokens=1,
                                 tenant="bootstrap", job_id="base")
    assert await redis_client.hget(tags_key, "owner-a") is None

    order: list[str] = []
    a_task = await _enqueue(limiter, changed, "owner-a", "a", order, priority=True)
    b_task = await _enqueue(limiter, changed, "owner-b", "b", order, priority=True)
    await base.release()
    leases = await asyncio.gather(
        asyncio.wait_for(a_task, 30), asyncio.wait_for(b_task, 30))
    assert order == ["a", "b"]
    await _drain(leases)
