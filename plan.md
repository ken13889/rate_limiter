Yes. Fast decrease and slow increase is the right direction.

The important point is that the library should not solve this by only tweaking one gain constant. The current adaptive loop in redis_backend.py increases rpm on every successful completion and decreases it on rate-limit, while the same rpm also drives both request spacing and slot count in redis_backend.py. That means clustered successes under concurrency can compound upward too quickly and increase concurrency at the same time. Your latest adaptive run in summary.json shows exactly that overshoot pattern. Also, adaptive config is currently effectively versioned as `adaptive:v1` in config.py, which is too coarse for a safe rollout of a new controller.

**Recommendation**
Implement an asymmetric, windowed controller with two different transition speeds:
- Fast downward reaction on hard negative signals such as provider `429` or strong slowdown.
- Slow upward ramp only after a stable observation window.
- Separate `target rpm` from `effective rpm`.
- Use `effective rpm` for admission math.
- Add asymmetric smoothing for service-time estimates too, not just rpm.
- Version the adaptive policy explicitly so old adaptive state is not silently reused under new logic.

This is a good idea. It is also production-friendly because it is simple, deterministic, and can stay fully Redis/Lua driven without background workers.

**Detailed Plan**
1. Add an explicit adaptive controller configuration object to the library instead of relying on hard-coded constants.
Create a new settings structure, preferably `AdaptivePolicySettings`, and hang it off `RedisLimiterSettings`. Keep current values as defaults so behavior is backward compatible until the new mode is enabled. Include fields for `initial_rpm`, `min_rpm`, `max_rpm`, `default_ms_per_token`, `default_service_tokens`, `min_service_seconds`, `cooldown_after_rate_limit_seconds`, `increase_interval_seconds`, `increase_factor_per_window`, `min_successes_per_window`, `min_window_tokens`, `slowdown_tolerance`, `slowdown_decrease_factor`, `rate_limit_decrease_factor`, `fast_ms_per_token_ewma_weight`, `slow_ms_per_token_ewma_weight`, and `max_upward_step_fraction_per_interval`.

2. Stop using a bare `adaptive:v1` signature for adaptive state.
The current signature in config.py does not encode controller parameters. That is not safe for rollout. Build a real adaptive policy signature in the backend, for example `adaptive:v2|init=12|min=2|max=600|up=1.02|upIntervalMs=15000|down429=0.8|cooldownMs=30000|...`. Pass that signature into the adaptive Lua paths and store it in Redis state. If there is a signature mismatch and active jobs exist, preserve the current `config_mismatch` behavior. If the state is idle, reinitialize it in place.

3. Introduce two rpm values in Redis state: `adaptive_target_rpm` and `adaptive_effective_rpm`.
`target_rpm` is where the controller wants to go. `effective_rpm` is what admission uses right now. This separation is the cleanest way to get “fast decrease, slow increase” without adding timers or daemons. Additional state fields should include `adaptive_last_transition_ms`, `adaptive_last_increase_ms`, `adaptive_last_decrease_ms`, `adaptive_cooldown_until_ms`, `adaptive_window_started_ms`, `adaptive_window_successes`, `adaptive_window_rate_limits`, `adaptive_window_slowdowns`, `adaptive_window_total_tokens`, `adaptive_window_total_elapsed_ms`, and optionally `adaptive_last_transition_reason`.

4. Use `effective_rpm`, not `target_rpm`, in `request_interval_ms()` and `slot_limit()`.
This is critical. Right now rpm directly affects both admission spacing and concurrency math. If you only slow the target and still admit using the raw learned rpm, you will still get unstable bursts. The functions around redis_backend.py and redis_backend.py should be changed so all adaptive read-path math uses `effective_rpm`.

5. Implement lazy transition advancement inside the Lua read path.
Do not add background timers. Every acquire and estimate already has `now_ms`. On each read, advance `effective_rpm` toward `target_rpm` based on elapsed time since `adaptive_last_transition_ms`. Decreases should apply immediately by setting `effective_rpm = min(effective_rpm, target_rpm)`. Increases should be rate-limited by time, for example one step every `increase_interval_seconds`. This keeps the system deterministic and makes transition speed independent of how many completions happen in one burst.

6. Replace “increase on every success” with “increase only on stable windows”.
This is the main controller change. The current per-success multiplication in redis_backend.py is the main source of overshoot under concurrency. On success, update window counters, but do not increase rpm immediately. Increase `target_rpm` only if all of these are true:
- `now_ms >= cooldown_until_ms`
- `now_ms - last_increase_ms >= increase_interval_ms`
- `window_successes >= min_successes_per_window`
- `window_total_tokens >= min_window_tokens`
- `window_rate_limits == 0`
- `window_slowdowns == 0`

After increasing, reset the window counters atomically in the same Lua call so concurrent completions cannot trigger multiple upward steps in the same interval.

7. Keep fast decrease on hard negatives, but classify signals more carefully.
A good production rule set is:
- Explicit `429` or `rate_limited` feedback: immediate multiplicative decrease, for example `target_rpm *= 0.8`, then clamp `effective_rpm` down immediately to match.
- Success with strong slowdown versus expected duration: freeze increases and optionally apply a mild decrease such as `0.9` or a bounded penalty.
- Generic provider `503` or transport failures: do not treat as quota saturation by default. At most freeze upward transitions for a short period. Do not hard-cut rpm on every `503`, because that mixes provider outages with capacity discovery.

8. Apply asymmetric smoothing to service-time estimates too.
This is the second important stabilization change. Right now average service time is updated symmetrically via a single EWMA weight in redis_backend.py. That is risky because if the model looks faster for a few completions, expected duration drops quickly, which also increases `slot_limit()`. Use two speeds:
- If observed `ms/token` is slower than the current estimate, update quickly.
- If observed `ms/token` is faster than the current estimate, update slowly.

Do the same for average service tokens if that estimate is also used to derive concurrency. This keeps the controller conservative on the way up and reactive on the way down.

9. Add a cooldown after rate-limit or sustained slowdown.
After a hard decrease, set `adaptive_cooldown_until_ms = now_ms + cooldown_after_rate_limit_ms`. During cooldown, allow further decreases but block any increases. This prevents immediate rebound after a single successful retry and is one of the highest-value stabilizers for bursty provider behavior.

10. Consider using bounded additive growth for `effective_rpm`, even if `target_rpm` remains multiplicative.
A very robust pattern is:
- `target_rpm` can increase by a small multiplicative step, for example `1.02` per stable window.
- `effective_rpm` can only move upward by `max(min_step_rpm, effective_rpm * max_upward_step_fraction_per_interval)` per interval.

This prevents high-rpm models from jumping too far in one transition while still letting low-rpm models recover reasonably quickly.

11. Keep the controller fully atomic inside Lua.
Do not split the control loop across Python and Lua. All state mutation for windows, cooldowns, target changes, and effective-rpm advancement should happen inside the same atomic Redis script calls that already own acquire, estimate, and complete. This avoids race conditions between concurrent completions.

12. Expose richer snapshot/debug state, but prefer metrics over logs.
Add snapshot visibility for `adaptive_target_rpm`, `adaptive_effective_rpm`, `adaptive_cooldown_until_ms`, `adaptive_window_successes`, `adaptive_window_rate_limits`, and `adaptive_last_transition_reason`. Emit metrics for these values. Avoid noisy logs on every completion. The right production approach is low-cardinality metrics plus a few sampled debug logs, not a verbose log stream.

13. Keep migration simple and safe.
Roll the new controller as `adaptive:v2`. Do not try to live-migrate active `adaptive:v1` state. Reinitialize only when the model state is idle, or use a namespace/version bump for canary rollout. Reusing old adaptive state with new math is not worth the ambiguity.

14. Preserve existing public API where possible.
If you can keep `ModelLimits` unchanged and move adaptive policy configuration into `RedisLimiterSettings`, do that. It minimizes downstream breakage. If needed, compute a backend-level adaptive signature instead of overloading `ModelLimits.config_signature`.

15. Do not just lower `ADAPTIVE_SUCCESS_GAIN`.
That would reduce some overshoot, but it would not fix the structural problem that upward adaptation is currently event-driven and compounding under concurrency. The real fix is windowed upward control plus separate target/effective rpm.

**Recommended Starting Defaults**
- `initial_rpm = 12.0`
- `min_rpm = 2.0`
- `max_rpm = 600.0`
- `increase_interval_seconds = 15.0`
- `increase_factor_per_window = 1.02`
- `min_successes_per_window = 8`
- `min_window_tokens = 4096`
- `cooldown_after_rate_limit_seconds = 30.0`
- `rate_limit_decrease_factor = 0.80`
- `slowdown_decrease_factor = 0.90`
- `slowdown_tolerance = 1.15`
- `fast_ms_per_token_ewma_weight = 0.20` when slower than estimate
- `slow_ms_per_token_ewma_weight = 0.05` when faster than estimate
- `max_upward_step_fraction_per_interval = 0.02`
- `min_upward_step_rpm = 0.5`

These are safe starting values, not sacred values. They should be load-tested.

**Controller Logic**
```text
On acquire or estimate:
  advance effective_rpm toward target_rpm using elapsed time
  if target_rpm < effective_rpm:
      effective_rpm = target_rpm immediately
  if target_rpm > effective_rpm:
      only move up by one bounded step per increase interval
  use effective_rpm for request_interval_ms and slot_limit

On complete(success):
  update avg service tokens
  update avg ms/token with asymmetric EWMA
  if elapsed_ms > expected_duration_ms * slowdown_tolerance:
      target_rpm = max(min_rpm, target_rpm * slowdown_decrease_factor)
      effective_rpm = min(effective_rpm, target_rpm)
      cooldown_until_ms = max(cooldown_until_ms, now_ms + slowdown_cooldown_ms)
      reset success window
  else:
      accumulate success window counters
      if now_ms >= cooldown_until_ms
         and now_ms - last_increase_ms >= increase_interval_ms
         and window_successes >= min_successes_per_window
         and window_total_tokens >= min_window_tokens
         and window_rate_limits == 0
         and window_slowdowns == 0:
            target_rpm = min(max_rpm, target_rpm * increase_factor_per_window)
            last_increase_ms = now_ms
            reset success window

On complete(rate_limited):
  new_rpm = max(min_rpm, max(target_rpm, effective_rpm) * rate_limit_decrease_factor)
  target_rpm = new_rpm
  effective_rpm = min(effective_rpm, new_rpm)
  cooldown_until_ms = now_ms + cooldown_after_rate_limit_ms
  request_next_free_ms = max(request_next_free_ms, now_ms + ceil(60000 / effective_rpm))
  reset success window
```

**Test Plan**
- Unit test that `effective_rpm` never increases more than one configured step per increase interval.
- Unit test that one `429` drops `effective_rpm` immediately in a single completion update.
- Unit test that success completions inside the same interval cause at most one upward transition.
- Unit test that cooldown blocks increases but not decreases.
- Unit test that slowdown causes either freeze or mild decrease without requiring a `429`.
- Unit test that faster-than-expected observations reduce `avg_ms_per_token` slowly, while slower-than-expected observations raise it quickly.
- Unit test that `estimate()` and `acquire()` compute consistent ETA from the same `effective_rpm`.
- Integration test that a concurrent success burst does not produce the old sawtooth rpm growth.
- Integration test that signature mismatch on active state still returns `config_mismatch`.
- Integration test that idle state can be reinitialized into `adaptive:v2`.
- Load test with your current probe profile and compare: success rate, rpm variance, queue depth variance, and high-priority vs low-priority success split across at least 5 repeated runs.

**Acceptance Criteria**
- `effective_rpm` never grows faster than the configured upward transition rate.
- Any explicit rate-limit event reduces `effective_rpm` immediately and starts cooldown.
- No more than one upward transition occurs per configured increase interval, regardless of concurrent completions.
- Adaptive rpm traces become ramp-like rather than sawtooth-like.
- Queue depth variance is lower than the current `adaptive:v1` controller under the same burst test.
- High-priority requests still outperform low-priority requests under contention.
- No regression in Redis atomicity, TTL cleanup, or queue recovery behavior.

**Rollout Plan**
- Implement as `adaptive:v2`, not an in-place mutation of `adaptive:v1`.
- Add metrics first, then controller logic, then canary rollout.
- Canary by namespace or model family before making it default.
- Run the exact same probe you already built and compare `adaptive_state_samples`, retry metrics, queue samples, and success split.
- Promote only after repeated-run variance is visibly lower, not just single-run success rate.

**Agent Handoff**
```text
Implement adaptive controller v2 in essential-rate-limiter.

Goal:
Replace the current per-success multiplicative adaptive rpm controller with a production-safe asymmetric controller that reacts quickly to overload and increases conservatively under stability.

Current issues to fix:
1. adaptive_rpm increases on every success and compounds too fast under concurrency.
2. adaptive_rpm currently drives both request spacing and slot limit, so upward jumps also raise concurrency too quickly.
3. adaptive:v1 config signature is too coarse and cannot safely version new adaptive policy settings.
4. Service-time EWMA is symmetric, which lets capacity estimates improve too quickly after a few fast completions.

Required changes:
1. Add AdaptivePolicySettings to RedisLimiterSettings.
2. Add adaptive:v2 policy signature that includes controller parameters.
3. Store adaptive_target_rpm and adaptive_effective_rpm in Redis state.
4. Use adaptive_effective_rpm for request_interval_ms and slot_limit.
5. Advance effective_rpm lazily on acquire/estimate using elapsed time since last transition.
6. On rate_limited feedback, decrease target/effective rpm immediately and set cooldown.
7. On success, do not increase rpm immediately; accumulate a stable observation window and increase target rpm only once per interval if the window is clean.
8. Add asymmetric EWMA for avg ms/token and avg service tokens.
9. Preserve config_mismatch behavior for active queues; reinitialize only idle adaptive states.
10. Add snapshot fields and metrics for target_rpm, effective_rpm, cooldown, window counters, and transition reason.
11. Add unit and integration tests for concurrent success bursts, immediate decreases, cooldown blocking, and adaptive:v2 migration.

Design requirements:
- No background worker.
- All control-loop state updates remain atomic in Redis Lua.
- Fast decrease, slow increase.
- Conservative upward slot growth.
- Production-safe migration and observability.
```