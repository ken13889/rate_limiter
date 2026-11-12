# Fair ordering details

- Per model and per lane, Redis keeps `v_priority` / `v_standard` (the tag of the
  most recently admitted job) and a `:tenant_tags:<lane>` hash of each tenant's last
  tag.
- Enqueue computes `tag = max(V, last_tag[tenant]) + 1` and writes it to the job.
  Admission sets `V` to the admitted job's tag when it is greater.
- The tenant hash is pruned in bounded HSCAN batches when `V` advances: entries whose
  tag is not greater than `V` would be replaced by `max(V, ...)` anyway.
- The score stride is 2^24. A live queue may contain fewer than 2^24 enqueues between
  idle resets; the idle TTL discards state long before that is reachable.
- A job removed without admission (busy refusal, cancel, release, queued-lease expiry,
  reaper, cleanup) rolls back its tenant's last tag when the entry still equals that
  job's tag. Otherwise refused or abandoned work would charge the owner.
- Creating fresh queue state (a new queue, or a limits change that resets the state key)
  deletes both tenant-tag hashes, so a returning owner does not inherit an old tag.
- `estimate` uses a hypothetical tag so reported position and ETA follow fair order.
- Tests: `tests/test_fair_queue.py` (requires `TEST_REDIS_URL`), including ten
  consecutive runs for stability.
