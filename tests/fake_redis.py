import asyncio


class WatchError(Exception):
    pass


class FakeRedisPipeline:
    def __init__(self, client: "FakeRedisClient") -> None:
        self._client = client
        self._watched_key: str | None = None
        self._watched_version = 0
        self._pending_mapping: dict[str, str] | None = None
        self._pending_ttl: int | None = None

    async def __aenter__(self) -> "FakeRedisPipeline":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def watch(self, key: str) -> None:
        self._watched_key = key
        self._watched_version = self._client.versions.get(key, 0)
        self._client.watch_calls += 1

    async def hgetall(self, key: str) -> dict[str, str]:
        return dict(self._client.data.get(key, {}))

    async def reset(self) -> None:
        self._pending_mapping = None
        self._pending_ttl = None

    def multi(self) -> None:
        return None

    def hset(self, key: str, mapping: dict[str, str]) -> None:
        self._watched_key = key
        self._pending_mapping = dict(mapping)

    def expire(self, key: str, ttl_seconds: int) -> None:
        self._watched_key = key
        self._pending_ttl = ttl_seconds

    async def execute(self) -> None:
        await asyncio.sleep(0)
        if self._client.forced_watch_errors > 0:
            self._client.forced_watch_errors -= 1
            raise WatchError("forced optimistic-lock collision")
        if self._watched_key is None:
            return None
        current_version = self._client.versions.get(self._watched_key, 0)
        if current_version != self._watched_version:
            raise WatchError("stale watch version")
        if self._pending_mapping is not None:
            self._client.data[self._watched_key] = dict(self._pending_mapping)
            self._client.versions[self._watched_key] = current_version + 1
        if self._pending_ttl is not None:
            self._client.expiry[self._watched_key] = self._pending_ttl


class FakeRedisClient:
    def __init__(
        self,
        *,
        forced_watch_errors: int = 0,
        current_time_seconds: float = 0.0,
        time_sequence: list[float] | None = None,
    ) -> None:
        self.data: dict[str, dict[str, str]] = {}
        self.expiry: dict[str, int] = {}
        self.versions: dict[str, int] = {}
        self.forced_watch_errors = forced_watch_errors
        self.current_time_seconds = current_time_seconds
        self.time_sequence = list(time_sequence or [])
        self.time_calls = 0
        self.watch_calls = 0
        self.closed = False

    def pipeline(self, *, transaction: bool) -> FakeRedisPipeline:
        assert transaction is True
        return FakeRedisPipeline(self)

    async def time(self) -> tuple[int, int]:
        self.time_calls += 1
        current_time_seconds = self.current_time_seconds
        if self.time_sequence:
            current_time_seconds = self.time_sequence.pop(0)
            self.current_time_seconds = current_time_seconds
        whole_seconds = int(current_time_seconds)
        microseconds = int((current_time_seconds - whole_seconds) * 1_000_000)
        return (whole_seconds, microseconds)

    async def aclose(self) -> None:
        self.closed = True


class FakeRedisRuntime:
    last_url: str | None = None
    last_kwargs: dict[str, object] | None = None
    last_client: FakeRedisClient | None = None

    @classmethod
    def from_url(cls, url: str, **kwargs: object) -> FakeRedisClient:
        cls.last_url = url
        cls.last_kwargs = dict(kwargs)
        cls.last_client = FakeRedisClient()
        return cls.last_client
