from __future__ import annotations


class InMemoryLimiterTodo:
    """
    TODO:
    Implement a thread-safe in-memory backend that mirrors the Redis backend API.

    The backend boundary is intentionally kept small in this project so the in-memory
    implementation can be added later without changing the public interface.
    """

    def __init__(self) -> None:
        raise NotImplementedError("in-memory backend is intentionally left as TODO")
