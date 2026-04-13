from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from .types import JobStatus

T = TypeVar("T")

_TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 409, 425, 429})
_DURATION_PART_RE = re.compile(r"(?P<value>\d+(?:\.\d+)?)(?P<unit>ms|s|m|h)")
_MESSAGE_RETRY_RE = re.compile(r"retry in (?P<value>\d+(?:\.\d+)?)s", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 5
    initial_delay_seconds: float = 1.0
    max_delay_seconds: float = 32.0
    exp_base: float = 2.0

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be > 0")
        if self.initial_delay_seconds < 0:
            raise ValueError("initial_delay_seconds must be >= 0")
        if self.max_delay_seconds < 0:
            raise ValueError("max_delay_seconds must be >= 0")
        if self.max_delay_seconds < self.initial_delay_seconds:
            raise ValueError("max_delay_seconds must be >= initial_delay_seconds")
        if self.exp_base < 1.0:
            raise ValueError("exp_base must be >= 1.0")

    def delay_seconds(self, attempt_number: int) -> float:
        if attempt_number <= 0:
            raise ValueError("attempt_number must be > 0")
        delay_seconds = self.initial_delay_seconds * (self.exp_base ** (attempt_number - 1))
        return min(self.max_delay_seconds, delay_seconds)


@dataclass(frozen=True, slots=True)
class ExecutionResult[T]:
    value: T
    attempts: int
    job_id: str
    waited_seconds: float
    backoff_seconds: float
    status: JobStatus


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen_ids: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen_ids:
        chain.append(current)
        seen_ids.add(id(current))
        current = current.__cause__ or current.__context__
    return chain


def _header_value(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter(name)
    if value is None:
        value = getter(name.lower())
    if value is None:
        return None
    return str(value)


def _status_code(exc: BaseException) -> int | None:
    direct_status = _coerce_int(getattr(exc, "status_code", None))
    if direct_status is not None:
        return direct_status

    code = _coerce_int(getattr(exc, "code", None))
    if code is not None:
        return code

    response = getattr(exc, "response", None)
    return _coerce_int(getattr(response, "status_code", None))


def _coerce_mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    return None


def _iter_error_payload_mappings(exc: BaseException) -> list[Mapping[str, Any]]:
    payloads: list[Mapping[str, Any]] = []
    stack: list[Any] = [
        getattr(exc, "details", None),
        getattr(exc, "body", None),
    ]
    args = getattr(exc, "args", ())
    if len(args) >= 2:
        stack.append(args[1])

    while stack:
        current = stack.pop()
        mapping = _coerce_mapping(current)
        if mapping is not None:
            payloads.append(mapping)
            nested_details = mapping.get("details")
            if nested_details is not None:
                stack.append(nested_details)
            nested_error = mapping.get("error")
            if nested_error is not None:
                stack.append(nested_error)
            continue
        if isinstance(current, list):
            stack.extend(current)
    return payloads


def _status_text(exc: BaseException) -> str | None:
    status = getattr(exc, "status", None)
    if isinstance(status, str) and status:
        return status

    for mapping in _iter_error_payload_mappings(exc):
        payload_status = mapping.get("status")
        if isinstance(payload_status, str) and payload_status:
            return payload_status
    return None


def _parse_duration_seconds(value: str) -> float | None:
    total_seconds = 0.0
    cursor = 0
    matched = False
    for match in _DURATION_PART_RE.finditer(value):
        if match.start() != cursor:
            return None
        matched = True
        cursor = match.end()
        amount = float(match.group("value"))
        unit = match.group("unit")
        if unit == "ms":
            total_seconds += amount / 1000.0
        elif unit == "s":
            total_seconds += amount
        elif unit == "m":
            total_seconds += amount * 60.0
        else:
            total_seconds += amount * 3600.0
    if not matched or cursor != len(value):
        return None
    return max(0.0, total_seconds)


def _parse_retry_after_value(raw_value: str, *, header_name: str) -> float | None:
    stripped = raw_value.strip()
    if not stripped:
        return None

    if header_name == "retry-after-ms":
        try:
            return max(0.0, float(stripped) / 1000.0)
        except ValueError:
            pass

    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass

    duration_seconds = _parse_duration_seconds(stripped)
    if duration_seconds is not None:
        return duration_seconds

    try:
        retry_at = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None

    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    return max(0.0, (retry_at - _utcnow()).total_seconds())


def extract_retry_after_seconds(exc: BaseException) -> float | None:
    parsed_values: list[float] = []

    for candidate in _exception_chain(exc):
        headers_candidates = (
            getattr(candidate, "headers", None),
            getattr(getattr(candidate, "response", None), "headers", None),
        )
        for headers in headers_candidates:
            for header_name in (
                "retry-after-ms",
                "retry-after",
                "x-ratelimit-reset-requests",
                "x-ratelimit-reset-tokens",
            ):
                raw_value = _header_value(headers, header_name)
                if raw_value is None:
                    continue
                parsed_value = _parse_retry_after_value(raw_value, header_name=header_name)
                if parsed_value is not None:
                    parsed_values.append(parsed_value)

    if parsed_values:
        return max(parsed_values)

    for candidate in _exception_chain(exc):
        for mapping in _iter_error_payload_mappings(candidate):
            retry_delay = mapping.get("retryDelay")
            if retry_delay is not None:
                parsed_retry_delay = _parse_retry_after_value(
                    str(retry_delay),
                    header_name="retry-after",
                )
                if parsed_retry_delay is not None:
                    return parsed_retry_delay

            message = mapping.get("message")
            if isinstance(message, str):
                match = _MESSAGE_RETRY_RE.search(message)
                if match is not None:
                    return max(0.0, float(match.group("value")))

    message = getattr(exc, "message", None)
    if isinstance(message, str):
        match = _MESSAGE_RETRY_RE.search(message)
        if match is not None:
            return max(0.0, float(match.group("value")))

    exc_text = str(exc)
    match = _MESSAGE_RETRY_RE.search(exc_text)
    if match is None:
        return None
    return max(0.0, float(match.group("value")))


def is_rate_limited_error(exc: BaseException) -> bool:
    for candidate in _exception_chain(exc):
        if _status_code(candidate) == 429:
            return True
        if _status_text(candidate) == "RESOURCE_EXHAUSTED":
            return True

    exc_text = str(exc).lower()
    return (
        "429" in exc_text
        or "resource_exhausted" in exc_text
        or "resource exhausted" in exc_text
        or "rate limit" in exc_text
    )


def is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
        return False

    for candidate in _exception_chain(exc):
        if isinstance(candidate, (TimeoutError, ConnectionError)):
            return True

        candidate_name = type(candidate).__name__.lower()
        if any(
            token in candidate_name
            for token in ("timeout", "connection", "connect", "transport", "protocol")
        ):
            return True

        status_code = _status_code(candidate)
        if status_code is not None:
            return status_code in _TRANSIENT_HTTP_STATUS_CODES or status_code >= 500

        if _status_text(candidate) == "RESOURCE_EXHAUSTED":
            return True

    return False