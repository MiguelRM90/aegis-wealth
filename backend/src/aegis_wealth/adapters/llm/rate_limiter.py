"""Free-tier rate limiter and HTTP retry helper for Google Gemini REST adapters.

Implements ADR-0006 (throttled requests respecting Gemini free-tier RPM limits)
with injectable monotonic clock and sleep functions so offline unit tests execute
in 0.00 ms without real wall-clock delays.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import cast

import httpx

GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class GeminiAPIError(RuntimeError):
    """Raised when the Gemini REST API returns a non-recoverable error or exhausts retries."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SlidingIntervalRateLimiter:
    """Enforce a minimum interval between consecutive outbound API requests (`60 / RPM`)."""

    def __init__(
        self,
        *,
        requests_per_minute: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute <= 0.0:
            raise ValueError("requests_per_minute must be strictly positive.")

        self._rpm = requests_per_minute
        self._min_interval_seconds = 60.0 / requests_per_minute
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._last_request_timestamp: float | None = None
        self._acquire_count = 0
        self._total_slept_seconds = 0.0

    @property
    def requests_per_minute(self) -> float:
        """Return configured maximum requests per minute."""
        return self._rpm

    @property
    def min_interval_seconds(self) -> float:
        """Return minimum spacing in seconds between consecutive calls."""
        return self._min_interval_seconds

    @property
    def acquire_count(self) -> int:
        """Return total number of permits acquired so far."""
        return self._acquire_count

    @property
    def total_slept_seconds(self) -> float:
        """Return cumulative throttling wait duration in seconds."""
        return round(self._total_slept_seconds, 6)

    def acquire(self) -> float:
        """Wait if necessary to honor the configured RPM limit and return seconds slept."""
        now = self._clock()
        slept = 0.0

        if self._last_request_timestamp is not None:
            elapsed = now - self._last_request_timestamp
            remaining = self._min_interval_seconds - elapsed
            if remaining > 0.0:
                self._sleep_fn(remaining)
                slept = remaining
                self._total_slept_seconds += slept
                now = self._clock()

        self._last_request_timestamp = now
        self._acquire_count += 1
        return slept


def _parse_retry_after_seconds(header_value: str | None) -> float | None:
    if header_value is None:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        parsed = float(stripped)
    except ValueError:
        return None
    return parsed if parsed > 0.0 else None


def post_gemini_json_with_retry(
    *,
    client: httpx.Client,
    endpoint_path: str,
    api_key: str,
    payload: dict[str, object],
    rate_limiter: SlidingIntervalRateLimiter | None = None,
    max_retries: int = 4,
    initial_backoff_seconds: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, object]:
    """Execute a throttled POST to Gemini REST API with exponential backoff on 429/5xx."""
    if not api_key.strip():
        raise ValueError("Gemini api_key cannot be empty.")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")
    if initial_backoff_seconds <= 0.0:
        raise ValueError("initial_backoff_seconds must be strictly positive.")

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key.strip(),
    }

    last_error: GeminiAPIError | None = None

    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            rate_limiter.acquire()

        try:
            response = client.post(endpoint_path, json=payload, headers=headers)
        except httpx.TransportError as exc:
            last_error = GeminiAPIError(f"Network transport error calling {endpoint_path}: {exc}")
            if attempt < max_retries:
                sleep_fn(initial_backoff_seconds * (2.0**attempt))
                continue
            raise last_error from exc

        if response.status_code == 200:
            try:
                body = response.json()
            except ValueError as exc:
                raise GeminiAPIError(
                    f"Malformed JSON returned by Gemini {endpoint_path}: {exc}",
                    status_code=response.status_code,
                ) from exc
            if not isinstance(body, dict):
                raise GeminiAPIError(
                    f"Expected JSON object from Gemini {endpoint_path}, got {type(body).__name__}.",
                    status_code=response.status_code,
                )
            return cast(dict[str, object], body)

        error_snippet = response.text[:400]
        last_error = GeminiAPIError(
            f"Gemini API HTTP {response.status_code} on {endpoint_path}: {error_snippet}",
            status_code=response.status_code,
        )

        if response.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
            retry_after = _parse_retry_after_seconds(response.headers.get("Retry-After"))
            computed_backoff = initial_backoff_seconds * (2.0**attempt)
            delay = (
                max(computed_backoff, retry_after)
                if retry_after is not None
                else (computed_backoff)
            )
            sleep_fn(delay)
            continue

        raise last_error

    raise last_error if last_error is not None else GeminiAPIError("Exhausted Gemini retries.")
