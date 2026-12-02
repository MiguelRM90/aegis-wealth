"""Contract and resilience tests for Gemini REST adapters & rate limiter (Subtask 4.2).

100% offline via `httpx.MockTransport` and simulated clocks: 0 network calls, 0 tokens.
"""

from __future__ import annotations

import hashlib
import json
from typing import cast

import httpx
import pytest
from pydantic import SecretStr

from aegis_wealth.adapters.embeddings import GeminiEmbeddingAdapter
from aegis_wealth.adapters.llm import (
    GeminiAPIError,
    GeminiLLMProviderAdapter,
    GeminiSettings,
    SlidingIntervalRateLimiter,
)
from aegis_wealth.application.ports import EmbeddingPort, LLMProviderPort
from tests.contracts.port_contracts import (
    EmbeddingPortContractSuite,
    LLMProviderPortContractSuite,
    SampleExtractionSchema,
)


class _SimulatedClock:
    """Deterministic fake monotonic clock advancing upon simulated `sleep` calls."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


def _deterministic_vector_for_text(text: str, dimension: int) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [float(digest[i % len(digest)]) + 1.0 for i in range(dimension)]


class TestGeminiLLMProviderContract(LLMProviderPortContractSuite):
    """Verify `GeminiLLMProviderAdapter` passes `LLMProviderPortContractSuite` offline."""

    def make_configured_llm_adapter(self) -> LLMProviderPort:
        def handler(request: httpx.Request) -> httpx.Response:
            # Security invariant: API key travels in header, never in URL query string
            assert request.headers.get("x-goog-api-key") == "test-secret-key"
            assert "key=" not in str(request.url)

            payload = cast(dict[str, object], json.loads(request.content.decode("utf-8")))
            if "tools" in payload:
                body: dict[str, object] = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "Checking ISIN Luhn tool..."},
                                    {
                                        "functionCall": {
                                            "name": "inspect_isin",
                                            "args": {"raw_code": "IE00B5BMR087"},
                                        }
                                    },
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 42,
                        "candidatesTokenCount": 14,
                        "thoughtsTokenCount": 26,
                    },
                }
            else:
                sample_json = SampleExtractionSchema(
                    isin="IE00B5BMR087",
                    ter_percent="0.07",
                ).model_dump_json()
                body = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "Extracting KID fields..."},
                                    {"text": sample_json},
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 35,
                        "candidatesTokenCount": 12,
                        "thoughtsTokenCount": 18,
                    },
                }
            return httpx.Response(200, json=body)

        client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            transport=httpx.MockTransport(handler),
        )
        return GeminiLLMProviderAdapter(
            api_key="test-secret-key",
            model_name="gemini-2.5-flash",
            http_client=client,
        )


class TestGeminiEmbeddingContract(EmbeddingPortContractSuite):
    """Verify `GeminiEmbeddingAdapter` passes `EmbeddingPortContractSuite` offline."""

    def make_embedding_adapter(self) -> EmbeddingPort:
        dim = 8

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("x-goog-api-key") == "test-emb-key"
            payload = cast(dict[str, object], json.loads(request.content.decode("utf-8")))

            if request.url.path.endswith(":batchEmbedContents"):
                reqs = cast(list[dict[str, object]], payload["requests"])
                embeddings: list[dict[str, object]] = []
                for req in reqs:
                    content = cast(dict[str, object], req["content"])
                    parts = cast(list[dict[str, str]], content["parts"])
                    text = parts[0]["text"]
                    embeddings.append({"values": _deterministic_vector_for_text(text, dim)})
                return httpx.Response(200, json={"embeddings": embeddings})

            content = cast(dict[str, object], payload["content"])
            parts = cast(list[dict[str, str]], content["parts"])
            text = parts[0]["text"]
            return httpx.Response(
                200,
                json={"embedding": {"values": _deterministic_vector_for_text(text, dim)}},
            )

        client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            transport=httpx.MockTransport(handler),
        )
        return GeminiEmbeddingAdapter(
            api_key="test-emb-key",
            dimension=dim,
            http_client=client,
        )


def test_sliding_interval_rate_limiter_enforces_rpm_spacing() -> None:
    clock = _SimulatedClock(initial=1000.0)
    limiter = SlidingIntervalRateLimiter(
        requests_per_minute=10.0,  # 6.0s minimum spacing
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert limiter.requests_per_minute == 10.0
    assert limiter.min_interval_seconds == 6.0

    # 1st call: immediate (0s sleep)
    assert limiter.acquire() == 0.0
    assert clock.sleeps == []

    # Advance 2.5s manually -> 2nd call must sleep remaining 3.5s
    clock.now += 2.5
    slept = limiter.acquire()
    assert slept == pytest.approx(3.5)
    assert clock.sleeps == [3.5]

    # Advance 10.0s (>= 6.0s) -> 3rd call requires 0s sleep
    clock.now += 10.0
    assert limiter.acquire() == 0.0
    assert limiter.acquire_count == 3
    assert limiter.total_slept_seconds == pytest.approx(3.5)

    with pytest.raises(ValueError, match="requests_per_minute must be strictly positive"):
        SlidingIntervalRateLimiter(requests_per_minute=0.0)


def test_gemini_retry_on_429_retry_after_and_transport_errors() -> None:
    clock = _SimulatedClock(initial=50.0)
    limiter = SlidingIntervalRateLimiter(
        requests_per_minute=12.0,  # 5.0s spacing
        clock=clock,
        sleep_fn=clock.sleep,
    )
    attempts = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "9"},
                json={"error": {"message": "Free tier RPM exceeded"}},
            )
        if attempts == 2:
            raise httpx.ConnectError("Transient TLS reset", request=request)
        sample_json = SampleExtractionSchema(
            isin="LU1681048804",
            ter_percent="0.15",
        ).model_dump_json()
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": sample_json}]}}],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 10,
                    "thoughtsTokenCount": 5,
                },
            },
        )

    client = httpx.Client(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        transport=httpx.MockTransport(flaky_handler),
    )
    adapter = GeminiLLMProviderAdapter(
        api_key="retry-key",
        rate_limiter=limiter,
        max_retries=3,
        initial_backoff_seconds=2.0,
        sleep_fn=clock.sleep,
        http_client=client,
    )

    res = adapter.generate_structured(
        prompt="Extract Amundi S&P 500 TER.",
        response_model=SampleExtractionSchema,
    )
    assert attempts == 3
    assert res.parsed.isin == "LU1681048804"
    # Thoughts tokens (5) + candidates tokens (10) = 15 output_tokens
    assert res.usage.input_tokens == 20
    assert res.usage.output_tokens == 15
    assert res.usage.total_tokens == 35
    # Attempt 1 failed with Retry-After=9s (>= 2.0s backoff), so 9.0s sleep occurred
    assert 9.0 in clock.sleeps


def test_gemini_non_retryable_400_and_malformed_payload_errors() -> None:
    bad_client = httpx.Client(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        transport=httpx.MockTransport(lambda _: httpx.Response(400, text="Invalid JSON schema")),
    )
    adapter = GeminiLLMProviderAdapter(api_key="k", http_client=bad_client)
    with pytest.raises(GeminiAPIError, match="HTTP 400") as exc_info:
        adapter.generate_structured(prompt="Hello", response_model=SampleExtractionSchema)
    assert exc_info.value.status_code == 400

    empty_cand_client = httpx.Client(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"candidates": []})),
    )
    adapter_empty = GeminiLLMProviderAdapter(api_key="k", http_client=empty_cand_client)
    with pytest.raises(GeminiAPIError, match="no candidates"):
        adapter_empty.generate_structured(prompt="Hello", response_model=SampleExtractionSchema)

    with pytest.raises(ValueError, match="temperature must be between"):
        GeminiLLMProviderAdapter(api_key="k", temperature=3.5, http_client=bad_client)


def test_gemini_settings_validation_and_secret_key_requirement() -> None:
    empty_settings = GeminiSettings(gemini_api_key=SecretStr(""))
    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        empty_settings.require_api_key()

    configured = GeminiSettings(
        gemini_api_key=SecretStr("  ai-studio-key-123  "),
        gemini_requests_per_minute=8.0,
    )
    assert configured.require_api_key() == "ai-studio-key-123"

    with pytest.raises(ValueError, match="gemini_requests_per_minute must be positive"):
        GeminiSettings(gemini_requests_per_minute=-1.0)
