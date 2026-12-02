"""Google Gemini REST adapter implementing `EmbeddingPort` (ADR-0006).

Uses `httpx` directly against Gemini v1beta `:embedContent` and `:batchEmbedContents`
with explicit `outputDimensionality` and deterministic L2 vector normalization.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import cast

import httpx

from aegis_wealth.adapters.llm.rate_limiter import (
    GEMINI_DEFAULT_BASE_URL,
    GeminiAPIError,
    SlidingIntervalRateLimiter,
    post_gemini_json_with_retry,
)


def _normalize_l2(raw_values: Sequence[float], expected_dimension: int) -> tuple[float, ...]:
    if len(raw_values) != expected_dimension:
        raise GeminiAPIError(
            f"Expected embedding vector of dimension {expected_dimension}, got {len(raw_values)}."
        )
    norm = math.sqrt(sum(val * val for val in raw_values))
    if norm == 0.0:
        raise GeminiAPIError("Gemini returned a zero-norm embedding vector.")
    return tuple(val / norm for val in raw_values)


def _extract_embedding_values(embedding_obj: object) -> list[float]:
    if not isinstance(embedding_obj, dict):
        raise GeminiAPIError("Missing or malformed 'embedding' object in Gemini response.")
    raw_values = cast(dict[str, object], embedding_obj).get("values")
    if not isinstance(raw_values, list) or not raw_values:
        raise GeminiAPIError("Gemini embedding object contained empty 'values'.")
    values_list = cast(list[object], raw_values)
    parsed: list[float] = []
    for item in values_list:
        if not isinstance(item, (int, float)):
            raise GeminiAPIError("Gemini embedding contained non-numeric coordinate.")
        parsed.append(float(item))
    return parsed


class GeminiEmbeddingAdapter:
    """Production `EmbeddingPort` adapter backed by Google Gemini Embedding REST API."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
        base_url: str = GEMINI_DEFAULT_BASE_URL,
        timeout_seconds: float = 60.0,
        rate_limiter: SlidingIntervalRateLimiter | None = None,
        max_retries: int = 4,
        initial_backoff_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        http_client: httpx.Client | None = None,
    ) -> None:
        normalized_model = model_name.strip()
        if not normalized_model:
            raise ValueError("model_name cannot be empty.")
        if not api_key.strip():
            raise ValueError("api_key cannot be empty.")
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer.")

        self._api_key = api_key.strip()
        self._model_name = normalized_model
        self._dimension = dimension
        self._rate_limiter = rate_limiter
        self._max_retries = max_retries
        self._initial_backoff = initial_backoff_seconds
        self._sleep_fn = sleep_fn
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_seconds)
        )

    @property
    def dimension(self) -> int:
        """Return configured output vector dimensionality."""
        return self._dimension

    def close(self) -> None:
        """Close the underlying `httpx.Client` if owned by this adapter."""
        if self._owns_client:
            self._client.close()

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Embed a single search query into an L2-normalized vector."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot embed empty text.")

        payload: dict[str, object] = {
            "model": f"models/{self._model_name}",
            "content": {"parts": [{"text": cleaned}]},
            "taskType": "RETRIEVAL_QUERY",
            "outputDimensionality": self._dimension,
        }
        body = post_gemini_json_with_retry(
            client=self._client,
            endpoint_path=f"/models/{self._model_name}:embedContent",
            api_key=self._api_key,
            payload=payload,
            rate_limiter=self._rate_limiter,
            max_retries=self._max_retries,
            initial_backoff_seconds=self._initial_backoff,
            sleep_fn=self._sleep_fn,
        )
        raw_values = _extract_embedding_values(body.get("embedding"))
        return _normalize_l2(raw_values, self._dimension)

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Embed a batch of document chunks preserving order."""
        if not texts:
            return []

        requests_list: list[dict[str, object]] = []
        for item in texts:
            cleaned = item.strip()
            if not cleaned:
                raise ValueError("Cannot embed empty text.")
            requests_list.append(
                {
                    "model": f"models/{self._model_name}",
                    "content": {"parts": [{"text": cleaned}]},
                    "taskType": "RETRIEVAL_DOCUMENT",
                    "outputDimensionality": self._dimension,
                }
            )

        payload: dict[str, object] = {"requests": requests_list}
        body = post_gemini_json_with_retry(
            client=self._client,
            endpoint_path=f"/models/{self._model_name}:batchEmbedContents",
            api_key=self._api_key,
            payload=payload,
            rate_limiter=self._rate_limiter,
            max_retries=self._max_retries,
            initial_backoff_seconds=self._initial_backoff,
            sleep_fn=self._sleep_fn,
        )

        raw_embeddings = body.get("embeddings")
        if not isinstance(raw_embeddings, list):
            raise GeminiAPIError("Gemini batchEmbedContents returned mismatched embedding count.")
        embeddings_list = cast(list[object], raw_embeddings)
        if len(embeddings_list) != len(texts):
            raise GeminiAPIError("Gemini batchEmbedContents returned mismatched embedding count.")

        return [
            _normalize_l2(_extract_embedding_values(entry), self._dimension)
            for entry in embeddings_list
        ]
