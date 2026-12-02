"""Google Gemini REST adapter implementing `LLMProviderPort` (ADR-0006).

Uses `httpx` directly against Gemini v1beta REST (`:generateContent`) with:
- Structured Outputs (`responseMimeType: "application/json"` + `responseJsonSchema`).
- Deterministic Tool Calling (`functionDeclarations` with `parametersJsonSchema`).
- Accurate Gemini 2.5 token accounting (`candidatesTokenCount + thoughtsTokenCount`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import cast

import httpx
from pydantic import BaseModel, ValidationError

from aegis_wealth.adapters.llm.rate_limiter import (
    GEMINI_DEFAULT_BASE_URL,
    GeminiAPIError,
    SlidingIntervalRateLimiter,
    post_gemini_json_with_retry,
)
from aegis_wealth.application.ports import (
    StructuredLLMResponse,
    TokenUsage,
    ToolCallingLLMResponse,
    ToolCallRequest,
    ToolSpecification,
)


def _extract_usage_metadata(body: dict[str, object], model_name: str) -> TokenUsage:
    raw_usage = body.get("usageMetadata")
    if isinstance(raw_usage, dict):
        usage_dict = cast(dict[str, object], raw_usage)
        prompt_tokens = usage_dict.get("promptTokenCount")
        candidate_tokens = usage_dict.get("candidatesTokenCount")
        thought_tokens = usage_dict.get("thoughtsTokenCount")

        in_tok = int(prompt_tokens) if isinstance(prompt_tokens, int) else 1
        cand_tok = int(candidate_tokens) if isinstance(candidate_tokens, int) else 0
        think_tok = int(thought_tokens) if isinstance(thought_tokens, int) else 0
        out_tok = max(1, cand_tok + think_tok)
    else:
        in_tok = 1
        out_tok = 1

    return TokenUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        model_name=model_name,
    )


def _extract_candidate_parts(body: dict[str, object]) -> list[dict[str, object]]:
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise GeminiAPIError(f"Gemini response contained no candidates: {body}")

    candidates_list = cast(list[object], candidates)
    first_candidate = candidates_list[0]
    if not isinstance(first_candidate, dict):
        raise GeminiAPIError("Malformed candidate entry in Gemini response.")

    cand_dict = cast(dict[str, object], first_candidate)
    content = cand_dict.get("content")
    if not isinstance(content, dict):
        finish_reason = cand_dict.get("finishReason", "UNKNOWN")
        raise GeminiAPIError(f"Gemini candidate missing content (finishReason={finish_reason!r}).")

    parts = cast(dict[str, object], content).get("parts")
    if not isinstance(parts, list) or not parts:
        raise GeminiAPIError("Gemini candidate content contained no parts.")

    parts_list = cast(list[object], parts)
    typed_parts: list[dict[str, object]] = []
    for part in parts_list:
        if isinstance(part, dict):
            typed_parts.append(cast(dict[str, object], part))
    return typed_parts


class GeminiLLMProviderAdapter:
    """Production `LLMProviderPort` adapter backed by Google Gemini REST API."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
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
        if temperature < 0.0 or temperature > 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0.")

        self._api_key = api_key.strip()
        self._model_name = normalized_model
        self._temperature = temperature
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
    def model_name(self) -> str:
        """Return configured Gemini model identifier."""
        return self._model_name

    def close(self) -> None:
        """Close the underlying `httpx.Client` if owned by this adapter."""
        if self._owns_client:
            self._client.close()

    def generate_structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
    ) -> StructuredLLMResponse[T]:
        """Generate structured JSON strictly validated against `response_model`."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("prompt cannot be empty.")

        payload: dict[str, object] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": cleaned_prompt}],
                }
            ],
            "generationConfig": {
                "temperature": self._temperature,
                "responseMimeType": "application/json",
                "responseJsonSchema": response_model.model_json_schema(),
            },
        }
        if system_instruction is not None and system_instruction.strip():
            payload["systemInstruction"] = {"parts": [{"text": system_instruction.strip()}]}

        body = post_gemini_json_with_retry(
            client=self._client,
            endpoint_path=f"/models/{self._model_name}:generateContent",
            api_key=self._api_key,
            payload=payload,
            rate_limiter=self._rate_limiter,
            max_retries=self._max_retries,
            initial_backoff_seconds=self._initial_backoff,
            sleep_fn=self._sleep_fn,
        )

        parts = _extract_candidate_parts(body)
        text_fragments = [
            cast(str, part["text"])
            for part in parts
            if isinstance(part.get("text"), str) and not part.get("thought", False)
        ]
        raw_json = "".join(text_fragments).strip()
        if not raw_json:
            raise GeminiAPIError("Gemini structured output returned empty JSON text.")

        try:
            parsed = response_model.model_validate_json(raw_json)
        except ValidationError as exc:
            raise GeminiAPIError(
                f"Gemini JSON failed Pydantic validation for {response_model.__name__}: {exc}"
            ) from exc

        usage = _extract_usage_metadata(body, self._model_name)
        return StructuredLLMResponse(parsed=parsed, usage=usage)

    def generate_with_tools(
        self,
        *,
        prompt: str,
        tools: Sequence[ToolSpecification],
        system_instruction: str | None = None,
    ) -> ToolCallingLLMResponse:
        """Select and parameterize tools from `tools` using Gemini Function Calling."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("prompt cannot be empty.")

        payload: dict[str, object] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": cleaned_prompt}],
                }
            ],
            "generationConfig": {
                "temperature": self._temperature,
            },
        }
        if system_instruction is not None and system_instruction.strip():
            payload["systemInstruction"] = {"parts": [{"text": system_instruction.strip()}]}

        if tools:
            declarations = [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parametersJsonSchema": spec.parameters_json_schema,
                }
                for spec in tools
            ]
            payload["tools"] = [{"functionDeclarations": declarations}]
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}

        body = post_gemini_json_with_retry(
            client=self._client,
            endpoint_path=f"/models/{self._model_name}:generateContent",
            api_key=self._api_key,
            payload=payload,
            rate_limiter=self._rate_limiter,
            max_retries=self._max_retries,
            initial_backoff_seconds=self._initial_backoff,
            sleep_fn=self._sleep_fn,
        )

        parts = _extract_candidate_parts(body)
        tool_calls: list[ToolCallRequest] = []
        text_fragments: list[str] = []

        for part in parts:
            if part.get("thought", False):
                continue
            fn_call = part.get("functionCall")
            if isinstance(fn_call, dict):
                fn_dict = cast(dict[str, object], fn_call)
                raw_name = fn_dict.get("name")
                raw_args = fn_dict.get("args", {})
                if not isinstance(raw_name, str) or not raw_name.strip():
                    raise GeminiAPIError("Gemini functionCall missing valid string 'name'.")
                args_dict = cast(dict[str, object], raw_args) if isinstance(raw_args, dict) else {}
                tool_calls.append(ToolCallRequest(tool_name=raw_name.strip(), arguments=args_dict))
            elif isinstance(part.get("text"), str):
                text_fragments.append(cast(str, part["text"]))

        combined_text = "".join(text_fragments).strip() or None
        usage = _extract_usage_metadata(body, self._model_name)
        return ToolCallingLLMResponse(
            tool_calls=tuple(tool_calls),
            text_response=combined_text,
            usage=usage,
        )
