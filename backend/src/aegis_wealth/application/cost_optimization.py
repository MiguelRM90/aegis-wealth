"""Cost optimization decorators: Entity-Guarded Semantic Cache & Small-to-Large Router.

Implements Subtask 4.3 (`AI_PROJECT_BLUEPRINT.md`):
1. `SmallToLargeRoutingLLMAdapter`: Decorator over `LLMProviderPort` routing bounded
   classification and simple KID prose synthesis to a lightweight model (`flash-lite`)
   while escalating tool parameterization and quantitative synthesis to a primary model.
2. `SemanticResponseCache` & `CachedAgentOrchestrator`: Vector similarity response cache
   protected by deterministic entity/numeric fingerprinting (`QueryEntitySignature`) so
   paraphrased queries hit at $0.000000 / 0 LLM tokens without ever colliding across
   distinct ISINs, monetary amounts, dates, or rates.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from collections.abc import Callable, Sequence
from decimal import Decimal, InvalidOperation
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from aegis_wealth.application.agent_orchestrator import (
    AgentResponse,
    AgentStateNode,
    IntentAndQueryPlan,
    SynthesizedAnswerDraft,
)
from aegis_wealth.application.ports import (
    EmbeddingPort,
    LLMProviderPort,
    StructuredLLMResponse,
    ToolCallingLLMResponse,
    ToolSpecification,
)
from aegis_wealth.application.telemetry import (
    AgentExecutionTrace,
    GenAIOperationName,
    StepTelemetrySpan,
)

_CANDIDATE_ISIN_RE = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}[0-9]\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:[.,]\d+)*(?![A-Za-z0-9_])")
_SPANISH_THOUSANDS_ONLY_RE = re.compile(r"^-?[1-9]\d{0,2}(?:\.\d{3})+$")
_ANGLO_THOUSANDS_ONLY_RE = re.compile(r"^-?[1-9]\d{0,2}(?:,\d{3})+$")


@runtime_checkable
class AgentQueryPort(Protocol):
    """Structural protocol satisfied by both `AgentOrchestrator` and `CachedAgentOrchestrator`."""

    def run(self, user_query: str, *, top_k: int | None = None) -> AgentResponse:
        """Execute a user query and return an immutable `AgentResponse`."""
        ...


class QueryEntitySignature(BaseModel):
    """Deterministic fingerprint of financial identifiers, dates, and exact numbers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin_codes: tuple[str, ...] = ()
    iso_dates: tuple[str, ...] = ()
    canonical_numbers: tuple[str, ...] = ()


def _normalize_numeric_token(raw_token: str) -> str | None:
    token = raw_token.strip()
    if not token:
        return None

    has_dot = "." in token
    has_comma = "," in token

    if has_dot and has_comma:
        if token.rfind(",") > token.rfind("."):
            # European format: 10.000,50 -> 10000.50
            cleaned = token.replace(".", "").replace(",", ".")
        else:
            # Anglo format: 10,000.50 -> 10000.50
            cleaned = token.replace(",", "")
    elif has_comma:
        if _ANGLO_THOUSANDS_ONLY_RE.match(token):
            cleaned = token.replace(",", "")
        else:
            cleaned = token.replace(",", ".")
    elif has_dot:
        cleaned = token.replace(".", "") if _SPANISH_THOUSANDS_ONLY_RE.match(token) else token
    else:
        cleaned = token

    if cleaned.count(".") > 1:
        return cleaned

    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return cleaned

    if dec == Decimal(0):
        return "0"
    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def extract_query_entity_signature(query: str) -> QueryEntitySignature:
    """Extract sorted canonical ISINs, ISO dates, and base-10 numbers from `query`."""
    upper_text = query.upper()
    isins = tuple(sorted(set(_CANDIDATE_ISIN_RE.findall(upper_text))))
    scrubbed = _CANDIDATE_ISIN_RE.sub(" ", upper_text)

    dates = tuple(sorted(set(_ISO_DATE_RE.findall(scrubbed))))
    scrubbed = _ISO_DATE_RE.sub(" ", scrubbed)

    canonical_nums: set[str] = set()
    for raw_num in _NUMERIC_TOKEN_RE.findall(scrubbed):
        norm = _normalize_numeric_token(raw_num)
        if norm is not None:
            canonical_nums.add(norm)

    return QueryEntitySignature(
        isin_codes=isins,
        iso_dates=dates,
        canonical_numbers=tuple(sorted(canonical_nums)),
    )


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Embedding dimension mismatch in semantic cache: {len(vec_a)} vs {len(vec_b)}."
        )
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class _SemanticCacheEntry(BaseModel):
    """Immutable stored entry inside `SemanticResponseCache`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_query: str
    embedding: tuple[float, ...]
    signature: QueryEntitySignature
    response: AgentResponse


class SemanticCacheLookupHit(BaseModel):
    """Diagnostic metadata returned when `SemanticResponseCache` resolves a hit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    matched_query: str
    similarity: float
    cached_response: AgentResponse


class SemanticResponseCache:
    """In-memory vector cache guarded by deterministic ISIN/date/number signatures."""

    def __init__(
        self,
        *,
        embedder: EmbeddingPort,
        similarity_threshold: float = 0.90,
        strict_entity_guard: bool = True,
        max_entries: int = 256,
    ) -> None:
        if similarity_threshold <= 0.0 or similarity_threshold > 1.0:
            raise ValueError("similarity_threshold must be in (0.0, 1.0].")
        if max_entries <= 0:
            raise ValueError("max_entries must be a positive integer.")

        self._embedder = embedder
        self._threshold = similarity_threshold
        self._strict_entity_guard = strict_entity_guard
        self._max_entries = max_entries
        self._entries: list[_SemanticCacheEntry] = []
        self._hit_count = 0
        self._miss_count = 0
        self._guard_blocked_count = 0

    @property
    def size(self) -> int:
        """Return current number of cached responses."""
        return len(self._entries)

    @property
    def hit_count(self) -> int:
        """Return number of semantic cache hits."""
        return self._hit_count

    @property
    def miss_count(self) -> int:
        """Return number of semantic cache misses."""
        return self._miss_count

    @property
    def guard_blocked_count(self) -> int:
        """Return count of vector near-matches blocked by `QueryEntitySignature` mismatch."""
        return self._guard_blocked_count

    def lookup(self, user_query: str) -> SemanticCacheLookupHit | None:
        """Search for a semantically equivalent cached response above `similarity_threshold`."""
        cleaned = user_query.strip()
        if not cleaned:
            raise ValueError("user_query cannot be empty.")

        query_vec = self._embedder.embed_query(cleaned)
        query_sig = extract_query_entity_signature(cleaned)

        best_entry: _SemanticCacheEntry | None = None
        best_sim = -1.0
        blocked_by_guard = False

        for entry in self._entries:
            sim = _cosine_similarity(query_vec, entry.embedding)
            if sim < self._threshold:
                continue

            if self._strict_entity_guard and entry.signature != query_sig:
                blocked_by_guard = True
                continue

            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is None:
            if blocked_by_guard:
                self._guard_blocked_count += 1
            self._miss_count += 1
            return None

        self._hit_count += 1
        return SemanticCacheLookupHit(
            matched_query=best_entry.source_query,
            similarity=round(best_sim, 6),
            cached_response=best_entry.response,
        )

    def store(self, user_query: str, response: AgentResponse) -> bool:
        """Insert a verified `AgentResponse` into the cache; skip unverified responses."""
        cleaned = user_query.strip()
        if not cleaned:
            raise ValueError("user_query cannot be empty.")
        if not response.grounding_report.grounding_verified:
            return False

        vec = self._embedder.embed_query(cleaned)
        sig = extract_query_entity_signature(cleaned)

        if len(self._entries) >= self._max_entries:
            self._entries.pop(0)

        self._entries.append(
            _SemanticCacheEntry(
                source_query=cleaned,
                embedding=vec,
                signature=sig,
                response=response,
            )
        )
        return True


class CachedAgentOrchestrator:
    """Decorator wrapping an `AgentQueryPort` with `SemanticResponseCache`."""

    def __init__(
        self,
        *,
        delegate: AgentQueryPort,
        cache: SemanticResponseCache,
        clock: Callable[[], float] = time.perf_counter,
        trace_id_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._delegate = delegate
        self._cache = cache
        self._clock = clock
        self._trace_id_factory = trace_id_factory

    @property
    def cache(self) -> SemanticResponseCache:
        """Expose underlying `SemanticResponseCache` for white-box inspection."""
        return self._cache

    def run(self, user_query: str, *, top_k: int | None = None) -> AgentResponse:
        """Return a 0-token cached response on hit, or delegate and populate cache on miss."""
        cleaned = user_query.strip()
        if not cleaned:
            raise ValueError("user_query cannot be empty.")

        t0 = self._clock()
        hit = self._cache.lookup(cleaned)
        lookup_ms = round(max(0.0, (self._clock() - t0) * 1000.0), 3)

        if hit is not None:
            trace_id = self._trace_id_factory()
            base = hit.cached_response
            cache_span = StepTelemetrySpan(
                span_id=f"{trace_id}-span-1",
                step_name=str(AgentStateNode.SEMANTIC_CACHE_HIT),
                operation_name=GenAIOperationName.CACHE,
                latency_ms=lookup_ms,
                token_usage=None,
                attributes={
                    "aegis.cache.hit": True,
                    "aegis.cache.similarity": hit.similarity,
                },
            )
            cached_trace = AgentExecutionTrace(
                trace_id=trace_id,
                gen_ai_system=base.trace.gen_ai_system,
                spans=(cache_span,),
                retrieved_chunks=base.trace.retrieved_chunks,
                tool_calls=base.trace.tool_calls,
                total_latency_ms=lookup_ms,
                total_input_tokens=0,
                total_output_tokens=0,
                total_tokens=0,
                theoretical_cost_usd=Decimal("0.000000"),
                actual_billed_cost_usd=Decimal("0.000000"),
            )
            return AgentResponse(
                user_query=cleaned,
                intent_plan=base.intent_plan,
                refused_by_guardrail=base.refused_by_guardrail,
                visited_states=(AgentStateNode.SEMANTIC_CACHE_HIT, *base.visited_states),
                resolved_isin_filter=base.resolved_isin_filter,
                retrieved_chunks=base.retrieved_chunks,
                executed_tools=base.executed_tools,
                answer_markdown=base.answer_markdown,
                citations=base.citations,
                grounding_report=base.grounding_report,
                regulatory_disclaimer=base.regulatory_disclaimer,
                llm_usages=(),
                total_input_tokens=0,
                total_output_tokens=0,
                total_tokens=0,
                trace=cached_trace,
            )

        fresh_response = self._delegate.run(cleaned, top_k=top_k)
        self._cache.store(cleaned, fresh_response)
        return fresh_response


class SmallToLargeRoutingLLMAdapter:
    """Decorator implementing `LLMProviderPort` via Small-to-Large model cascading.

    Routing rules:
    - `IntentAndQueryPlan` (State 1): routed to `small_llm` (fast enum + keyword planning).
    - `generate_with_tools` (State 3): ALWAYS routed to `large_llm` (exact `StrictDecimal`
      tool parameterization across 11 financial and Spanish IRPF engines).
    - `SynthesizedAnswerDraft` (State 4): routed to `small_llm` when no deterministic tools
      ran (`Deterministic Tool Outputs: None`), and escalated to `large_llm` whenever tool
      outputs must be woven into quantitative/tax explanations (unless overridden).
    """

    def __init__(
        self,
        *,
        small_llm: LLMProviderPort,
        large_llm: LLMProviderPort,
        route_non_tool_synthesis_to_small: bool = True,
    ) -> None:
        self._small_llm = small_llm
        self._large_llm = large_llm
        self._route_non_tool_synthesis_to_small = route_non_tool_synthesis_to_small
        self._small_call_count = 0
        self._large_call_count = 0

    @property
    def small_call_count(self) -> int:
        """Return total invocations routed to `small_llm`."""
        return self._small_call_count

    @property
    def large_call_count(self) -> int:
        """Return total invocations routed to `large_llm`."""
        return self._large_call_count

    def _should_use_small_for_structured(
        self,
        prompt: str,
        response_model: type[BaseModel],
    ) -> bool:
        if response_model is IntentAndQueryPlan:
            return True
        if response_model is SynthesizedAnswerDraft and self._route_non_tool_synthesis_to_small:
            has_executed_tools = "Deterministic Tool Outputs:\n-" in prompt
            return not has_executed_tools
        return False

    def generate_structured[T: BaseModel](
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
    ) -> StructuredLLMResponse[T]:
        """Route structured generation to `small_llm` or `large_llm` by task complexity."""
        if self._should_use_small_for_structured(prompt, response_model):
            self._small_call_count += 1
            return self._small_llm.generate_structured(
                prompt=prompt,
                response_model=response_model,
                system_instruction=system_instruction,
            )

        self._large_call_count += 1
        return self._large_llm.generate_structured(
            prompt=prompt,
            response_model=response_model,
            system_instruction=system_instruction,
        )

    def generate_with_tools(
        self,
        *,
        prompt: str,
        tools: Sequence[ToolSpecification],
        system_instruction: str | None = None,
    ) -> ToolCallingLLMResponse:
        """Always escalate deterministic tool selection & parameterization to `large_llm`."""
        self._large_call_count += 1
        return self._large_llm.generate_with_tools(
            prompt=prompt,
            tools=tools,
            system_instruction=system_instruction,
        )
