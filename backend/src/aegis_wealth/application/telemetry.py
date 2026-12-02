"""White-box agent telemetry and OpenTelemetry GenAI (`gen_ai.*`) trace contracts (Subtask 3.3).

Implements step-level latency measurement via injectable monotonic clocks, token and
unit-economics accounting in exact `Decimal` (ADR-0003 zero actual spend vs. theoretical
pay-as-you-go shadow pricing), RRF hybrid retrieval score telemetry, and canonical
OpenTelemetry GenAI attribute export.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from aegis_wealth.application.ports import ScoredChunk, TokenUsage
from aegis_wealth.domain.value_objects import DecimalInput, Isin, parse_strict_decimal

USD_MICRO_QUANTUM = Decimal("0.000001")
ONE_MILLION = Decimal("1000000")

type OTelAttributeValue = str | int | float | bool


class GenAIOperationName(StrEnum):
    """Canonical operation names aligned with OpenTelemetry GenAI semantic conventions."""

    CHAT = "chat"
    RETRIEVAL = "retrieval"
    EXECUTE_TOOL = "execute_tool"
    GUARDRAIL = "guardrail"
    VERIFICATION = "verification"
    CACHE = "cache"


class ModelPricing(BaseModel):
    """Reference per-1M-token tariff for unit-economics shadow pricing (ADR-0003 & ADR-0010).

    Defaults to Google Gemini 2.5 Flash public pay-as-you-go rates ($0.15 / 1M input tokens,
    $0.60 / 1M output tokens) so execution traces can prove the `< $0.003 USD` per query SLO
    while actual billed expenditure on the Gemini Free Tier remains `$0.000000`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_cost_per_million_usd: Decimal = Decimal("0.15")
    output_cost_per_million_usd: Decimal = Decimal("0.60")
    model_tariffs: dict[str, tuple[Decimal, Decimal]] = Field(
        default_factory=dict,
        exclude=True,
    )

    def __init__(
        self,
        *,
        input_cost_per_million_usd: DecimalInput = Decimal("0.15"),
        output_cost_per_million_usd: DecimalInput = Decimal("0.60"),
        model_tariffs: Mapping[str, tuple[DecimalInput, DecimalInput]] | None = None,
    ) -> None:
        parsed_tariffs: dict[str, tuple[Decimal, Decimal]] = {}
        if model_tariffs is not None:
            for model_id, (raw_in, raw_out) in model_tariffs.items():
                key = model_id.strip()
                if not key:
                    raise ValueError("Model tariff key cannot be empty.")
                in_dec = parse_strict_decimal(raw_in)
                out_dec = parse_strict_decimal(raw_out)
                if in_dec < Decimal(0) or out_dec < Decimal(0):
                    raise ValueError("Token pricing rates cannot be negative.")
                parsed_tariffs[key] = (in_dec, out_dec)

        super().__init__(
            input_cost_per_million_usd=input_cost_per_million_usd,  # type: ignore[arg-type]
            output_cost_per_million_usd=output_cost_per_million_usd,  # type: ignore[arg-type]
            model_tariffs=parsed_tariffs,
        )

    @classmethod
    def gemini_tier_catalog(cls) -> Self:
        """Return `ModelPricing` populated with Gemini 2.5 and 3.x tier rates."""
        return cls(
            input_cost_per_million_usd="0.15",
            output_cost_per_million_usd="0.60",
            model_tariffs={
                "gemini-3.5-flash-lite": ("0.30", "2.50"),
                "gemini-3.8-flash": ("0.75", "3.75"),
                "gemini-3.1-pro-preview": ("2.00", "12.00"),
                "gemini-2.5-flash-lite": ("0.075", "0.30"),
                "fake-gemini-2.5-flash-lite": ("0.075", "0.30"),
                "gemini-2.5-flash": ("0.15", "0.60"),
                "fake-gemini-2.5-flash": ("0.15", "0.60"),
                "gemini-2.5-pro": ("1.25", "10.00"),
                "fake-gemini-2.5-pro": ("1.25", "10.00"),
            },
        )

    @field_validator("input_cost_per_million_usd", "output_cost_per_million_usd", mode="before")
    @classmethod
    def _validate_non_negative_decimal(cls, value: object) -> Decimal:
        parsed = parse_strict_decimal(value)
        if parsed < Decimal(0):
            raise ValueError("Token pricing rates cannot be negative.")
        return parsed

    @field_serializer("input_cost_per_million_usd", "output_cost_per_million_usd")
    def _serialize_decimal(self, value: Decimal) -> str:
        return str(value)

    def rates_for_model(self, model_name: str) -> tuple[Decimal, Decimal]:
        """Resolve `(input_per_1m, output_per_1m)` for `model_name` or default rates."""
        return self.model_tariffs.get(
            model_name.strip(),
            (self.input_cost_per_million_usd, self.output_cost_per_million_usd),
        )

    def calculate_theoretical_cost_usd(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
    ) -> Decimal:
        """Compute theoretical pay-as-you-go USD cost quantized to 6 decimal places."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts cannot be negative.")
        raw_usd = (
            (Decimal(input_tokens) * self.input_cost_per_million_usd)
            + (Decimal(output_tokens) * self.output_cost_per_million_usd)
        ) / ONE_MILLION
        return raw_usd.quantize(USD_MICRO_QUANTUM, rounding=ROUND_HALF_UP)

    def calculate_usages_theoretical_cost_usd(
        self,
        usages: Sequence[TokenUsage],
    ) -> Decimal:
        """Sum exact per-span USD cost across `usages`, quantizing once at the boundary."""
        raw_total = Decimal(0)
        for usage in usages:
            in_rate, out_rate = self.rates_for_model(usage.model_name)
            raw_total += (
                (Decimal(usage.input_tokens) * in_rate) + (Decimal(usage.output_tokens) * out_rate)
            ) / ONE_MILLION
        return raw_total.quantize(USD_MICRO_QUANTUM, rounding=ROUND_HALF_UP)


class RetrievedChunkTelemetry(BaseModel):
    """White-box telemetry record for a single hybrid-retrieved KID chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    document_id: str
    isin: Isin
    section_id: str
    section_heading: str
    page_number: int
    bm25_score: float
    vector_score: float
    rrf_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None

    @classmethod
    def from_scored_chunk(cls, scored: ScoredChunk) -> Self:
        """Build a compact telemetry summary from a `ScoredChunk`."""
        meta = scored.chunk.metadata
        return cls(
            chunk_id=scored.chunk.chunk_id,
            document_id=meta.document_id,
            isin=meta.isin,
            section_id=meta.section_id,
            section_heading=meta.section_heading,
            page_number=meta.page_number,
            bm25_score=scored.bm25_score,
            vector_score=scored.vector_score,
            rrf_score=scored.rrf_score,
            bm25_rank=scored.bm25_rank,
            vector_rank=scored.vector_rank,
        )


class ToolCallTelemetry(BaseModel):
    """Telemetry record for a single deterministic in-process tool execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    normalized_arguments: dict[str, object]
    serialized_output: dict[str, object]
    latency_ms: float

    @model_validator(mode="after")
    def _validate_non_negative_latency(self) -> Self:
        if self.latency_ms < 0.0:
            raise ValueError("latency_ms cannot be negative.")
        return self


class StepTelemetrySpan(BaseModel):
    """Timed execution span for a single node in the deterministic agent state machine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    span_id: str
    step_name: str
    operation_name: GenAIOperationName
    latency_ms: float
    token_usage: TokenUsage | None = None
    attributes: dict[str, OTelAttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_span(self) -> Self:
        if not self.span_id.strip():
            raise ValueError("span_id cannot be empty.")
        if not self.step_name.strip():
            raise ValueError("step_name cannot be empty.")
        if self.latency_ms < 0.0:
            raise ValueError("latency_ms cannot be negative.")
        return self

    def to_otel_attributes(
        self,
        *,
        gen_ai_system: str = "google_gemini",
    ) -> dict[str, OTelAttributeValue]:
        """Export span attributes mapped to OpenTelemetry `gen_ai.*` semantic conventions."""
        otel: dict[str, OTelAttributeValue] = {
            "gen_ai.system": gen_ai_system,
            "gen_ai.operation.name": str(self.operation_name),
            "gen_ai.agent.step": self.step_name,
            "aegis.span.id": self.span_id,
            "aegis.span.latency_ms": self.latency_ms,
        }
        if self.token_usage is not None:
            otel["gen_ai.request.model"] = self.token_usage.model_name
            otel["gen_ai.usage.input_tokens"] = self.token_usage.input_tokens
            otel["gen_ai.usage.output_tokens"] = self.token_usage.output_tokens
            otel["gen_ai.usage.total_tokens"] = self.token_usage.total_tokens

        for key, val in self.attributes.items():
            otel[key] = val
        return otel


class AgentExecutionTrace(BaseModel):
    """Complete white-box execution trace for a single agent turn (Subtask 3.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trace_id: str
    gen_ai_system: str = "google_gemini"
    spans: tuple[StepTelemetrySpan, ...]
    retrieved_chunks: tuple[RetrievedChunkTelemetry, ...] = ()
    tool_calls: tuple[ToolCallTelemetry, ...] = ()
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    theoretical_cost_usd: Decimal
    actual_billed_cost_usd: Decimal = Decimal("0.000000")

    @field_validator("theoretical_cost_usd", "actual_billed_cost_usd", mode="before")
    @classmethod
    def _validate_cost_decimals(cls, value: object) -> Decimal:
        parsed = parse_strict_decimal(value)
        if parsed < Decimal(0):
            raise ValueError("USD cost cannot be negative.")
        return parsed.quantize(USD_MICRO_QUANTUM, rounding=ROUND_HALF_UP)

    @field_serializer("theoretical_cost_usd", "actual_billed_cost_usd")
    def _serialize_cost(self, value: Decimal) -> str:
        return str(value)

    @model_validator(mode="after")
    def _validate_trace_invariants(self) -> Self:
        if not self.trace_id.strip():
            raise ValueError("trace_id cannot be empty.")
        if self.total_latency_ms < 0.0:
            raise ValueError("total_latency_ms cannot be negative.")
        if self.total_input_tokens < 0 or self.total_output_tokens < 0:
            raise ValueError("Token totals cannot be negative.")
        if self.total_tokens != self.total_input_tokens + self.total_output_tokens:
            raise ValueError("total_tokens must equal total_input_tokens + total_output_tokens.")
        return self

    def to_otel_trace_dict(self) -> dict[str, object]:
        """Export the full trace as an OpenTelemetry `gen_ai.*` compatible dictionary."""
        return {
            "trace_id": self.trace_id,
            "attributes": {
                "gen_ai.system": self.gen_ai_system,
                "gen_ai.usage.input_tokens": self.total_input_tokens,
                "gen_ai.usage.output_tokens": self.total_output_tokens,
                "gen_ai.usage.total_tokens": self.total_tokens,
                "aegis.trace.total_latency_ms": self.total_latency_ms,
                "aegis.trace.theoretical_cost_usd": str(self.theoretical_cost_usd),
                "aegis.trace.actual_billed_cost_usd": str(self.actual_billed_cost_usd),
                "aegis.retrieval.chunk_count": len(self.retrieved_chunks),
                "aegis.tools.call_count": len(self.tool_calls),
            },
            "spans": [
                {
                    "span_id": span.span_id,
                    "name": span.step_name,
                    "latency_ms": span.latency_ms,
                    "attributes": span.to_otel_attributes(gen_ai_system=self.gen_ai_system),
                }
                for span in self.spans
            ],
        }
