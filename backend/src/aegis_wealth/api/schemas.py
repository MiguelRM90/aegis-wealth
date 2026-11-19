"""HTTP request and response schemas for the FastAPI driving adapter (Subtask 3.4)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Health check payload reporting active tools and replay scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = "ok"
    service: str = "aegis-wealth-api"
    version: str = "0.1.0"
    registered_tool_count: int
    replay_scenario_count: int


class AgentQueryRequest(BaseModel):
    """HTTP request payload for `POST /api/v1/agent/query`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(
        description="Natural-language European retail investment or Spanish IRPF query."
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of hybrid RAG chunks to retrieve.",
    )
