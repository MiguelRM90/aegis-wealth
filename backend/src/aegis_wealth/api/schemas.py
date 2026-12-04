"""HTTP request and response schemas for the FastAPI driving adapter (Subtasks 3.4 & 5.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

type ApiRuntimeMode = Literal["offline_fake", "live_gemini"]


class HealthResponse(BaseModel):
    """Health check payload reporting active tools, replay scenarios, and runtime mode.

    Never exposes API keys, credentials, or internal environment variables.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = "ok"
    service: str = "aegis-wealth-api"
    version: str = "0.1.0"
    runtime_mode: ApiRuntimeMode = "offline_fake"
    active_model: str = "gemini-2.5-flash"
    registered_tool_count: int
    replay_scenario_count: int


class AgentQueryRequest(BaseModel):
    """HTTP request payload for `POST /api/v1/agent/query`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural-language European retail investment or Spanish IRPF query.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of hybrid RAG chunks to retrieve.",
    )
