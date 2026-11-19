"""API layer: FastAPI routers, request/response schemas, and composition root."""

from aegis_wealth.api.app import app, create_app, router
from aegis_wealth.api.dependencies import (
    build_curated_trace_replay_catalog,
    build_seeded_knowledge_store,
    get_agent_orchestrator,
    get_tool_registry,
    get_trace_replay_catalog,
)
from aegis_wealth.api.schemas import AgentQueryRequest, HealthResponse

__all__ = [
    "AgentQueryRequest",
    "HealthResponse",
    "app",
    "build_curated_trace_replay_catalog",
    "build_seeded_knowledge_store",
    "create_app",
    "get_agent_orchestrator",
    "get_tool_registry",
    "get_trace_replay_catalog",
    "router",
]
