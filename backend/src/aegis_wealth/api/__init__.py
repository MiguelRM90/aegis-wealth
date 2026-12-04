"""API layer: FastAPI routers, request/response schemas, and composition root."""

from aegis_wealth.api.app import (
    LOOPBACK_ORIGIN_REGEX,
    app,
    create_app,
    is_allowed_loopback_origin,
    router,
    sanitize_error_detail,
)
from aegis_wealth.api.dependencies import (
    build_curated_trace_replay_catalog,
    build_live_agent_orchestrator,
    build_manifest_knowledge_store,
    build_seeded_knowledge_store,
    get_agent_orchestrator,
    get_api_runtime_metadata,
    get_tool_registry,
    get_trace_replay_catalog,
    is_live_api_mode_enabled,
)
from aegis_wealth.api.schemas import AgentQueryRequest, ApiRuntimeMode, HealthResponse
from aegis_wealth.api.server import validate_loopback_host
from aegis_wealth.api.trace_exporter import (
    assert_zero_secret_leakage,
    build_live_trace_replay_catalog,
    export_trace_catalog_safely,
)

__all__ = [
    "LOOPBACK_ORIGIN_REGEX",
    "AgentQueryRequest",
    "ApiRuntimeMode",
    "HealthResponse",
    "app",
    "assert_zero_secret_leakage",
    "build_curated_trace_replay_catalog",
    "build_live_agent_orchestrator",
    "build_live_trace_replay_catalog",
    "build_manifest_knowledge_store",
    "build_seeded_knowledge_store",
    "create_app",
    "export_trace_catalog_safely",
    "get_agent_orchestrator",
    "get_api_runtime_metadata",
    "get_tool_registry",
    "get_trace_replay_catalog",
    "is_allowed_loopback_origin",
    "is_live_api_mode_enabled",
    "router",
    "sanitize_error_detail",
    "validate_loopback_host",
]
