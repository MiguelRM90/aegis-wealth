"""FastAPI driving adapter and HTTP endpoint definitions (Subtask 3.4).

Implements ADR-0003 (Live local backend + Trace Replay catalog endpoint) and
ADR-0004 (Hexagonal API boundary).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, status

from aegis_wealth.api.dependencies import (
    get_agent_orchestrator,
    get_tool_registry,
    get_trace_replay_catalog,
)
from aegis_wealth.api.schemas import AgentQueryRequest, HealthResponse
from aegis_wealth.application.agent_orchestrator import AgentOrchestrator, AgentResponse
from aegis_wealth.application.ports import ToolCallRequest, ToolSpecification
from aegis_wealth.application.tool_registry import (
    ToolArgumentsValidationError,
    ToolDomainExecutionError,
    ToolExecutionResult,
    ToolRegistry,
    UnknownToolError,
)
from aegis_wealth.application.trace_replay import TraceReplayCatalog

router = APIRouter(prefix="/api/v1", tags=["v1"])


@router.get("/health")
def health_check(
    registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
    catalog: Annotated[TraceReplayCatalog, Depends(get_trace_replay_catalog)],
) -> HealthResponse:
    """Return service health, registered tool count, and Trace Replay scenario count."""
    return HealthResponse(
        registered_tool_count=len(registry.list_tool_names()),
        replay_scenario_count=len(catalog.scenarios),
    )


@router.get("/tools")
def list_tools(
    registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
) -> tuple[ToolSpecification, ...]:
    """List all registered deterministic tools and their Pydantic-generated JSON Schemas."""
    return registry.list_specifications()


@router.post("/tools/execute")
def execute_tool(
    call: ToolCallRequest,
    registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
) -> ToolExecutionResult:
    """Execute a single deterministic domain tool directly via the in-process `ToolRegistry`."""
    try:
        return registry.execute(call)
    except UnknownToolError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (ToolArgumentsValidationError, ToolDomainExecutionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post("/agent/query")
def query_agent(
    request: AgentQueryRequest,
    orchestrator: Annotated[AgentOrchestrator, Depends(get_agent_orchestrator)],
) -> AgentResponse:
    """Run the deterministic agent state machine and return the response with telemetry."""
    try:
        return orchestrator.run(request.query, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.get("/traces/replay")
def list_trace_replays(
    catalog: Annotated[TraceReplayCatalog, Depends(get_trace_replay_catalog)],
) -> TraceReplayCatalog:
    """Return the pre-recorded 4-scenario `TraceReplayCatalog` for the White-Box Inspector."""
    return catalog


def create_app() -> FastAPI:
    """Create and configure the Aegis Wealth FastAPI application."""
    application = FastAPI(
        title="Aegis Wealth API",
        version="0.1.0",
        description=(
            "Agentic AI & Hybrid RAG platform for the European (Spanish-market) retail "
            "investment ecosystem."
        ),
    )
    application.include_router(router)
    return application


app = create_app()
