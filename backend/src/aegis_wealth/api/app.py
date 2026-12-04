"""FastAPI driving adapter, security middlewares, and HTTP endpoints (Subtasks 3.4 & 5.2).

Implements ADR-0003 (Live local backend + Trace Replay catalog endpoint),
ADR-0004 (Hexagonal API boundary), and defense-in-depth loopback security so
browser tabs from external origins can never invoke or probe the local API.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from aegis_wealth.adapters.llm import GeminiAPIError
from aegis_wealth.api.dependencies import (
    get_agent_orchestrator,
    get_api_runtime_metadata,
    get_tool_registry,
    get_trace_replay_catalog,
)
from aegis_wealth.api.schemas import AgentQueryRequest, ApiRuntimeMode, HealthResponse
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

LOOPBACK_ORIGIN_REGEX = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"
_COMPILED_LOOPBACK_ORIGIN = re.compile(LOOPBACK_ORIGIN_REGEX)
_GOOGLE_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{12,}")
_API_HEADER_SECRET_PATTERN = re.compile(r"(x-goog-api-key\s*[:=]\s*)\S+", re.IGNORECASE)

router = APIRouter(prefix="/api/v1", tags=["v1"])


def sanitize_error_detail(message: str) -> str:
    """Redact any potential API-key token from error strings as defense in depth."""
    redacted_key = _GOOGLE_API_KEY_PATTERN.sub("[REDACTED_API_KEY]", message)
    return _API_HEADER_SECRET_PATTERN.sub(r"\1[REDACTED_API_KEY]", redacted_key)


def is_allowed_loopback_origin(origin: str) -> bool:
    """Return True if `origin` strictly matches `http://localhost` or `http://127.0.0.1`."""
    return _COMPILED_LOOPBACK_ORIGIN.fullmatch(origin.strip()) is not None


@router.get("/health")
def health_check(
    registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
    catalog: Annotated[TraceReplayCatalog, Depends(get_trace_replay_catalog)],
    runtime_meta: Annotated[tuple[ApiRuntimeMode, str], Depends(get_api_runtime_metadata)],
) -> HealthResponse:
    """Return service health, runtime mode, registered tool count, and scenario count."""
    runtime_mode, active_model = runtime_meta
    return HealthResponse(
        runtime_mode=runtime_mode,
        active_model=active_model,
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
            detail=sanitize_error_detail(str(exc)),
        ) from exc
    except (ToolArgumentsValidationError, ToolDomainExecutionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=sanitize_error_detail(str(exc)),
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
            detail=sanitize_error_detail(str(exc)),
        ) from exc
    except GeminiAPIError as exc:
        http_status = (
            status.HTTP_429_TOO_MANY_REQUESTS
            if exc.status_code == 429
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(
            status_code=http_status,
            detail=sanitize_error_detail(str(exc)),
        ) from exc


@router.get("/traces/replay")
def list_trace_replays(
    catalog: Annotated[TraceReplayCatalog, Depends(get_trace_replay_catalog)],
) -> TraceReplayCatalog:
    """Return the pre-recorded 4-scenario `TraceReplayCatalog` for the White-Box Inspector."""
    return catalog


def create_app() -> FastAPI:
    """Create and configure the Aegis Wealth FastAPI application with loopback security."""
    application = FastAPI(
        title="Aegis Wealth API",
        version="0.1.0",
        description=(
            "Agentic AI & Hybrid RAG platform for the European (Spanish-market) retail "
            "investment ecosystem."
        ),
    )

    @application.middleware("http")
    async def enforce_loopback_origin(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        origin = request.headers.get("origin")
        if origin is not None and not is_allowed_loopback_origin(origin):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={
                    "detail": (
                        "Forbidden cross-origin request: Aegis Wealth Live API accepts "
                        "local loopback origins (localhost / 127.0.0.1) only."
                    )
                },
            )
        return await call_next(request)

    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOOPBACK_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    application.include_router(router)
    return application


app = create_app()
