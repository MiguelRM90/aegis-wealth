"""Tests for FastAPI endpoints, Composition Root DI, and Trace Replay export (Subtask 3.4)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import anyio
import httpx
import pytest
from fastapi import FastAPI

from aegis_wealth.api import (
    build_curated_trace_replay_catalog,
    create_app,
    get_agent_orchestrator,
)
from aegis_wealth.application import (
    TraceReplayCatalog,
    TraceReplayScenario,
    load_trace_replay_catalog,
    save_trace_replay_catalog,
)


class _AsgiTestClient:
    """Strictly typed synchronous test wrapper over `httpx.ASGITransport`."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def get(self, url: str) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.get(url)

        return anyio.run(_call)

    def post(self, url: str, *, json: dict[str, object]) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.post(url, json=json)

        return anyio.run(_call)


def test_health_and_tools_listing_endpoints() -> None:
    client = _AsgiTestClient(create_app())

    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {
        "status": "ok",
        "service": "aegis-wealth-api",
        "version": "0.1.0",
        "registered_tool_count": 11,
        "replay_scenario_count": 4,
    }

    tools_resp = client.get("/api/v1/tools")
    assert tools_resp.status_code == 200
    tools_payload = cast(list[dict[str, object]], tools_resp.json())
    assert len(tools_payload) == 11
    assert tools_payload[0]["name"] == "inspect_isin"


def test_execute_tool_endpoint_success_and_error_mappings() -> None:
    client = _AsgiTestClient(create_app())

    # 1. Successful deterministic tool execution
    ok_resp = client.post(
        "/api/v1/tools/execute",
        json={
            "tool_name": "calculate_ter_drag",
            "arguments": {
                "initial_capital_amount": "10000.00",
                "annual_gross_return_rate": "0.07",
                "annual_ter_rate": "0.0020",
                "years": 20,
            },
        },
    )
    assert ok_resp.status_code == 200
    body = cast(dict[str, object], ok_resp.json())
    assert body["tool_name"] == "calculate_ter_drag"
    serialized_out = cast(dict[str, object], body["serialized_output"])
    assert serialized_out["net_terminal_wealth"] == {
        "amount": "37275.64",
        "currency": "EUR",
    }

    # 2. Unknown tool -> 404 Not Found
    not_found_resp = client.post(
        "/api/v1/tools/execute",
        json={"tool_name": "unknown_tool", "arguments": {}},
    )
    assert not_found_resp.status_code == 404
    not_found_body = cast(dict[str, str], not_found_resp.json())
    assert "not registered" in not_found_body["detail"]

    # 3. Binary float argument -> 422 Unprocessable Content
    float_resp = client.post(
        "/api/v1/tools/execute",
        json={
            "tool_name": "calculate_ter_drag",
            "arguments": {
                "initial_capital_amount": 10000.0,
                "annual_gross_return_rate": "0.07",
                "annual_ter_rate": "0.0020",
                "years": 20,
            },
        },
    )
    assert float_resp.status_code == 422
    float_body = cast(dict[str, str], float_resp.json())
    assert "Float and boolean values are forbidden" in float_body["detail"]

    # 4. Domain invariant violation (ETF in Art. 94 fund transfer) -> 422
    domain_err_resp = client.post(
        "/api/v1/tools/execute",
        json={
            "tool_name": "execute_fund_transfer",
            "arguments": {
                "source_lots": [
                    {
                        "acquisition_date": "2022-01-01",
                        "shares_quantity": "10.000000",
                        "cost_basis_amount": "1000.00",
                    }
                ],
                "source_vehicle_type": "ETF",
                "target_vehicle_type": "INDEX_FUND",
                "source_nav_amount": "120.00",
                "target_nav_amount": "100.00",
            },
        },
    )
    assert domain_err_resp.status_code == 422
    domain_err_body = cast(dict[str, str], domain_err_resp.json())
    assert "listed ETFs are excluded" in domain_err_body["detail"]


def test_agent_query_endpoint_and_dependency_override() -> None:
    app = create_app()
    client = _AsgiTestClient(app)

    resp = client.post(
        "/api/v1/agent/query",
        json={"query": "¿Cuál es el TER del ETF IE00BK5BQT80?", "top_k": 3},
    )
    assert resp.status_code == 200
    payload = cast(dict[str, object], resp.json())
    assert payload["refused_by_guardrail"] is False
    trace = cast(dict[str, object], payload["trace"])
    assert trace["actual_billed_cost_usd"] == "0.000000"

    # Whitespace-only query triggers 422
    empty_resp = client.post(
        "/api/v1/agent/query",
        json={"query": "   ", "top_k": 3},
    )
    assert empty_resp.status_code == 422

    # Verify dependency_overrides compatibility (equivalent to ASP.NET ConfigureTestServices)
    default_orch = get_agent_orchestrator()
    app.dependency_overrides[get_agent_orchestrator] = lambda: default_orch
    override_resp = client.post(
        "/api/v1/agent/query",
        json={"query": "Consulta con override de dependencia"},
    )
    assert override_resp.status_code == 200
    app.dependency_overrides.clear()


def test_trace_replay_endpoint_and_json_catalog_round_trip(tmp_path: Path) -> None:
    client = _AsgiTestClient(create_app())

    replay_resp = client.get("/api/v1/traces/replay")
    assert replay_resp.status_code == 200
    catalog = TraceReplayCatalog.model_validate(replay_resp.json())
    assert catalog.schema_version == "1.0.0"
    assert len(catalog.scenarios) == 4

    tags = [s.workflow_tag for s in catalog.scenarios]
    assert tags == [
        "WORKFLOW_C_FACTUAL_KID",
        "WORKFLOW_A_TER_DRAG",
        "WORKFLOW_B_ETF_VS_FUND_IRPF",
        "GUARDRAIL_MIFID_II_REFUSAL",
    ]
    assert catalog.scenarios[3].response.refused_by_guardrail is True

    # Round-trip save and load to tmp_path
    out_file = tmp_path / "traces" / "replay.json"
    save_trace_replay_catalog(catalog, out_file)
    loaded = load_trace_replay_catalog(out_file)
    assert loaded == catalog

    # Verify committed backend/data/trace_replay_catalog.json matches canonical catalog
    canonical_path = Path(__file__).resolve().parents[2] / "data" / "trace_replay_catalog.json"
    assert canonical_path.is_file()
    committed_catalog = load_trace_replay_catalog(canonical_path)
    assert committed_catalog.model_dump(mode="json") == (
        build_curated_trace_replay_catalog().model_dump(mode="json")
    )


def test_trace_replay_validation_guards() -> None:
    catalog = build_curated_trace_replay_catalog()
    sample_scenario = catalog.scenarios[0]

    with pytest.raises(ValueError, match="scenario_id cannot be empty"):
        TraceReplayScenario(
            scenario_id="  ",
            title=sample_scenario.title,
            description=sample_scenario.description,
            workflow_tag=sample_scenario.workflow_tag,
            response=sample_scenario.response,
            otel_trace=sample_scenario.otel_trace,
        )

    with pytest.raises(ValueError, match="title cannot be empty"):
        TraceReplayScenario(
            scenario_id="id-1",
            title="  ",
            description=sample_scenario.description,
            workflow_tag=sample_scenario.workflow_tag,
            response=sample_scenario.response,
            otel_trace=sample_scenario.otel_trace,
        )

    with pytest.raises(ValueError, match="description cannot be empty"):
        TraceReplayScenario(
            scenario_id="id-1",
            title=sample_scenario.title,
            description="  ",
            workflow_tag=sample_scenario.workflow_tag,
            response=sample_scenario.response,
            otel_trace=sample_scenario.otel_trace,
        )

    with pytest.raises(ValueError, match="workflow_tag cannot be empty"):
        TraceReplayScenario(
            scenario_id="id-1",
            title=sample_scenario.title,
            description=sample_scenario.description,
            workflow_tag="  ",
            response=sample_scenario.response,
            otel_trace=sample_scenario.otel_trace,
        )

    with pytest.raises(ValueError, match="schema_version cannot be empty"):
        TraceReplayCatalog(schema_version="  ", scenarios=(sample_scenario,))

    with pytest.raises(ValueError, match="must contain at least one scenario"):
        TraceReplayCatalog(scenarios=())

    with pytest.raises(ValueError, match="Duplicate scenario_id"):
        TraceReplayCatalog(scenarios=(sample_scenario, sample_scenario))
