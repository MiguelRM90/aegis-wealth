"""Tests for FastAPI endpoints, loopback security, DI, and Trace Replay export."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import anyio
import httpx
import pytest
from fastapi import FastAPI

from aegis_wealth.adapters.llm import GeminiAPIError
from aegis_wealth.api import (
    assert_zero_secret_leakage,
    build_curated_trace_replay_catalog,
    create_app,
    export_trace_catalog_safely,
    get_agent_orchestrator,
    sanitize_error_detail,
    validate_loopback_host,
)
from aegis_wealth.application import (
    AgentOrchestrator,
    TraceReplayCatalog,
    TraceReplayScenario,
    load_trace_replay_catalog,
    save_trace_replay_catalog,
)


class _AsgiTestClient:
    """Strictly typed synchronous test wrapper over `httpx.ASGITransport`."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.get(url, headers=headers)

        return anyio.run(_call)

    def post(
        self,
        url: str,
        *,
        json: dict[str, object],
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                return await client.post(url, json=json, headers=headers)

        return anyio.run(_call)


def test_health_and_tools_listing_endpoints() -> None:
    client = _AsgiTestClient(create_app())

    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {
        "status": "ok",
        "service": "aegis-wealth-api",
        "version": "0.1.0",
        "runtime_mode": "offline_fake",
        "active_model": "gemini-2.5-flash",
        "registered_tool_count": 11,
        "replay_scenario_count": 4,
    }

    tools_resp = client.get("/api/v1/tools")
    assert tools_resp.status_code == 200
    tools_payload = cast(list[dict[str, object]], tools_resp.json())
    assert len(tools_payload) == 11
    assert tools_payload[0]["name"] == "inspect_isin"


def test_loopback_origin_guard_and_strict_cors_headers() -> None:
    client = _AsgiTestClient(create_app())

    # Allowed Angular dev server origin
    allowed_resp = client.get(
        "/api/v1/health",
        headers={"Origin": "http://localhost:4200"},
    )
    assert allowed_resp.status_code == 200
    assert allowed_resp.headers.get("access-control-allow-origin") == "http://localhost:4200"

    # External website tab attempting drive-by localhost abuse -> blocked with 403
    for untrusted_origin in (
        "https://attacker.example",
        "http://192.168.1.44:4200",
        "null",
    ):
        blocked_resp = client.post(
            "/api/v1/agent/query",
            json={"query": "¿Cuál es el TER del ETF IE00BK5BQT80?"},
            headers={"Origin": untrusted_origin},
        )
        assert blocked_resp.status_code == 403
        assert "loopback origins" in cast(dict[str, str], blocked_resp.json())["detail"]


def test_api_key_redaction_and_loopback_host_enforcement(tmp_path: Path) -> None:
    fake_secret = "AIzaSyDummyTestKey1234567890abcdef"
    leaked_msg = f"Upstream error with key={fake_secret} and x-goog-api-key: {fake_secret}"
    sanitized = sanitize_error_detail(leaked_msg)
    assert fake_secret not in sanitized
    assert "[REDACTED_API_KEY]" in sanitized

    # Verify GeminiAPIError mapping (429 & 502) never leaks credentials in HTTP responses
    class _FailingOrchestrator:
        def run(self, user_query: str, *, top_k: int = 5) -> object:
            raise GeminiAPIError(f"Quota exceeded for {fake_secret}", status_code=429)

    app = create_app()
    app.dependency_overrides[get_agent_orchestrator] = lambda: cast(
        AgentOrchestrator, _FailingOrchestrator()
    )
    client = _AsgiTestClient(app)
    err_resp = client.post(
        "/api/v1/agent/query",
        json={"query": "Consulta de prueba"},
    )
    assert err_resp.status_code == 429
    err_detail = cast(dict[str, str], err_resp.json())["detail"]
    assert fake_secret not in err_detail
    assert "[REDACTED_API_KEY]" in err_detail

    # Server bind guard rejects 0.0.0.0 and external IPs
    assert validate_loopback_host("127.0.0.1") == "127.0.0.1"
    assert validate_loopback_host("localhost") == "localhost"
    with pytest.raises(ValueError, match="Refusing non-loopback bind host"):
        validate_loopback_host("0.0.0.0")

    # Trace exporter security gate blocks any accidental secret serialization
    with pytest.raises(RuntimeError, match="Security gate aborted export"):
        assert_zero_secret_leakage('{"note": "my-secret-value"}', ["my-secret-value"])
    with pytest.raises(RuntimeError, match="Security gate aborted export"):
        assert_zero_secret_leakage(f'{{"note": "{fake_secret}"}}', [])

    safe_out = tmp_path / "safe_catalog.json"
    export_trace_catalog_safely(
        build_curated_trace_replay_catalog(),
        safe_out,
        secrets_to_check=[fake_secret],
    )
    assert safe_out.is_file()


def test_execute_tool_endpoint_success_and_error_mappings() -> None:
    client = _AsgiTestClient(create_app())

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

    not_found_resp = client.post(
        "/api/v1/tools/execute",
        json={"tool_name": "unknown_tool", "arguments": {}},
    )
    assert not_found_resp.status_code == 404
    not_found_body = cast(dict[str, str], not_found_resp.json())
    assert "not registered" in not_found_body["detail"]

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

    empty_resp = client.post(
        "/api/v1/agent/query",
        json={"query": "   ", "top_k": 3},
    )
    assert empty_resp.status_code == 422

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

    out_file = tmp_path / "traces" / "replay.json"
    save_trace_replay_catalog(catalog, out_file)
    loaded = load_trace_replay_catalog(out_file)
    assert loaded == catalog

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
