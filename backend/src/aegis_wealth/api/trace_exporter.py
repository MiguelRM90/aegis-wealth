"""CLI utility to export `TraceReplayCatalog` in offline or live Gemini mode (Subtask 5.2).

Enforces a mandatory zero-secret serialization gate before writing any JSON trace to disk.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from aegis_wealth.api.app import sanitize_error_detail
from aegis_wealth.api.dependencies import (
    CANONICAL_SCENARIO_SPECS,
    build_curated_trace_replay_catalog,
    build_live_agent_orchestrator,
    load_local_gemini_settings,
)
from aegis_wealth.application.agent_orchestrator import AgentOrchestrator
from aegis_wealth.application.trace_replay import TraceReplayCatalog, TraceReplayScenario

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_LIVE_OUTPUT = _REPO_ROOT / "backend" / "data" / "local" / "live_trace_replay_catalog.json"
_FRONTEND_TRACE_PATH = _REPO_ROOT / "frontend" / "public" / "traces" / "trace_replay_catalog.json"


def assert_zero_secret_leakage(serialized_json: str, secret_values: Sequence[str]) -> None:
    """Raise `RuntimeError` if any secret or API key pattern appears in `serialized_json`."""
    for secret in secret_values:
        candidate = secret.strip()
        if candidate and candidate in serialized_json:
            raise RuntimeError(
                "Security gate aborted export: detected credential material inside trace JSON."
            )
    if sanitize_error_detail(serialized_json) != serialized_json:
        raise RuntimeError(
            "Security gate aborted export: detected API-key pattern inside trace JSON."
        )


def build_live_trace_replay_catalog(orchestrator: AgentOrchestrator) -> TraceReplayCatalog:
    """Execute the 4 canonical business-case workflows through a live `AgentOrchestrator`."""
    scenarios: list[TraceReplayScenario] = []
    for scenario_id, title, description, workflow_tag, query in CANONICAL_SCENARIO_SPECS:
        response = orchestrator.run(query)
        scenarios.append(
            TraceReplayScenario.from_agent_response(
                scenario_id=scenario_id,
                title=title,
                description=description,
                workflow_tag=workflow_tag,
                response=response,
            )
        )
    return TraceReplayCatalog(scenarios=tuple(scenarios))


def export_trace_catalog_safely(
    catalog: TraceReplayCatalog,
    output_path: Path,
    *,
    secrets_to_check: Sequence[str] = (),
) -> None:
    """Validate zero secret presence and write canonical UTF-8 JSON to `output_path`."""
    payload = catalog.model_dump(mode="json")
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    assert_zero_secret_leakage(serialized, secrets_to_check)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized, encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `python -m aegis_wealth.api.trace_exporter`."""
    parser = argparse.ArgumentParser(
        description="Export Aegis Wealth TraceReplayCatalog with zero-secret verification."
    )
    parser.add_argument(
        "--mode",
        choices=("fake", "live"),
        default="live",
        help="Execution mode: 'live' calls Gemini using backend/.env; 'fake' uses offline fakes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_LIVE_OUTPUT,
        help="Destination JSON file path.",
    )
    parser.add_argument(
        "--sync-frontend",
        action="store_true",
        help="Also write the exported catalog to frontend/public/traces/trace_replay_catalog.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Trace Replay exporter CLI."""
    args = build_arg_parser().parse_args(argv)
    secrets: list[str] = []

    if args.mode == "live":
        cfg = load_local_gemini_settings()
        secrets.append(cfg.require_api_key())
        orchestrator = build_live_agent_orchestrator(cfg)
        catalog = build_live_trace_replay_catalog(orchestrator)
    else:
        catalog = build_curated_trace_replay_catalog()

    export_trace_catalog_safely(catalog, args.output, secrets_to_check=secrets)
    if args.sync_frontend:
        export_trace_catalog_safely(catalog, _FRONTEND_TRACE_PATH, secrets_to_check=secrets)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
