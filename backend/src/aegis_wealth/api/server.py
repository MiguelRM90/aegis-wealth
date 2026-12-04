"""Loopback-bound local server launcher for Aegis Wealth Live Mode (ADR-0003).

Enforces strict loopback host binding (`127.0.0.1` or `localhost`) so a developer's
local Gemini-backed server is never exposed to LAN or public Wi-Fi peers.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

import uvicorn

from aegis_wealth.api.dependencies import load_local_gemini_settings

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def validate_loopback_host(host: str) -> str:
    """Ensure `host` binds strictly to the local loopback interface."""
    normalized = host.strip().lower()
    if normalized not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback bind host {host!r}. For API key and quota security "
            "(ADR-0003), Aegis Wealth Live API only binds to '127.0.0.1' or 'localhost'."
        )
    return normalized


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `python -m aegis_wealth.api.server`."""
    parser = argparse.ArgumentParser(
        description="Run the Aegis Wealth FastAPI server strictly bound to 127.0.0.1."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable live Google Gemini mode reading GEMINI_API_KEY from backend/.env.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback interface to bind ('127.0.0.1' or 'localhost'). Default: 127.0.0.1.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Local TCP port to bind. Default: 8000.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate security invariants and start Uvicorn on the loopback interface."""
    args = build_arg_parser().parse_args(argv)
    safe_host = validate_loopback_host(args.host)

    if args.live:
        cfg = load_local_gemini_settings()
        cfg.require_api_key()
        os.environ["AEGIS_API_MODE"] = "live"
    else:
        os.environ["AEGIS_API_MODE"] = "offline_fake"

    uvicorn.run(
        "aegis_wealth.api.app:app",
        host=safe_host,
        port=args.port,
        reload=False,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
