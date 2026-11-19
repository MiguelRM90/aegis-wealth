"""CLI entrypoint to run the Aegis Wealth MCP server over stdio."""

from __future__ import annotations

from aegis_wealth.adapters.mcp_server.server import McpServerAdapter


def main() -> None:
    """Start the MCP stdio server exposing all 11 Aegis Wealth domain tools."""
    server = McpServerAdapter()
    server.serve_stdio()


if __name__ == "__main__":  # pragma: no cover
    main()
