# 0008. MCP server as an adapter, in-process ToolRegistry

- **Status**: Accepted
- **Date**: 2026-11-11

## Context

The original rules required every calculation to be exposed via the Model Context Protocol. MCP is a protocol for exposing tools to external clients (IDEs, desktop assistants, other agents). Routing the in-process orchestrator through MCP (JSON-RPC over stdio/HTTP) adds latency and complexity with no benefit.

## Decision

- Domain engines are registered in an in-process `ToolRegistry` in `application/`, with JSON schemas generated from Pydantic models. The orchestrator uses it directly.
- `adapters/mcp_server/` exposes the same registry to external MCP clients.

## Consequences

- Single source of truth for tool definitions, two delivery mechanisms.
- Demonstrates MCP knowledge without misusing it.
