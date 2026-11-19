"""Model Context Protocol (MCP) JSON-RPC 2.0 driving adapter exposing `ToolRegistry`.

Implements ADR-0008 (In-process `ToolRegistry` as single source of truth; outbound-facing
MCP server adapter for external IDE and desktop AI clients) and ADR-0010 (exact Decimal
string serialization).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from enum import IntEnum
from typing import TextIO, cast

from pydantic import BaseModel, ConfigDict

from aegis_wealth.application.ports import ToolCallRequest
from aegis_wealth.application.tool_registry import (
    ToolArgumentsValidationError,
    ToolDomainExecutionError,
    ToolRegistry,
    UnknownToolError,
    create_default_tool_registry,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
JSONRPC_VERSION = "2.0"

type JsonRpcId = str | int | None


class JsonRpcErrorCode(IntEnum):
    """Standard JSON-RPC 2.0 error codes used by the MCP specification."""

    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602


class McpToolDescriptor(BaseModel):
    """MCP `tools/list` entry mapping a `ToolSpecification` to the MCP tool schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    inputSchema: dict[str, object]


class McpTextContent(BaseModel):
    """Text content item inside an MCP `tools/call` response envelope."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str = "text"
    text: str


class McpCallToolResult(BaseModel):
    """Official MCP `tools/call` result envelope distinguishing tool vs. protocol errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: tuple[McpTextContent, ...]
    structuredContent: dict[str, object] | None = None
    isError: bool = False


class McpServerAdapter:
    """JSON-RPC 2.0 MCP server adapter exposing the in-process `ToolRegistry` (ADR-0008)."""

    def __init__(
        self,
        tool_registry: ToolRegistry | None = None,
        *,
        server_name: str = "aegis-wealth-mcp",
        server_version: str = "0.1.0",
    ) -> None:
        if not server_name.strip():
            raise ValueError("server_name cannot be empty.")
        if not server_version.strip():
            raise ValueError("server_version cannot be empty.")

        self._registry = (
            tool_registry if tool_registry is not None else create_default_tool_registry()
        )
        self._server_name = server_name.strip()
        self._server_version = server_version.strip()

    def handle_message(self, payload: Mapping[str, object]) -> dict[str, object] | None:
        """Process a single parsed JSON-RPC 2.0 message dictionary.

        Returns `None` for JSON-RPC notifications (messages without an `"id"` key).
        """
        has_id = "id" in payload
        raw_id = payload.get("id")
        req_id: JsonRpcId = raw_id if isinstance(raw_id, (str, int)) else None

        if payload.get("jsonrpc") != JSONRPC_VERSION:
            return self._error_response(
                req_id=req_id,
                code=JsonRpcErrorCode.INVALID_REQUEST,
                message="Invalid JSON-RPC version: expected '2.0'.",
            )

        method = payload.get("method")
        if not isinstance(method, str) or not method.strip():
            return self._error_response(
                req_id=req_id,
                code=JsonRpcErrorCode.INVALID_REQUEST,
                message="JSON-RPC 'method' must be a non-empty string.",
            )

        # JSON-RPC 2.0 notifications omit the "id" member and must not receive a response
        if not has_id:
            return None

        if method == "initialize":
            return self._result_response(
                req_id=req_id,
                result={
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": self._server_name,
                        "version": self._server_version,
                    },
                },
            )

        if method == "ping":
            return self._result_response(req_id=req_id, result={})

        if method == "tools/list":
            tools = [
                McpToolDescriptor(
                    name=spec.name,
                    description=spec.description,
                    inputSchema=spec.parameters_json_schema,
                ).model_dump(mode="json")
                for spec in self._registry.list_specifications()
            ]
            return self._result_response(req_id=req_id, result={"tools": tools})

        if method == "tools/call":
            return self._handle_tools_call(req_id=req_id, params=payload.get("params"))

        return self._error_response(
            req_id=req_id,
            code=JsonRpcErrorCode.METHOD_NOT_FOUND,
            message=f"Method not found: {method!r}",
        )

    def _handle_tools_call(
        self,
        *,
        req_id: JsonRpcId,
        params: object,
    ) -> dict[str, object]:
        if not isinstance(params, Mapping):
            return self._error_response(
                req_id=req_id,
                code=JsonRpcErrorCode.INVALID_PARAMS,
                message="MCP 'tools/call' requires an object 'params' field.",
            )

        typed_params = cast(Mapping[str, object], params)
        tool_name = typed_params.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return self._error_response(
                req_id=req_id,
                code=JsonRpcErrorCode.INVALID_PARAMS,
                message="MCP 'tools/call' requires a non-empty string 'name' parameter.",
            )

        raw_arguments = typed_params.get("arguments", {})
        if not isinstance(raw_arguments, Mapping):
            return self._error_response(
                req_id=req_id,
                code=JsonRpcErrorCode.INVALID_PARAMS,
                message="MCP 'tools/call' parameter 'arguments' must be a JSON object.",
            )

        typed_arguments = dict(cast(Mapping[str, object], raw_arguments))

        try:
            exec_result = self._registry.execute(
                ToolCallRequest(tool_name=tool_name, arguments=typed_arguments)
            )
        except UnknownToolError as exc:
            return self._error_response(
                req_id=req_id,
                code=JsonRpcErrorCode.INVALID_PARAMS,
                message=str(exc),
            )
        except (ToolArgumentsValidationError, ToolDomainExecutionError) as exc:
            error_tool_result = McpCallToolResult(
                content=(McpTextContent(text=str(exc)),),
                isError=True,
            )
            return self._result_response(
                req_id=req_id,
                result=error_tool_result.model_dump(mode="json", exclude_none=True),
            )

        serialized_text = json.dumps(exec_result.serialized_output, ensure_ascii=False)
        ok_tool_result = McpCallToolResult(
            content=(McpTextContent(text=serialized_text),),
            structuredContent=exec_result.serialized_output,
            isError=False,
        )
        return self._result_response(
            req_id=req_id,
            result=ok_tool_result.model_dump(mode="json", exclude_none=True),
        )

    def handle_raw_line(self, line: str) -> str | None:
        """Parse a single newline-delimited JSON-RPC frame and return the response string."""
        stripped = line.strip()
        if not stripped:
            return None

        try:
            parsed: object = json.loads(stripped)
        except json.JSONDecodeError as exc:
            err = self._error_response(
                req_id=None,
                code=JsonRpcErrorCode.PARSE_ERROR,
                message=f"Parse error: {exc}",
            )
            return json.dumps(err, ensure_ascii=False)

        if not isinstance(parsed, Mapping):
            err = self._error_response(
                req_id=None,
                code=JsonRpcErrorCode.INVALID_REQUEST,
                message="JSON-RPC payload must be a JSON object.",
            )
            return json.dumps(err, ensure_ascii=False)

        response = self.handle_message(cast(Mapping[str, object], parsed))
        if response is None:
            return None
        return json.dumps(response, ensure_ascii=False)

    def serve_stdio(
        self,
        *,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        """Serve MCP JSON-RPC 2.0 requests line-by-line over `stdio` streams."""
        reader = input_stream if input_stream is not None else sys.stdin
        writer = output_stream if output_stream is not None else sys.stdout

        for line in reader:
            response_line = self.handle_raw_line(line)
            if response_line is not None:
                writer.write(response_line + "\n")
                writer.flush()

    @staticmethod
    def _result_response(
        *,
        req_id: JsonRpcId,
        result: dict[str, object],
    ) -> dict[str, object]:
        return {
            "jsonrpc": JSONRPC_VERSION,
            "id": req_id,
            "result": result,
        }

    @staticmethod
    def _error_response(
        *,
        req_id: JsonRpcId,
        code: JsonRpcErrorCode,
        message: str,
    ) -> dict[str, object]:
        return {
            "jsonrpc": JSONRPC_VERSION,
            "id": req_id,
            "error": {
                "code": int(code),
                "message": message,
            },
        }
