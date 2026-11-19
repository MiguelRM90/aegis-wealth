"""Unit and protocol tests for the MCP JSON-RPC 2.0 server adapter (Subtask 3.5)."""

from __future__ import annotations

import io
import json
from typing import cast

import pytest

from aegis_wealth.adapters.mcp_server import (
    MCP_PROTOCOL_VERSION,
    JsonRpcErrorCode,
    McpServerAdapter,
)


def test_mcp_initialize_notification_ping_and_tools_list() -> None:
    server = McpServerAdapter()

    # 1. initialize handshake
    init_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": MCP_PROTOCOL_VERSION},
        }
    )
    assert init_resp is not None
    assert init_resp["id"] == 1
    init_result = cast(dict[str, object], init_resp["result"])
    assert init_result["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert init_result["serverInfo"] == {
        "name": "aegis-wealth-mcp",
        "version": "0.1.0",
    }

    # 2. notifications/initialized (no "id" -> returns None)
    notif_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }
    )
    assert notif_resp is None

    # 3. ping
    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": "ping-1", "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": "ping-1", "result": {}}

    # 4. tools/list
    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    list_result = cast(dict[str, object], list_resp["result"])
    tools = cast(list[dict[str, object]], list_result["tools"])
    assert len(tools) == 11
    assert tools[0]["name"] == "inspect_isin"
    assert isinstance(tools[0]["inputSchema"], dict)


def test_mcp_tools_call_success_and_tool_vs_protocol_errors() -> None:
    server = McpServerAdapter()

    # 1. Successful tool call
    call_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "calculate_savings_tax",
                "arguments": {
                    "taxable_base_amount": "6000.00",
                    "fiscal_year": 2025,
                },
            },
        }
    )
    assert call_resp is not None
    result = cast(dict[str, object], call_resp["result"])
    assert result["isError"] is False
    structured = cast(dict[str, object], result["structuredContent"])
    assert structured["total_tax"] == {"amount": "1140.00", "currency": "EUR"}
    content_items = cast(list[dict[str, str]], result["content"])
    parsed_text = cast(dict[str, object], json.loads(content_items[0]["text"]))
    assert parsed_text["total_tax"] == {"amount": "1140.00", "currency": "EUR"}

    # 2. Tool validation error (binary float) -> result with isError=True (not protocol error)
    val_err_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "calculate_savings_tax",
                "arguments": {
                    "taxable_base_amount": 6000.0,
                },
            },
        }
    )
    assert val_err_resp is not None
    assert "error" not in val_err_resp
    val_result = cast(dict[str, object], val_err_resp["result"])
    assert val_result["isError"] is True
    val_content = cast(list[dict[str, str]], val_result["content"])
    assert "Float and boolean values are forbidden" in val_content[0]["text"]

    # 3. Domain invariant error (ETF in Art. 94 fund transfer) -> result with isError=True
    dom_err_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "execute_fund_transfer",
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
        }
    )
    assert dom_err_resp is not None
    dom_result = cast(dict[str, object], dom_err_resp["result"])
    assert dom_result["isError"] is True
    dom_content = cast(list[dict[str, str]], dom_result["content"])
    assert "listed ETFs are excluded" in dom_content[0]["text"]

    # 4. Unknown tool name -> JSON-RPC protocol error (-32602 INVALID_PARAMS)
    unknown_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "non_existent_tool", "arguments": {}},
        }
    )
    assert unknown_resp is not None
    err_obj = cast(dict[str, object], unknown_resp["error"])
    assert err_obj["code"] == int(JsonRpcErrorCode.INVALID_PARAMS)
    assert "not registered" in cast(str, err_obj["message"])


def test_mcp_jsonrpc_protocol_validation_errors() -> None:
    server = McpServerAdapter()

    # Invalid jsonrpc version
    bad_ver = server.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"})
    assert bad_ver is not None
    assert cast(dict[str, object], bad_ver["error"])["code"] == int(
        JsonRpcErrorCode.INVALID_REQUEST
    )

    # Missing method
    no_method = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "  "})
    assert no_method is not None
    assert cast(dict[str, object], no_method["error"])["code"] == int(
        JsonRpcErrorCode.INVALID_REQUEST
    )

    # Unknown method
    unknown_method = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    assert unknown_method is not None
    assert cast(dict[str, object], unknown_method["error"])["code"] == int(
        JsonRpcErrorCode.METHOD_NOT_FOUND
    )

    # Malformed tools/call params (not a mapping, missing name, non-mapping arguments)
    bad_params_1 = server.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": "invalid"}
    )
    assert bad_params_1 is not None
    assert cast(dict[str, object], bad_params_1["error"])["code"] == int(
        JsonRpcErrorCode.INVALID_PARAMS
    )

    bad_params_2 = server.handle_message(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": ""}}
    )
    assert bad_params_2 is not None
    assert cast(dict[str, object], bad_params_2["error"])["code"] == int(
        JsonRpcErrorCode.INVALID_PARAMS
    )

    bad_params_3 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "inspect_isin", "arguments": [1, 2]},
        }
    )
    assert bad_params_3 is not None
    assert cast(dict[str, object], bad_params_3["error"])["code"] == int(
        JsonRpcErrorCode.INVALID_PARAMS
    )

    # Raw line parse error and non-object JSON payload
    parse_err_line = server.handle_raw_line("{broken_json")
    assert parse_err_line is not None
    assert json.loads(parse_err_line)["error"]["code"] == int(JsonRpcErrorCode.PARSE_ERROR)

    array_err_line = server.handle_raw_line("[1, 2, 3]")
    assert array_err_line is not None
    assert json.loads(array_err_line)["error"]["code"] == int(JsonRpcErrorCode.INVALID_REQUEST)


def test_mcp_serve_stdio_stream_session_and_constructor_guards() -> None:
    with pytest.raises(ValueError, match="server_name cannot be empty"):
        McpServerAdapter(server_name="   ")

    with pytest.raises(ValueError, match="server_version cannot be empty"):
        McpServerAdapter(server_version="   ")

    server = McpServerAdapter()
    requests = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "   ",  # Blank line ignored
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "inspect_isin",
                    "arguments": {"raw_code": "IE00BK5BQT80"},
                },
            }
        ),
    ]
    stdin_buffer = io.StringIO("\n".join(requests) + "\n")
    stdout_buffer = io.StringIO()

    server.serve_stdio(input_stream=stdin_buffer, output_stream=stdout_buffer)

    output_lines = [line for line in stdout_buffer.getvalue().splitlines() if line.strip()]
    # Only the 2 request frames with "id" emit responses; notification & blank line emit none
    assert len(output_lines) == 2
    resp_1 = json.loads(output_lines[0])
    resp_2 = json.loads(output_lines[1])
    assert resp_1["id"] == 1
    assert resp_2["id"] == 2
    assert resp_2["result"]["isError"] is False
    assert resp_2["result"]["structuredContent"]["is_valid"] is True
