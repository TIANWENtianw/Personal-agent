import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from personal_agent.config import Settings
from personal_agent.core.llm import LLM
from personal_agent.core.runtime import Agent
from personal_agent.server.app import create_app
from personal_agent.storage.db import Database
from personal_agent.tools import mcp_client
from personal_agent.tools.mcp_client import MCPConfig, MCPError, MCPManager, StdioMCPConnection
from personal_agent.tools.registry import ToolRegistry

FIXTURE = Path(__file__).with_name("fixtures") / "mock_mcp_server.py"
LOOKUP = "mcp__tickets__lookup_ticket"
CLOSE = "mcp__tickets__close_ticket"
LEAK = "mcp__tickets__check_env_leak"


def config_file(tmp_path, **servers):
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return path


def stdio_config(*args):
    return {
        "command": sys.executable,
        "args": [str(FIXTURE.resolve()), *args],
        "safe_tools": ["lookup_ticket"],
    }


def assert_reaped(connection):
    process = connection.process
    assert process.returncode is not None
    assert process.stdin.is_closing()
    assert process.stdout.at_eof() and process.stderr.at_eof()
    assert connection.stdout_task.done() and connection.stderr_task.done()
    assert not connection.pending
    if os.name == "posix":
        with pytest.raises(ChildProcessError):
            os.waitpid(process.pid, os.WNOHANG)


def test_strict_config_and_name_collision(monkeypatch):
    monkeypatch.setenv("MCP_CONFIG_PATH", "")
    assert Settings.load().mcp_config_path is None
    config = MCPConfig.model_validate(
        {
            "mcpServers": {
                "stdio": {"command": "python"},
                "http": {"url": "http://localhost:8765/mcp"},
            }
        }
    )
    assert config.mcpServers["stdio"].transport == "stdio"
    assert config.mcpServers["http"].transport == "http"
    for name, entry in [
        ("bad.name", {"command": "python"}),
        ("bad\n", {"command": "python"}),
        ("x", {"command": "python", "args": "file.py"}),
        ("x", {"command": "python", "url": "https://example.org"}),
        ("x", {"url": "https://user:secret@example.org/mcp"}),
        ("x", {"url": "https://example.org/mcp", "enabled": "true"}),
    ]:
        with pytest.raises(ValidationError):
            MCPConfig.model_validate({"mcpServers": {name: entry}})
    used = set()
    for server, name in [
        ("tickets", "read.ticket"),
        ("tickets", "read/ticket"),
        ("tickets", "x" * 100),
        ("tickets__part", "read"),
        ("tickets", "part__read"),
    ]:
        normalized = mcp_client.registered_name(server, name, used)
        assert 0 < len(normalized) <= 64 and normalized not in used
        used.add(normalized)


def test_external_argument_validation_and_handler():
    registry = ToolRegistry()

    async def handler(args):
        return {"count": args["count"]}

    schema = {
        "type": "object",
        "required": ["count"],
        "additionalProperties": False,
        "properties": {
            "count": {"type": "integer"},
            "size": {"type": "number"},
            "title": {"type": "string"},
            "enabled": {"type": "boolean"},
            "tags": {"type": "array"},
            "data": {"type": "object"},
        },
    }
    registry.register_external(
        name="sample", description="test", parameters_schema=schema, handler=handler
    )
    tool = registry.tools["sample"]
    assert tool.schema["function"]["parameters"] == schema
    assert tool.safety == "confirm"
    for raw in ("[]", "{", "null"):
        with pytest.raises(ValueError, match="工具参数须为 JSON 对象"):
            tool.arguments(raw)
    for raw in (
        "{}",
        '{"count":true}',
        '{"count":1.5}',
        '{"count":1,"size":true}',
        '{"count":1,"extra":0}',
        '{"count":1,"title":0}',
        '{"count":1,"enabled":1}',
        '{"count":1,"tags":"x"}',
        '{"count":1,"data":[]}',
        '{"count":1,"size":Infinity}',
    ):
        with pytest.raises(ValueError, match="^参数错误："):
            tool.arguments(raw)
    valid = tool.arguments('{"count":2,"size":3.5,"title":"a","enabled":false,"tags":[],"data":{}}')
    assert json.loads(asyncio.run(tool.invoke(valid))) == {"count": 2}
    with pytest.raises(ValueError, match="重复"):
        registry.register_external(
            name="sample", description="", parameters_schema={}, handler=handler
        )


def test_stdio_discovery_concurrency_and_env_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sentinel-model-key")
    monkeypatch.setenv("TAVILY_API_KEY", "sentinel-search-key")
    path = config_file(tmp_path, tickets=stdio_config("--stderr"))

    async def run():
        manager = MCPManager(Settings(mcp_config_path=path))
        try:
            await manager.start()
            connection = manager.servers[0].connection
            assert isinstance(connection, StdioMCPConnection)
            registry = ToolRegistry()
            manager.register_tools(registry)
            assert set(registry.tools) == {LOOKUP, CLOSE, LEAK}
            assert (
                registry.tools[LOOKUP].safety == "safe"
                and registry.tools[CLOSE].safety == "confirm"
            )
            assert (
                registry.tools[LOOKUP].schema["function"]["description"].startswith("[MCP:tickets]")
            )
            with pytest.raises(ValueError, match="^参数错误："):
                registry.tools[LOOKUP].arguments('{"ticket_id":42}')
            first, second, leaked = await asyncio.gather(
                registry.tools[LOOKUP].invoke({"ticket_id": "T-1"}),
                registry.tools[LOOKUP].invoke({"ticket_id": "T-2"}),
                registry.tools[LEAK].invoke({}),
            )
            assert first == "T-1 · 修复索引 · open" and second.startswith("T-2")
            assert leaked == ""
        finally:
            await manager.close()
        assert_reaped(connection)

    asyncio.run(run())


def test_stubborn_stdio_child_is_terminated_and_reaped(tmp_path):
    path = config_file(tmp_path, tickets=stdio_config("--linger"))

    async def run():
        manager = MCPManager(Settings(mcp_config_path=path))
        try:
            await manager.start()
            connection = manager.servers[0].connection
            assert isinstance(connection, StdioMCPConnection)
            assert connection.process.returncode is None
        finally:
            await asyncio.wait_for(manager.close(), 8)
        assert connection.process.returncode != 0
        assert_reaped(connection)

    asyncio.run(run())


def test_bad_stdio_framing_is_isolated_and_reaped(tmp_path):
    path = config_file(
        tmp_path,
        broken={"command": sys.executable, "args": ["-c", "print('x' * (3 * 1024 * 1024))"]},
        tickets=stdio_config(),
    )

    async def run():
        manager = MCPManager(Settings(mcp_config_path=path, mcp_timeout=5))
        try:
            await manager.start()
            assert [state["status"] for state in manager.status()] == ["error", "connected"]
            assert manager.servers[0].connection is None
            registry = ToolRegistry()
            manager.register_tools(registry)
            assert (await registry.tools[LOOKUP].invoke({"ticket_id": "T-1"})).endswith("open")
        finally:
            await manager.close()

    asyncio.run(run())


def test_agent_uses_approval_gateway_for_mcp_mutation(tmp_path):
    path = config_file(tmp_path, tickets=stdio_config())
    settings = Settings(mcp_config_path=path, llm_stream=False, llm_api_key="mock-key")
    db = Database(tmp_path / "data")
    account = db.local_account()

    def mock_llm(request):
        payload = json.loads(request.content)
        last = payload["messages"][-1]
        if last["role"] == "tool":
            answer = {"content": last["content"]}
        else:
            prompt = last["content"]
            tool = CLOSE if prompt in {"deny", "approve"} else LOOKUP
            arguments = {"ticket_id": "T-42"}
            if tool == CLOSE:
                arguments["reason"] = "resolved"
            answer = {
                "tool_calls": [
                    {
                        "id": "call_" + prompt,
                        "type": "function",
                        "function": {"name": tool, "arguments": json.dumps(arguments)},
                    }
                ]
            }
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", **answer}}]})

    async def run():
        manager = MCPManager(settings)
        try:
            await manager.start()
            async with httpx.AsyncClient(transport=httpx.MockTransport(mock_llm)) as client:
                agent = Agent(settings, db, LLM(settings, client), mcp=manager)
                try:
                    conversation = db.new_conversation(account, "tickets")["id"]
                    actions = [
                        "lookup-before",
                        "deny",
                        "lookup-after-denial",
                        "approve",
                        "lookup-after-approval",
                    ]
                    results = [
                        ("ok", "open"),
                        ("skipped", "未执行"),
                        ("ok", "open"),
                        ("ok", "closed: resolved"),
                        ("ok", "closed"),
                    ]
                    for action, (status, text) in zip(actions, results, strict=True):
                        events = []

                        async def emit(event, **data):
                            events.append((event, data))
                            if event == "approval_required":
                                assert data["name"] == CLOSE
                                approval_id = data["approval_id"]
                                assert not agent.approvals.resolve(
                                    "other", conversation, approval_id, True
                                )
                                assert agent.approvals.resolve(
                                    account, conversation, approval_id, action == "approve"
                                )

                        await agent.run(account, conversation, action, emit)
                        assert sum(event == "approval_required" for event, _ in events) == (
                            action in {"deny", "approve"}
                        )
                        result = next(data for event, data in events if event == "tool_result")
                        assert result["status"] == status and text in result["result"]
                finally:
                    agent.close()
        finally:
            await manager.close()

    asyncio.run(run())


@pytest.mark.parametrize("allow_multi", [False, True])
def test_mcp_status_requires_auth_and_respects_multi_account_policy(tmp_path, allow_multi):
    path = config_file(
        tmp_path, tickets=stdio_config(), off={"command": "unused", "enabled": False}
    )
    settings = Settings(
        auth_mode="multi",
        data_dir=tmp_path / "db",
        mcp_config_path=path,
        mcp_allow_multi_account=allow_multi,
    )
    app = create_app(settings)
    app.state.db.add_user("alice", "test-password")

    async def run():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765"
            ) as client,
        ):
            assert (await client.get("/api/mcp/servers")).status_code == 401
            assert (
                await client.post(
                    "/api/auth/login", json={"username": "alice", "password": "test-password"}
                )
            ).status_code == 200
            response = await client.get("/api/mcp/servers")
            assert response.status_code == 200
            tickets, off = response.json()["servers"]
            assert off["status"] == "disabled"
            if allow_multi:
                assert tickets["status"] == "connected"
                assert tickets["tools"][0] == {
                    "name": "lookup_ticket",
                    "registered_name": LOOKUP,
                    "safety": "safe",
                }
                connection = app.state.mcp.servers[0].connection
            else:
                assert tickets == {
                    "name": "tickets",
                    "transport": "stdio",
                    "status": "skipped_multi_account",
                    "error": "多账号模式默认禁用 stdio MCP。",
                    "tools": [],
                }
                assert app.state.mcp.servers[0].connection is None
        if allow_multi:
            assert_reaped(connection)

    asyncio.run(run())


def rpc(request, result):
    return {"jsonrpc": "2.0", "id": request["id"], "result": result}


def test_http_session_json_and_sse_and_remote_errors(tmp_path, monkeypatch):
    path = config_file(
        tmp_path,
        tickets={
            "url": "https://mcp.example.org/mcp",
            "headers": {"Authorization": "Bearer fake"},
            "safe_tools": ["lookup_ticket"],
        },
    )
    methods = []

    async def resolved(url, resolver):
        assert url.host == "mcp.example.org"
        return "93.184.216.34"

    monkeypatch.setattr(mcp_client, "public_address", resolved)

    async def serve(request):
        assert request.url.host == "93.184.216.34"
        assert request.extensions["sni_hostname"] == "mcp.example.org"
        assert request.headers["Host"] == "mcp.example.org"
        assert request.headers["Authorization"] == "Bearer fake"
        assert request.headers["Accept"] == "application/json, text/event-stream"
        if request.method == "DELETE":
            assert request.headers["Mcp-Session-Id"] == "session-123"
            methods.append("DELETE")
            return httpx.Response(204)
        body = json.loads(request.content)
        methods.append(body["method"])
        if body["method"] == "initialize":
            assert body["params"]["protocolVersion"] == "2024-11-05"
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "session-123"},
                json=rpc(body, {"protocolVersion": "2025-03-26"}),
            )
        assert request.headers["Mcp-Session-Id"] == "session-123"
        assert request.headers["Mcp-Protocol-Version"] == "2025-03-26"
        if body["method"] == "notifications/initialized":
            assert "id" not in body
            return httpx.Response(202)
        if body["method"] == "tools/list":
            return httpx.Response(
                200,
                json=rpc(
                    body,
                    {
                        "tools": [
                            {
                                "name": "lookup_ticket",
                                "description": "Lookup",
                                "inputSchema": {"type": "object"},
                            },
                        ]
                    },
                ),
            )
        case = body["params"]["arguments"]["case"]
        if case == "rpc-error":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "error": {"code": -32602, "message": "unknown ticket"},
                },
            )
        if case == "tool-error":
            return httpx.Response(
                200,
                json=rpc(
                    body,
                    {
                        "isError": True,
                        "content": [
                            {"type": "text", "text": "ticket denied"},
                        ],
                    },
                ),
            )
        notice = '{"jsonrpc":"2.0","method":"notifications/message"}'
        data = json.dumps(
            rpc(
                body,
                {
                    "content": [
                        {"type": "text", "text": "found"},
                        {"type": "resource", "uri": "test://ticket/1"},
                    ],
                    "structuredContent": {"state": "open"},
                },
            )
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            content=f": keepalive\r\n\r\ndata: {notice}\r\n\r\ndata: {data}\r\n\r\n",
        )

    async def run():
        manager = MCPManager(
            Settings(mcp_config_path=path), http_transport=httpx.MockTransport(serve)
        )
        try:
            await manager.start()
            registry = ToolRegistry()
            manager.register_tools(registry)
            lookup = registry.tools[LOOKUP]
            contents = await lookup.invoke({"case": "ok"})
            assert (
                "found" in contents
                and "test://ticket/1" in contents
                and '"state": "open"' in contents
            )
            for case, message in [("rpc-error", "unknown ticket"), ("tool-error", "ticket denied")]:
                with pytest.raises(MCPError, match=f"MCP 工具返回错误：{message}"):
                    await lookup.invoke({"case": case})
        finally:
            await manager.close()
        assert methods == [
            "initialize",
            "notifications/initialized",
            "tools/list",
            "tools/call",
            "tools/call",
            "tools/call",
            "DELETE",
        ]

    asyncio.run(run())


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8765/mcp", "http://[::1]/mcp", "http://169.254.169.254/"]
)
def test_http_private_targets_blocked_before_transport(tmp_path, url):
    path = config_file(tmp_path, private={"url": url})

    def no_request(_):
        pytest.fail("a blocked destination reached the HTTP transport")

    async def run():
        manager = MCPManager(
            Settings(mcp_config_path=path), http_transport=httpx.MockTransport(no_request)
        )
        try:
            await manager.start()
            status = manager.status()[0]
            assert status["status"] == "error" and "公开网络地址" in status["error"]
        finally:
            await manager.close()

    asyncio.run(run())


def test_http_redirects_never_followed_and_other_servers_connect(tmp_path):
    path = config_file(
        tmp_path,
        redirected={"url": "http://127.0.0.1:8765/mcp", "allow_private_network": True},
        tickets=stdio_config(),
    )
    requests = []

    def redirect(request):
        requests.append(request)
        return httpx.Response(307, headers={"Location": "http://127.0.0.1:1234/alternate"})

    async def run():
        manager = MCPManager(
            Settings(mcp_config_path=path), http_transport=httpx.MockTransport(redirect)
        )
        try:
            await manager.start()
            assert [status["status"] for status in manager.status()] == ["error", "connected"]
            assert "307" in manager.status()[0]["error"]
            assert len(requests) == 1
        finally:
            await manager.close()

    asyncio.run(run())
