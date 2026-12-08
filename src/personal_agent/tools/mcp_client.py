import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from itertools import count
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

from personal_agent.config import Settings

from .registry import Safety, ToolRegistry, reject_json_constant, validate_external_schema
from .web import public_address

LOG = logging.getLogger(__name__)
PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_VERSIONS = {PROTOCOL_VERSION, "2025-03-26", "2025-06-18", "2025-11-25"}
MAX_MESSAGE = 2 * 1024 * 1024
MAX_TOOLS = 200
BASE_ENV = {
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
    "VIRTUAL_ENV",
}


class MCPError(ValueError):
    pass


class RPCError(MCPError):
    pass


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    enabled: bool = True
    safe_tools: list[str] = Field(default_factory=list)


class StdioConfig(ServerConfig):
    transport: Literal["stdio"]
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class HttpConfig(ServerConfig):
    transport: Literal["http"]
    url: str = Field(max_length=2048)
    headers: dict[str, str] = Field(default_factory=dict)
    allow_private_network: bool = False

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.port == 0
            or "#" in value
            or "\\" in value
            or any(char.isspace() or ord(char) < 32 for char in value)
        ):
            raise ValueError("MCP URL 须为有效的 HTTP(S) 地址。")
        return value


class MCPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    mcpServers: dict[
        Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,24}$")],
        Annotated[StdioConfig | HttpConfig, Field(discriminator="transport")],
    ]

    @field_validator("mcpServers", mode="before")
    @classmethod
    def infer_transport(cls, servers):
        if not isinstance(servers, dict):
            return servers
        inferred = {}
        for name, server in servers.items():
            if isinstance(server, dict) and "transport" not in server:
                candidates = {"command": "stdio", "url": "http"}
                transports = [transport for key, transport in candidates.items() if key in server]
                if len(transports) == 1:
                    server = {**server, "transport": transports[0]}
            inferred[name] = server
        return inferred


def decode_messages(payload: bytes) -> list[dict]:
    try:
        decoded = json.loads(payload.decode("utf-8"), parse_constant=reject_json_constant)
    except (ValueError, RecursionError) as exc:
        raise MCPError("MCP 消息不是有效的 UTF-8 JSON。") from exc
    messages = decoded if isinstance(decoded, list) else [decoded]
    if not messages or any(
        not isinstance(item, dict) or item.get("jsonrpc") != "2.0" for item in messages
    ):
        raise MCPError("MCP 消息不符合 JSON-RPC 2.0。")
    return messages


def has_response(message: dict, request_id: int) -> bool:
    return (
        type(message.get("id")) is int and message["id"] == request_id and "method" not in message
    )


def error_detail(value) -> str:
    if isinstance(value, dict) and isinstance(value.get("message"), str):
        return value["message"][:2000]
    return json.dumps(value, ensure_ascii=False)[:2000]


class MCPConnection:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.ids = count(1)
        self.protocol_version: str | None = None

    async def exchange(self, message: dict, request_id: int | None) -> dict | None:
        raise NotImplementedError

    async def request(self, method: str, params: dict) -> dict:
        request_id = next(self.ids)
        async with asyncio.timeout(self.timeout):
            response = await self.exchange(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}, request_id
            )
        if response is None:
            raise MCPError("MCP 服务未返回匹配的响应。")
        if "error" in response:
            raise RPCError(error_detail(response["error"]))
        result = response.get("result")
        if not isinstance(result, dict):
            raise MCPError("MCP 响应缺少有效的 result 对象。")
        return result

    async def discover(self) -> list[dict]:
        result = await self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "personal-agent", "version": "0.2.0"},
            },
        )
        version = result.get("protocolVersion")
        if not isinstance(version, str) or version not in SUPPORTED_VERSIONS:
            raise MCPError("MCP 服务返回了不支持的协议版本。")
        self.protocol_version = version
        async with asyncio.timeout(self.timeout):
            await self.exchange({"jsonrpc": "2.0", "method": "notifications/initialized"}, None)

        tools: list[dict] = []
        cursors: set[str] = set()
        params = {}
        while len(tools) < MAX_TOOLS:
            page = await self.request("tools/list", params)
            entries = page.get("tools")
            if not isinstance(entries, list):
                raise MCPError("MCP 工具清单格式无效。")
            tools.extend(entries[: MAX_TOOLS - len(tools)])
            cursor = page.get("nextCursor")
            if cursor is None or len(tools) == MAX_TOOLS:
                break
            if not isinstance(cursor, str) or cursor in cursors or len(cursors) >= MAX_TOOLS:
                raise MCPError("MCP 工具清单的分页游标无效。")
            cursors.add(cursor)
            params = {"cursor": cursor}
        return tools

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        try:
            result = await self.request("tools/call", {"name": tool_name, "arguments": arguments})
        except TimeoutError as exc:
            raise MCPError("MCP 工具返回错误：调用超时。") from exc
        except (MCPError, OSError) as exc:
            raise MCPError(f"MCP 工具返回错误：{exc}") from exc
        content = result.get("content", [])
        if not isinstance(content, list):
            raise MCPError("MCP 工具返回错误：content 须为列表。")
        parts = []
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                parts.append(block["text"])
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
        if "structuredContent" in result:
            parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
        message = "\n".join(parts)
        if result.get("isError") is True:
            raise MCPError(f"MCP 工具返回错误：{message[:2000] or '服务端未提供详情。'}")
        return message

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        raise NotImplementedError


async def drain_pipe(stream: asyncio.StreamReader) -> None:
    # The server may log arbitrarily on stderr. Drain it without forwarding secrets.
    while await stream.read(65536):
        pass


class StdioMCPConnection(MCPConnection):
    def __init__(self, config: StdioConfig, timeout: float):
        super().__init__(timeout)
        self.config = config
        self.process: asyncio.subprocess.Process | None = None
        self.pending: dict[int, asyncio.Future] = {}
        self.write_lock = asyncio.Lock()
        self.stdout_task: asyncio.Task | None = None
        self.stderr_task: asyncio.Task | None = None
        self.closing: asyncio.Task | None = None
        self.failure = "MCP 子进程连接已关闭。"

    async def start(self) -> None:
        # Windows environment keys are case-insensitive.
        env = {key: value for key, value in os.environ.items() if key.upper() in BASE_ENV}
        env.update(self.config.env)
        process = asyncio.create_task(
            asyncio.create_subprocess_exec(
                self.config.command,
                *self.config.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                limit=MAX_MESSAGE + 1,
            )
        )
        try:
            self.process = await asyncio.shield(process)
        except asyncio.CancelledError:
            with suppress(OSError):
                self.process = await process
                self._monitor()
                await self.close()
            raise
        self._monitor()

    def _monitor(self) -> None:
        assert self.process is not None
        assert self.process.stdout is not None and self.process.stderr is not None
        self.stdout_task = asyncio.create_task(self._read_stdout(self.process.stdout))
        self.stderr_task = asyncio.create_task(drain_pipe(self.process.stderr))

    async def _write(self, message: dict) -> None:
        if self.closing is not None or self.process is None or self.process.stdin is None:
            raise MCPError(self.failure)
        payload = json.dumps(message, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(payload) > MAX_MESSAGE:
            raise MCPError("MCP 请求超过 2 MiB。")
        async with self.write_lock:
            try:
                self.process.stdin.write(payload + b"\n")
                await self.process.stdin.drain()
            except OSError as exc:
                raise MCPError("无法写入 MCP 子进程。") from exc

    async def exchange(self, message: dict, request_id: int | None) -> dict | None:
        if request_id is None:
            await self._write(message)
            return None
        future = asyncio.get_running_loop().create_future()
        self.pending[request_id] = future
        try:
            await self._write(message)
            return await future
        finally:
            self.pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()

    async def _read_stdout(self, stream: asyncio.StreamReader) -> None:
        try:
            while line := await stream.readline():
                if len(line.rstrip(b"\r\n")) > MAX_MESSAGE:
                    raise MCPError("MCP 响应超过 2 MiB。")
                for message in decode_messages(line):
                    identifier = message.get("id")
                    if "method" in message and type(identifier) in (int, str):
                        await self._respond(message)
                    elif type(identifier) is int and (future := self.pending.get(identifier)):
                        if not future.done():
                            future.set_result(message)
            raise MCPError("MCP 子进程已关闭输出。")
        except (ValueError, OSError) as exc:
            if self.closing is None:
                self.failure = (
                    str(exc) if isinstance(exc, MCPError) else "无法读取 MCP 子进程响应。"
                )
                self._begin_close()

    async def _respond(self, message: dict) -> None:
        if self.closing is not None:
            return
        response = {"jsonrpc": "2.0", "id": message["id"]}
        if message["method"] == "ping":
            response["result"] = {}
        else:
            response["error"] = {"code": -32601, "message": "Method not supported"}
        async with asyncio.timeout(self.timeout):
            await self._write(response)

    def _begin_close(self) -> asyncio.Task:
        if self.closing is None:
            self.closing = asyncio.create_task(self._shutdown())
        return self.closing

    async def close(self) -> None:
        await asyncio.shield(self._begin_close())

    async def _shutdown(self) -> None:
        for future in self.pending.values():
            if not future.done():
                future.set_exception(MCPError(self.failure))
        process = self.process
        if process is None:
            return
        assert process.stdin is not None and process.stdout is not None
        tasks = [task for task in (self.stdout_task, self.stderr_task) if task is not None]
        if self.stdout_task is not None and self.stdout_task.done():
            # A framing error can stop the reader before the child closes its output.
            tasks.append(asyncio.create_task(drain_pipe(process.stdout)))
        process.stdin.close()
        try:
            try:
                await asyncio.wait_for(process.wait(), 2)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        process.kill()
                    process._transport.close()
                    await process.wait()
        finally:
            # asyncio's Process has no public pipe-close API for stdout or stderr.
            # Close the transport after reaping, including pipes still held by a wrapper.
            process._transport.close()
            await asyncio.gather(*tasks, return_exceptions=True)
            with suppress(OSError):
                await process.stdin.wait_closed()


async def sse_messages(response: httpx.Response) -> AsyncIterator[dict]:
    buffer = bytearray()
    data: list[bytes] = []
    size = 0
    async for chunk in response.aiter_bytes():
        buffer.extend(chunk)
        while (end := buffer.find(b"\n")) >= 0:
            if end > MAX_MESSAGE:
                raise MCPError("MCP SSE 行超过 2 MiB。")
            line = bytes(buffer[:end]).rstrip(b"\r")
            del buffer[: end + 1]
            if line.startswith(b"data:"):
                field = line[5:].removeprefix(b" ")
                size += len(field) + 1
                if size > MAX_MESSAGE:
                    raise MCPError("MCP SSE 事件超过 2 MiB。")
                data.append(field)
            elif not line:
                if data:
                    for message in decode_messages(b"\n".join(data)):
                        yield message
                data.clear()
                size = 0
        if len(buffer) > MAX_MESSAGE:
            raise MCPError("MCP SSE 行超过 2 MiB。")


class HttpMCPConnection(MCPConnection):
    def __init__(
        self,
        config: HttpConfig,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        super().__init__(settings.mcp_timeout)
        self.config = config
        self.resolver = settings.web_public_dns
        self.url = httpx.URL(config.url)
        self.client = httpx.AsyncClient(
            transport=transport, timeout=self.timeout, trust_env=False, follow_redirects=False
        )
        self.session_id: str | None = None

    async def _target(self) -> tuple[httpx.URL, httpx.Headers, dict]:
        url = self.url
        headers = httpx.Headers(self.config.headers)
        headers["Accept"] = "application/json, text/event-stream"
        headers["Host"] = url.netloc.decode("ascii")
        headers.pop("Mcp-Session-Id", None)
        headers.pop("Mcp-Protocol-Version", None)
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["Mcp-Protocol-Version"] = self.protocol_version
        extensions = {}
        if not self.config.allow_private_network:
            try:
                address = await public_address(url, self.resolver)
            except ValueError as exc:
                raise MCPError(str(exc)) from exc
            extensions["sni_hostname"] = url.raw_host.decode("ascii")
            url = url.copy_with(host=address)
        return url, headers, extensions

    async def exchange(self, message: dict, request_id: int | None) -> dict | None:
        url, headers, extensions = await self._target()
        headers["Content-Type"] = "application/json"
        try:
            async with self.client.stream(
                "POST", url, headers=headers, extensions=extensions, json=message
            ) as response:
                if not response.is_success:
                    raise MCPError(f"MCP HTTP 请求失败（HTTP {response.status_code}）。")
                if session := response.headers.get("Mcp-Session-Id"):
                    if not session.isascii() or any(not 33 <= ord(char) <= 126 for char in session):
                        raise MCPError("MCP 会话标识无效。")
                    self.session_id = session
                if request_id is None:
                    return None
                async with aclosing(self._response_messages(response)) as messages:
                    async for item in messages:
                        if has_response(item, request_id):
                            return item
        except httpx.HTTPError as exc:
            raise MCPError(f"MCP HTTP 传输失败（{type(exc).__name__}）。") from exc
        return None

    @staticmethod
    async def _response_messages(response: httpx.Response) -> AsyncIterator[dict]:
        media = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media == "text/event-stream":
            async with aclosing(sse_messages(response)) as events:
                async for item in events:
                    yield item
        elif media == "application/json":
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > MAX_MESSAGE:
                    raise MCPError("MCP HTTP 响应超过 2 MiB。")
                body.extend(chunk)
            for item in decode_messages(body):
                yield item
        else:
            raise MCPError("MCP HTTP 响应须为 JSON 或 SSE。")

    async def close(self) -> None:
        try:
            if self.session_id:
                with suppress(TimeoutError, httpx.HTTPError, ValueError):
                    async with asyncio.timeout(min(self.timeout, 2)):
                        url, headers, extensions = await self._target()
                        async with self.client.stream(
                            "DELETE", url, headers=headers, extensions=extensions
                        ):
                            pass
        finally:
            await self.client.aclose()


class RemoteTool(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict = Field(alias="inputSchema")

    _valid_schema = field_validator("parameters")(validate_external_schema)


def registered_name(server: str, original: str, used: set[str]) -> str:
    raw = f"mcp__{server}__{original}"
    name = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if len(name) > 64:
        name = f"{name[:54]}_{sha256(raw.encode()).hexdigest()[:8]}"
    if name in used:
        prefix = name[:54]
        serial = 0
        while name in used:
            identity = f"{server}\0{original}\0{serial}"
            name = f"{prefix}_{sha256(identity.encode()).hexdigest()[:8]}"
            serial += 1
    return name


@dataclass
class BoundTool:
    definition: RemoteTool
    registered_name: str
    safety: Safety


@dataclass
class ServerState:
    name: str
    transport: str | None
    status: str = "pending"
    error: str | None = None
    tools: list[BoundTool] = field(default_factory=list)
    connection: MCPConnection | None = None

    def connection_failed(self) -> bool:
        return isinstance(self.connection, StdioMCPConnection) and (
            self.connection.closing is not None
            or (
                self.connection.process is not None
                and self.connection.process.returncode is not None
            )
        )


class MCPManager:
    def __init__(
        self, settings: Settings, *, http_transport: httpx.AsyncBaseTransport | None = None
    ):
        self.settings = settings
        self.http_transport = http_transport
        self.servers: list[ServerState] = []

    async def start(self) -> None:
        if self.settings.mcp_config_path is None:
            return
        path = Path(self.settings.mcp_config_path)
        try:
            with path.open("r", encoding="utf-8-sig") as config_file:
                content = config_file.read(MAX_MESSAGE + 1)
            if len(content) > MAX_MESSAGE:
                raise ValueError("MCP 配置文件过大。")
            config = MCPConfig.model_validate_json(content)
        except FileNotFoundError:
            LOG.warning("MCP 配置文件不存在。")
            return
        except (OSError, ValueError) as exc:
            error = f"无法加载 MCP 配置（{type(exc).__name__}）。"
            LOG.warning("%s", error)
            self.servers = [ServerState("config", None, "error", error)]
            return

        self.servers = [
            ServerState(name, server.transport) for name, server in config.mcpServers.items()
        ]
        entries = list(zip(self.servers, config.mcpServers.values(), strict=True))
        try:
            discovered = await asyncio.gather(
                *(self._connect(state, server) for state, server in entries)
            )
        except asyncio.CancelledError:
            await self.close()
            raise
        used: set[str] = set()
        for (state, server), definitions in zip(entries, discovered, strict=True):
            for definition in definitions:
                name = registered_name(state.name, definition.name, used)
                used.add(name)
                safety: Safety = "safe" if definition.name in server.safe_tools else "confirm"
                state.tools.append(BoundTool(definition, name, safety))

    async def _connect(
        self, state: ServerState, config: StdioConfig | HttpConfig
    ) -> list[RemoteTool]:
        if not config.enabled:
            state.status = "disabled"
            return []
        if (
            isinstance(config, StdioConfig)
            and self.settings.auth_mode == "multi"
            and not self.settings.mcp_allow_multi_account
        ):
            state.status = "skipped_multi_account"
            state.error = "多账号模式默认禁用 stdio MCP。"
            LOG.warning("MCP %s: %s", state.name, state.error)
            return []
        try:
            if isinstance(config, StdioConfig):
                state.connection = StdioMCPConnection(config, self.settings.mcp_timeout)
            else:
                state.connection = HttpMCPConnection(config, self.settings, self.http_transport)
            async with asyncio.timeout(self.settings.mcp_timeout):
                await state.connection.start()
                raw_tools = await state.connection.discover()
            definitions = [RemoteTool.model_validate(tool) for tool in raw_tools]
            if len({tool.name for tool in definitions}) != len(definitions):
                raise MCPError("MCP 服务返回了重复的工具名称。")
        except Exception as exc:
            if isinstance(exc, MCPError) and not isinstance(exc, RPCError):
                error = str(exc)
            elif isinstance(exc, TimeoutError):
                error = "MCP 启动或工具发现超时。"
            else:
                error = f"MCP 启动或工具发现失败（{type(exc).__name__}）。"
            state.status, state.error = "error", error
            LOG.warning("MCP %s: %s", state.name, error)
            await self._close_connection(state)
            return []
        state.status = "connected"
        return definitions

    def register_tools(self, registry: ToolRegistry) -> None:
        for state in self.servers:
            if state.connection is None or state.connection_failed():
                continue
            for tool in state.tools:
                definition = tool.definition
                registry.register_external(
                    name=tool.registered_name,
                    description=f"[MCP:{state.name}] {definition.description}",
                    parameters_schema=definition.parameters,
                    handler=partial(state.connection.call_tool, definition.name),
                    safety=tool.safety,
                )

    def status(self) -> list[dict]:
        status = []
        for state in self.servers:
            failed = state.connection_failed()
            status.append(
                {
                    "name": state.name,
                    "transport": state.transport,
                    "status": "error" if failed else state.status,
                    "error": "MCP 子进程连接已关闭。" if failed else state.error,
                    "tools": [
                        {
                            "name": tool.definition.name,
                            "registered_name": tool.registered_name,
                            "safety": tool.safety,
                        }
                        for tool in state.tools
                    ],
                }
            )
        return status

    @staticmethod
    async def _close_connection(state: ServerState) -> None:
        connection = state.connection
        if connection is not None:
            try:
                await connection.close()
            except Exception as exc:
                LOG.warning("MCP %s 关闭失败（%s）。", state.name, type(exc).__name__)
            finally:
                state.connection = None

    async def close(self) -> None:
        await asyncio.gather(*(self._close_connection(state) for state in self.servers))
