# 阶段三工程规格说明书（Spec）：MCP（Model Context Protocol）客户端适配层

> **执行对象**：编码 Agent（Codex）
> **建议执行时机**：在**阶段二**完成并通过验收后再执行本阶段。
> **核心原则**：**不引入重型第三方框架**，基于项目现有的 `asyncio`、`anyio`、`httpx` 与 `pydantic` 实现轻量标准 MCP Client（遵循 JSON-RPC 2.0），无缝接入现有 `ToolRegistry`、`Approvals` 人工审批网关与多账号安全边界。

---

## 1. 背景与设计目标

当前 `Personal Agent` 的工具必须通过修改 Python 源码、使用 `@registry.tool` 装饰器注册（`src/personal_agent/tools/registry.py`）。为了对齐主流 AI Agent 工具生态，需要实现标准 **MCP Client 适配层**：

1. 通过 JSON 配置文件（兼容 Claude Desktop / Cursor 常见的 `mcpServers` 结构）挂载外部 MCP Server。
2. 支持 **`stdio`（本地子进程）** 和 **`http`（Streamable HTTP / JSON-RPC over HTTP）** 两种传输协议。
3. 自动完成握手（`initialize`）与工具发现（`tools/list`），将外部工具动态注册进 `ToolRegistry`。
4. **安全第一**：
   - 外部 MCP 工具默认安全等级为 `safety="confirm"`（执行前必须走现有的 SSE / CLI 人工审批流！），仅当用户在配置里显式把某工具列入 `safe_tools` 白名单时才设为 `safe`。
   - `stdio` 子进程默认使用**最小化环境变量白名单**，严禁把宿主进程的 `LLM_API_KEY`、`TAVILY_API_KEY` 等敏感密钥无意泄漏给第三方 MCP 子进程。
   - 多账号模式（`AUTH_MODE=multi`）下默认禁止启动宿主机级别的 `stdio` MCP Server（除非管理员显式开启 `MCP_ALLOW_MULTI_ACCOUNT=true`）。

---

## 2. 配置文件格式约定（`mcp_servers.json`）

当配置了 `MCP_CONFIG_PATH`（例如 `mcp_servers.json`）且文件存在时，按如下格式解析（用 Pydantic 严格校验）：

```json
{
  "mcpServers": {
    "notes_helper": {
      "transport": "stdio",
      "command": "python",
      "args": ["scripts/my_mcp_server.py"],
      "env": {
        "CUSTOM_VAR": "value"
      },
      "safe_tools": ["list_items", "read_item"],
      "enabled": true
    },
    "remote_docs": {
      "transport": "http",
      "url": "https://mcp.example.org/mcp",
      "headers": {
        "Authorization": "Bearer xxx"
      },
      "allow_private_network": false,
      "safe_tools": ["search_docs"],
      "enabled": true
    }
  }
}
```
- `transport` 可省略：含有 `command` 时自动识别为 `"stdio"`，含有 `url` 时自动识别为 `"http"`。
- `server_name` 必须匹配 `[A-Za-z0-9_-]{1,24}`。

---

## 3. 模块与文件级改动规格

### 3.1 扩展配置：`src/personal_agent/config.py` 与 `.env.example`

在 `Settings` 中新增：
```python
mcp_config_path: Path | None = None
mcp_timeout: float = Field(30.0, gt=0, le=300)
mcp_allow_multi_account: bool = False
```
- 若 `mcp_config_path` 为空字符串（例如 `.env` 中写 `MCP_CONFIG_PATH=`），通过 validator 归一化为 `None`。
- 在 `.env.example` 中补充注释说明。

---

### 3.2 扩展动态工具注册：`src/personal_agent/tools/registry.py`

现有 `ToolRegistry.tool()` 依赖 `inspect.signature` 反射 Python 类型注解；外部 MCP 工具提供的是原始 JSON Schema（`inputSchema`）。请在 `ToolRegistry` 中新增 `register_external` 方法，保持现有 `Tool` 调用接口（`tool.arguments(raw)`、`await tool.invoke(args)`、`tool.safety`、`tool.schema`）完全一致：

```python
def register_external(
    self,
    *,
    name: str,
    description: str,
    parameters_schema: dict,
    handler: Callable[[dict], Awaitable[str | dict | list]],
    safety: Safety = "confirm",
) -> None:
```

**参数校验要求（`arguments(raw: str) -> dict`）**：
- `name` 必须唯一且匹配 `[A-Za-z0-9_-]{1,64}`。
- 解析 `raw` JSON 字符串，若不是合法 JSON 或顶层不是 `dict`（JSON object），抛出 `ValueError("参数错误：工具参数须为 JSON 对象。")`。
- 校验 `parameters_schema` 中的 `required` 必填字段存在；若 `additionalProperties` 为 `False`，拒绝未声明的多余字段；对 `properties` 中声明了基本 `type`（`"string"`、`"integer"`、`"number"`、`"boolean"`、`"array"`、`"object"`）的字段做严格类型检查（注意在 Python 中 `bool` 是 `int` 的子类，`"integer"` / `"number"` 必须排除 `isinstance(v, bool)`！），不合法时抛出以 `"参数错误："` 开头的 `ValueError`（与现有单测错误前缀保持一致）。
- `invoke(args: dict)` 调用异步 `handler(args)` 并序列化返回值。

---

### 3.3 新增 MCP 客户端管理器：`src/personal_agent/tools/mcp_client.py`

实现协议层与连接生命周期管理：

1. **命名空间规则**：
   - 注册到 `ToolRegistry` 的工具名为 `mcp__{server_name}__{tool_name}`（将非法字符替换为 `_`；若总长超过 64 字符，截断前 54 字符并拼接 `_{sha256[:8]}` 确保合法且不冲突）。
   - 工具 `description` 前缀标明来源：`f"[MCP:{server_name}] {tool_description}"`。
2. **`StdioMCPConnection`**：
   - 使用 `asyncio.create_subprocess_exec(command, *args, stdin=PIPE, stdout=PIPE, stderr=PIPE, env=clean_env)` 启动子进程。
   - **环境变量隔离（`clean_env`）**：仅从宿主 `os.environ` 继承基础运行变量（如 `PATH`、`PATHEXT`、`SYSTEMROOT`、`TEMP`、`TMP`、`HOME`、`USERPROFILE`、`LANG`、`LC_ALL`、`PYTHONPATH`、`VIRTUAL_ENV`），再叠加配置里显式声明的 `server.env`，**绝不透传 `LLM_API_KEY` 等密钥**。
   - 使用异步锁或 `id -> Future` 映射管理并发 JSON-RPC 请求，按行读写 UTF-8 JSON（单行消息上限 2MB 防内存溢出）。
   - 握手序列：
     1. 发送 `initialize` 请求（`jsonrpc: "2.0"`, `protocolVersion: "2024-11-05"`, `capabilities: {}`, `clientInfo: {"name": "personal-agent", "version": "0.2.0"}`）。
     2. 收到响应后发送 `notifications/initialized` 通知。
     3. 调用 `tools/list`（若返回 `nextCursor` 则循环拉取，最多 200 个工具）。
   - 关闭时：关闭 `stdin`，等待进程退出（超时 2 秒后 `terminate()` / `kill()`），确保 Windows 与 Linux 下均无僵尸进程或未关闭管道告警。
3. **`HttpMCPConnection`**：
   - 若 `not server.allow_private_network`，复用 `personal_agent.tools.web` 的 `public_url` 与 `public_address`（或校验非内网地址）防止通过配置发起 SSRF。
   - 发送 JSON-RPC `POST` 请求（`Accept: application/json, text/event-stream`），兼容返回 `application/json` 或 `text/event-stream`（SSE `data:` 事件）的标准 Streamable HTTP 响应，维护服务端可能返回的 `Mcp-Session-Id` 请求头。
4. **`tools/call` 结果转换与容错**：
   - 使用 `asyncio.timeout(settings.mcp_timeout)` 控制单次调用超时。
   - 解析 `result.content` 列表（拼接 `type == "text"` 的 `text` 字段，或将资源/结构化内容序列化为文本）；若 JSON-RPC 返回 `error` 或 `result.isError == True`，抛出 `ValueError(f"MCP 工具返回错误：{detail}")`，由 `Agent.execute_tool` 统一捕获并标记 `status="error"`，**绝不能让单个 MCP Server 崩溃拖垮整个 Agent 服务**。
5. **`MCPManager`**：
   - `async def start() -> None`：在应用启动时连接所有 `enabled=True` 的 Server。若在 `settings.auth_mode == "multi"` 且 `not settings.mcp_allow_multi_account` 时遇到 `stdio` Server，跳过连接并记录一条清晰 warning 状态（`"skipped_multi_account"`）。若某个 Server 启动失败，记录失败原因但**不阻塞主服务启动**。
   - `def register_tools(self, registry: ToolRegistry) -> None`：将所有已连接 Server 的工具通过 `registry.register_external(...)` 注入当前 `ToolRegistry`，根据 `tool_name in server.safe_tools` 决定 `safety="safe"` 还是 `"confirm"`。
   - `def status(self) -> list[dict]`：返回所有配置的 Server 状态列表（`name`、`transport`、`status`、`error`、`tools`: `[{"name": ..., "registered_name": ..., "safety": ...}]`）。
   - `async def close() -> None`：优雅关闭所有连接与子进程。

---

### 3.4 接入运行时与服务端：`runtime.py` 与 `server/app.py`

1. **`src/personal_agent/core/runtime.py`**：
   - `Agent.__init__` 新增可选参数 `mcp: MCPManager | None = None`（默认 `None`，保持全部旧代码与旧测试零改动兼容）。
   - `Agent.registry(account, memory)` 中：若 `self.mcp is not None`，调用 `self.mcp.register_tools(registry)`。
2. **`src/personal_agent/server/app.py`**：
   - 在 `lifespan(app)` 中：创建 `MCPManager(settings)`，调用 `await mcp.start()`，传入 `Agent(settings, db, LLM(settings, client), mcp=mcp)`；在 `finally:` 中确保 `await mcp.close()` 被调用。
   - 新增已认证只读接口 `GET /api/mcp/servers`：返回 `{"servers": mcp.status()}`，方便用户和前端检查外部 MCP Server 连接状态与工具安全级别。

---

## 4. 测试与评测要求

1. **新增零依赖测试用 MCP Server：`tests/fixtures/mock_mcp_server.py`**：
   - 约 60–80 行纯标准库 Python 脚本，通过 `sys.stdin` / `sys.stdout` 实现最小 JSON-RPC 2.0 MCP Server：
     - 工具 1：`lookup_ticket(ticket_id: str)`（供测试配置为 `safe_tools` 白名单，返回工单标题与状态）。
     - 工具 2：`close_ticket(ticket_id: str, reason: str)`（未入白名单，默认 `confirm` 需人工审批，修改内部状态并返回关闭确认）。
     - 工具 3：`check_env_leak()`（返回子进程 `os.environ.get("LLM_API_KEY", "")`，用于测试宿主密钥未被泄露！）。
2. **新增完整单元测试：`tests/test_mcp.py`**：
   - 测试 `stdio` 握手、工具自动发现、命名空间化与 Schema 严格类型校验（含 `bool` 伪装成 `int` 的拒绝测试）。
   - 测试环境变量隔离：宿主存在 `LLM_API_KEY` 时，`check_env_leak` 返回空字符串。
   - 测试与 `Agent.run()` + `Approvals` 端到端联动：`lookup_ticket` 直接执行无需审批；`close_ticket` 必须触发 `approval_required` 事件，拒绝时跳过执行，批准后成功返回结果。
   - 测试 `AUTH_MODE=multi` 默认拦截 `stdio` MCP Server，以及 `GET /api/mcp/servers` 接口返回正确状态。
   - 测试 HTTP MCP 传输（使用 `httpx.MockTransport`）以及内网 SSRF 地址拦截。
3. **扩展评测集与文档**：
   - 在 `evals/`（`tests/test_evals.py` 或 `evals/runner.py`）支持注入 `mcp_config_path`，新增 1–2 个 MCP 工具调用与审批评测用例。
   - 更新 `README.md`，新增「混合检索（Hybrid RAG）」、「MCP 外部工具接入」和「离线与端到端评测（Evals）」三个简洁章节，将阶段二跑出的真实对比指标写入文档。

---

## 5. 验收红线与交付命令（Codex 完成后必须逐条自检）

```powershell
# 1. 代码规范与格式检查（必须 0 报错）
uv run --no-sync ruff check
uv run --no-sync ruff format --check

# 2. 全量单元测试（含 test_mcp.py 与原有全部测试 100% 通过，无残留子进程）
uv run --no-sync pytest -q
```
