# Personal Agent

一个可自托管的个人效率助手。用浏览器或终端调研公开资料、整理工作区文件、管理待办，并在新对话中继续使用已保存的偏好和笔记。后端基于 FastAPI 与 SQLite，Web 界面随 Python 包一起安装。

![Personal Agent Web 界面的对话、工具卡片和工作区](docs/web-ui.png)

*演示截图使用模拟模型，展示写入调研笔记、查看工具参数和浏览工作区。*

## 无密钥演示

```sh
uv run personal-agent demo
```

打开 [本地演示](http://127.0.0.1:8766)，选择一个示例并发送。三个场景分别展示默认词法检索、旧记忆召回和文件修改审批。演示使用预设模型回复、真实工具和临时数据目录，无需配置 `.env` 或调用模型 API。

## 快速开始

安装 uv 后，克隆项目并复制环境变量模板。 [uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone https://github.com/TIANWENtianw/Personal-agent.git
cd Personal-agent
cp .env.example .env
```

PowerShell 中用 `Copy-Item .env.example .env` 复制配置。填入 `LLM_API_KEY`，按需修改 `LLM_BASE_URL` 和 `LLM_MODEL`，然后启动服务。

```sh
uv run personal-agent serve
```

默认使用本地免登录模式。打开本地 Web 界面，输入下方的示例任务。 [打开 Personal Agent](http://127.0.0.1:8765)

> 查找 Python 官方 SQLite 全文检索资料，保留来源链接，把摘要保存成工作区 Markdown。记住我的调研笔记需要保留原始链接。

新建对话后，可继续问「我对调研笔记有什么要求？找出刚才的 SQLite 笔记。」

## 终端

```sh
uv run personal-agent chat
uv run personal-agent chat --message "计算 0.1 + 0.2"
uv run personal-agent chat --server https://agent.example.org --username alice
```

本地模式下，CLI 优先连接已启动的服务。服务未运行时，CLI 会为当前终端会话启动本地服务。多行输入用 Enter 换行，按 Esc 再按 Enter 发送。用 `/help` 查看命令，`/list` 与 `/use ID` 可继续既有对话，`/history`、`/usage`、`/memories` 可查看状态。交互模式会提示审批，单次 `--message` 会跳过需要审批的工具。

## 自托管

将 `AUTH_MODE` 设为 `multi`，创建一个或多个账号，再启动服务。

```sh
uv run personal-agent user add alice
uv run personal-agent user list
uv run personal-agent serve --host 0.0.0.0
```

公网访问时，用 HTTPS 反向代理，转发原始 Host，并关闭 SSE 缓冲。设置 `PUBLIC_ORIGIN=https://agent.example.org` 与 `COOKIE_SECURE=true`。运行单个服务进程，以便在同一进程内管理流式请求与审批。多账号使用独立工作区和对话，SQLite 中保存有过期时间的登录会话摘要。备份时应包含数据目录中的 SQLite 和工作区，可先停止服务再备份。

### Docker Compose

复制并填写 `.env` 后启动 Compose。

```sh
docker compose up --build -d
```

默认只向宿主机的 127.0.0.1:8765 发布端口。使用多账号时设为 `AUTH_MODE=multi`，并运行 `docker compose run --rm agent personal-agent user add alice`。在宿主反向代理上配置 HTTPS 或按需设置 `AGENT_PUBLISH_HOST` 与 `AGENT_PUBLISH_PORT`。Compose 使用命名卷 `agent-data`。容器访问宿主机的模型服务时，需使用从容器可达的地址。 [uv 的 Docker 指南](https://docs.astral.sh/uv/guides/integration/docker/)

## 配置

| 设置 | 用途 |
| --- | --- |
| `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` | 支持 Chat Completions 和工具调用的 OpenAI 兼容模型。使用本地 Ollama 时，API 根地址可填 `http://127.0.0.1:11434/v1`，密钥留空，模型填支持工具调用的已安装型号。 |
| `LLM_CONTEXT_TOKENS`、`LLM_OUTPUT_TOKENS` | 设置模型上下文估算预算和单次输出上限。 |
| `LLM_TIMEOUT`、`LLM_RETRIES`、`LLM_STREAM` | 单次模型请求超时、自动重试和是否优先流式调用。不支持上报流式用量时用估算值。 |
| `AGENT_MAX_STEPS`、`AGENT_APPROVAL_TIMEOUT` | 每轮工具步骤上限，以及审批等待秒数。 |
| `AGENT_TURN_TOKEN_BUDGET` | 单轮用量达到阈值后进入一次无工具汇总。默认 `0` 表示关闭此预算护栏。 |
| `AUTH_MODE`、`SESSION_HOURS`、`COOKIE_SECURE`、`PUBLIC_ORIGIN` | 本地或多账号、会话有效期、HTTPS Cookie、代理公开 URL。 |
| `HOST`、`PORT`、`DATA_DIR`、`WORKSPACE_MAX_BYTES` | 监听地址、端口、数据路径、单个工作区文件上限。 |
| `SEARCH_PROVIDER`、`TAVILY_API_KEY`、`SERPER_API_KEY` | `auto` 优先使用已配置的 Tavily 或 Serper。无密钥时先查 DuckDuckGo，遇到验证或服务错误时改用 Bing RSS。也可显式选中 DuckDuckGo、Tavily 或 Serper。 |
| `WEB_PUBLIC_DNS` | 网页抓取默认用系统 DNS。若本地代理返回合成地址，可设为 `cloudflare`，通过 HTTPS 解析公开域名。 |
| `INDEX_PDF` | 默认索引 UTF-8 Markdown 和文本。要索引有文本层的 PDF，设置 `INDEX_PDF=true`，并执行 `uv run --extra pdf personal-agent serve`。PDF 取前 100 页。Compose 镜像已包含此扩展。 |

服务从当前目录的 `.env` 读取配置，进程环境变量优先。Docker Compose 内部设置 `LOCAL_CONTAINER=true`，允许主机环回端口映射到容器，直接运行本地模式则使用默认环回绑定。模型供应商需支持 OpenAI 风格的工具调用，配置字段见 [环境变量模板](.env.example) 和 [OpenAI 工具调用文档](https://developers.openai.com/api/docs/guides/function-calling/)。

文件工具可浏览子目录、读行区间、创建文件和搜索文本。精确编辑、删除文件和忘掉记忆，需要在当前 Web 或 CLI 对话里批准。删除的文件可从账号工作区的 `.trash/` 目录恢复。通过 Web 上传时采用新建语义，遇到重名会提示。文件工具、搜索和知识索引在服务端运行，模型提供方会收到完成当前任务所需的消息、已注入记忆和工具输出。公开搜索会向所选搜索服务发送查询。

免费搜索使用公开网页入口，结果受服务可用性及限流影响。 [DuckDuckGo HTML](https://safe.duckduckgo.com/duckduckgo-help-pages/features/non-javascript) · [Bing 搜索 RSS](https://blogs.bing.com/search/2005/1/RSS-Feeds-for-Search-Results/)

旧版用户沿用 `agent_server_data/`。服务首次打开旧版数据库时，会保留账号 ID 与密码，并把已有历史和用量迁入名为「旧版对话」的对话。账号工作区位置保持一致。旧版账号使用 `AUTH_MODE=multi` 登录，免登录模式拥有独立的本地账号。

## 检索模式与混合检索（Hybrid RAG）

默认使用 `fts_relaxed`。系统先清洗问句，再用 SQLite FTS5 对核心词匹配，候选不足时用 OR 扩展并按 BM25 排名。长期记忆按当前问题匹配，再补充近期条目。

在 25 条知识检索用例上，`fts_relaxed` 与 `hybrid` 的 Recall@5 均为 **96%**。两档的 Recall@1 分别为 **96%** 和 **84%**，MRR 分别为 **0.960** 和 **0.900**。默认值依据这套语料上的首位排序表现选定。 [三档消融](docs/eval-ablation.md)

在 `.env` 中设置 `RETRIEVAL_MODE=hybrid` 并重启，可启用向量余弦与 RRF 融合。Hybrid 默认在本地计算向量，可配置 `EMBEDDING_MODEL` 使用兼容的 `/embeddings` 接口，失败时回退到本地。设置 `RETRIEVAL_MODE=fts` 可运行严格关键词匹配基线。

## MCP 外部工具接入

将 `MCP_CONFIG_PATH` 指向管理员维护的 JSON 文件，重启服务后自动发现工具。支持本地子进程 `stdio` 和返回 JSON 或 SSE 的 Streamable HTTP。只有配置在 `safe_tools` 里的原始工具名可以直接执行，其余工具沿用 Web 和终端的人工审批。工具注册名形如 `mcp__notes__list_items`。 [MCP 传输规范](https://modelcontextprotocol.io/specification/2025-03-26/basic/transports)

```json
{
  "mcpServers": {
    "notes": {
      "command": "python",
      "args": ["scripts/my_mcp_server.py"],
      "safe_tools": ["list_items"]
    },
    "remote_docs": {
      "url": "https://mcp.example.org/mcp",
      "safe_tools": ["search_docs"]
    }
  }
}
```

包含凭据的配置文件应放在仓库外。子进程只继承基础运行变量，额外变量由配置中的 `env` 提供。HTTP 连接默认只使用公开网络地址，可信的内网服务需显式设置 `allow_private_network: true`。多账号模式默认跳过 stdio，管理员可用 `MCP_ALLOW_MULTI_ACCOUNT=true` 启用可信的共享服务。外部服务的账号与数据访问范围由其自身配置决定。登录后，`GET /api/mcp/servers` 可查看连接状态及工具的审批级别。

## 离线与端到端评测（Evals）

离线检索套件在临时工作区运行。端到端套件使用已配置的模型 API，其中 MCP 工单用例使用本地模拟服务。若要给其余端到端用例接入单独的 MCP 配置，可显式添加 `--mcp-config 路径`。

仓库中的 `docs/eval-agent.json` 记录的是 10 项任务的历史运行。当前套件有 12 项任务，数值题检查计算工具返回值和最终答案是否都与预期数值一致。历史成绩应按其运行时的用例和判分口径解读。

阶段四在同一语料上比较严格 FTS、放宽 FTS 与 Hybrid，保留了跨语言未命中用例和融合重排的退化案例。 [三档消融](docs/eval-ablation.md) · [工程详报](docs/ENGINEERING_REPORT.md)

```sh
uv run python -m evals.runner --suite retrieval --retrieval-mode hybrid --output docs/eval-hybrid.json
uv run python -m evals.runner --suite retrieval --ablation --markdown docs/eval-ablation.md
uv run python -m evals.runner --suite agent --live --output docs/eval-agent.json
```

## 架构

```mermaid
flowchart LR
  Web["Web UI"] --> API["FastAPI · REST / SSE"]
  CLI["Rich CLI"] --> API
  API --> Auth["账号与登录会话"]
  API --> Run["Agent 循环"]
  Run --> Context["上下文预算与摘要"]
  Run --> Registry["工具注册与审批"]
  Registry --> Workspace["账号工作区"]
  Registry --> Search["联网检索"]
  Registry --> Memory["相关性记忆与工作区检索"]
  Registry --> MCP["MCP 外部工具"]
  Auth --> SQLite[("SQLite")]
  Context --> SQLite
  Memory --> SQLite
```

SSE 对话入口为 `POST /api/conversations/{id}/stream`，对应 `delta`、`tool_call`、`approval_required`、`tool_result` 和 `done` 等事件。审批通过 `POST /api/conversations/{id}/approvals/{approval_id}` 提交。Web 与 CLI 都可管理同一套会话数据。详见 [API 入口](src/personal_agent/server/app.py)。

## 扩展工具

用 `ToolRegistry.tool` 注册带类型注解和文档字符串的 Python 函数。可以将下方示例加入内置工具的 `register` 函数。 [内置工具实现](src/personal_agent/tools/builtin.py)

```python
@registry.tool
def word_count(text: str) -> int:
    """统计以空白分隔的词数。"""
    return len(text.split())
```

使用 `@registry.tool(safety="confirm")` 请求运行前审批。提交工具前请参考项目的实现与验收约定。 [贡献指南](CONTRIBUTING.md)

项目采用 MIT 协议，随包分发的前端库使用各自的许可证。 [MIT 协议](LICENSE) · [第三方许可声明](src/personal_agent/server/static/vendor/THIRD_PARTY_NOTICES.txt)
