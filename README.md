# 从零开始学 AI Agent 开发（新手实战版）

这个项目用最少的 Python 代码、不依赖任何复杂框架，带你用 **4 个递进的小程序**彻底搞懂 AI Agent 的本质。

## 一句话理解什么是 Agent

> **Agent = 大模型（大脑） + 工具（手脚） + 循环（反复思考直到把事办成）**

- 普通聊天机器人：你问一句，模型答一句（只能“动嘴”）。
- AI Agent：你给一个目标，模型自己决定要不要查资料、算数学、写文件；拿到结果后再继续思考，直到任务真正完成（能“动手”）。

---

## 第一步：配置你的 API

在运行模型调用的机器上，打开或创建项目目录里的 `.env`，按 `变量名=值` 的格式设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`。第 4 课只需要在服务端配置。

---

## 第二步：按顺序运行 4 节课

在本目录打开终端，直接用 `uv run` 运行（无需手动激活虚拟环境）：

### 第 1 课：连上大模型（`01_hello_llm.py`）
```powershell
uv run 01_hello_llm.py
```
- **你会学到**：如何用代码给大模型发消息；理解 `system`（人设）、`user`（用户提问）、`assistant`（模型回答）三种角色。

### 第 2 课：给大模型装上“手脚”（`02_llm_with_tool.py`）
```powershell
uv run 02_llm_with_tool.py
```
- **你会学到**：什么是 **Tool Calling（工具调用）**。大模型其实**不会自己运行代码**，它只是输出一个“请帮我调用 xxx 函数、参数是 yyy”的请求，由我们的 Python 代码执行后，再把结果告诉它。

### 第 3 课：真正的最小 Agent（`03_minimal_agent.py`）
```powershell
uv run 03_minimal_agent.py
```
- **你会学到**：什么是 **Agent 循环（ReAct Loop）**。把“思考 → 调工具 → 看结果 → 再思考”放进一个 `while` 循环里，再加上文件读写工具，你就拥有了一个能帮你查时间、做计算、记笔记的真实 Agent！

### 第 4 课：客户端 / 服务端 Agent 与实时日志

在服务端项目目录配置 `.env` 中的 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`。创建账号时，终端会提示输入并确认密码。

```powershell
uv run agent_server.py add-user alice
uv run agent_server.py add-user bob
uv run agent_server.py serve
```

在另一个终端启动客户端，输入已创建的用户名和密码。客户端仅使用 Python 标准库，`.env` 和模型密钥由服务端读取。

```powershell
uv run 04_agent_with_logging.py
```

- `/history` 查看当前账号的历史，`/usage` 查看该账号累计 Token，`/logout` 退出登录以切换账号，`exit` 关闭客户端。重新登录可以继续使用该账号的历史。
- 终端实时显示回复、消息角色轨迹、耗时和工具调用。服务端将历史保存在 `agent_server_data/accounts.sqlite3`，按账号 ID 分开保存详细日志和工具文件。旧版 `logs/agent_trace.log` 与 `agent_workspace/` 缺少账号归属，新账号从空历史开始。
- 默认地址为 `http://127.0.0.1:8765`。可用服务端 `serve --port 9000` 和客户端 `--server http://127.0.0.1:9000` 更换端口。远程访问时，用 HTTPS 反向代理转发到服务端并关闭流式响应缓冲，客户端通过 `--server https://你的服务域名` 连接。
- 跨用户部署时，将服务端数据目录和 `.env` 放在仅服务端运行账号可读的位置。多人共用电脑时，使用各自的系统账号或终端会话，避免共享终端滚屏。

你可以试着对它说：
- `现在几点了？请把当前时间和一句鼓励我的话，写进 diary.txt 文件里`
- `帮我算一下 128 * 37 + 456 是多少，再把结果追加写到 math.txt 里，然后读出来给我确认`

---

## 下一步怎么进阶？

把这 4 节课跑通并看懂后，你可以按这个顺序继续挑战（随时让我陪你一起写）：
1. **加一个联网搜索或查天气工具**（接入真实外部 API）
2. **给 Agent 加“记忆”**（让它记住你的偏好、能检索本地文档 / RAG）
3. **接入 MCP 工具**（复用社区现成的工具生态）
4. **认识主流框架**（如 LangGraph、Google ADK、OpenAI Agents SDK）
