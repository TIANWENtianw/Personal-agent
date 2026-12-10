# 阶段四工程规格说明书（Spec）：循环收敛护栏、读写屏障并发、运行遥测与三档消融实验报告

> **执行对象**：编码 Agent（Codex）
> **设计定位**：坚持 `Personal Agent` **“秒级交互、状态持久化、高安全可控单 Agent 平台”** 的核心路线（**严禁引入笨重的多 Agent 串联角色**），重点补强 **Agent 循环层内功（Token 预算护栏 + 倒数一步软预警 + 真实 `prompt_tokens` 动态预算校准）**、**只读工具并发加速**、**结构化运行遥测（Telemetry）**、**引用来源防幻觉核查（URL Grounding）**，以及**检索三档消融实验与诚实工程详报（`docs/ENGINEERING_REPORT.md`）**。
> **核心约束**：**不新增任何第三方 Python 包依赖**，保持现有 78+ `pytest` 单测、`personal-agent demo`、`ruff check` 与 `ruff format --check` 100% 通过。

---

## 1. 模块一：Agent 循环收敛护栏与动态 Token 预算校准

### 1.1 配置扩展（`src/personal_agent/config.py` & `.env.example`）

在 `Settings` 中新增：
```python
agent_turn_token_budget: int = Field(0, ge=0, le=1_000_000)
```
- 默认值 `0` 表示**不启用单轮 Token 硬上限**（保持现有所有单元测试零改动兼容）；生产环境可在 `.env` 中配置如 `AGENT_TURN_TOKEN_BUDGET=32000` 防止单轮异常烧穿额度。
- 同时将 `retrieval_mode` 扩展为支持中间消融档位（详见模块四）：
  ```python
  retrieval_mode: Literal["fts", "fts_relaxed", "hybrid"] = "hybrid"
  ```
- 在 `.env.example` 中补充 `AGENT_TURN_TOKEN_BUDGET=0` 的注释说明。

### 1.2 基于 API 真实 `prompt_tokens` 的零依赖自适应上下文校准（`context.py` & `runtime.py`）

- **痛点**：`context.py` 的 `estimate()` 使用 UTF-8 字节数除以 3 静态估算 Token，免去了重型分词器依赖，但遇到高密度中文或紧凑 JSON 工具输出时可能与真实模型 Tokenizer 存在比例偏差。
- **方案**：
  1. 在 `Agent.run()` 单轮多步循环中维护 `token_scale: float = 1.0`。
  2. 每次 `self.complete(...)` 返回后，若 `usage["estimated_calls"] == 0` 且 `usage["prompt"] > 0`（即服务端上报了真实 `prompt_tokens` 真值）：
     - 计算当步发送的本地估算值 `raw_estimated = max(1, estimate(messages) + (estimate(schemas) if not final_step else 0))`。
     - 计算观测比例并钳制在安全区间：`token_scale = min(2.5, max(0.6, usage["prompt"] / raw_estimated))`。
  3. `Agent.context(..., token_scale: float = 1.0)` 计算可用预算时，将总预算按校准系数折算为本地估算尺度（或等价缩放）：
     ```python
     raw_budget = self.settings.llm_context_tokens - self.settings.llm_output_tokens - 24
     scaled_budget = int(raw_budget / token_scale) - estimate(registry)
     ```
     （注意确保当 `token_scale == 1.0` 时与原公式 `llm_context_tokens - llm_output_tokens - estimate(registry) - 24` 完全一致！）

### 1.3 零额外调用的“倒数一步软预警”与“Token 预算硬收尾”（`src/personal_agent/core/runtime.py`）

1. **倒数一步 / 80% 预算软预警（Soft Convergence Hint，零额外 API 请求）**：
   - 在 `Agent.run()` 的循环中（`not final_step` 且 `step > 0`），当满足以下任一条件时触发软预警：
     - 步数进入最后一个可调工具步：`self.settings.agent_max_steps >= 2 and step == self.settings.agent_max_steps - 1`；
     - 或配置了单轮 Token 预算且已消耗 >= 80%：`self.settings.agent_turn_token_budget > 0 and turn_usage["total"] >= int(self.settings.agent_turn_token_budget * 0.8)`。
   - **注入方式（不污染数据库与前端 `tool_result` 卡片）**：
     - 仅在当次发往 `self.complete` 的内存 `messages` 副本上，若最后一条消息 `messages[-1]["role"] == "tool"`，复制该字典并在其 `content` 末尾追加：
       `"\n\n[系统提示：剩余工具调用额度即将耗尽，若现有信息已足够请直接汇总回答，不再继续调用工具。]"`
     - **切勿修改已写入 SQLite 的原始 `tool` 消息**。
2. **Token 预算耗尽优雅收尾（Graceful Budget Synthesis）**：
   - 在 `Agent.run()` 进入下一步前，判断 `budget_hit = self.settings.agent_turn_token_budget > 0 and turn_usage["total"] >= self.settings.agent_turn_token_budget`。
   - 将 `final_step = (step == self.settings.agent_max_steps) or budget_hit`：
     - 一旦触发 `final_step`，走现有的无工具强制汇总分支（`schemas=None`），提示语区分步数耗尽与预算耗尽（如 `"单轮 Token 预算已达上限。整理已经得到的结果，说明尚未完成的事项。"`），随后执行一次汇总输出并正常 `break` 收尾，把前面已检索到的成果抢救回来，而不是直接报错丢弃！

---

## 2. 模块二：读写屏障式（Read-Write Barrier）同轮只读工具并发执行

### 2.1 工具并行安全标记（`src/personal_agent/tools/registry.py` 及各工具注册处）

- **为什么不能把所有 `safety="safe"` 工具无脑并发？**
  `write_file` 与 `remember` 虽然免人工审批（`safety="safe"`），但它们会修改工作区文件或数据库；若同一轮同时出现 `[write_file("a.md", ...), read_file("a.md")]`，并发执行会产生读写竞态！
- **设计方案**：
  1. 在 `Tool`、`ExternalTool`、`ToolRegistry.tool(..., safety="safe", parallel: bool = False)` 与 `ToolRegistry.register_external(..., parallel: bool = False)` 中新增布尔属性 `parallel: bool = False`（当 `safety == "confirm"` 时强制不允许 `parallel=True`，若传入 `safety="confirm", parallel=True` 抛出 `ValueError`）。
  2. 将内置**纯只读、无副作用工具**显式标记为 `parallel=True`：
     - `builtin.py`：`get_current_time`、`calculate`
     - `filesystem.py`：`list_files`、`read_file`、`search_files`（注：`write_file`、`edit_file`、`delete_file` 保持 `parallel=False`）
     - `web.py`：`web_search`、`fetch_webpage`
     - `memory/store.py` & `memory_tools.py`：`recall`、`search_knowledge`（注：`remember`、`forget` 保持 `parallel=False`）
     - `mcp_client.py`：保持保守默认 `parallel=False`（外部 MCP 服务即使在 `safe_tools` 中也可能有状态或使用串行句柄，默认顺序执行最稳妥）。

### 2.2 `Agent.tool_round` 连续只读批次并发调度（`src/personal_agent/core/runtime.py`）

重构 `tool_round`，满足**并发加速 + 读写屏障 + 事件与落库顺序 100% 确定性**：
1. 按 `message["tool_calls"]` 原始顺序解析参数：
   - 将连续的「工具存在、参数校验通过且 `tool.parallel is True`」的调用归为一个**并发只读批次（Parallel Read Batch）**；
   - 任何「工具不存在、参数错误、或 `tool.parallel is False`（含写操作与 `confirm` 审批操作）」作为**顺序屏障（Sequential Barrier）**单独执行。
2. 对每个并发只读批次：
   - 先按原始顺序依次 `await emit("tool_call", **request)`；
   - 使用 `asyncio.gather(*(self.execute_tool(...) for ...))` **并发执行**该批次所有只读工具（同时统计单工具耗时）；
   - 待该批次 `gather` 完成后，**严格按原始 `tool_calls` 顺序**追加 `outputs`、写日志并依次 `await emit("tool_result", ...)`！
3. 保留原有的 `try ... finally` 事务保障：若中途取消或异常，未产出结果的剩余 `tool_calls` 仍补齐 `"对话已中断，未获得工具结果。"` 并通过 `self.db.append(conversation, message, *outputs)` 原子落库。

---

## 3. 模块三：结构化运行遥测（Telemetry）与 DeepSeek 缓存命中统计

### 3.1 扩展 `usage_for` 识别缓存命中（`src/personal_agent/core/context.py` & `storage/db.py`）

- 保持 `EMPTY_USAGE` 原有 5 个数据库列（`prompt`, `completion`, `total`, `calls`, `estimated_calls`）完全不变（避免破坏 `usage_logs` 表结构与现有 API 测试）。
- 新增辅助提取函数 `cached_tokens_for(reported: dict) -> int`：
  - 同时兼容 DeepSeek 官方顶层字段 `reported.get("prompt_cache_hit_tokens")` 与 OpenAI 兼容嵌套字段 `(reported.get("prompt_tokens_details") or {}).get("cached_tokens")`（取非负整数，缺失记 `0`）。

### 3.2 单轮遥测结构与 `done` 事件扩展（`src/personal_agent/core/runtime.py`）

在 `Agent.run()` 中采集单轮高精度计时（基于 `time.perf_counter()`）与运行状态，组装 `telemetry: dict`：
```python
telemetry = {
    "wall_ms": ...,  # 本轮总挂钟耗时（毫秒，int 或保留 1 位小数）
    "llm_ms": ...,  # 大模型请求总耗时（含流式生成与摘要调用）
    "tool_ms": ...,  # 工具实际执行耗时（并发批次按批次挂钟耗时计，且扣除人工审批等待时间！）
    "approval_wait_ms": ...,  # 等待用户点击审批的挂钟耗时
    "ttft_ms": ...,  # 首步首个文本/事件到达耗时（无则为 None）
    "steps_used": ...,  # 实际执行的工具轮次数（0..agent_max_steps）
    "max_steps": self.settings.agent_max_steps,
    "step_utilization": ...,  # round(steps_used / max_steps, 3)
    "cached_prompt_tokens": ...,  # 本轮累计前缀缓存命中的输入 Token 数
    "token_scale": ...,  # round(token_scale, 3)，本轮动态校准系数
    "soft_warned": ...,  # bool，是否触发过倒数一步/80%预算软预警
    "budget_exhausted": ...,  # bool，是否因步数或 Token 预算耗尽触发强制收尾
}
```
- 在 `Agent.run()` 结尾发出：`await emit("done", usage=turn_usage, total=total, telemetry=telemetry)`（保留原有 `usage` 与 `total` 字段名与结构不变，100% 兼容现有前端与 `test_api.py`）。
- 在 Web 前端（`src/personal_agent/server/static/app.js`）和 CLI（`src/personal_agent/cli/main.py`）的回合用量提示处：若收到 `telemetry`，以不突兀的轻量辅助信息补充展示总耗时/工具耗时（以及当 `cached_prompt_tokens > 0` 时展示缓存命中数），注意不要破坏现有页面布局或 `test_api.py` 测试断言。

---

## 4. 模块四：检索三档消融实验（Ablation）与引用防幻觉核查（Grounding）

### 4.1 知识库与记忆检索的中间消融档 `fts_relaxed`（`knowledge.py` & `store.py`）

为了科学隔离“查询清洗 + FTS5 放宽 `OR`”与“特征向量 + 动态 IDF + RRF 融合”各自的真实贡献：
1. 当 `settings.retrieval_mode == "fts"` 时：原版严格 `AND` + 固定最近 8 条记忆（Baseline）。
2. 当 `settings.retrieval_mode == "fts_relaxed"` 时（**新增消融组**）：
   - `KnowledgeIndex.search()`：执行与 `hybrid` 相同的词法第一路（`clean_query` 核心词 `AND` 优先，不足时回退 `OR` + FTS5 BM25 `ORDER BY rank`），**不写入/不查询 `knowledge_vectors`，不做向量打分与 RRF 融合**。
   - `MemoryStore`：仅做 `clean_query` 拆词后的词面子串命中排序，不使用特征哈希余弦向量。
3. 当 `settings.retrieval_mode == "hybrid"` 时：完整的两路检索（FTS5 + 向量余弦 + 动态 IDF）+ RRF 融合。
4. **扩充检索评测集（`evals/datasets/retrieval_cases.json`）**：
   - 在保留原有 20 条检索用例的基础上，**新增 5 条 `subword_paraphrase`（近义改写/局部词根重合但完整双字词错位）高难检索用例**（总计 25 条），专门检验在纯 FTS5 `OR` 词频排序出现噪声或排名靠后时，1/2/3-gram 特征向量 + 动态 IDF + RRF 在 **`Recall@1` 与 `MRR` 首位排序精度**上的增益（同时若有连本地哈希向量也难以命中的纯跨语言零字面重合题，如实保留 1 条以客观体现本地哈希向量的真实边界！**严禁为了凑 100% 而删改难题或硬编码词表**）。

### 4.2 三档消融 CLI 与 URL 引用防幻觉核查（`evals/runner.py`）

1. **新增 `--ablation` 参数**：
   - 运行 `uv run --no-sync python -m evals.runner --suite retrieval --ablation --markdown docs/eval-ablation.md` 时，自动在同一语料上依次运行 `fts`、`fts_relaxed`、`hybrid` 三档，输出三列对比 Markdown 表及增量归因（`Δ(fts_relaxed - fts)` 与 `Δ(hybrid - fts_relaxed)`）。
2. **新增确定性引用溯源核查（URL Grounding Check）**：
   - 实现纯函数 `check_url_grounding(answer: str, allowed_texts: list[str]) -> tuple[bool, list[str]]`：
     - 提取 `answer` 中出现的所有 `http(s)://...` URL（剥离末尾标点如 `).,;]>”`）；
     - 检查每个 URL 是否真实出现在本任务的用户提问、预设文件或工具返回内容中；返回 `(是否全部有据可查, 编造的未授权 URL 列表)`。
   - 在 `check_agent_task_expectation` 中支持 `"must_ground_urls": true`，并在 `evaluate_agent_tasks` 的 `summary` 中汇总 `url_grounding_rate` 以及平均遥测指标（`avg_llm_ms`、`avg_tool_ms`、`cached_prompt_tokens`）。

---

## 5. 模块五：撰写客观工程详报 `docs/ENGINEERING_REPORT.md`

请基于**真实跑出的实验读数**编写 `docs/ENGINEERING_REPORT.md`（约 120–180 行，风格严谨克制、重数据与权衡分析，并在 `README.md` 评测章节加一个指向它的链接）：

1. **架构定位与技术选型权衡**：为什么针对个人效率场景采用「单 Agent 异步读写屏障并发 + SQLite 单库 + 实时审批网关」，对比多 Agent 串联管线在首字延迟（秒级 vs 分钟级）、状态一致性与安全边界上的取舍。
2. **检索与记忆三档消融实验（真实数据）**：嵌入 `fts` / `fts_relaxed` / `hybrid` 在 25 条用例（4 类场景）上的 Recall@1、Recall@5、MRR 与延迟表；**如实解读**词法放宽解决了多少召回、向量 + RRF 贡献了多少首位排序（Recall@1 / MRR），以及本地特征哈希向量在零字面重合跨语言检索上的客观局限（即为何保留 `/embeddings` 扩展点）。
3. **运行时内功与并发加速验证**：说明读写屏障并发（N 个只读工具耗时从 $\sum t_i$ 降至 $\max t_i$）、基于真实 `prompt_tokens` 的动态预算校准、以及软预警 + Token 预算硬护栏的机制。
4. **安全纵深与已知系统边界**：总结 SSRF 逐跳 DNS Pinning、MCP `stdio` 环境变量白名单与多租户管控、以及当前进程内 `Approvals` Future 为何要求单进程部署（及未来向 Redis/SQLite 事件表扩展的路径）。

---

## 6. 单元测试要求（新增 `tests/test_runtime_guards.py`）

请新增离线单元测试覆盖以下全部场景：
1. **读写屏障并发提速与顺序确定性**：构造 3 个各 `asyncio.sleep(0.08)` 的只读工具（`parallel=True`），验证同轮并发总耗时 `< 0.18s`（远小于串行 `0.24s+`），且 `tool_result` 事件与落库顺序严格等于 `tool_calls` 顺序；若中间夹一个 `write_file`（`parallel=False`），验证写操作前后的读操作严格按屏障顺序执行，绝不竞态。
2. **Token 预算护栏与软预警**：验证 `agent_turn_token_budget` 达 80%（或倒数第 1 步）时向模型输入注入了软预警但**未污染 SQLite 存储的原始工具结果**；预算达 100% 时自动触发无工具强制收尾并输出 `telemetry["budget_exhausted"] is True`。
3. **动态 `token_scale` 校准与 DeepSeek/OpenAI 缓存 Token 提取**：验证当 Mock LLM 返回高于本地预估的真实 `prompt_tokens` 及 `prompt_cache_hit_tokens` 时，`telemetry["token_scale"] > 1.0`、`telemetry["cached_prompt_tokens"]` 统计准确，且下一步上下文裁剪按校准后预算生效。
4. **三档消融与 URL Grounding 校验**：验证 `--ablation` 输出三档指标，以及 `check_url_grounding` 能精准拦截模型凭空捏造的 URL 并放行工具真实返回过的 URL。

---

## 7. 验收红线与自检命令（Codex 完成后必须逐条执行）

```powershell
# 1. 代码风格与格式化检查（0 告警）
uv run --no-sync ruff check
uv run --no-sync ruff format --check

# 2. 全量单元测试（原有 78+ 测试与新增测试 100% 通过）
uv run --no-sync pytest -q

# 3. 更新混合检索结果与三档消融报告
uv run --no-sync python -m evals.runner --suite retrieval --output docs/eval-hybrid.json
uv run --no-sync python -m evals.runner --suite retrieval --ablation --markdown docs/eval-ablation.md
```
