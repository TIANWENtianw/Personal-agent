# 阶段二工程规格说明书（Spec）：混合检索（Hybrid RAG）与相关性记忆召回

> **执行对象**：编码 Agent（Codex）
> **前置基线**：`docs/eval-baseline.json`（知识库总 Recall@5 = `30.0%`，自然语言与模糊查询 = `0.0%`；记忆查询 Recall@5 = `0.0%`，上下文注入命中率 = `62.5%`）
> **核心原则**：**禁止新增重型第三方依赖**（如 `numpy`、`scikit-learn`、`chromadb`、`faiss`、`langchain` 等），仅使用 Python 3.11+ 标准库（`math`、`array`、`sqlite3`、`collections` 等）与 `pyproject.toml` 现有依赖（`httpx`、`pydantic`、`anyio`）。所有改动必须通过 `ruff check`、`ruff format --check` 与 `pytest`。

---

## 1. 背景与要解决的具体问题

1. **知识库检索过严导致自然语言 0 召回**（`src/personal_agent/memory/knowledge.py`）：
   - 现状：`KnowledgeIndex.search()` 将查询词用 `" AND ".join(...)` 拼接后执行 FTS5 `MATCH`。用户使用自然语言提问（如“请问为什么中文全文检索需要做二元组分词？”）时，只要任一虚词二元组未在文档出现，就返回空列表 `[]`。
   - 现状缺乏语义/向量相似度通道与多路融合排序。
2. **长期记忆召回与上下文注入过于朴素**（`src/personal_agent/memory/store.py` & `src/personal_agent/core/runtime.py`）：
   - 现状：`MemoryStore.recall(query)` 仅使用 `SQL LIKE '%query%'`，整句提问无法命中键值。
   - 现状：`Agent.context()` 每次固定取 `memory.recall(limit=8)`（仅按 `updated_at DESC` 取最近 8 条），当记忆超过 8 条时，早期重要偏好无法按当前问题相关性被注入。
3. **适配无 Embedding 接口的模型环境（如 DeepSeek）**：
   - 用户主力模型为 DeepSeek（官方无 `/embeddings` 接口）。因此系统必须提供**双后端向量能力**：
     - 未配置 `EMBEDDING_MODEL` 时：默认使用**本地零依赖特征向量（加权词元 + CJK 字符 n-gram TF-IDF 余弦相似度）**，开箱即用。
     - 配置 `EMBEDDING_MODEL` 时：调用 OpenAI 兼容 `POST {base_url}/embeddings` 获取稠密语义向量；若接口报错或超时，自动优雅降级到本地向量，绝不中断对话或检索。

---

## 2. 模块与文件级改动规格

### 2.1 配置项扩展：`src/personal_agent/config.py` 与 `.env.example`

在 `Settings` 中新增以下字段（保持现有字段与默认值不变）：

```python
retrieval_mode: Literal["fts", "hybrid"] = "hybrid"
embedding_model: str = ""
embedding_base_url: str = ""
embedding_api_key: SecretStr = SecretStr("")
embedding_dimensions: int = Field(512, ge=64, le=4096)
```

**校验与回退规则**：
- 若 `embedding_base_url` 非空，在 `validate_endpoints` 中按与 `llm_base_url` 相同的规则校验必须是合法的 `http`/`https` 根地址（无用户名、无 query/fragment）；若为空，运行时回退使用 `llm_base_url`。
- 若 `embedding_api_key` 为空，运行时回退使用 `llm_api_key`。
- `retrieval_mode == "fts"` 时必须完整保留旧版严格 `AND` + 固定最近 8 条记忆的行为，以便随时复现 Baseline 做 A/B 对比。
- 同步在 `.env.example` 末尾补充上述配置项的注释说明。

---

### 2.2 新增向量与特征计算模块：`src/personal_agent/memory/embeddings.py`

实现零重型依赖的向量编码、二进制序列化、余弦相似度以及可选远程 `/embeddings` 客户端：

1. **查询清洗与中文虚词降权/过滤**：
   - 维护常见口语提问停用词/虚词集合（如 `请问`、`帮我`、`查一下`、`怎么`、`如何`、`为什么`、`什么`、`哪些`、`多少`、`有没有`、`的`、`了`、`吗`、`呢`、`吧`、`是`、`在` 等）以及常见同义概念轻量扩展或字符级 n-gram 特征，避免问句虚词拉偏相似度。
2. **本地零依赖向量器（`local_embed(text: str, dims: int = 512) -> array('f')`）**：
   - 提取归一化后的英文/数字词元、CJK 单字（权重较低，如 `0.35`）、CJK 二元组（权重 `1.0`）、CJK 三元组（权重 `1.2`），对停用词大幅降权或剔除。
   - 使用确定性哈希（如 `blake2b` / `sha256` 取索引与正负号，即 Feature Hashing / Signed Random Projection）投射到长度为 `dims` 的 `array('f')`，并对高频词项使用亚线性 TF（`1 + math.log(tf)`），最后做 L2 归一化。
   - *注*：由于使用了确定性哈希与固定维度，无需维护全局词表即可支持增量文件索引与 SQLite BLOB 持久化。
3. **远程 Embedding 客户端（`Embedder` 类）**：
   - 属性 `backend_id -> str`：当 `settings.embedding_model` 为空时返回 `f"local-hash-v1:{dims}"`；非空时返回 `f"api:{settings.embedding_model}"`。
   - 方法 `embed_texts(texts: list[str]) -> tuple[str, list[array('f')]]`：
     - 若配置了 `embedding_model`，使用 `httpx.Client`（或传入的同步 transport，便于单测离线 Mock）请求 `{base_url.rstrip('/')}/embeddings`，请求体 `{"model": ..., "input": texts}`，超时控制在 `min(settings.llm_timeout, 15.0)` 秒。返回结果做 L2 归一化。
     - 若未配置 `embedding_model`，或远程请求抛出 `httpx.HTTPError` / 数据格式异常，记录 warning 日志并自动回退到 `local_embed`，返回实际使用的 `backend_id` 与向量列表（注意：若远程失败回退到本地，返回的 `backend_id` 应标记为本地 backend，避免把降级向量当成远程向量缓存，或仅在内存中参与当次查询）。
4. **二进制序列化与相似度工具函数**：
   - `pack_vector(vec: array) -> bytes` / `unpack_vector(blob: bytes) -> array`（基于小端序 `float32`，即 `array('f')`）。
   - `cosine_similarity(a: array, b: array) -> float`：若维度不一致（例如切换了远程模型与本地降级），直接返回 `0.0` 并触发回退计算；对已 L2 归一化的同维向量即点积 `sum(x * y for x, y in zip(a, b))`。

---

### 2.3 升级知识库混合检索：`src/personal_agent/memory/knowledge.py`

1. **构造函数向后兼容**：
   ```python
   class KnowledgeIndex:
       def __init__(
           self,
           db: Database,
           index_pdf: bool,
           settings: Settings | None = None,
           embed_transport: httpx.BaseTransport | None = None,
       ):
   ```
   - 当 `settings is None` 时，为了不破坏现有 `tests/test_storage.py` 中直接调用 `KnowledgeIndex(db, False)` 的旧测试，默认采用 `Settings()`（即 `retrieval_mode="hybrid"`），同时确保现有单测断言（路径、行号、片段、PDF 提取、删除同步）100% 兼容！
   - 在 `src/personal_agent/core/runtime.py` 中初始化时传入 `KnowledgeIndex(db, settings.index_pdf, settings=settings)`。

2. **SQLite 向量表与增量刷新（`refresh()`）**：
   - 新增普通表存储切片向量：
     ```sql
     CREATE TABLE IF NOT EXISTS knowledge_vectors (
         account TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
         path TEXT NOT NULL,
         start_line INTEGER NOT NULL,
         excerpt TEXT NOT NULL,
         backend TEXT NOT NULL,
         vector BLOB NOT NULL,
         PRIMARY KEY (account, path, start_line)
     )
     ```
   - 在 `refresh(account, workspace)` 中：
     - 检查该 `account` 下是否已有当前 `embedder.backend_id` 的向量；如果不仅 `fingerprint` 没变，而且 `knowledge_vectors` 中该文件的 `backend` 与当前一致，则跳过重算。
     - 若文件新增/修改或 `backend` 发生变化，在更新 `knowledge_chunks` 的同时批量生成各 chunk 的向量并写入 `knowledge_vectors`。
     - 当文件被删除时，同步清理 `knowledge_chunks`、`knowledge_files` 与 `knowledge_vectors`。

3. **双模式检索逻辑（`search(account, workspace, query, limit)`）**：
   - **当 `retrieval_mode == "fts"` 时**：保持现有严格 `" AND ".join(f'"{w}"' for w in words)` 逻辑不变（用于基线对比）。
   - **当 `retrieval_mode == "hybrid"` 时**：
     - **第一路：FTS5 词法检索（Lexical BM25）**
       - 先对查询提取全部词项 `all_words`，同时提取剔除口语提问虚词后的核心词项 `core_words`（若剔除后为空则回退为 `all_words`）。
       - 先尝试核心词 `AND` 查询获取高精度候选；若结果数 `< limit * 3`，再执行核心词（及原始词）的 `OR` 查询（`MATCH '"w1" OR "w2" ...' ORDER BY rank`），按先后去重合并为词法候选排名列表 `lexical_ranked`（取前 `max(limit * 4, 20)` 条）。
     - **第二路：向量相似度检索（Vector Cosine）**
       - 对 `query` 生成查询向量 `q_vec`（若远程调用失败则自动用 `local_embed(query)` 并对候选文本动态算本地向量）。
       - 计算该 `account` 下所有切片的余弦相似度，过滤掉极低分噪声（如 `sim <= 0.05`），按相似度降序取前 `max(limit * 4, 20)` 条作为 `vector_ranked`。
     - **RRF 倒数排名融合（Reciprocal Rank Fusion）**：
       - 以 `(path, start_line)` 为唯一切片键：
         $$\text{score}(d) = \frac{w_{\text{lex}}}{k + \text{rank}_{\text{lex}}(d)} + \frac{w_{\text{vec}}}{k + \text{rank}_{\text{vec}}(d)}$$
         其中 $k = 60$，建议 $w_{\text{lex}} = 1.0, w_{\text{vec}} = 1.0$（若某切片同时被两路召回则自然获得双倍叠加高分；对精确子串命中可给予微小加分奖励以保证精确关键词稳居第一）。
       - 按融合分数降序排列，返回前 `limit` 条，每条字典包含 `{"path": ..., "start_line": ..., "excerpt": ...}`（保持与原工具返回结构一致，避免破坏前端或现有测试断言）。

---

### 2.4 升级长期记忆相关性召回：`src/personal_agent/memory/store.py` 与 `src/personal_agent/core/runtime.py`

1. **`MemoryStore` 新增相关性检索方法**：
   - 保持 `MemoryStore(db, account)` 原有构造签名可用（可选接收 `settings: Settings | None = None`）。
   - 新增 `recall_relevant(self, query: str, limit: int = 8) -> list[dict]`：
     - 读取该账号下的全部记忆条目（通常数十至数百条，内存计算耗时 `< 2 ms`）。
     - 若 `query.strip()` 为空，直接按 `updated_at DESC` 返回前 `limit` 条。
     - 若 `query.strip()` 非空，对每条记忆文本 `f"{key}: {value}"` 综合计算：
       1. 精确/子串命中加分（`key` 出现在 `query` 中，或 `query` 核心词出现在 `key`/`value` 中）
       2. 核心词元 / CJK 二元组重合度（BM25 / Jaccard 风格得分）
       3. `local_embed`（或 `Embedder`）向量余弦相似度
       4. 极小的时间新鲜度打破平局项（`1e-4 * rank_recency`）
     - 按综合相关性得分降序返回前 `limit` 条（格式仍为 `[{"key": ..., "value": ..., "updated_at": ...}]`）。
   - 优化现有 `recall(self, query: str = "", limit: int = 12) -> list[dict]` 工具方法：
     - 当 `query` 为空时，行为不变。
     - 当 `query` 非空时，先跑原有 `SQL LIKE`；若处于 `hybrid` 模式且 `LIKE` 结果不足 `limit` 条，用 `recall_relevant(query, limit)` 过滤掉无关联条目（得分需大于最小相关性阈值，避免完全无关查询返回垃圾结果）后补齐去重！这样既保证旧单测 `one.recall("中文")` 100% 通过，又让 Agent 主动调用 `recall("饮食忌口")` 这类自然语言查询时能查到结果。

2. **`Agent.context()` 动态相关性记忆注入（`src/personal_agent/core/runtime.py`）**：
   - 在 `Agent.context(...)` 中：
     - 当 `self.settings.retrieval_mode == "fts"` 时：保持原有 `memory.recall(limit=8)` 不变。
     - 当 `self.settings.retrieval_mode == "hybrid"` 时：
       - 从 `pending`（若存在且 `role == "user"`）或 `history` 中最后一条 `role == "user"` 消息提取当前用户问题 `current_query`。
       - 若 `current_query` 非空：先取 `relevant = memory.recall_relevant(current_query, limit=6)`，再取 `recent = memory.recall(limit=4)`，按 `key` 保序去重合并后截取前 `8` 条注入 `preferences`！这样**既不丢当前问题高度相关的早期记忆，又保留最近刚聊过的偏好**。

---

### 2.5 对接评测运行器：`evals/runner.py`

- 在 `evaluate_retrieval()` 中：
  - 初始化 `KnowledgeIndex(db, index_pdf=False, settings=cfg)` 与 `MemoryStore(db, account)`。
  - 当 `cfg.retrieval_mode == "fts"` 时，强制走基线路径（`memory_store.recall(case["query"], limit=5)` 与固定 `memory_store.recall(limit=8)`），确保设置 `RETRIEVAL_MODE=fts` 随时能复现 Baseline；当 `cfg.retrieval_mode == "hybrid"` 时，走 `recall_relevant`（以及模拟 `Agent.context` 的 `6 相关 + 4 最近 -> 去重取 Top 8` 注入策略）进行评测。

---

## 3. 测试要求（必须新增到 `tests/`）

请在 `tests/test_storage.py` 或新建 `tests/test_hybrid_retrieval.py` 中补充以下单元测试（全部离线运行，不访问真实外网）：

1. **自然语言与模糊检索测试**：在包含多篇中文 Markdown 的工作区中，验证长自然语言问句在 `retrieval_mode="fts"` 下返回空，而在 `retrieval_mode="hybrid"` 下能排第 1 命中目标文档。
2. **远程 `/embeddings` 接口与故障降级测试**：使用 `httpx.MockTransport` 模拟 OpenAI `/embeddings` 接口：
   - 正常返回向量时，验证 `knowledge_vectors` 表记录了 `api:<model>` 向量且能按语义排序；
   - 模拟 `/embeddings` 返回 HTTP 500 或超时，验证 `KnowledgeIndex.search` 不抛异常，自动降级到本地向量完成检索。
3. **增量指纹与文件删除同步测试**：修改或删除工作区文档后，调用 `search()` 验证 `knowledge_vectors` 中旧切片已被更新或彻底清除，不会搜出幽灵旧内容。
4. **相关性记忆注入测试**：写入 12 条记忆（目标记忆排在最早的第 1 条，后面再写 11 条无关记忆），验证 `Agent.context()` 在收到与第 1 条相关的问题时，生成的 `system` 提示词中包含第 1 条记忆。

---

## 4. 验收红线与交付命令（Codex 完成后必须逐条自检）

Codex 完成编码后，请依次运行以下 4 条命令并确保**全部通过且达到量化红线**：

```powershell
# 1. 代码风格与格式化检查（必须 0 报错）
uv run --no-sync ruff check
uv run --no-sync ruff format --check

# 2. 全量单元测试（原 46 个 + 新增混合检索测试必须 100% 通过）
uv run --no-sync pytest -q

# 3. 运行混合检索评测并输出 JSON
uv run --no-sync python -m evals.runner --suite retrieval --output docs/eval-hybrid.json

# 4. 生成 Baseline vs Hybrid 的 Markdown 对比报告
uv run --no-sync python -m evals.runner --compare docs/eval-baseline.json docs/eval-hybrid.json --markdown docs/eval-retrieval-comparison.md
```

### 定量验收红线（以 `docs/eval-retrieval-comparison.md` 为准）
- `exact_keyword` 分类 `Recall@1` 保持 **`100.0%`**（不得因引入模糊检索而劣化精确匹配！）。
- 知识库总体 `Recall@5` 从 `30.0%` 提升至 **`>= 85.0%`**，总体 `MRR` 从 `0.300` 提升至 **`>= 0.750`**。
- 长期记忆 `Query Recall@5` 从 `0.0%` 提升至 **`>= 87.5%`**，`Top-8 Context Injection Hit` 从 `62.5%` 提升至 **`>= 87.5%`**（目标 `100.0%`）。
- 单次检索平均延迟保持在 **`< 50 ms`**（本地模式）。
