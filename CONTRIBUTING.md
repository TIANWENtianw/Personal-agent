# 贡献指南

## 开发环境

需要 Python 3.11+、uv 和具备 FTS5 的 SQLite。uv 管理的 Python 已包含 FTS5。 [uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked --extra pdf
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked pytest
```

测试使用临时工作区和模拟 OpenAI 兼容接口，无需 API Key。可以从 `tests/test_api.py` 的闭环测试了解一次对话如何调用工具、保存文件并在新对话中继续检索。修改依赖时提交更新后的 `uv.lock`。

## 开发工具

1. 在 `src/personal_agent/tools/` 中选择相应模块，编写同步或异步函数。
2. 用类型注解声明每个输入，用简短 docstring 描述工具用途与约束。用 `Annotated` 与 Pydantic `Field` 表达范围及长度限制。
3. 在模块的注册函数中注册工具，并在需要时从 Agent 的 `registry()` 调用注册函数。绑定账号专属资源时，复用现有 `Workspace`、`MemoryStore` 或索引对象。
4. 对删除、替换已有资源等操作设置 `safety="confirm"`。审批在运行时统一处理，待审批操作应在批准后才产生副作用。
5. 返回简短文本或可序列化的结构。为外部调用设置时限，并避免在结果、错误和日志中记录密钥。测试覆盖参数校验、失败路径和账号隔离。

## 提交变更

相关改动集中在同一个 PR。描述涉及的用户流程、验证命令及任何需要迁移的数据。界面改动附桌面和移动截图，API 改动说明请求及响应格式。
