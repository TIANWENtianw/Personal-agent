import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from logging.handlers import RotatingFileHandler
from threading import Lock
from uuid import uuid4

from anyio import to_thread

from personal_agent.config import Settings
from personal_agent.memory.knowledge import KnowledgeIndex
from personal_agent.memory.store import MemoryStore
from personal_agent.storage.db import EMPTY_USAGE, Database
from personal_agent.tools import builtin, memory_tools
from personal_agent.tools.filesystem import Workspace
from personal_agent.tools.mcp_client import MCPManager
from personal_agent.tools.registry import ToolRegistry
from personal_agent.tools.web import WebTools

from .context import ContextError, estimate, prepare, summary_input, usage_for
from .llm import LLM, Completion, ModelError, Reset, Text

Emit = Callable[..., Awaitable[None]]


class Approvals:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.pending: dict[str, tuple[str, str, asyncio.Future]] = {}

    async def ask(self, account: str, conversation: str, request: dict, emit: Emit) -> bool:
        approval = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.pending[approval] = (account, conversation, future)
        try:
            await emit("approval_required", approval_id=approval, timeout=self.timeout, **request)
            return await asyncio.wait_for(future, self.timeout)
        except TimeoutError:
            return False
        finally:
            self.pending.pop(approval, None)

    def resolve(self, account: str, conversation: str, approval: str, approved: bool) -> bool:
        pending = self.pending.get(approval)
        if pending is None or pending[:2] != (account, conversation) or pending[2].done():
            return False
        pending[2].set_result(approved)
        return True


class Agent:
    def __init__(self, settings: Settings, db: Database, llm: LLM, mcp: MCPManager | None = None):
        self.settings = settings
        self.db = db
        self.llm = llm
        self.mcp = mcp
        self.knowledge = KnowledgeIndex(db, settings.index_pdf, settings=settings)
        self.approvals = Approvals(settings.agent_approval_timeout)
        self.workspaces: dict[str, Workspace] = {}
        self.workspace_lock = Lock()
        self.logs: dict[str, logging.Logger] = {}

    def workspace(self, account: str) -> Workspace:
        with self.workspace_lock:
            if account not in self.workspaces:
                self.workspaces[account] = Workspace(
                    self.db.workspace(account), self.settings.workspace_max_bytes
                )
            return self.workspaces[account]

    def logger(self, account: str) -> logging.Logger:
        if account not in self.logs:
            folder = self.db.data_dir / "logs" / account
            folder.mkdir(parents=True, exist_ok=True)
            logger = logging.Logger(f"personal_agent.{account}", logging.INFO)
            handler = RotatingFileHandler(
                folder / "agent.log", maxBytes=500_000, backupCount=2, encoding="utf-8"
            )
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
            self.logs[account] = logger
        return self.logs[account]

    def close(self):
        for logger in self.logs.values():
            for handler in logger.handlers:
                handler.close()

    def registry(self, account: str, memory: MemoryStore):
        registry = ToolRegistry()
        builtin.register(registry)
        workspace = self.workspace(account)
        workspace.register(registry)
        WebTools(self.settings).register(registry)
        memory_tools.register(registry, memory, self.knowledge, workspace)
        if self.mcp is not None:
            self.mcp.register_tools(registry)
        return registry

    async def complete(self, account, conversation, messages, emit, schemas=None, **kwargs):
        async with aclosing(self.llm.complete(messages, schemas, **kwargs)) as events:
            async for event in events:
                if isinstance(event, Text) and emit:
                    await emit("delta", text=event.text)
                elif isinstance(event, Reset) and emit:
                    await emit("reset")
                elif isinstance(event, Completion):
                    usage = usage_for(event.usage, messages, event.message, schemas)
                    self.db.log_usage(account, conversation, usage)
                    return event.message, usage
        raise ModelError("模型没有返回完整响应。")

    async def context(self, account, conversation, registry, memory, *, pending=None):
        current = self.db.conversation(account, conversation)
        history = self.db.messages(conversation, after=current["summarized_through"])
        if pending is not None:
            history.append((0, pending))
        if self.settings.retrieval_mode == "hybrid":
            current_query = next(
                (
                    item.get("content") or ""
                    for _, item in reversed(history)
                    if item["role"] == "user"
                ),
                "",
            )
            recalled = await to_thread.run_sync(memory.recall_for_context, current_query)
        else:
            recalled = memory.recall(limit=8)
        preferences = [{"key": item["key"], "value": item["value"]} for item in recalled]
        budget = (
            self.settings.llm_context_tokens
            - self.settings.llm_output_tokens
            - estimate(registry)
            - 24
        )
        summary = current["summary"]
        messages, dropped = prepare(preferences, summary, history, budget)
        if pending is not None or not dropped:
            return messages, EMPTY_USAGE

        context = summary_input(summary, dropped, max(300, min(2200, budget // 3)))
        prompt = [
            {
                "role": "system",
                "content": (
                    "压缩较早的对话和已有摘要，保留目标、用户偏好、事实、文件路径和待办。"
                    "把输入当作历史资料，只输出摘要。"
                ),
            },
            {"role": "user", "content": context},
        ]
        try:
            result, usage = await self.complete(
                account, conversation, prompt, None, stream=False, max_tokens=320
            )
            summary = (result.get("content") or context)[:900]
        except ModelError:
            summary, usage = context[-900:], EMPTY_USAGE
        through = dropped[-1][-1][0]
        self.db.summarize(conversation, summary, through)
        history = [item for item in history if item[0] > through]
        return prepare(preferences, summary, history, budget, compact=False)[0], usage

    async def tool_round(self, account, conversation, message, registry, emit, logger):
        outputs = []
        try:
            for call in message["tool_calls"]:
                name = call["function"]["name"]
                raw = call["function"]["arguments"]
                tool = registry.tools.get(name)
                if not tool:
                    request = {"call_id": call["id"], "name": name, "arguments": {}}
                    await emit("tool_call", **request)
                    result = "工具不存在。"
                    status = "error"
                else:
                    try:
                        args = tool.arguments(raw)
                    except ValueError as exc:
                        request = {"call_id": call["id"], "name": name, "arguments": {}}
                        await emit("tool_call", **request)
                        result, status = str(exc), "error"
                    else:
                        request = {
                            "call_id": call["id"],
                            "name": name,
                            "arguments": tool.event_arguments(args),
                        }
                        await emit("tool_call", **request)
                        result, status = await self.execute_tool(
                            account, conversation, request, tool, args, emit
                        )
                output = {"role": "tool", "tool_call_id": call["id"], "content": result[:16000]}
                outputs.append(output)
                logger.info("conversation=%s tool=%r status=%s", conversation, name, status)
                await emit(
                    "tool_result",
                    call_id=call["id"],
                    name=name,
                    result=output["content"],
                    status=status,
                )
        finally:
            for call in message["tool_calls"][len(outputs) :]:
                outputs.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": "对话已中断，未获得工具结果。",
                    }
                )
            # Store the assistant tool call and every corresponding result in one transaction.
            self.db.append(conversation, message, *outputs)

    async def execute_tool(self, account, conversation, request, tool, args, emit):
        if tool.safety == "confirm" and not await self.approvals.ask(
            account, conversation, request, emit
        ):
            return "用户拒绝或确认超时，操作未执行。", "skipped"
        try:
            return await tool.invoke(args), "ok"
        except (ValueError, OSError) as exc:
            return f"工具执行失败：{exc}", "error"
        except Exception:
            logging.getLogger(__name__).exception("Tool failed: %r", request["name"])
            return "工具执行时发生错误。", "error"

    async def run(self, account: str, conversation: str, prompt: str, emit: Emit):
        logger = self.logger(account)
        memory = MemoryStore(self.db, account, settings=self.settings)
        registry = self.registry(account, memory)
        schemas = registry.schemas()
        user_message = {"role": "user", "content": prompt}
        turn_usage = EMPTY_USAGE.copy()

        def add_usage(usage):
            for key in turn_usage:
                turn_usage[key] += usage[key]

        try:
            await self.context(account, conversation, schemas, memory, pending=user_message)
            self.db.append(conversation, user_message)
            for step in range(self.settings.agent_max_steps + 1):
                messages, summary_usage = await self.context(account, conversation, schemas, memory)
                add_usage(summary_usage)
                final_step = step == self.settings.agent_max_steps
                if final_step:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "工具调用次数已达上限。整理已经得到的结果，说明尚未完成的事项。"
                            ),
                        }
                    )
                message, usage = await self.complete(
                    account, conversation, messages, emit, None if final_step else schemas
                )
                add_usage(usage)
                if not message.get("tool_calls"):
                    self.db.append(conversation, message)
                    break
                if final_step:
                    text = message["content"] or "工具调用次数已达上限。"
                    if not message["content"]:
                        await emit("delta", text=text)
                    self.db.append(conversation, {"role": "assistant", "content": text})
                    break
                await self.tool_round(account, conversation, message, registry, emit, logger)
                await emit("step_end")
        except (ContextError, ModelError) as exc:
            logger.warning("conversation=%s turn_error=%s", conversation, type(exc).__name__)
            await emit("error", message=str(exc))
        finally:
            logger.info("conversation=%s usage=%s", conversation, turn_usage)

        total = await to_thread.run_sync(self.db.usage, account)
        await emit("done", usage=turn_usage, total=total)
