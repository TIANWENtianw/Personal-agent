import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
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
from personal_agent.tools.registry import ExternalTool, Tool, ToolRegistry
from personal_agent.tools.web import WebTools

from .context import ContextError, cached_tokens_for, estimate, prepare, summary_input, usage_for
from .llm import LLM, Completion, ModelError, Reset, Text

Emit = Callable[..., Awaitable[None]]
SOFT_HINT = (
    "\n\n[系统提示：剩余工具调用额度即将耗尽，若现有信息已足够请直接汇总回答，不再继续调用工具。]"
)


@dataclass
class ToolCall:
    request: dict
    tool: Tool | ExternalTool | None = None
    args: dict | None = None
    error: str = ""

    @classmethod
    def parse(cls, call, registry):
        name = call["function"]["name"]
        request = {"call_id": call["id"], "name": name, "arguments": {}}
        tool = registry.tools.get(name)
        if tool is None:
            return cls(request, error="工具不存在。")
        try:
            args = tool.arguments(call["function"]["arguments"])
            request["arguments"] = tool.event_arguments(args)
        except ValueError as exc:
            return cls(request, error=str(exc))
        return cls(request, tool, args)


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

    async def complete(
        self, account, conversation, messages, emit, schemas=None, *, telemetry=None, **kwargs
    ):
        started = time.perf_counter()
        try:
            async with aclosing(self.llm.complete(messages, schemas, **kwargs)) as events:
                async for event in events:
                    if isinstance(event, Text) and emit:
                        await emit("delta", text=event.text)
                    elif isinstance(event, Reset) and emit:
                        await emit("reset")
                    elif isinstance(event, Completion):
                        usage = usage_for(event.usage, messages, event.message, schemas)
                        self.db.log_usage(account, conversation, usage)
                        if telemetry is not None:
                            telemetry["cached_prompt_tokens"] += cached_tokens_for(event.usage)
                        return event.message, usage
        finally:
            if telemetry is not None:
                telemetry["llm_ms"] += (time.perf_counter() - started) * 1000
        raise ModelError("模型没有返回完整响应。")

    async def context(
        self,
        account,
        conversation,
        registry,
        memory,
        *,
        pending=None,
        token_scale=1.0,
        telemetry=None,
        compact=True,
    ):
        current = self.db.conversation(account, conversation)
        history = self.db.messages(conversation, after=current["summarized_through"])
        if pending is not None:
            history.append((0, pending))
        if self.settings.retrieval_mode != "fts":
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
        raw_budget = self.settings.llm_context_tokens - self.settings.llm_output_tokens - 24
        budget = int(raw_budget / token_scale) - (estimate(registry) if registry is not None else 0)
        summary = current["summary"]
        messages, dropped = prepare(preferences, summary, history, budget, compact=compact)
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
                account,
                conversation,
                prompt,
                None,
                stream=False,
                max_tokens=320,
                telemetry=telemetry,
            )
            summary = (result.get("content") or context)[:900]
        except ModelError:
            summary, usage = context[-900:], EMPTY_USAGE
        through = dropped[-1][-1][0]
        self.db.summarize(conversation, summary, through)
        history = [item for item in history if item[0] > through]
        return prepare(preferences, summary, history, budget, compact=False)[0], usage

    async def tool_round(
        self, account, conversation, message, registry, emit, logger, *, telemetry=None
    ):
        outputs = []

        async def invoke(call):
            if call.tool is None:
                return call.error, "error", 0.0
            started = time.perf_counter()
            before = telemetry["approval_wait_ms"] if telemetry is not None else 0
            result, status = await self.execute_tool(
                account, conversation, call.request, call.tool, call.args, emit, telemetry=telemetry
            )
            elapsed = (time.perf_counter() - started) * 1000
            waited = telemetry["approval_wait_ms"] - before if telemetry is not None else 0
            return result, status, max(0.0, elapsed - waited)

        async def dispatch(batch, *, parallel):
            for call in batch:
                await emit("tool_call", **call.request)
            started = time.perf_counter()
            approval_before = telemetry["approval_wait_ms"] if telemetry is not None else 0
            if parallel:
                tasks = [asyncio.create_task(invoke(call)) for call in batch]
                try:
                    results = await asyncio.gather(*tasks)
                finally:
                    unfinished = [task for task in tasks if not task.done()]
                    for task in unfinished:
                        task.cancel()
                    if unfinished:
                        await asyncio.gather(*unfinished, return_exceptions=True)
            else:
                results = [await invoke(batch[0])]
            if telemetry is not None and any(call.tool is not None for call in batch):
                approval_wait = telemetry["approval_wait_ms"] - approval_before
                telemetry["tool_ms"] += max(
                    0.0, (time.perf_counter() - started) * 1000 - approval_wait
                )
            for call, (result, status, elapsed) in zip(batch, results, strict=True):
                identifier, name = call.request["call_id"], call.request["name"]
                output = {"role": "tool", "tool_call_id": identifier, "content": result[:16000]}
                outputs.append(output)
                logger.info(
                    "conversation=%s tool=%r status=%s wall_ms=%.1f",
                    conversation,
                    name,
                    status,
                    elapsed,
                )
                await emit(
                    "tool_result",
                    call_id=identifier,
                    name=name,
                    result=output["content"],
                    status=status,
                )

        try:
            reads = []
            for raw in message["tool_calls"]:
                call = ToolCall.parse(raw, registry)
                if call.tool is not None and call.tool.parallel:
                    reads.append(call)
                    continue
                if reads:
                    await dispatch(reads, parallel=True)
                    reads.clear()
                await dispatch([call], parallel=False)
            if reads:
                await dispatch(reads, parallel=True)
        finally:
            for call in message["tool_calls"][len(outputs) :]:
                outputs.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": "对话已中断，未获得工具结果。",
                    }
                )
            self.db.append(conversation, message, *outputs)

    async def execute_tool(
        self, account, conversation, request, tool, args, emit, *, telemetry=None
    ):
        if tool.safety == "confirm":
            started = time.perf_counter()
            try:
                approved = await self.approvals.ask(account, conversation, request, emit)
            finally:
                if telemetry is not None:
                    telemetry["approval_wait_ms"] += (time.perf_counter() - started) * 1000
            if not approved:
                return "用户拒绝或确认超时，操作未执行。", "skipped"
        try:
            return await tool.invoke(args), "ok"
        except (ValueError, OSError) as exc:
            return f"工具执行失败：{exc}", "error"
        except Exception:
            logging.getLogger(__name__).exception("Tool failed: %r", request["name"])
            return "工具执行时发生错误。", "error"

    async def run(self, account: str, conversation: str, prompt: str, emit: Emit):
        started = time.perf_counter()
        logger = self.logger(account)
        memory = MemoryStore(self.db, account, settings=self.settings)
        registry = self.registry(account, memory)
        schemas = registry.schemas()
        user_message = {"role": "user", "content": prompt}
        turn_usage = EMPTY_USAGE.copy()
        max_steps = self.settings.agent_max_steps
        budget = self.settings.agent_turn_token_budget
        token_scale = 1.0
        telemetry = {
            "wall_ms": 0.0,
            "llm_ms": 0.0,
            "tool_ms": 0.0,
            "approval_wait_ms": 0.0,
            "ttft_ms": None,
            "steps_used": 0,
            "max_steps": max_steps,
            "step_utilization": 0.0,
            "cached_prompt_tokens": 0,
            "token_scale": 1.0,
            "soft_warned": False,
            "budget_exhausted": False,
        }

        def add_usage(usage):
            for key in turn_usage:
                turn_usage[key] += usage[key]

        async def record(event, **data):
            if telemetry["ttft_ms"] is None and event in {"delta", "tool_call"}:
                telemetry["ttft_ms"] = (time.perf_counter() - started) * 1000
            await emit(event, **data)

        try:
            await self.context(account, conversation, schemas, memory, pending=user_message)
            self.db.append(conversation, user_message)
            for step in range(max_steps + 1):
                budget_hit = budget > 0 and turn_usage["total"] >= budget
                final_step = step == max_steps or budget_hit
                messages, summary_usage = await self.context(
                    account,
                    conversation,
                    None if final_step else schemas,
                    memory,
                    token_scale=token_scale,
                    telemetry=telemetry,
                    compact=not final_step,
                )
                add_usage(summary_usage)
                if not final_step and budget > 0 and turn_usage["total"] >= budget:
                    budget_hit = final_step = True
                    messages, _ = await self.context(
                        account, conversation, None, memory, token_scale=token_scale, compact=False
                    )
                request_schemas = None if final_step else schemas
                if final_step:
                    telemetry["budget_exhausted"] = True
                    limit_notice = (
                        "单轮 Token 预算已达上限。" if budget_hit else "工具调用次数已达上限。"
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": limit_notice + "整理已经得到的结果，说明尚未完成的事项。",
                        }
                    )
                elif (
                    step > 0
                    and (
                        (max_steps >= 2 and step == max_steps - 1)
                        or (budget > 0 and turn_usage["total"] >= int(budget * 0.8))
                    )
                    and messages[-1]["role"] == "tool"
                ):
                    messages[-1] = {**messages[-1], "content": messages[-1]["content"] + SOFT_HINT}
                    telemetry["soft_warned"] = True
                message, usage = await self.complete(
                    account, conversation, messages, record, request_schemas, telemetry=telemetry
                )
                add_usage(usage)
                if usage["estimated_calls"] == 0 and usage["prompt"] > 0:
                    local_estimate = estimate(messages) + (
                        estimate(schemas) if not final_step else 0
                    )
                    token_scale = min(2.5, max(0.6, usage["prompt"] / max(1, local_estimate)))
                if not message.get("tool_calls"):
                    self.db.append(conversation, message)
                    break
                if final_step:
                    text = message["content"] or limit_notice
                    if not message["content"]:
                        await record("delta", text=text)
                    self.db.append(conversation, {"role": "assistant", "content": text})
                    break
                telemetry["steps_used"] += 1
                await self.tool_round(
                    account, conversation, message, registry, record, logger, telemetry=telemetry
                )
                await emit("step_end")
        except (ContextError, ModelError) as exc:
            logger.warning("conversation=%s turn_error=%s", conversation, type(exc).__name__)
            await emit("error", message=str(exc))
        finally:
            logger.info("conversation=%s usage=%s", conversation, turn_usage)

        total = await to_thread.run_sync(self.db.usage, account)
        telemetry["wall_ms"] = (time.perf_counter() - started) * 1000
        telemetry["step_utilization"] = round(telemetry["steps_used"] / max_steps, 3)
        telemetry["token_scale"] = round(token_scale, 3)
        for key in ("wall_ms", "llm_ms", "tool_ms", "approval_wait_ms", "ttft_ms"):
            if telemetry[key] is not None:
                telemetry[key] = round(telemetry[key], 1)
        await emit("done", usage=turn_usage, total=total, telemetry=telemetry)
