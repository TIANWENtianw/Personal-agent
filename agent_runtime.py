"""第 4 课的服务端 Agent 循环和工具。"""

import ast
import json
import logging
import operator
import time
from datetime import datetime
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import Callable

from openai import BadRequestError, OpenAI


SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "你是一个能干的个人小助手 Agent。你可以查时间、做计算、读写工作区文件。"
        "接到复杂任务时，请一步步调用工具完成，再清晰地向用户汇报结果。"
    ),
}
WINDOWS_DEVICES = {
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"{kind}{number}" for kind in ("COM", "LPT") for number in "123456789¹²³"),
}


def _format_history_chain(messages: list) -> str:
    """把当前 messages 列表概括成一行可读轨迹，例如：system -> user -> assistant(调工具) -> tool"""
    labels = []
    for m in messages:
        role = m.get("role", "?")
        if role == "assistant" and m.get("tool_calls"):
            names = [tc["function"]["name"] for tc in m["tool_calls"]]
            labels.append(f"assistant(调工具:{','.join(names)})")
        else:
            labels.append(role)
    return " -> ".join(labels)


# ============================================================
# Agent 工具
# ============================================================


def _safe_path(workspace: Path, filename: str) -> Path:
    relative = PureWindowsPath(filename)
    if not relative.parts or relative.anchor:
        raise ValueError("只能使用工作区内的相对路径。")
    for part in relative.parts:
        if (
            part in {".", ".."}
            or part.endswith((".", " "))
            or part.split(".", 1)[0].rstrip().upper() in WINDOWS_DEVICES
            or any(char in '<>:"|?*' or ord(char) < 32 for char in part)
        ):
            raise ValueError("文件路径包含不允许的名称。")
    target = workspace.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(workspace):
        raise ValueError("只能访问当前账号的工作区。")
    return target


def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression: str) -> str:
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_operators:
            return allowed_operators[type(node.op)](_eval(node.operand))
        raise ValueError("只支持数字和加减乘除运算")

    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval(tree.body))
    except Exception as exc:
        return f"计算出错：{exc}"


def list_files(workspace: Path) -> str:
    files = [p.name for p in workspace.iterdir() if p.is_file()]
    if not files:
        return "目前工作区里还没有任何文件。"
    return "工作区文件列表：" + ", ".join(sorted(files))


def read_file(workspace: Path, filename: str) -> str:
    try:
        path = _safe_path(workspace, filename)
        if not path.exists():
            return f"文件 {filename} 不存在。"
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"读取失败：{exc}"


def write_file(workspace: Path, filename: str, content: str) -> str:
    try:
        path = _safe_path(workspace, filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"已成功写入文件：{filename}"
    except Exception as exc:
        return f"写入失败：{exc}"


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "精确计算数学表达式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学算式，如 '128 * 37'"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "列出工作区（agent_workspace）里已有的所有文件。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取工作区里的某个文本文件内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "文件名，如 'diary.txt'"}
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "在工作区里创建或覆盖写入一个文本文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "文件名，如 'diary.txt'"},
                    "content": {"type": "string", "description": "要写入的完整文本内容"},
                },
                "required": ["filename", "content"],
            },
        },
    },
]


# ============================================================
# 带实时日志的 Agent 核心循环
# ============================================================


def stream_llm_response(
    messages: list, client: OpenAI, model: str, log: logging.Logger, on_delta: Callable[[str], None]
) -> tuple[dict, object, float | None, float]:
    """
    流式调用大模型，转发文本增量，同时收集工具调用碎片、usage 和首字延迟(TTFT)。
    返回：(assistant_msg 字典, usage 对象, 首字耗时秒数或 None, 总耗时秒数)
    """
    t0 = time.perf_counter()
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            stream=True,
            stream_options={"include_usage": True},
        )
    except BadRequestError:
        log.debug("当前接口不支持 stream_options，自动降级为不带 stream_options 的流式调用")
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            stream=True,
        )

    content_parts: list[str] = []
    tool_calls_map: dict[int, dict] = {}
    usage = None
    ttft: float | None = None

    with stream:
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            if delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                on_delta(delta.content)
                content_parts.append(delta.content)

            if delta.tool_calls:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {"id": "", "name": "", "arguments": ""}
                    if tc_delta.id:
                        tool_calls_map[idx]["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tool_calls_map[idx]["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            tool_calls_map[idx]["arguments"] += tc_delta.function.arguments

    total_elapsed = time.perf_counter() - t0

    full_content = "".join(content_parts)
    tool_calls = [
        {
            "id": tc["id"],
            "type": "function",
            "function": {"name": tc["name"], "arguments": tc["arguments"]},
        }
        for _, tc in sorted(tool_calls_map.items())
    ]

    if tool_calls:
        assistant_msg = {
            "role": "assistant",
            "content": full_content or None,
            "tool_calls": tool_calls,
        }
    else:
        assistant_msg = {"role": "assistant", "content": full_content}

    return assistant_msg, usage, ttft, total_elapsed


def run_agent(
    messages: list,
    turn_id: int,
    session_usage: dict,
    *,
    client: OpenAI,
    model: str,
    workspace: Path,
    log: logging.Logger,
    on_delta: Callable[[str], None],
    max_steps: int = 8,
) -> tuple[str, dict, list[str]]:
    log.info(f"========== 第 {turn_id} 轮任务开始 ==========")
    turn_usage = {"prompt": 0, "completion": 0, "total": 0}
    called_tools: list[str] = []
    tool_functions = {
        "get_current_time": get_current_time,
        "calculate": calculate,
        "list_files": partial(list_files, workspace),
        "read_file": partial(read_file, workspace),
        "write_file": partial(write_file, workspace),
    }


    for step in range(1, max_steps + 1):
        # 1. 发送前：展示我们到底给大模型寄去了多少条历史消息
        log.info(
            f"[步骤 {step}] 📤 打包发送给大模型：共 {len(messages)} 条消息 | 轨迹：{_format_history_chain(messages)}"
        )
        # 详细快照只写入日志文件（DEBUG 级别），避免刷屏终端
        snapshot = json.dumps(messages, ensure_ascii=False, indent=2)
        log.debug(f"[步骤 {step}] 发送给大模型的完整 messages 快照:\n{snapshot}")

        # 2. 流式调用大模型（转发文本增量并收集工具调用和 Token）
        assistant_msg, usage, ttft, llm_elapsed = stream_llm_response(
            messages, client, model, log, on_delta
        )
        messages.append(assistant_msg)
        session_usage["calls"] += 1

        # 统计本次调用的输入/输出 Token（让你亲眼看到“历史越长，输入 Token 越多”）
        if usage:
            p_tok = usage.prompt_tokens or 0
            c_tok = usage.completion_tokens or 0
            t_tok = usage.total_tokens or (p_tok + c_tok)
            turn_usage["prompt"] += p_tok
            turn_usage["completion"] += c_tok
            turn_usage["total"] += t_tok
            session_usage["prompt"] += p_tok
            session_usage["completion"] += c_tok
            session_usage["total"] += t_tok

            # 如果接口返回了前缀缓存命中数（如 DeepSeek / OpenAI），也顺便展示
            cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
            cache_note = f"（含缓存命中 {cached}）" if cached else ""
            usage_info = f" | 📊 Token：输入={p_tok}{cache_note}，输出={c_tok}，合计={t_tok}"
        else:
            usage_info = " | 📊 Token：当前接口未返回 usage 数据"

        timing_info = (
            f"首字 {ttft:.2f}s / 总耗时 {llm_elapsed:.2f}s"
            if ttft is not None
            else f"总耗时 {llm_elapsed:.2f}s"
        )

        # 3. 检查大模型是“准备回复”还是“要调用工具”
        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            log.info(f"[步骤 {step}] ✅ 流式回复完成（{timing_info}{usage_info}）")
            log.debug(f"[步骤 {step}] 最终回复内容：{assistant_msg.get('content')}")
            log.info(f"========== 第 {turn_id} 轮任务结束 ==========")
            return assistant_msg.get("content") or "", turn_usage, called_tools

        log.info(
            f"[步骤 {step}] 🧠 大模型请求调用 {len(tool_calls)} 个工具（{timing_info}{usage_info}）"
        )

        # 4. 逐个执行工具并记录耗时与返回值
        for idx, tool_call in enumerate(tool_calls, start=1):
            tool_name = tool_call["function"]["name"]
            raw_args = tool_call["function"]["arguments"] or "{}"
            try:
                tool_args = json.loads(raw_args)
            except json.JSONDecodeError:
                tool_args = {}
                log.warning(f"[步骤 {step}.{idx}] ⚠️ 工具参数 JSON 解析失败：{raw_args}")

            log.info(f"[步骤 {step}.{idx}] 🔧 执行本地工具：{tool_name}({tool_args})")

            t_tool = time.perf_counter()
            func = tool_functions.get(tool_name)
            if func is None:
                result = f"错误：找不到名为 {tool_name} 的工具。"
            else:
                try:
                    result = func(**tool_args)
                except Exception as exc:
                    result = f"工具运行出错：{exc}"
            tool_elapsed = (time.perf_counter() - t_tool) * 1000

            log.info(f"[步骤 {step}.{idx}] 📥 工具返回（{tool_elapsed:.1f}ms）：{result}")
            called_tools.append(f"{tool_name}({tool_args}) -> {result}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": str(result),
                }
            )

    log.warning(f"⚠️ 达到最大步数上限 ({max_steps})，强制暂停循环。")
    notice = "（已达到最大思考步数上限，任务暂停。）"
    messages.append({"role": "assistant", "content": notice})
    on_delta(notice)
    return notice, turn_usage, called_tools
