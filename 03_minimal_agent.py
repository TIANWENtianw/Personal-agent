"""
第 3 课：真正的最小 AI Agent（ReAct 循环 + 文件读写能力）

对比第 2 课的变化：
- 第 2 课只能调用一次工具就结束。
- 第 3 课加上了 `while` 循环：只要模型还想继续调用工具，就一直循环执行，
  直到模型觉得“任务完成了”，不再调用工具，才把最终结果汇报给你！

这就是所有现代 AI Agent（包括编程助手）最核心的底层引擎。
"""

import ast
import json
import operator
import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

load_dotenv()

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL")

if not api_key or "在这里填你的" in api_key:
    print("❌ 请先复制 .env.example 为 .env，并在 .env 中填好你的 LLM_API_KEY！")
    raise SystemExit(1)

client = OpenAI(api_key=api_key, base_url=base_url)

# 安全沙箱目录：Agent 只能在 agent_workspace/ 里面读写文件，防止误改你的其他文件
WORKSPACE = Path(__file__).parent / "agent_workspace"
WORKSPACE.mkdir(exist_ok=True)


def _safe_path(filename: str) -> Path:
    """确保文件路径一定落在 agent_workspace 目录内部（新手也要养成安全好习惯）。"""
    target = (WORKSPACE / filename).resolve()
    if not target.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("安全限制：只能访问 agent_workspace 目录内的文件！")
    return target


# ============================================================
# 第一部分：准备 5 个实用小工具
# ============================================================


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


def list_files() -> str:
    files = [p.name for p in WORKSPACE.iterdir() if p.is_file()]
    if not files:
        return "目前工作区里还没有任何文件。"
    return "工作区文件列表：" + ", ".join(sorted(files))


def read_file(filename: str) -> str:
    try:
        path = _safe_path(filename)
        if not path.exists():
            return f"文件 {filename} 不存在。"
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"读取失败：{exc}"


def write_file(filename: str, content: str) -> str:
    try:
        path = _safe_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"已成功写入文件：{filename}"
    except Exception as exc:
        return f"写入失败：{exc}"


TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
}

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
# 第二部分：Agent 核心循环（最核心的 30 行代码！）
# ============================================================


def stream_llm_response(messages: list) -> tuple[dict, object]:
    """
    以流式（stream=True）调用大模型：
    1. 普通回复文字一边生成一边打印（打字机效果）
    2. 工具调用碎片按 index 自动拼回完整字典
    3. 通过 include_usage 在流结束时拿到输入/输出 Token
    """
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            stream=True,
            stream_options={"include_usage": True},
        )
    except BadRequestError:
        # 少数兼容接口不支持 stream_options，自动降级为普通流式
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            stream=True,
        )

    content_parts: list[str] = []
    tool_calls_map: dict[int, dict] = {}
    usage = None
    printed_header = False

    for chunk in stream:
        # 流式开启 include_usage 后，最后一个 chunk 往往只有 usage、没有 choices
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        # 实时打印文本碎片（打字机效果）
        if delta.content:
            if not printed_header:
                print("\nAgent：", end="", flush=True)
                printed_header = True
            print(delta.content, end="", flush=True)
            content_parts.append(delta.content)

        # 拼接流式传来的工具调用碎片
        if delta.tool_calls:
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

    if printed_header:
        print()  # 流式输出结束后换行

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

    return assistant_msg, usage


def run_agent(messages: list, session_usage: dict, max_steps: int = 8) -> tuple[str, dict, list[str]]:
    """
    让 Agent 自主循环思考和调用工具，直到得出最终回答（流式输出版）。
    返回值：(最终回答, 本轮 Token 统计, 本轮调用过的工具记录列表)
    """
    turn_usage = {"prompt": 0, "completion": 0, "total": 0}
    called_tools: list[str] = []

    for step in range(1, max_steps + 1):
        assistant_msg, usage = stream_llm_response(messages)

        # 累加本次请求的输入/输出 Token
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

        messages.append(assistant_msg)

        # 如果模型没有要求调用任何工具，说明它已经流式输出完最终答复！
        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            return assistant_msg.get("content") or "", turn_usage, called_tools

        # 否则，逐一执行模型请求的工具，并把结果喂回去，进入下一轮循环
        for tool_call in tool_calls:
            tool_name = tool_call["function"]["name"]
            tool_args = json.loads(tool_call["function"]["arguments"] or "{}")
            print(f"  [第 {step} 步 | 调用工具] {tool_name}({tool_args})")

            func = TOOL_FUNCTIONS.get(tool_name)
            if func is None:
                result = f"错误：找不到名为 {tool_name} 的工具。"
            else:
                result = func(**tool_args)

            print(f"  [第 {step} 步 | 工具返回] {result}")
            called_tools.append(f"{tool_name}({tool_args}) -> {result}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": str(result),
                }
            )

    print("\nAgent：（已达到最大思考步数上限，任务暂停。）")
    return "（已达到最大思考步数上限，任务暂停。）", turn_usage, called_tools


def print_turn_summary(turn_usage: dict, session_usage: dict, called_tools: list[str]) -> None:
    """在每轮回答后直接打印调用工具和输入/输出 Token 摘要。"""
    print("\n" + "-" * 55)
    if called_tools:
        print(f"🔧 本轮调用工具（共 {len(called_tools)} 次）：")
        for i, item in enumerate(called_tools, start=1):
            print(f"   {i}. {item}")
    else:
        print("🔧 本轮调用工具：无")
    print(
        f"📊 本轮 Token：输入 {turn_usage['prompt']} | "
        f"输出 {turn_usage['completion']} | 合计 {turn_usage['total']}"
    )
    print(
        f"📈 累计 Token：输入 {session_usage['prompt']} | "
        f"输出 {session_usage['completion']} | 合计 {session_usage['total']}"
    )
    print("-" * 55)


# ============================================================
# 第三部分：启动终端对话
# ============================================================


def main():
    print("=" * 55)
    print("🤖 你的第一个最小 AI Agent 已启动！（输入 exit 退出）")
    print(f"📁 文件工作区：{WORKSPACE}")
    print("💡 试试说：查一下现在几点，并把时间和一句鼓励我的话写进 diary.txt")
    print("=" * 55)

    # 整个对话期间共用同一个 messages 列表，这样 Agent 就有了“短期记忆”
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个能干的个人小助手 Agent。你可以查时间、做计算、读写工作区文件。"
                "接到复杂任务时，请一步步调用工具完成，再清晰地向用户汇报结果。"
            ),
        }
    ]
    session_usage = {"prompt": 0, "completion": 0, "total": 0}

    while True:
        user_input = input("\n你：").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("再见！")
            break

        messages.append({"role": "user", "content": user_input})
        _, turn_usage, called_tools = run_agent(messages, session_usage)
        print_turn_summary(turn_usage, session_usage, called_tools)


if __name__ == "__main__":
    main()
