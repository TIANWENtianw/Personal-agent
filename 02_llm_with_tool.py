"""
第 2 课：给大模型装上“手脚”——工具调用（Tool Calling）

学习目标：
1. 理解关键事实：大模型本身【不能】看手表，也【不擅长】精确心算。
2. 学会用“工具说明书（JSON Schema）”告诉大模型：我们有哪些 Python 函数可以帮它干活。
3. 亲眼看到一次完整的工具调用流程：
   用户提问 -> 模型决定调用工具 -> 我们的代码执行工具 -> 把结果喂回模型 -> 模型组织最终回答
"""

import ast
import json
import operator
import os
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL")

if not api_key or "在这里填你的" in api_key:
    print("❌ 请先复制 .env.example 为 .env，并在 .env 中填好你的 LLM_API_KEY！")
    raise SystemExit(1)

client = OpenAI(api_key=api_key, base_url=base_url)


# ============================================================
# 第一部分：编写真正的 Python 工具函数（Agent 的“手脚”）
# ============================================================


def get_current_time() -> str:
    """获取电脑当前的日期和时间。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression: str) -> str:
    """安全地计算加减乘除和括号组成的数学表达式。"""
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
        result = _eval(tree.body)
        return str(result)
    except Exception as exc:
        return f"计算出错：{exc}"


# 把“工具名称”和“真实函数”对应起来，方便后面按名字调用
TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
}


# ============================================================
# 第二部分：给大模型看的“工具说明书”（告诉它什么时候用、怎么传参）
# ============================================================

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取用户电脑当前的日期和时间。当用户问现在几点、今天几号时调用。",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "精确计算数学表达式，例如 '128 * 37 + 456'。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学算式，只包含数字和 + - * / ( )",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]


# ============================================================
# 第三部分：体验一次完整的“提问 -> 调工具 -> 总结回答”
# ============================================================

messages = [
    {"role": "system", "content": "你是一个严谨的助手。需要查时间或做数学计算时，务必使用工具，不要自己瞎猜。"},
    {"role": "user", "content": "现在几点了？另外帮我算一下 (128 * 37 + 456) 等于多少？"},
]

print("👤 用户提问：", messages[-1]["content"])
print("\n--- 第 1 次询问大模型（带上工具说明书） ---")

first_response = client.chat.completions.create(
    model=model,
    messages=messages,
    tools=TOOLS_SCHEMA,  # 关键：把工具列表交给大模型
)

assistant_msg = first_response.choices[0].message
messages.append(assistant_msg)

# 检查大模型是不是想调用工具
if assistant_msg.tool_calls:
    for tool_call in assistant_msg.tool_calls:
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments or "{}")
        print(f"🤖 模型决定调用工具：{tool_name}，参数：{tool_args}")

        # 真正执行 Python 函数的是我们的代码，不是大模型！
        func = TOOL_FUNCTIONS[tool_name]
        tool_result = func(**tool_args)
        print(f"🔧 工具执行结果：{tool_result}")

        # 把工具的执行结果，按固定格式放回 messages 里
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            }
        )

    print("\n--- 第 2 次询问大模型（让它根据工具结果组织最终回答） ---")
    second_response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS_SCHEMA,
    )
    print("🤖 最终回答：")
    print(second_response.choices[0].message.content)
else:
    # 如果模型觉得不需要工具，就直接打印回复
    print("🤖 模型直接回答：", assistant_msg.content)
