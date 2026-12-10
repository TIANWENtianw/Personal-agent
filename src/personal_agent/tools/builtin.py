import ast
import operator
from datetime import datetime
from decimal import Decimal, DecimalException, localcontext
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field

from .registry import ToolRegistry

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def get_current_time(timezone: str = "") -> str:
    """获取当前时间。timezone 可填 IANA 时区名称，例如 Asia/Hong_Kong。"""
    try:
        if timezone:
            return datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")
        return datetime.now().astimezone().isoformat(timespec="seconds")
    except ZoneInfoNotFoundError as exc:
        raise ValueError("未知时区，请使用 IANA 时区名称。") from exc


def calculate(expression: Annotated[str, Field(min_length=1, max_length=256)]) -> str:
    """使用 50 位有效数字计算算式，支持括号、加减乘除、取余和整数幂（**）。"""
    expression = expression.strip()

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            return Decimal(ast.get_source_segment(expression, node).replace("_", ""))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = value(node.operand)
            return -operand if isinstance(node.op, ast.USub) else +operand
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or right % 1):
                raise ValueError("指数须为 -100 至 100 的整数。")
            return OPERATORS[type(node.op)](left, right)
        raise ValueError("只支持十进制数字、括号和算术运算。")

    if len(expression) > 256:
        raise ValueError("算式过长。")
    try:
        with localcontext() as context:
            context.prec = 50
            context.Emax, context.Emin = 999, -999
            result = +value(ast.parse(expression, mode="eval").body)
            return str(result)
    except (SyntaxError, DecimalException) as exc:
        raise ValueError("算式格式无效或结果超出计算范围。") from exc


def register(registry: ToolRegistry) -> None:
    registry.tool(get_current_time, parallel=True)
    registry.tool(calculate, parallel=True)
