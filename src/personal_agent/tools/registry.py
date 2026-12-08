import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_type_hints

from anyio import to_thread
from pydantic import ConfigDict, ValidationError, create_model

Safety = Literal["safe", "confirm"]


@dataclass(frozen=True)
class Tool:
    function: Callable
    parameters: type
    schema: dict
    safety: Safety

    def arguments(self, raw: str) -> dict:
        try:
            params = self.parameters.model_validate_json(raw)
        except ValidationError as exc:
            raise ValueError(
                f"参数错误：{exc.errors(include_input=False, include_url=False)}"
            ) from exc
        # Preserve typed values for contributed tools.
        return {name: getattr(params, name) for name in self.parameters.model_fields}

    async def invoke(self, args: dict) -> str:
        if inspect.iscoroutinefunction(self.function):
            result = await self.function(**args)
        else:
            result = await to_thread.run_sync(lambda: self.function(**args))
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def tool(self, function=None, *, safety: Safety = "safe"):
        if safety not in {"safe", "confirm"}:
            raise ValueError("工具的安全级别须为 safe 或 confirm。")
        if function is None:
            return lambda handler: self.tool(handler, safety=safety)
        name = function.__name__
        if name in self.tools or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError(f"无效或重复的工具名称：{name}")
        hints = get_type_hints(function, include_extras=True)
        fields = {}
        for param in inspect.signature(function).parameters.values():
            if param.name not in hints or param.kind not in (
                param.POSITIONAL_OR_KEYWORD,
                param.KEYWORD_ONLY,
            ):
                raise TypeError(f"{name}.{param.name} 需要类型注解和具名参数")
            default = ... if param.default is param.empty else param.default
            fields[param.name] = (hints[param.name], default)
        model = create_model(
            f"{name}_arguments", __config__=ConfigDict(extra="forbid", strict=True), **fields
        )
        parameters = model.model_json_schema()
        parameters.pop("title", None)
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": inspect.getdoc(function) or "",
                "parameters": parameters,
            },
        }
        self.tools[name] = Tool(function, model, schema, safety)
        return function

    def schemas(self) -> list[dict]:
        return [tool.schema for tool in self.tools.values()]
