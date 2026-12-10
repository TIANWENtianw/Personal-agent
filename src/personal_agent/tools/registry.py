import inspect
import json
import re
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, get_type_hints

from anyio import to_thread
from pydantic import ConfigDict, ValidationError, create_model

Safety = Literal["safe", "confirm"]
TOOL_TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def tool_result(result) -> str:
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


def reject_json_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


def validate_external_schema(schema: dict) -> dict:
    if not isinstance(schema, dict):
        raise ValueError("工具参数 Schema 无效。")
    required = schema.get("required", [])
    if (
        not isinstance(required, list)
        or any(not isinstance(item, str) for item in required)
        or not isinstance(schema.get("properties", {}), dict)
    ):
        raise ValueError("工具参数 Schema 无效。")
    return schema


@dataclass(frozen=True)
class Tool:
    function: Callable
    parameters: type
    schema: dict
    safety: Safety
    parallel: bool = False

    def arguments(self, raw: str) -> dict:
        try:
            params = self.parameters.model_validate_json(raw)
        except ValidationError as exc:
            raise ValueError(
                f"参数错误：{exc.errors(include_input=False, include_url=False)}"
            ) from exc
        # Preserve typed values for contributed tools.
        return {name: getattr(params, name) for name in self.parameters.model_fields}

    def event_arguments(self, args: dict) -> dict:
        return self.parameters.model_validate(args).model_dump(mode="json")

    async def invoke(self, args: dict) -> str:
        if inspect.iscoroutinefunction(self.function):
            result = await self.function(**args)
        else:
            result = await to_thread.run_sync(lambda: self.function(**args))
        return tool_result(result)


@dataclass(frozen=True)
class ExternalTool:
    handler: Callable[[dict], Awaitable[str | dict | list]]
    schema: dict
    safety: Safety
    parallel: bool = False

    def arguments(self, raw: str) -> dict:
        try:
            args = json.loads(raw, parse_constant=reject_json_constant)
            if not isinstance(args, dict):
                raise ValueError()
            json.dumps(args, allow_nan=False)
        except (ValueError, RecursionError) as exc:
            raise ValueError("参数错误：工具参数须为 JSON 对象。") from exc
        schema = self.schema["function"]["parameters"]
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in args:
                raise ValueError(f"参数错误：缺少必填字段 {name}。")
        for name, value in args.items():
            if name not in properties and schema.get("additionalProperties") is False:
                raise ValueError(f"参数错误：未声明字段 {name}。")
            definition = properties.get(name, {})
            kind = definition.get("type") if isinstance(definition, dict) else None
            types = TOOL_TYPES.get(kind) if isinstance(kind, str) else None
            if types and type(value) not in types:
                raise ValueError(f"参数错误：字段 {name} 须为 {kind}。")
        return args

    def event_arguments(self, args: dict) -> dict:
        return args

    async def invoke(self, args: dict) -> str:
        return tool_result(await self.handler(args))


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool | ExternalTool] = {}

    def _check_registration(self, name: str, safety: Safety, parallel: bool):
        if safety not in {"safe", "confirm"}:
            raise ValueError("工具的安全级别须为 safe 或 confirm。")
        if safety == "confirm" and parallel:
            raise ValueError("需要审批的工具不能并行执行。")
        if name in self.tools or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError(f"无效或重复的工具名称：{name}")

    def tool(self, function=None, *, safety: Safety = "safe", parallel: bool = False):
        if function is None:
            return lambda handler: self.tool(handler, safety=safety, parallel=parallel)
        name = function.__name__
        self._check_registration(name, safety, parallel)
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
        self.tools[name] = Tool(function, model, schema, safety, parallel)
        return function

    def register_external(
        self,
        *,
        name: str,
        description: str,
        parameters_schema: dict,
        handler: Callable[[dict], Awaitable[str | dict | list]],
        safety: Safety = "confirm",
        parallel: bool = False,
    ) -> None:
        self._check_registration(name, safety, parallel)
        validate_external_schema(parameters_schema)
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": deepcopy(parameters_schema),
            },
        }
        self.tools[name] = ExternalTool(handler, schema, safety, parallel)

    def schemas(self) -> list[dict]:
        return [tool.schema for tool in self.tools.values()]
