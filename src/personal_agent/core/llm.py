import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from uuid import uuid4

import httpx

from personal_agent.config import Settings


class ModelError(Exception):
    pass


class ProviderError(ModelError):
    def __init__(self, status: int, detail: str = ""):
        self.status = status
        self.use_completion_limit = "max_completion_tokens" in detail and "max_tokens" in detail
        details = {
            401: "请检查 LLM_API_KEY。",
            403: "请检查模型权限。",
            404: "请检查 LLM_BASE_URL 与 LLM_MODEL。",
            429: "模型服务已限流。",
        }
        super().__init__(f"模型 API 返回 HTTP {status}。{details.get(status, '')}")


@dataclass
class Completion:
    message: dict
    usage: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Reset:
    pass


def assemble(content: str, reasoning: str, calls) -> dict:
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    normalized = []
    seen = set()
    for call in calls or []:
        identifier = call.get("id")
        if not identifier or identifier in seen:
            identifier = f"call_{uuid4().hex}"
        seen.add(identifier)
        function = call.get("function") or {}
        arguments = function.get("arguments") or "{}"
        normalized.append(
            {
                "id": identifier,
                "type": "function",
                "function": {
                    "name": function.get("name") or "invalid_tool",
                    "arguments": arguments if isinstance(arguments, str) else "{}",
                },
            }
        )
    if normalized:
        message["tool_calls"] = normalized
    return message


def nonstream(payload: dict) -> Completion:
    message = payload["choices"][0]["message"]
    return Completion(
        assemble(
            message.get("content") or "",
            message.get("reasoning_content") or "",
            message.get("tool_calls"),
        ),
        payload.get("usage") or {},
    )


async def sse_payloads(response: httpx.Response):
    lines = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
        elif not line and lines:
            yield "\n".join(lines)
            lines.clear()
    if lines:
        yield "\n".join(lines)


class LLM:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.endpoint = settings.llm_base_url.rstrip("/") + "/chat/completions"
        self.stream_usage = True
        self.limit_field = "max_tokens"

    async def _request(self, body: dict) -> AsyncIterator[Text | Completion]:
        key = self.settings.llm_api_key.get_secret_value()
        if httpx.URL(self.endpoint).host == "api.openai.com" and not key:
            raise ModelError("请先在 .env 中设置 LLM_API_KEY。")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with self.client.stream(
            "POST", self.endpoint, json=body, headers=headers
        ) as response:
            if not response.is_success:
                detail = ""
                if response.status_code in {400, 422}:
                    async for chunk in response.aiter_bytes(chunk_size=4096):
                        detail = chunk.decode("utf-8", errors="replace")
                        break
                raise ProviderError(response.status_code, detail)
            event_stream = "text/event-stream" in response.headers.get("content-type", "").lower()
            if not body["stream"] or not event_stream:
                await response.aread()
                reply = nonstream(response.json())
                if reply.message["content"]:
                    yield Text(reply.message["content"])
                yield reply
                return

            content, reasoning, calls, usage = [], [], {}, {}
            finished = False
            async for data in sse_payloads(response):
                if data == "[DONE]":
                    finished = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ModelError("模型流式接口报告错误。")
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    if choice.get("index", 0) != 0:
                        continue
                    delta = choice.get("delta") or {}
                    if part := delta.get("content"):
                        content.append(part)
                        yield Text(part)
                    if part := delta.get("reasoning_content"):
                        reasoning.append(part)
                    for item in delta.get("tool_calls") or []:
                        call = calls.setdefault(
                            item["index"], {"id": "", "function": {"name": "", "arguments": ""}}
                        )
                        if item.get("id"):
                            call["id"] = item["id"]
                        for field_name, part in (item.get("function") or {}).items():
                            if field_name in call["function"] and part:
                                call["function"][field_name] += part
                    finished = finished or bool(choice.get("finish_reason"))
            if not finished or not (content or calls):
                raise ModelError("模型流中断或返回空内容。")
            yield Completion(
                assemble(
                    "".join(content), "".join(reasoning), [calls[index] for index in sorted(calls)]
                ),
                usage,
            )

    async def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        stream: bool = True,
        max_tokens: int | None = None,
    ):
        body = {
            "model": self.settings.llm_model,
            "messages": messages,
            "stream": stream and self.settings.llm_stream,
        }
        if tools:
            body["tools"] = tools

        retries = 0
        while True:
            include_usage = body["stream"] and self.stream_usage
            request = {
                **body,
                self.limit_field: max_tokens or self.settings.llm_output_tokens,
                **({"stream_options": {"include_usage": True}} if include_usage else {}),
            }
            emitted = False
            try:
                async with (
                    asyncio.timeout(self.settings.llm_timeout),
                    aclosing(self._request(request)) as events,
                ):
                    async for event in events:
                        emitted = emitted or isinstance(event, Text)
                        yield event
                return
            except ProviderError as exc:
                if exc.use_completion_limit and "max_tokens" in request:
                    self.limit_field = "max_completion_tokens"
                    continue
                if include_usage and exc.status in {400, 422}:
                    self.stream_usage = False
                    continue
                if body["stream"] and exc.status in {400, 405, 415, 422, 501}:
                    body["stream"] = False
                    continue
                if exc.status not in {408, 409, 429} and exc.status < 500:
                    raise
                error = exc
            except (
                httpx.TransportError,
                TimeoutError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                ModelError,
            ) as exc:
                if (
                    isinstance(exc, ModelError)
                    and httpx.URL(self.endpoint).host == "api.openai.com"
                    and not self.settings.llm_api_key
                ):
                    raise
                error = exc
            if retries < self.settings.llm_retries:
                await asyncio.sleep(min(0.35 * 2**retries, 3))
                retries += 1
            elif body["stream"] and not isinstance(error, ProviderError):
                body["stream"] = False
            else:
                if isinstance(error, ModelError):
                    raise error
                raise ModelError("模型响应超时、中断或格式无效，请重试。") from error
            if emitted:
                yield Reset()
