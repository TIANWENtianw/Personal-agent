import asyncio
import json

import httpx
import pytest
from pydantic import Field

from personal_agent.config import Settings
from personal_agent.core.context import estimate, paired, prepare
from personal_agent.core.llm import LLM, Completion, Reset, Text
from personal_agent.tools.builtin import calculate
from personal_agent.tools.registry import ToolRegistry
from personal_agent.tools.web import (
    duckduckgo_results,
    extract_text,
    fetch_page,
    free_search,
    public_address,
    public_url,
)


def test_registry_schema_and_validation():
    registry = ToolRegistry()

    @registry.tool(safety="confirm")
    def sample(count: int = Field(gt=0), enabled: bool = False) -> dict:
        """Sample tool."""
        return {"count": count, "enabled": enabled}

    registered = registry.tools["sample"]
    schema = registry.schemas()[0]["function"]
    assert registered.safety == "confirm"
    assert schema["description"] == "Sample tool."
    assert schema["parameters"]["properties"]["count"]["exclusiveMinimum"] == 0
    args = registered.arguments('{"count":4}')
    assert json.loads(asyncio.run(registered.invoke(args))) == {"count": 4, "enabled": False}
    for bad in ('{"count":"4"}', '{"count":0}', '{"count":4,"unknown":0}', "[]"):
        with pytest.raises(ValueError, match="参数错误"):
            registered.arguments(bad)


def test_calculator():
    assert calculate("0.1+0.2") == "0.3"
    assert calculate("-(2 ** 4) + 8 / 2") == "-12"
    for expression in ("sum([1, 2])", "5 ** (10 ** 9)", "1 / 0", "True"):
        with pytest.raises(ValueError):
            calculate(expression)


def test_context_cuts_whole_turns_and_repairs_legacy_orphans():
    large = "历史资料" * 900
    old = [(1, {"role": "user", "content": large}), (2, {"role": "assistant", "content": large})]
    call = {"id": "first", "type": "function", "function": {"name": "calculate", "arguments": "{}"}}
    second = {**call, "id": "second"}
    new = [
        (3, {"role": "user", "content": "继续"}),
        (4, {"role": "tool", "tool_call_id": "orphan", "content": "irrelevant"}),
        (5, {"role": "assistant", "content": "", "tool_calls": [call, second]}),
        (6, {"role": "tool", "tool_call_id": "first", "content": large}),
        (7, {"role": "tool", "tool_call_id": "second", "content": large}),
    ]
    output, omitted = prepare([], "", old + new, 1600)
    assert omitted == [old]
    assert [entry["role"] for entry in output] == ["system", "user", "assistant", "tool", "tool"]
    assert [entry["tool_call_id"] for entry in output[-2:]] == ["first", "second"]
    assert estimate(output) <= 1600
    assert paired(new[:-1]) == [[new[0][1]]]


def test_openai_sse_combines_deltas_without_usage_option():
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        if body.get("stream_options"):
            return httpx.Response(400)
        chunks = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "t1",
                                    "function": {"name": "calcu", "arguments": '{"ex'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"name": "late", "arguments": 'pression":"2+3"}'},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
            + "data: [DONE]\n\n",
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            llm = LLM(Settings(llm_base_url="http://mock/v1"), client)
            return [event async for event in llm.complete([{"role": "user", "content": "算一下"}])]

    events = asyncio.run(run())
    assert len(requests) == 2
    assert len(events) == 1 and isinstance(events[0], Completion)
    function = events[0].message["tool_calls"][0]["function"]
    assert function == {"name": "calculate", "arguments": '{"expression":"2+3"}'}
    assert events[0].usage["prompt_tokens"] == 10


def test_interrupted_stream_resets_then_falls_back_to_nonstream():
    def handle(request):
        if json.loads(request.content)["stream"]:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"choices":[{"delta":{"content":"半截"}}]}\n\n',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "完整答复"}}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            llm = LLM(Settings(llm_base_url="http://mock/v1", llm_retries=0), client)
            return [event async for event in llm.complete([])]

    events = asyncio.run(run())
    assert events[:3] == [Text("半截"), Reset(), Text("完整答复")]
    assert events[-1].message["content"] == "完整答复"


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://user@example.org",
        "https://example.org:8080",
        "http://example.org\\foo",
    ],
)
def test_public_url_rejects_invalid_webpage_targets(url):
    with pytest.raises(ValueError):
        public_url(url)


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "[::1]", "169.254.169.254", "10.0.0.1", "[::ffff:198.51.100.5]"]
)
def test_fetch_rejects_nonpublic_addresses(host):
    with pytest.raises(ValueError, match="公开网络"):
        asyncio.run(public_address(public_url("http://" + host)))


def test_clean_web_text_and_search_results():
    html = b"<title>Test</title><nav>Menu</nav><main><script>ignored</script><p>Useful</p></main>"
    assert extract_text(html, "text/html", None) == ("Test", "Useful")
    results = duckduckgo_results(b"""<div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa">Title</a>
      <a class="result__snippet">Summary</a></div>""")
    assert results == [{"title": "Title", "snippet": "Summary", "url": "https://example.org/a"}]


def test_fetch_pins_address_and_preserves_host_across_redirect(monkeypatch):
    def handle(request):
        assert request.url.host == "93.184.216.34"
        assert request.extensions["sni_hostname"] == "example.org"
        assert request.headers["Host"] == "example.org"
        if request.url.path == "/":
            return httpx.Response(302, headers={"Location": "/article"})
        return httpx.Response(
            200,
            stream=httpx.ByteStream(b"<title>Article</title><main>Body</main>"),
            headers={"Content-Type": "text/html"},
        )

    async def dns(*args, **kwargs):
        return [(None, None, None, None, ("93.184.216.34", 443))]

    client = httpx.AsyncClient
    monkeypatch.setattr("personal_agent.tools.web.getaddrinfo", dns)
    monkeypatch.setattr(
        "personal_agent.tools.web.httpx.AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs),
    )
    page = asyncio.run(fetch_page("https://example.org"))
    assert page["url"] == "https://example.org/article"
    assert page["title"] == "Article" and page["text"] == "Body"


def test_free_search_uses_public_rss_if_duckduckgo_requires_verification():
    def handle(request):
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(202, text='<div class="anomaly-modal">Verification</div>')
        assert request.url.host == "www.bing.com"
        return httpx.Response(
            200,
            text="""<rss><channel><item><title>Docs</title>
            <link>https://example.org/page</link><description>Summary</description>
            </item></channel></rss>""",
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await free_search(client, "sample", True)

    provider, results = asyncio.run(run())
    assert provider == "bing" and results[0]["title"] == "Docs"


def test_model_completion_token_limit_compatibility():
    def handle(request):
        if "max_tokens" in json.loads(request.content):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter max_tokens. Use max_completion_tokens instead."
                    }
                },
            )
        assert json.loads(request.content)["max_completion_tokens"] == 800
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            llm = LLM(Settings(llm_base_url="http://mock/v1"), client)
            return [event async for event in llm.complete([], stream=False, max_tokens=800)]

    assert asyncio.run(run())[-1].message["content"] == "OK"
