import asyncio
import json
from contextlib import asynccontextmanager

import httpx

from personal_agent.config import Settings
from personal_agent.demo import DRAFT, EXAMPLES, PREFERENCE, RUNBOOK, create_demo_app
from personal_agent.server.app import create_app
from personal_agent.tools.web import WebTools


def events(response):
    frames = response.text.strip().split("\n\n")
    return [
        (kind[7:], json.loads(data[6:]))
        for frame in frames
        if frame.startswith("event: ")
        for kind, data in [frame.splitlines()]
    ]


def stream_reply(text="", *, tools=()):
    calls = [
        {
            "index": index,
            "id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }
        for index, (name, args) in enumerate(tools)
    ]
    payloads = [
        {"choices": [{"index": 0, "delta": {"tool_calls": calls} if calls else {"content": text}}]},
        {
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else "stop"}
            ]
        },
        {
            "choices": [],
            "usage": {"prompt_tokens": 28, "completion_tokens": 12, "total_tokens": 40},
        },
    ]
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n" for payload in payloads)
        + "data: [DONE]\n\n",
    )


@asynccontextmanager
async def serving(app):
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8765",
        ) as client,
    ):
        yield client


async def start(client, title):
    response = await client.post("/api/conversations", json={"title": title})
    assert response.status_code == 201
    return "/api/conversations/" + response.json()["id"]


def test_portfolio_demo_uses_real_retrieval_memory_and_approval(tmp_path):
    async def run():
        app = create_demo_app(tmp_path)
        async with serving(app) as client:
            status = (await client.get("/api/status")).json()
            assert status["model"] == "离线演示" and status["demo_examples"] == list(EXAMPLES)
            assert (await client.get("/api/mcp/servers")).json() == {"servers": []}
            for example, tool, expected in (
                (EXAMPLES[0], "search_knowledge", [RUNBOOK, "5 分钟", "2%"]),
                (EXAMPLES[1], "recall", [PREFERENCE, "后续负责人"]),
            ):
                path = await start(client, example["title"])
                frames = events(
                    await client.post(path + "/stream", json={"message": example["prompt"]})
                )
                result = next(data for name, data in frames if name == "tool_result")
                assert result["name"] == tool and result["status"] == "ok"
                answer = "".join(data["text"] for name, data in frames if name == "delta")
                assert all(piece in answer for piece in expected)

            example = EXAMPLES[2]
            path = await start(client, example["title"])
            for approved, status, label in (
                (False, "skipped", "状态：草稿"),
                (True, "ok", "状态：已完成"),
            ):
                pending = asyncio.create_task(
                    client.post(path + "/stream", json={"message": example["prompt"]})
                )
                async with asyncio.timeout(3):
                    while not app.state.agent.approvals.pending:
                        await asyncio.sleep(0.01)
                approval_id = next(iter(app.state.agent.approvals.pending))
                decision = await client.post(
                    path + "/approvals/" + approval_id, json={"approved": approved}
                )
                assert decision.status_code == 204
                result = next(data for name, data in events(await pending) if name == "tool_result")
                assert result["name"] == "edit_file" and result["status"] == status
                file = await client.get("/api/files/download", params={"path": DRAFT})
                assert label in file.content.decode("utf-8")

    asyncio.run(run())


def test_end_to_end_research_note_and_cross_session_memory(tmp_path, monkeypatch):
    async def web_search(self, query: str) -> dict:
        assert query == "solar research"
        return {"results": [{"title": "Public source", "url": "https://example.org/solar"}]}

    monkeypatch.setattr(WebTools, "web_search", web_search)

    def model(request):
        body = json.loads(request.content)
        messages = body["messages"]
        last = messages[-1]
        if last["role"] == "user" and "调研" in last["content"]:
            return stream_reply(tools=[("web_search", {"query": "solar research"})])
        if last.get("tool_call_id") == "call_web_search":
            assert "https://example.org/solar" in last["content"]
            return stream_reply(
                tools=[
                    (
                        "write_file",
                        {
                            "filename": "研究/太阳能.md",
                            "content": "# 太阳能\n光伏调研见 https://example.org/solar",
                        },
                    ),
                    ("remember", {"key": "写作风格", "value": "始终使用短句"}),
                ]
            )
        if last.get("tool_call_id") == "call_remember":
            return stream_reply("已保存研究笔记并记住写作偏好。")
        if last["role"] == "user":
            assert "始终使用短句" in messages[0]["content"]
            assert not any(row.get("tool_call_id") == "call_web_search" for row in messages)
            return stream_reply(tools=[("search_knowledge", {"query": "光伏调研"})])
        assert "太阳能.md" in last["content"]
        return stream_reply("研究/太阳能.md 已找到。")

    async def run():
        app = create_app(
            Settings(data_dir=tmp_path, llm_base_url="http://mock/v1"),
            llm_transport=httpx.MockTransport(model),
        )
        async with serving(app) as client:
            homepage = await client.get("/")
            assert homepage.status_code == 200 and "Personal Agent" in homepage.text
            assert (await client.get("/static/vendor/markdown-it.min.js")).status_code == 200
            first = await start(client, "调研")
            response = await client.post(
                first + "/stream", json={"message": "调研，并记住写作偏好"}
            )
            frames = events(response)
            assert next(data for kind, data in frames if kind == "done")["usage"]["total"] == 120
            assert [data["name"] for kind, data in frames if kind == "tool_result"] == [
                "web_search",
                "write_file",
                "remember",
            ]
            assert (
                (await client.get(first + "/messages")).json()[-1]["content"].startswith("已保存")
            )
            second = await start(client, "复用")
            response = await client.post(second + "/stream", json={"message": "查之前的笔记"})
            assert ("delta", {"text": "研究/太阳能.md 已找到。"}) in events(response)
            assert (await client.get("/api/usage")).json()["total"]["total"] == 200
            params = {"path": "研究/太阳能.md"}
            downloaded = await client.get("/api/files/download", params=params)
            assert "光伏调研" in downloaded.text
            upload = await client.post("/api/files", params={"path": "test.txt"}, content=b"hello")
            assert upload.status_code == 201
            assert (
                await client.post("/api/files", params={"path": "test.txt"}, content=b"x")
            ).status_code == 409
            assert (
                await client.get("/api/files/download", params={"path": "../.env"})
            ).status_code == 400
            assert (await client.patch(second, json={"title": "新标题"})).json()[
                "title"
            ] == "新标题"
            assert (await client.delete(second)).status_code == 204
            assert len((await client.get("/api/conversations")).json()) == 1

    asyncio.run(run())


def test_approval_decline_and_approve(tmp_path):
    def model(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "user":
            return stream_reply(tools=[("delete_file", {"filename": "draft.md"})])
        return stream_reply("已处理。")

    async def run():
        app = create_app(
            Settings(data_dir=tmp_path, llm_base_url="http://mock/v1", agent_approval_timeout=4),
            llm_transport=httpx.MockTransport(model),
        )
        async with serving(app) as client:
            await client.post("/api/files?path=draft.md", content=b"test")
            conversation = await start(client, "测试审批")
            for approved in (False, True):
                task = asyncio.create_task(
                    client.post(conversation + "/stream", json={"message": "删除 draft.md"})
                )
                async with asyncio.timeout(3):
                    while not app.state.agent.approvals.pending:
                        await asyncio.sleep(0.01)
                pending = next(iter(app.state.agent.approvals.pending))
                duplicate = await client.post(conversation + "/stream", json={"message": "并发"})
                assert duplicate.status_code == 409
                assert (await client.delete(conversation)).status_code == 409
                before = await client.get("/api/files/download?path=draft.md")
                assert before.status_code == 200
                endpoint = conversation + "/approvals/" + pending
                assert (await client.post(endpoint, json={"approved": approved})).status_code == 204
                response = await task
                assert ("approval_required", pending) in [
                    (kind, data.get("approval_id")) for kind, data in events(response)
                ]
                result = next(data for kind, data in events(response) if kind == "tool_result")
                assert result["status"] == ("ok" if approved else "skipped")
                after = await client.get("/api/files/download?path=draft.md")
                assert after.status_code == (404 if approved else 200)

    asyncio.run(run())


def test_persistent_sessions_and_account_isolation(tmp_path):
    async def run():
        settings = Settings(data_dir=tmp_path, auth_mode="multi")
        first = create_app(settings)
        first.state.db.add_user("alice", "alice-password")
        first.state.db.add_user("bob", "bob-password")
        async with serving(first) as client:
            assert (await client.get("/api/conversations")).status_code == 401
            assert (
                await client.post(
                    "/api/auth/login",
                    headers={"Origin": "https://other.example"},
                    json={"username": "alice", "password": "alice-password"},
                )
            ).status_code == 403
            login = await client.post(
                "/api/auth/login", json={"username": "alice", "password": "alice-password"}
            )
            assert "HttpOnly" in login.headers["set-cookie"]
            token = client.cookies.get("personal_agent_session")
            conversation = await start(client, "private")
            await client.post("/api/files?path=private.txt", content=b"secret")
            await client.put("/api/memories", json={"key": "name", "value": "alice"})
        async with serving(create_app(settings)) as client:
            client.headers["Authorization"] = f"Bearer {token}"
            assert (await client.get(conversation + "/messages")).status_code == 200
            assert (await client.post("/api/auth/logout")).status_code == 204
            assert (await client.get(conversation + "/messages")).status_code == 401
            del client.headers["Authorization"]
            assert (
                await client.post(
                    "/api/auth/login", json={"username": "bob", "password": "bob-password"}
                )
            ).is_success
            assert (await client.get(conversation + "/messages")).status_code == 404
            assert (await client.get("/api/files")).json() == []
            assert (await client.get("/api/memories")).json() == []

    asyncio.run(run())


def test_older_turns_are_summarized_and_history_preserved(tmp_path):
    requests = []

    def model(request):
        body = json.loads(request.content)
        requests.append(body)
        if not body["stream"]:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "保留早期项目名"}}]}
            )
        assert "保留早期项目名" in body["messages"][0]["content"]
        return stream_reply("已继续。")

    async def run():
        settings = Settings(
            data_dir=tmp_path,
            llm_base_url="http://mock/v1",
            llm_context_tokens=6000,
            llm_output_tokens=1000,
        )
        app = create_app(settings, llm_transport=httpx.MockTransport(model))
        async with serving(app) as client:
            base = await start(client, "长对话")
            early = "早期工作记录" * 1800
            app.state.db.append(
                base.split("/")[-1],
                {"role": "user", "content": early},
                {"role": "assistant", "content": "旧答复"},
            )
            response = await client.post(base + "/stream", json={"message": "继续"})
            assert ("delta", {"text": "已继续。"}) in events(response)
            history = (await client.get(base + "/messages")).json()
            assert history[0]["content"] == early and len(history) == 4
            assert len(requests) == 2

    asyncio.run(run())
