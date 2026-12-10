import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest

from evals.runner import check_url_grounding, evaluate_agent_tasks, main
from personal_agent.config import Settings
from personal_agent.core.context import CUT, cached_tokens_for, estimate
from personal_agent.core.llm import LLM
from personal_agent.core.runtime import SOFT_HINT, Agent
from personal_agent.memory.knowledge import KnowledgeIndex
from personal_agent.storage.db import EMPTY_USAGE, Database
from personal_agent.tools.filesystem import Workspace
from personal_agent.tools.registry import ToolRegistry


def tool_call(name, identifier, **arguments):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def response(*, text="", tools=(), usage=None):
    message = {"role": "assistant", "content": text}
    if tools:
        message["tool_calls"] = list(tools)
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage or {}})


@pytest.fixture
def run_round(tmp_path):
    async def run(registry, calls, *, emit, telemetry=None):
        db = Database(tmp_path)
        account = db.local_account()
        conversation = db.new_conversation(account, "tools")["id"]
        agent = Agent(Settings(), db, None)
        try:
            await agent.tool_round(
                account,
                conversation,
                {"role": "assistant", "tool_calls": calls},
                registry,
                emit,
                agent.logger(account),
                telemetry=telemetry,
            )
            return [row for _, row in db.messages(conversation) if row["role"] == "tool"]
        finally:
            agent.close()

    return run


def test_parallel_read_batch_wall_time_and_original_order(run_round):
    async def run():
        registry = ToolRegistry()
        other_reads_finished = asyncio.Event()
        completion_order = []
        events = []
        event_times = {}

        @registry.tool(parallel=True)
        async def read(label: str) -> str:
            await asyncio.sleep(0.08)
            if label == "first":
                await other_reads_finished.wait()
            completion_order.append(label)
            if len(completion_order) == 2:
                other_reads_finished.set()
            return label

        async def emit(kind, **data):
            event = kind, data["call_id"]
            events.append(event)
            event_times[event] = time.perf_counter()

        order = ["first", "second", "third"]
        timing = {"tool_ms": 0.0, "approval_wait_ms": 0.0}
        outputs = await asyncio.wait_for(
            run_round(
                registry,
                [tool_call("read", label, label=label) for label in order],
                emit=emit,
                telemetry=timing,
            ),
            timeout=2,
        )
        elapsed = event_times[("tool_result", "third")] - event_times[("tool_call", "first")]
        assert elapsed < 0.18, elapsed
        assert 75 < timing["tool_ms"] < 175
        assert completion_order[-1] == "first"
        assert events == [(kind, label) for kind in ("tool_call", "tool_result") for label in order]
        assert [item["content"] for item in outputs] == order

    asyncio.run(run())


def test_write_and_invalid_tool_calls_are_barriers(tmp_path, run_round):
    async def run():
        registry = ToolRegistry()
        workspace = Workspace(tmp_path / "files", 1024)
        workspace.write_file("state.md", "before")
        workspace.register(registry)
        events = []

        @registry.tool(parallel=True)
        async def check() -> str:
            await asyncio.sleep(0.02)
            return workspace.path("state.md").read_text()

        async def emit(kind, **data):
            events.append((kind, data["call_id"]))

        calls = [
            tool_call("check", "one"),
            tool_call("check", "two"),
            tool_call("write_file", "write", filename="new.md", content="written"),
            tool_call("read_file", "after", filename="new.md"),
            tool_call("check", "invalid", extra=True),
            tool_call("read_file", "last", filename="new.md"),
        ]
        outputs = await run_round(registry, calls, emit=emit)
        assert [item["tool_call_id"] for item in outputs] == [call["id"] for call in calls]
        assert events.index(("tool_result", "two")) < events.index(("tool_call", "write"))
        assert events.index(("tool_result", "write")) < events.index(("tool_call", "after"))
        assert events.index(("tool_result", "after")) < events.index(("tool_call", "invalid"))
        assert events.index(("tool_result", "invalid")) < events.index(("tool_call", "last"))
        assert [item["content"] for item in outputs[:2]] == ["before", "before"]
        assert outputs[3]["content"].strip() == outputs[5]["content"].strip() == "written"

    asyncio.run(run())


def test_cancelled_parallel_batch_persists_paired_results(tmp_path):
    async def run():
        db = Database(tmp_path)
        account = db.local_account()
        conversation = db.new_conversation(account, "cancel")["id"]
        agent = Agent(Settings(), db, None)
        registry = ToolRegistry()
        ready = asyncio.Event()
        active = []

        @registry.tool(parallel=True)
        async def read(label: str) -> str:
            active.append(label)
            if len(active) == 2:
                ready.set()
            try:
                await asyncio.sleep(20)
                return label
            finally:
                active.remove(label)

        async def emit(event, **data):
            pass

        calls = [tool_call("read", n, label=n) for n in ("a", "b", "c")]
        task = asyncio.create_task(
            agent.tool_round(
                account,
                conversation,
                {"role": "assistant", "tool_calls": calls},
                registry,
                emit,
                agent.logger(account),
            )
        )
        try:
            await asyncio.wait_for(ready.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            rows = [item for _, item in db.messages(conversation)]
            assert not active
            assert [row["tool_call_id"] for row in rows[1:]] == ["a", "b", "c"]
            assert all("未获得工具结果" in row["content"] for row in rows[1:])
        finally:
            agent.close()

    asyncio.run(run())


async def run_agent(tmp_path, settings, model, registry):
    db = Database(tmp_path)
    account = db.local_account()
    conversation = db.new_conversation(account, "run")["id"]
    events = []

    async def emit(kind, **data):
        events.append((kind, data))
        if kind == "approval_required":
            await asyncio.sleep(0.035)
            assert agent.approvals.resolve(account, conversation, data["approval_id"], True)

    async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as client:
        agent = Agent(settings, db, LLM(settings, client))
        agent.registry = lambda *_: registry
        try:
            await agent.run(account, conversation, "请处理任务。", emit)
        finally:
            agent.close()
    return events, [row for _, row in db.messages(conversation)]


@pytest.mark.parametrize("budget,max_steps", [(100, 6), (0, 2)])
def test_convergence_hint_is_transient_and_final_call_has_no_tools(tmp_path, budget, max_steps):
    registry = ToolRegistry()
    requests = []

    @registry.tool
    def read() -> str:
        return "原始内容"

    def model(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 3:
            return response(text="已汇总。")
        total = 80 if len(requests) == 1 else 20
        return response(
            tools=[tool_call("read", str(len(requests)))],
            usage={"prompt_tokens": total - 5, "completion_tokens": 5, "total_tokens": total},
        )

    settings = Settings(
        agent_max_steps=max_steps,
        agent_turn_token_budget=budget,
        llm_stream=False,
        llm_base_url="http://mock/v1",
    )
    events, stored = asyncio.run(run_agent(tmp_path, settings, model, registry))
    assert len(requests) == 3 and "tools" not in requests[-1]
    assert ("Token 预算" if budget else "工具调用次数") in requests[-1]["messages"][-1]["content"]
    assert requests[1]["messages"][-1]["content"] == "原始内容" + SOFT_HINT
    assert all(SOFT_HINT not in (row.get("content") or "") for row in stored)
    assert all(data["result"] == "原始内容" for kind, data in events if kind == "tool_result")
    final = events[-1][1]
    assert set(final["usage"]) == set(final["total"]) == set(EMPTY_USAGE)
    telemetry = final["telemetry"]
    assert telemetry["steps_used"] == 2
    assert telemetry["soft_warned"] is telemetry["budget_exhausted"] is True
    assert telemetry["step_utilization"] == round(2 / max_steps, 3)


def test_real_usage_calibrates_next_context_and_separates_approval_wait(tmp_path):
    registry = ToolRegistry()
    raw_tool_text = "原始检索片段。" * 480
    requests = []

    @registry.tool(safety="confirm")
    async def review() -> str:
        await asyncio.sleep(0.01)
        return raw_tool_text

    def model(request):
        payload = json.loads(request.content)
        requests.append(payload)
        raw = estimate(payload["messages"]) + estimate(payload["tools"])
        usage = {"prompt_tokens": raw * 2, "completion_tokens": 5}
        if len(requests) == 1:
            usage.update(prompt_cache_hit_tokens=44, prompt_tokens_details={"cached_tokens": 44})
            return response(tools=[tool_call("review", "review")], usage=usage)
        usage["prompt_tokens_details"] = {"cached_tokens": 22}
        return response(text="已核对。", usage=usage)

    settings = Settings(
        llm_context_tokens=2300,
        llm_output_tokens=400,
        llm_stream=False,
        llm_base_url="http://mock/v1",
    )
    events, stored = asyncio.run(run_agent(tmp_path, settings, model, registry))
    assert len(requests) == 2
    latest = requests[1]["messages"][-1]["content"]
    assert latest.endswith(CUT) and len(latest) < 800
    assert next(item["content"] for item in stored if item["role"] == "tool") == raw_tool_text
    telemetry = events[-1][1]["telemetry"]
    assert telemetry["cached_prompt_tokens"] == 66 and telemetry["token_scale"] == 2.0
    assert telemetry["wall_ms"] >= telemetry["llm_ms"] + telemetry["tool_ms"]
    assert 0 < telemetry["tool_ms"] < telemetry["approval_wait_ms"]
    assert telemetry["ttft_ms"] is not None
    assert (
        cached_tokens_for(
            {"prompt_cache_hit_tokens": -1, "prompt_tokens_details": {"cached_tokens": 11}}
        )
        == 11
    )
    assert (
        cached_tokens_for({"prompt_cache_hit_tokens": True, "prompt_tokens_details": "invalid"})
        == 0
    )


def test_ablation_cli_and_grounding(tmp_path, capsys):
    report = tmp_path / "report.md"
    assert main(["--suite", "retrieval", "--ablation", "--markdown", str(report)]) == 0
    document = report.read_text(encoding="utf-8")
    assert "fts | fts_relaxed | hybrid" in document and "知识用例 25 条" in document
    assert "subword_05" in document and "Δ(hybrid - fts_relaxed)" in capsys.readouterr().out
    sources = ["资料 https://example.org/p, https://example.org/wiki/Thing_(v2)"]
    assert check_url_grounding("[资料](https://example.org/p)。", sources) == (True, [])
    assert check_url_grounding("https://example.org/wiki/Thing_(v2)]", sources) == (True, [])
    assert check_url_grounding("https://example.org/p-fake).,;]>”", sources) == (
        False,
        ["https://example.org/p-fake"],
    )


def test_url_grounding_and_telemetry_in_agent_eval():
    def model(request):
        last = json.loads(request.content)["messages"][-1]
        if last["role"] == "user":
            return response(tools=[tool_call("read_file", "source", filename="source.md")])
        url = "https://example.org/doc"
        assert url in last["content"]
        return response(
            text=f"资料见 {url}，另见 https://example.org/absent。",
            usage={"prompt_tokens": 70, "completion_tokens": 15, "prompt_cache_hit_tokens": 21},
        )

    case = {
        "id": "grounding",
        "category": "evidence",
        "description": "verify citations",
        "setup_files": {"source.md": "出处 https://example.org/doc"},
        "turns": [[{"prompt": "请查看出处。"}]],
        "expect": {"must_ground_urls": True},
    }
    report = asyncio.run(
        evaluate_agent_tasks(
            {"tasks": [case]},
            Settings(llm_base_url="http://mock/v1", llm_stream=False),
            llm_transport=httpx.MockTransport(model),
        )
    )
    assert report["summary"]["url_grounding_rate"] == 0
    assert report["summary"]["avg_llm_ms"] > 0 and report["summary"]["avg_tool_ms"] > 0
    assert report["summary"]["cached_prompt_tokens"] == 21
    assert "https://example.org/absent" in report["details"][0]["failures"][0]


def test_relaxed_leaves_vector_rows_untouched_and_hybrid_refreshes_them(tmp_path):
    db = Database(tmp_path)
    account = db.local_account()
    workspace = Workspace(tmp_path / "files", 1024)
    hybrid = KnowledgeIndex(db, False, Settings(retrieval_mode="hybrid"))
    relaxed = KnowledgeIndex(db, False)
    assert relaxed.settings.retrieval_mode == "fts_relaxed"
    workspace.write_file("delete.md", "原始向量")
    workspace.write_file("change.md", "早期内容")
    hybrid.refresh(account, workspace)
    workspace.delete_file("delete.md")
    Path(workspace.root / "change.md").write_text("发布记录", encoding="utf-8")
    assert relaxed.search(account, workspace, "发布记录", 5)[0]["path"] == "change.md"
    with db.transaction() as conn:
        assert {
            row["excerpt"] for row in conn.execute("SELECT excerpt FROM knowledge_vectors")
        } == {"原始向量", "早期内容"}
    assert hybrid.search(account, workspace, "发布记录", 5)[0]["path"] == "change.md"
    with db.transaction() as conn:
        assert [
            row["excerpt"] for row in conn.execute("SELECT excerpt FROM knowledge_vectors")
        ] == ["发布记录"]
