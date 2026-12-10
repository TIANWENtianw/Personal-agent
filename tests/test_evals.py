import asyncio
import json

import httpx
import pytest

from evals.runner import (
    DATASETS_DIR,
    check_agent_task_expectation,
    evaluate_agent_tasks,
    evaluate_retrieval,
    format_comparison_markdown,
    recall_at_k,
    reciprocal_rank,
)
from personal_agent.config import Settings
from personal_agent.tools.filesystem import Workspace


def test_retrieval_metrics():
    assert recall_at_k(["a.md", "b.md", "c.md"], ["b.md"], 1) == 0.0
    assert recall_at_k(["a.md", "b.md", "c.md"], ["b.md"], 2) == 1.0
    assert reciprocal_rank(["a.md", "b.md", "c.md"], ["b.md"]) == 0.5
    assert reciprocal_rank(["a.md", "c.md"], ["missing.md"]) == 0.0


@pytest.mark.parametrize(
    ("answer", "status", "tool_result", "passed"),
    [
        ("答复。\n结果：1,298.0", "ok", "1298", True),
        ("结果：12980", "ok", "1298", False),
        ("结果：1298", "error", "计算出错", False),
        ("结果：1298", "ok", "1", False),
        ("我猜是 1298，但没有确定。", "ok", "1298", False),
    ],
)
def test_numeric_eval_requires_exact_final_answer_and_successful_tool(
    tmp_path, answer, status, tool_result, passed
):
    dataset = json.loads((DATASETS_DIR / "agent_tasks.json").read_text(encoding="utf-8"))
    case = next(task for task in dataset["tasks"] if task["id"] == "tool_calc_01")
    result, failures = check_agent_task_expectation(
        case["expect"],
        final_answer=answer,
        called_tools=["calculate"],
        approvals_requested=[],
        tool_results={"calculate": [{"status": status, "result": tool_result}]},
        runtime_errors=[],
        summarized=False,
        workspace=Workspace(tmp_path, 1024),
    )
    assert result is passed
    assert bool(failures) is not passed


def test_retrieval_eval_runs_on_dataset():
    dataset = json.loads((DATASETS_DIR / "retrieval_cases.json").read_text(encoding="utf-8"))
    report = evaluate_retrieval(dataset, settings=Settings())
    assert report["knowledge"]["total_cases"] == len(dataset["retrieval_cases"])
    assert report["memory"]["total_cases"] == len(dataset["memory_cases"])
    assert 0.0 <= report["knowledge"]["recall_at_5"] <= 1.0
    assert 0.0 <= report["memory"]["context_injection_hit"] <= 1.0
    md = format_comparison_markdown(report, report)
    assert "Baseline" in md and "Upgraded" in md


def test_agent_eval_harness_with_mock_llm():
    step = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        step["count"] += 1
        if step["count"] == 1:
            payload = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_calc",
                                    "type": "function",
                                    "function": {
                                        "name": "calculate",
                                        "arguments": '{"expression": "(128 * 37 + 456) / 4"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
            }
        else:
            payload = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "计算结果是 1298。",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 12, "total_tokens": 92},
            }
        return httpx.Response(200, json=payload)

    dataset = {
        "tasks": [
            {
                "id": "mock_calc",
                "category": "tool_use",
                "description": "Mock calc test",
                "turns": [[{"prompt": "计算 (128 * 37 + 456) / 4"}]],
                "expect": {
                    "must_call_tools": ["calculate"],
                    "answer_contains_any": ["1298"],
                },
            }
        ]
    }
    settings = Settings(llm_api_key="test-key", llm_stream=False)
    report = asyncio.run(
        evaluate_agent_tasks(dataset, settings, llm_transport=httpx.MockTransport(handler))
    )
    assert report["summary"]["passed"] == 1
    assert report["summary"]["pass_rate"] == 1.0
    assert report["summary"]["total_tokens"] == 157


def test_agent_eval_compaction_and_error_capture():
    def compaction_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        last_user = next(
            (m["content"] for m in reversed(body["messages"]) if m["role"] == "user"), ""
        )
        if "压缩较早的对话" in body["messages"][0]["content"]:
            reply = "历史摘要：发布版本代号 Nebula-7749，周五上线。"
        elif "内部代号是什么" in last_user:
            reply = "第一轮提到的内部代号是 Nebula-7749。"
        else:
            reply = "科普说明：" + ("Python 异步与 SQLite WAL 高并发读写。" * 35)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
            },
        )

    dataset = json.loads((DATASETS_DIR / "agent_tasks.json").read_text(encoding="utf-8"))
    compaction_task = next(t for t in dataset["tasks"] if t["id"] == "context_compaction_01")
    settings = Settings(llm_api_key="test-key", llm_stream=False, llm_retries=0)
    report = asyncio.run(
        evaluate_agent_tasks(
            {"tasks": [compaction_task]},
            settings,
            llm_transport=httpx.MockTransport(compaction_handler),
        )
    )
    assert report["details"][0]["passed"], report["details"][0]["failures"]

    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server boom")

    fail_report = asyncio.run(
        evaluate_agent_tasks(
            {"tasks": [dataset["tasks"][0]]},
            settings,
            llm_transport=httpx.MockTransport(failing_handler),
        )
    )
    assert not fail_report["details"][0]["passed"]
    assert any("运行时错误" in msg for msg in fail_report["details"][0]["failures"])


def test_agent_eval_uses_mcp_fixture_and_scores_tool_outcomes():
    lookup = "mcp__tickets__lookup_ticket"
    close = "mcp__tickets__close_ticket"
    dataset = json.loads((DATASETS_DIR / "agent_tasks.json").read_text(encoding="utf-8"))
    tasks = [task for task in dataset["tasks"] if task.get("mcp_ticket_fixture")]
    assert len(tasks) == 2

    def handler(request):
        payload = json.loads(request.content)
        last = payload["messages"][-1]
        if last["role"] == "tool":
            message = {"content": last["content"]}
        else:
            name = lookup if "查询" in last["content"] else close
            assert name in {schema["function"]["name"] for schema in payload["tools"]}
            args = {"ticket_id": "T-42"}
            if name == close:
                args["reason"] = "resolved"
            message = {
                "tool_calls": [
                    {
                        "id": "fixture-call",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ]
            }
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", **message}}]}
        )

    report = asyncio.run(
        evaluate_agent_tasks(
            {"tasks": tasks},
            Settings(llm_api_key="mock", llm_stream=False, auth_mode="multi"),
            llm_transport=httpx.MockTransport(handler),
        )
    )
    assert report["summary"]["passed"] == 2, report["details"]
    assert report["details"][0]["tool_statuses"] == {lookup: ["ok"]}
    assert report["details"][1]["tool_statuses"] == {close: ["skipped"]}
