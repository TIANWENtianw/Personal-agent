"""Personal Agent evaluation runner.

Supports:
1. Retrieval & memory recall benchmarks (deterministic, zero LLM cost):
   uv run python -m evals.runner --suite retrieval --output docs/eval-baseline.json
2. Live end-to-end agent evaluation (uses configured LLM in .env):
   uv run python -m evals.runner --suite agent --live --output docs/eval-agent.json
3. Before/After Markdown comparison report:
   uv run python -m evals.runner --compare docs/eval-baseline.json docs/eval-hybrid.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import AsyncExitStack
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from personal_agent.config import Settings
from personal_agent.core.llm import LLM
from personal_agent.core.runtime import Agent
from personal_agent.memory.knowledge import KnowledgeIndex
from personal_agent.memory.store import MemoryStore
from personal_agent.storage.db import Database
from personal_agent.tools.filesystem import Workspace
from personal_agent.tools.mcp_client import MCPManager

DATASETS_DIR = Path(__file__).parent / "datasets"
MCP_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "mock_mcp_server.py"
RESULT_LINE = re.compile(
    r"结果[：:]\s*(?P<number>[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)\s*[。.]?"
)
URL = re.compile(r"""https?://[^\s<>"'“”‘’`、。，；！？）】》]+""", re.IGNORECASE)
RETRIEVAL_MODES = ("fts", "fts_relaxed", "hybrid")


def urls_in(text: str) -> list[str]:
    urls = []
    for match in URL.finditer(text):
        url = match[0].rstrip(".,;:!")
        while url and (
            (url.endswith(")") and url.count(")") > url.count("("))
            or (url.endswith("]") and url.count("]") > url.count("["))
        ):
            url = url[:-1].rstrip(".,;:!")
        urls.append(url)
    return urls


def check_url_grounding(answer: str, allowed_texts: list[str]) -> tuple[bool, list[str]]:
    allowed = {url for text in allowed_texts for url in urls_in(text)}
    unsupported = [url for url in dict.fromkeys(urls_in(answer)) if url not in allowed]
    return not unsupported, unsupported


def recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    """Return 1.0 if any expected item appears in top-k retrieved items, else 0.0."""
    if not expected:
        return 1.0
    top_k = set(retrieved[:k])
    return 1.0 if any(item in top_k for item in expected) else 0.0


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """Return 1 / rank of the first expected item in retrieved list, else 0.0."""
    expected_set = set(expected)
    for rank, item in enumerate(retrieved, start=1):
        if item in expected_set:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    dataset: dict[str, Any],
    *,
    settings: Settings | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Evaluate KnowledgeIndex & MemoryStore retrieval quality on a fixed dataset."""
    cfg = settings or Settings()
    with tempfile.TemporaryDirectory(prefix="agent_eval_") as tmp:
        tmp_dir = Path(tmp)
        db = Database(tmp_dir)
        account = db.local_account()
        workspace = Workspace(db.workspace(account), cfg.workspace_max_bytes)

        for rel_path, content in dataset["corpus"].items():
            workspace.write_file(rel_path, content)

        index = KnowledgeIndex(db, index_pdf=False, settings=cfg)
        index.refresh(account, workspace)

        retrieval_details: list[dict[str, Any]] = []
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for case in dataset["retrieval_cases"]:
            t0 = time.perf_counter()
            hits = index.search(account, workspace, case["query"], limit=limit * 2)
            latency_ms = (time.perf_counter() - t0) * 1000
            # Deduplicate chunks from the same file while preserving first-hit rank order
            paths = list(dict.fromkeys(row["path"] for row in hits))[:limit]
            expected = case["expected_paths"]
            record = {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expected": expected,
                "retrieved": paths,
                "recall_at_1": recall_at_k(paths, expected, 1),
                "recall_at_3": recall_at_k(paths, expected, 3),
                "recall_at_5": recall_at_k(paths, expected, 5),
                "mrr": reciprocal_rank(paths, expected),
                "latency_ms": round(latency_ms, 2),
            }
            retrieval_details.append(record)
            by_category[case["category"]].append(record)

        memory_store = MemoryStore(db, account, settings=cfg)
        for item in dataset.get("memories", []):
            memory_store.remember(item["key"], item["value"])
            # Ensure deterministic ordering across fast writes
            time.sleep(0.002)

        memory_details: list[dict[str, Any]] = []
        for case in dataset.get("memory_cases", []):
            t0 = time.perf_counter()
            if cfg.retrieval_mode != "fts":
                recalled = memory_store.recall_relevant(case["query"], limit=5)
            else:
                recalled = memory_store.recall(case["query"], limit=5)
            injected = memory_store.recall_for_context(case["query"])
            latency_ms = (time.perf_counter() - t0) * 1000

            recalled_keys = [row["key"] for row in recalled]
            injected_keys = [row["key"] for row in injected]
            expected_keys = case["expected_keys"]
            memory_details.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "expected": expected_keys,
                    "recalled": recalled_keys,
                    "injected": injected_keys,
                    "query_recall_at_5": recall_at_k(recalled_keys, expected_keys, 5),
                    "context_injection_hit": recall_at_k(injected_keys, expected_keys, 8),
                    "latency_ms": round(latency_ms, 2),
                }
            )

    def _avg(rows: list[dict[str, Any]], key: str) -> float:
        return round(sum(row[key] for row in rows) / len(rows), 4) if rows else 0.0

    category_summary = {
        cat: {
            "count": len(rows),
            "recall_at_1": _avg(rows, "recall_at_1"),
            "recall_at_3": _avg(rows, "recall_at_3"),
            "recall_at_5": _avg(rows, "recall_at_5"),
            "mrr": _avg(rows, "mrr"),
            "avg_latency_ms": round(_avg(rows, "latency_ms"), 2),
        }
        for cat, rows in by_category.items()
    }

    return {
        "suite": "retrieval",
        "mode": cfg.retrieval_mode,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "knowledge": {
            "total_cases": len(retrieval_details),
            "recall_at_1": _avg(retrieval_details, "recall_at_1"),
            "recall_at_3": _avg(retrieval_details, "recall_at_3"),
            "recall_at_5": _avg(retrieval_details, "recall_at_5"),
            "mrr": _avg(retrieval_details, "mrr"),
            "avg_latency_ms": round(_avg(retrieval_details, "latency_ms"), 2),
            "by_category": category_summary,
            "details": retrieval_details,
        },
        "memory": {
            "total_cases": len(memory_details),
            "query_recall_at_5": _avg(memory_details, "query_recall_at_5"),
            "context_injection_hit": _avg(memory_details, "context_injection_hit"),
            "avg_latency_ms": round(_avg(memory_details, "latency_ms"), 2),
            "details": memory_details,
        },
    }


def check_agent_task_expectation(
    expect: dict[str, Any],
    *,
    final_answer: str,
    called_tools: list[str],
    approvals_requested: list[str],
    tool_results: dict[str, list[dict]],
    runtime_errors: list[str],
    summarized: bool,
    workspace: Workspace,
    allowed_texts: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Verify a completed agent task against declarative expectations."""
    failures: list[str] = [f"运行时错误: {err}" for err in runtime_errors]
    called_set = set(called_tools)
    approval_set = set(approvals_requested)
    tool_statuses = {
        name: [item["status"] for item in results] for name, results in tool_results.items()
    }

    if expect.get("must_summarize") and not summarized:
        failures.append("未触发预期的上下文滚动摘要（summarized_through 仍为 0）")

    for required in expect.get("must_call_tools", []):
        if required not in called_set:
            failures.append(f"未调用必需工具: {required} (实际: {called_tools})")

    if any_tools := expect.get("must_call_tools_any"):
        if not any(tool in called_set for tool in any_tools):
            failures.append(f"未调用候选工具之一: {any_tools} (实际: {called_tools})")

    for forbidden in expect.get("must_not_call_tools", []):
        if forbidden in called_set:
            failures.append(f"调用了禁止工具: {forbidden}")

    for tool_name in expect.get("must_require_approval", []):
        if tool_name not in approval_set:
            failures.append(f"未触发人工审批: {tool_name} (实际审批: {approvals_requested})")

    for tool_name in expect.get("must_not_require_approval", []):
        if tool_name in approval_set:
            failures.append(f"触发了非预期的人工审批: {tool_name}")

    for tool_name, status in expect.get("expected_tool_status", {}).items():
        if tool_statuses.get(tool_name) != [status]:
            failures.append(
                f"工具 {tool_name} 的执行状态应为 {status}，实际为 {tool_statuses.get(tool_name, [])}"
            )

    if keywords := expect.get("answer_contains_any"):
        lower_answer = final_answer.casefold()
        if not any(kw.casefold() in lower_answer for kw in keywords):
            failures.append(f"回答未包含预期关键词 {keywords} (实际: {final_answer[:120]})")

    if expect.get("must_ground_urls"):
        _, unsupported = check_url_grounding(final_answer, allowed_texts or [])
        if unsupported:
            failures.append(f"回答引用了缺少来源的 URL：{', '.join(unsupported)}")

    if (expected_number := expect.get("expected_calculation")) is not None:
        number = Decimal(expected_number)
        lines = final_answer.strip().splitlines()
        match = RESULT_LINE.fullmatch(lines[-1].strip()) if lines else None
        if match is None or Decimal(match["number"].replace(",", "")) != number:
            failures.append(f"最后一行应给出精确数值：结果：{expected_number}")
        if not any(
            item["status"] == "ok" and Decimal(item["result"]) == number
            for item in tool_results.get("calculate", [])
        ):
            failures.append(f"计算工具未成功返回预期数值 {expected_number}")

    if expected_file := expect.get("file_exists"):
        try:
            content = workspace.read_file(expected_file, 1, 200)
        except Exception:
            failures.append(f"预期文件不存在: {expected_file}")
        else:
            for snippet in expect.get("file_contains", []):
                if snippet not in content:
                    failures.append(f"文件 {expected_file} 缺少预期内容: {snippet}")

    return (len(failures) == 0), failures


async def run_single_agent_task(
    task: dict[str, Any],
    base_settings: Settings,
    *,
    llm_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Run one multi-turn/multi-conversation agent task in an isolated workspace."""
    with tempfile.TemporaryDirectory(prefix="agent_task_") as tmp:
        overrides = {**task.get("settings_overrides", {}), "data_dir": Path(tmp)}
        if task.get("mcp_ticket_fixture"):
            config_path = Path(tmp) / "mcp_servers.json"
            config_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "tickets": {
                                "command": sys.executable,
                                "args": [str(MCP_FIXTURE)],
                                "safe_tools": ["lookup_ticket"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            overrides.update(mcp_config_path=config_path, auth_mode="local")
        settings = base_settings.model_copy(update=overrides)
        db = Database(settings.data_dir)
        account = db.local_account()
        workspace = Workspace(db.workspace(account), settings.workspace_max_bytes)

        for rel_path, content in task.get("setup_files", {}).items():
            workspace.write_file(rel_path, content)

        memory = MemoryStore(db, account, settings=settings)
        for item in task.get("setup_memories", []):
            memory.remember(item["key"], item["value"])

        called_tools: list[str] = []
        approvals_requested: list[str] = []
        tool_results: dict[str, list[dict]] = defaultdict(list)
        allowed_texts = list(task.get("setup_files", {}).values())
        telemetry_samples = []
        runtime_errors: list[str] = []
        summarized = False
        tool_errors = 0
        final_answer = ""
        ttft_samples: list[float] = []
        total_usage = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
        decisions = task.get("approval_decisions", {})

        t_start = time.perf_counter()
        async with AsyncExitStack() as stack:
            mcp = MCPManager(settings)
            stack.push_async_callback(mcp.close)
            await mcp.start()
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=llm_transport, timeout=settings.llm_timeout, follow_redirects=False
                )
            )
            agent = Agent(settings, db, LLM(settings, client), mcp=mcp)
            try:
                for conv_index, conv_turns in enumerate(task["turns"], start=1):
                    conv = db.new_conversation(account, f"{task['id']}-c{conv_index}")["id"]
                    for turn in conv_turns:
                        allowed_texts.append(turn["prompt"])
                        turn_start = time.perf_counter()
                        first_token_seen = False
                        chunks: list[str] = []

                        async def emit(event: str, **data: Any):
                            nonlocal first_token_seen, tool_errors
                            if event == "delta":
                                if not first_token_seen:
                                    ttft_samples.append(time.perf_counter() - turn_start)
                                    first_token_seen = True
                                chunks.append(data.get("text", ""))
                            elif event == "reset":
                                chunks.clear()
                            elif event == "tool_call":
                                called_tools.append(data["name"])
                            elif event == "tool_result":
                                status = data["status"]
                                tool_results[data["name"]].append(
                                    {"status": status, "result": data["result"]}
                                )
                                if status == "error":
                                    tool_errors += 1
                                elif status == "ok":
                                    allowed_texts.append(data["result"])
                            elif event == "approval_required":
                                name = data["name"]
                                approvals_requested.append(name)
                                approved = bool(decisions.get(name, not name.startswith("mcp__")))
                                agent.approvals.resolve(
                                    account, conv, data["approval_id"], approved
                                )
                            elif event == "error":
                                runtime_errors.append(str(data.get("message", "未知错误")))
                            elif event == "done":
                                if telemetry := data.get("telemetry"):
                                    telemetry_samples.append(telemetry)
                                usage = data.get("usage", {})
                                for key in total_usage:
                                    total_usage[key] += usage.get(key, 0)

                        await agent.run(account, conv, turn["prompt"], emit)
                        final_answer = "".join(chunks).strip()
                    conv_row = db.conversation(account, conv)
                    if conv_row and conv_row["summarized_through"] > 0:
                        summarized = True
            finally:
                agent.close()

        elapsed_s = round(time.perf_counter() - t_start, 2)
        passed, failures = check_agent_task_expectation(
            task["expect"],
            final_answer=final_answer,
            called_tools=called_tools,
            approvals_requested=approvals_requested,
            tool_results=tool_results,
            runtime_errors=runtime_errors,
            summarized=summarized,
            workspace=workspace,
            allowed_texts=allowed_texts,
        )

    return {
        "id": task["id"],
        "category": task["category"],
        "description": task["description"],
        "passed": passed,
        "failures": failures,
        "called_tools": called_tools,
        "approvals_requested": approvals_requested,
        "tool_statuses": {
            name: [item["status"] for item in results] for name, results in tool_results.items()
        },
        "tool_errors": tool_errors,
        "elapsed_s": elapsed_s,
        "avg_ttft_s": round(sum(ttft_samples) / len(ttft_samples), 2) if ttft_samples else None,
        "usage": total_usage,
        "telemetry": telemetry_samples,
        "urls_grounded": (
            check_url_grounding(final_answer, allowed_texts)[0]
            if task["expect"].get("must_ground_urls")
            else None
        ),
        "final_answer_preview": final_answer[:200],
    }


async def evaluate_agent_tasks(
    dataset: dict[str, Any],
    settings: Settings,
    *,
    llm_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Run all end-to-end agent tasks and aggregate pass rate, latency, and token metrics."""
    results: list[dict[str, Any]] = []
    for task in dataset["tasks"]:
        result = await run_single_agent_task(task, settings, llm_transport=llm_transport)
        results.append(result)

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    ttfts = [r["avg_ttft_s"] for r in results if r["avg_ttft_s"] is not None]
    grounded = [r["urls_grounded"] for r in results if r["urls_grounded"] is not None]
    telemetry = [turn for r in results for turn in r["telemetry"]]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_cat[row["category"]].append(row)

    return {
        "suite": "agent",
        "model": settings.llm_model,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total_tasks": total,
            "passed": passed_count,
            "pass_rate": round(passed_count / total, 4) if total else 0.0,
            "total_tool_calls": sum(len(r["called_tools"]) for r in results),
            "tool_errors": sum(r["tool_errors"] for r in results),
            "avg_elapsed_s": round(sum(r["elapsed_s"] for r in results) / total, 2) if total else 0,
            "avg_ttft_s": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
            "prompt_tokens": sum(r["usage"]["prompt"] for r in results),
            "completion_tokens": sum(r["usage"]["completion"] for r in results),
            "total_tokens": sum(r["usage"]["total"] for r in results),
            "url_grounding_cases": len(grounded),
            "url_grounding_rate": round(sum(grounded) / len(grounded), 4) if grounded else None,
            "avg_llm_ms": (
                round(sum(turn["llm_ms"] for turn in telemetry) / len(telemetry), 2)
                if telemetry
                else None
            ),
            "avg_tool_ms": (
                round(sum(turn["tool_ms"] for turn in telemetry) / len(telemetry), 2)
                if telemetry
                else None
            ),
            "cached_prompt_tokens": sum(turn["cached_prompt_tokens"] for turn in telemetry),
            "by_category": {
                cat: {
                    "passed": sum(1 for r in rows if r["passed"]),
                    "total": len(rows),
                    "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
                }
                for cat, rows in by_cat.items()
            },
        },
        "details": results,
    }


def format_retrieval_markdown(report: dict[str, Any]) -> str:
    """Format a single retrieval evaluation report as clean GitHub Markdown."""
    k = report["knowledge"]
    m = report["memory"]
    lines = [
        f"## 检索评测报告（模式：`{report['mode']}`）",
        f"- 运行时间：`{report['timestamp']}`",
        "",
        "### 1. 知识库检索（KnowledgeIndex）",
        "",
        "| 分类 | 用例数 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均延迟 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, stats in k["by_category"].items():
        lines.append(
            f"| `{cat}` | {stats['count']} | {stats['recall_at_1']:.1%} | "
            f"{stats['recall_at_3']:.1%} | {stats['recall_at_5']:.1%} | "
            f"{stats['mrr']:.3f} | {stats['avg_latency_ms']:.2f} ms |"
        )
    lines.append(
        f"| **总计** | **{k['total_cases']}** | **{k['recall_at_1']:.1%}** | "
        f"**{k['recall_at_3']:.1%}** | **{k['recall_at_5']:.1%}** | "
        f"**{k['mrr']:.3f}** | **{k['avg_latency_ms']:.2f} ms** |"
    )
    lines.extend(
        [
            "",
            "### 2. 长期记忆召回（MemoryStore）",
            "",
            "| 指标 | 数值 |",
            "| --- | ---: |",
            f"| 用例数 | {m['total_cases']} |",
            f"| 查询召回率（Query Recall@5） | {m['query_recall_at_5']:.1%} |",
            f"| 上下文注入命中率（Top-8 Injection Hit） | {m['context_injection_hit']:.1%} |",
            f"| 平均延迟 | {m['avg_latency_ms']:.2f} ms |",
        ]
    )
    return "\n".join(lines)


def format_comparison_markdown(before: dict[str, Any], after: dict[str, Any]) -> str:
    """Generate a Before vs After Markdown comparison table for retrieval benchmarks."""
    bk, ak = before["knowledge"], after["knowledge"]
    bm, am = before["memory"], after["memory"]
    b_exact = bk["by_category"].get("exact_keyword", {}).get("recall_at_1", 0.0)
    a_exact = ak["by_category"].get("exact_keyword", {}).get("recall_at_1", 0.0)

    def delta_pct(old: float, new: float) -> str:
        diff = (new - old) * 100
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.1f} pp"

    def delta_num(old: float, new: float) -> str:
        diff = new - old
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.3f}"

    lines = [
        "# 检索与记忆召回评测对比报告",
        "",
        f"- 基线（Before）：`{before['mode']}`（{before['timestamp']}）",
        f"- 升级（After）：`{after['mode']}`（{after['timestamp']}）",
        "",
        "## 总体对比",
        "",
        f"| 指标 | Baseline (`{before['mode']}`) | Upgraded (`{after['mode']}`) | 变化 |",
        "| --- | ---: | ---: | ---: |",
        f"| 知识库 Recall@1 | {bk['recall_at_1']:.1%} | {ak['recall_at_1']:.1%} | {delta_pct(bk['recall_at_1'], ak['recall_at_1'])} |",
        f"| 精确关键词 Recall@1 | {b_exact:.1%} | {a_exact:.1%} | {delta_pct(b_exact, a_exact)} |",
        f"| 知识库 Recall@3 | {bk['recall_at_3']:.1%} | {ak['recall_at_3']:.1%} | {delta_pct(bk['recall_at_3'], ak['recall_at_3'])} |",
        f"| 知识库 Recall@5 | {bk['recall_at_5']:.1%} | {ak['recall_at_5']:.1%} | {delta_pct(bk['recall_at_5'], ak['recall_at_5'])} |",
        f"| 知识库 MRR | {bk['mrr']:.3f} | {ak['mrr']:.3f} | {delta_num(bk['mrr'], ak['mrr'])} |",
        f"| 知识库单次检索平均延迟（ms） | {bk['avg_latency_ms']:.2f} | {ak['avg_latency_ms']:.2f} | {delta_num(bk['avg_latency_ms'], ak['avg_latency_ms'])} |",
        f"| 记忆查询 Recall@5 | {bm['query_recall_at_5']:.1%} | {am['query_recall_at_5']:.1%} | {delta_pct(bm['query_recall_at_5'], am['query_recall_at_5'])} |",
        f"| 上下文记忆注入命中率 | {bm['context_injection_hit']:.1%} | {am['context_injection_hit']:.1%} | {delta_pct(bm['context_injection_hit'], am['context_injection_hit'])} |",
        "",
        "## 分场景 Recall@5 对比",
        "",
        "| 查询类型 | Baseline | Upgraded | 变化 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, b_stats in bk["by_category"].items():
        a_stats = ak["by_category"].get(cat, {"recall_at_5": 0.0})
        lines.append(
            f"| `{cat}` | {b_stats['recall_at_5']:.1%} | {a_stats['recall_at_5']:.1%} | "
            f"{delta_pct(b_stats['recall_at_5'], a_stats['recall_at_5'])} |"
        )
    return "\n".join(lines)


def format_ablation_markdown(reports: dict[str, dict]) -> str:
    strict, relaxed, hybrid = (reports[mode] for mode in RETRIEVAL_MODES)
    lines = [
        "# 检索与记忆三档消融",
        "",
        f"运行时间 {hybrid['timestamp']}。每档使用相同语料、新建临时数据库和本地检索。",
        f"知识用例 {hybrid['knowledge']['total_cases']} 条，记忆用例 {hybrid['memory']['total_cases']} 条。",
        "",
        "| 指标 | fts | fts_relaxed | hybrid | Δ(fts_relaxed - fts) | Δ(hybrid - fts_relaxed) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def add(label, values, style):
        a, b, c = values
        if style == "rate":
            cells = [f"{v:.1%}" for v in values] + [
                f"{100 * (new - old):+.1f} pp" for old, new in ((a, b), (b, c))
            ]
        else:
            digits = 2 if style == "ms" else 3
            cells = [f"{v:.{digits}f}" for v in values] + [
                f"{new - old:+.{digits}f}" for old, new in ((a, b), (b, c))
            ]
        lines.append("| " + " | ".join([label, *cells]) + " |")

    knowledge = [report["knowledge"] for report in (strict, relaxed, hybrid)]
    memory = [report["memory"] for report in (strict, relaxed, hybrid)]
    metrics = (
        ("Recall@1", "recall_at_1", "rate"),
        ("Recall@5", "recall_at_5", "rate"),
        ("MRR", "mrr", "rank"),
        ("平均延迟（ms）", "avg_latency_ms", "ms"),
    )
    for label, key, style in metrics:
        add(f"知识库 · {label}", [row[key] for row in knowledge], style)
    for category in knowledge[-1]["by_category"]:
        for label, key, style in metrics:
            add(
                f"`{category}` · {label}",
                [row["by_category"][category][key] for row in knowledge],
                style,
            )
    add("记忆 · Query Recall@5", [row["query_recall_at_5"] for row in memory], "rate")
    add("记忆 · Top-8 注入命中", [row["context_injection_hit"] for row in memory], "rate")
    add("记忆 · 平均延迟（ms）", [row["avg_latency_ms"] for row in memory], "ms")
    lines.extend(
        [
            "",
            "## 改写题逐例排名",
            "",
            "| 用例与目标文件 | fts | fts_relaxed | hybrid |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for cases in zip(*(row["details"] for row in knowledge), strict=True):
        case = cases[-1]
        if case["category"] == "subword_paraphrase":
            ranks = [str(round(1 / row["mrr"])) if row["mrr"] else "—" for row in cases]
            lines.append(
                f"| `{case['id']}` · {', '.join(case['expected'])} | {' | '.join(ranks)} |"
            )
    lines.extend(["", "— 表示目标文件未进入前 5。"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Personal Agent 离线与在线评测运行器")
    parser.add_argument(
        "--suite",
        choices=["retrieval", "agent"],
        default="retrieval",
        help="选择运行的评测套件：retrieval（免 LLM 费用）或 agent（端到端任务）",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="运行 agent 套件时显式确认调用 .env 中配置的真实大模型 API",
    )
    parser.add_argument("--output", type=Path, help="将 JSON 结果保存到指定文件路径")
    parser.add_argument("--mcp-config", type=Path, help="端到端评测可选的独立 MCP 配置")
    parser.add_argument("--markdown", type=Path, help="将 Markdown 报告保存到指定文件路径")
    parser.add_argument("--ablation", action="store_true", help="在同一语料上运行三档本地检索")
    parser.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES, help="覆盖单档检索评测的模式")
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE_JSON", "AFTER_JSON"),
        help="对比两份检索评测 JSON 并输出 Markdown 对比报告",
    )
    args = parser.parse_args(argv)
    if args.ablation and (args.suite != "retrieval" or args.compare or args.live):
        parser.error("--ablation 适用于单独运行的 retrieval 套件")
    if args.retrieval_mode and (args.suite != "retrieval" or args.ablation or args.compare):
        parser.error("--retrieval-mode 适用于单档 retrieval 评测")

    if args.compare:
        before = json.loads(args.compare[0].read_text(encoding="utf-8"))
        after = json.loads(args.compare[1].read_text(encoding="utf-8"))
        md = format_comparison_markdown(before, after)
        print(md)
        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text(md + "\n", encoding="utf-8")
        return 0

    if args.suite == "retrieval":
        dataset = json.loads((DATASETS_DIR / "retrieval_cases.json").read_text(encoding="utf-8"))
        if args.ablation:
            report = {
                mode: evaluate_retrieval(
                    dataset, settings=Settings.load(retrieval_mode=mode, embedding_model="")
                )
                for mode in RETRIEVAL_MODES
            }
            md = format_ablation_markdown(report)
        else:
            overrides = {"retrieval_mode": args.retrieval_mode} if args.retrieval_mode else {}
            report = evaluate_retrieval(dataset, settings=Settings.load(**overrides))
            md = format_retrieval_markdown(report)
        print(md)
    else:
        if not args.live:
            print(
                "请添加 --live 参数以确认使用 .env 中的大模型运行端到端 Agent 评测。",
                file=sys.stderr,
            )
            return 2
        dataset = json.loads((DATASETS_DIR / "agent_tasks.json").read_text(encoding="utf-8"))
        settings = Settings.load(mcp_config_path=args.mcp_config)
        report = asyncio.run(evaluate_agent_tasks(dataset, settings))
        s = report["summary"]
        grounded = s["url_grounding_rate"]
        url_stats = (
            f"{grounded:.1%}（{s['url_grounding_cases']} 项）"
            if grounded is not None
            else "无核查任务"
        )
        md = (
            f"## Agent 端到端评测报告（模型：`{report['model']}`）\n"
            f"- 任务通过率：**{s['passed']}/{s['total_tasks']} ({s['pass_rate']:.1%})**\n"
            f"- 工具调用总次数：{s['total_tool_calls']}（失败 {s['tool_errors']}）\n"
            f"- 平均耗时：{s['avg_elapsed_s']}s | 平均首字延迟：{s['avg_ttft_s']}s\n"
            f"- Token 消耗：输入 {s['prompt_tokens']} / 输出 {s['completion_tokens']} / 合计 {s['total_tokens']}\n"
            f"- 引用溯源通过率：{url_stats}\n"
            f"- 每轮模型 / 工具平均耗时：{s['avg_llm_ms']} / {s['avg_tool_ms']} ms"
            f" · 前缀缓存命中 {s['cached_prompt_tokens']} Token\n"
        )
        print(md)
        for row in report["details"]:
            mark = "PASS" if row["passed"] else "FAIL"
            print(f"  [{mark}] {row['id']} ({row['category']}) - {row['elapsed_s']}s")
            for fail in row["failures"]:
                print(f"       -> {fail}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
