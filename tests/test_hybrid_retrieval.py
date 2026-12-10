import asyncio
import json
import struct
from array import array

import httpx
import pytest
from pydantic import ValidationError

from personal_agent.config import Settings
from personal_agent.core.llm import LLM
from personal_agent.core.runtime import Agent
from personal_agent.memory.embeddings import (
    Embedder,
    cosine_similarity,
    local_embed,
    pack_vector,
    unpack_vector,
)
from personal_agent.memory.knowledge import KnowledgeIndex
from personal_agent.memory.store import MemoryStore
from personal_agent.storage.db import Database
from personal_agent.tools.filesystem import Workspace

TARGET = "fts.md"
QUERY = "请问为什么中文全文检索需要做二元组分词？"


@pytest.fixture
def library(tmp_path):
    db = Database(tmp_path)
    account = db.local_account()
    workspace = Workspace(db.workspace(account), 16_384)
    workspace.write_file(TARGET, "# 全文检索\n中文全文检索依赖 CJK 二元组分词构建索引。")
    workspace.write_file("travel.md", "# 出差交通\n高铁临时变更，出发前打印车票和酒店预订单。")
    workspace.write_file("meeting.md", "# 会议纪要\n讨论检索系统部署和测试安排。")
    return db, account, workspace


def stored_vectors(db, account):
    with db.transaction() as connection:
        return [
            dict(row)
            for row in connection.execute(
                "SELECT path, start_line, excerpt, backend, vector FROM knowledge_vectors "
                "WHERE account = ? ORDER BY path, start_line",
                (account,),
            )
        ]


@pytest.mark.parametrize(
    "url",
    [
        "ftp://host/v1",
        "http://u@host/v1",
        "https://host/v1?q=x",
        "https://host/v1?",
        "https://host/#f",
        "https://host:invalid/v1",
    ],
)
def test_embedding_url_validation(url):
    with pytest.raises(ValidationError, match="EMBEDDING_BASE_URL"):
        Settings(embedding_base_url=url)


def test_local_embedding_is_deterministic_and_float32_little_endian():
    vector = local_embed("SQLite 中文全文检索")
    assert len(vector) == 512
    assert vector == local_embed("ＳＱＬｉｔｅ 中文全文检索")
    assert vector == unpack_vector(pack_vector(vector))
    assert pack_vector(array("f", [1, -0.5])) == struct.pack("<ff", 1, -0.5)
    assert cosine_similarity(vector, vector) == pytest.approx(1)
    assert cosine_similarity(vector, local_embed("全文检索", 64)) == 0
    assert not any(local_embed("请问"))


def test_hybrid_recovers_natural_language_and_fuzzy_hits_after_fts_indexing(library):
    db, account, workspace = library
    fts = KnowledgeIndex(db, False, Settings(retrieval_mode="fts"))
    assert fts.search(account, workspace, QUERY, 5) == []
    assert stored_vectors(db, account) == []

    hybrid = KnowledgeIndex(db, False, Settings(retrieval_mode="hybrid"))
    for query in (QUERY, "全文索引的中文字符切分", "二元组分词"):
        first = hybrid.search(account, workspace, query, 5)[0]
        assert first["path"] == TARGET
        assert first["start_line"] == 1 and "二元组分词" in first["excerpt"]
        assert set(first) == {"path", "start_line", "excerpt"}
    assert len(stored_vectors(db, account)) == 3


def test_remote_embeddings_rank_semantic_match_and_reuse_cached_documents(tmp_path):
    db = Database(tmp_path)
    account = db.local_account()
    workspace = Workspace(db.workspace(account), 4096)
    workspace.write_file("fruit.md", "香蕉苹果")
    workspace.write_file("meeting.md", "预约会议")
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        assert request.method == "POST"
        assert str(request.url) == "https://embedding.test/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer embedding-key"
        assert request.extensions["timeout"]["read"] == 15
        rows = [
            {"index": index, "embedding": [0, 5] if "会议" in text else [3, 0]}
            for index, text in enumerate(body["input"])
        ]
        return httpx.Response(200, json={"data": rows[::-1]})

    settings = Settings(
        retrieval_mode="hybrid",
        embedding_model="test-model",
        embedding_base_url="https://embedding.test/v1/",
        embedding_api_key="embedding-key",
        llm_api_key="llm-key",
    )
    transport = httpx.MockTransport(handler)
    index = KnowledgeIndex(db, False, settings, transport)
    query = "甜点"
    assert index.search(account, workspace, query, 5)[0]["path"] == "fruit.md"
    assert index.search(account, workspace, query, 5)[0]["path"] == "fruit.md"
    assert len(calls) == 3
    assert sorted(calls[0]["input"]) == ["预约会议", "香蕉苹果"]
    assert calls[1:] == [{"model": "test-model", "input": [query]}] * 2
    rows = stored_vectors(db, account)
    assert {row["backend"] for row in rows} == {"api:test-model"}
    assert unpack_vector(rows[0]["vector"]) == array("f", [1, 0])

    new_settings = settings.model_copy(update={"embedding_model": "new-model"})
    assert KnowledgeIndex(db, False, new_settings, transport).search(account, workspace, query, 5)
    assert sorted(calls[3]["input"]) == ["预约会议", "香蕉苹果"]
    assert {row["backend"] for row in stored_vectors(db, account)} == {"api:new-model"}


@pytest.mark.parametrize("failure", ["http", "timeout", "invalid"])
def test_remote_failure_uses_local_index_then_recovers(library, failure, caplog):
    db, account, workspace = library
    healthy = False

    def handler(request):
        assert str(request.url) == "https://model.test/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer llm-key"
        if not healthy:
            if failure == "timeout":
                raise httpx.ReadTimeout("unavailable", request=request)
            if failure == "http":
                return httpx.Response(500)
            return httpx.Response(200, json={"data": [{"embedding": ["invalid"]}]})
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"embedding": [1, 2]} for _ in texts]})

    settings = Settings(
        retrieval_mode="hybrid",
        embedding_model="test-model",
        llm_base_url="https://model.test/v1",
        llm_api_key="llm-key",
    )
    index = KnowledgeIndex(db, False, settings, httpx.MockTransport(handler))
    assert index.search(account, workspace, QUERY, 5)[0]["path"] == TARGET
    assert {row["backend"] for row in stored_vectors(db, account)} == {"local-hash-v1:512"}
    assert "using local vectors" in caplog.text
    healthy = True
    assert index.search(account, workspace, QUERY, 5)
    assert {row["backend"] for row in stored_vectors(db, account)} == {"api:test-model"}


@pytest.mark.parametrize("dimension_mismatch", [False, True])
def test_failed_remote_query_can_use_existing_remote_excerpts(library, dimension_mismatch):
    db, account, workspace = library

    def handler(request):
        texts = json.loads(request.content)["input"]
        if texts == [QUERY] and not dimension_mismatch:
            raise httpx.ReadTimeout("query timed out", request=request)
        vector = [1, 2, 3] if texts == [QUERY] else [1, 2]
        return httpx.Response(200, json={"data": [{"embedding": vector} for _ in texts]})

    settings = Settings(retrieval_mode="hybrid", embedding_model="test-model")
    index = KnowledgeIndex(db, False, settings, httpx.MockTransport(handler))
    assert index.search(account, workspace, QUERY, 5)[0]["path"] == TARGET
    assert {row["backend"] for row in stored_vectors(db, account)} == {"api:test-model"}


def test_vector_refresh_updates_modified_files_and_removes_deleted_files(library, monkeypatch):
    db, account, workspace = library
    original = Embedder.embed_texts
    batch_sizes = []

    def trace(embedder, texts):
        batch_sizes.append(len(texts))
        return original(embedder, texts)

    monkeypatch.setattr(Embedder, "embed_texts", trace)
    index = KnowledgeIndex(db, False, Settings(retrieval_mode="hybrid"))
    index.refresh(account, workspace)
    prior = {row["path"]: row for row in stored_vectors(db, account)}
    index.refresh(account, workspace)
    assert batch_sizes == [3]
    workspace.edit_file(
        TARGET, "中文全文检索依赖 CJK 二元组分词构建索引。", "新主题：蓝莓栽培与土壤酸度。"
    )
    assert index.search(account, workspace, "蓝莓栽培", 5)[0]["path"] == TARGET
    after = {row["path"]: row for row in stored_vectors(db, account)}
    assert batch_sizes == [3, 1, 1]
    assert "二元组" not in after[TARGET]["excerpt"]
    assert after[TARGET]["vector"] != prior[TARGET]["vector"]
    assert after["travel.md"] == prior["travel.md"]

    workspace.delete_file(TARGET)
    assert all(row["path"] != TARGET for row in index.search(account, workspace, "蓝莓栽培", 5))
    with db.transaction() as connection:
        for table in ("knowledge_files", "knowledge_chunks", "knowledge_vectors"):
            assert (
                connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE account = ? AND path = ?",
                    (account, TARGET),
                ).fetchone()[0]
                == 0
            )


def test_fts_edit_invalidates_vectors_even_before_returning_to_hybrid(library):
    db, account, workspace = library
    hybrid = KnowledgeIndex(db, False, Settings(retrieval_mode="hybrid"))
    hybrid.refresh(account, workspace)
    assert {row["path"] for row in stored_vectors(db, account)} == {
        TARGET,
        "meeting.md",
        "travel.md",
    }

    fts = KnowledgeIndex(db, False, Settings(retrieval_mode="fts"))
    workspace.edit_file(TARGET, "二元组分词", "逐字符切分")
    fts.refresh(account, workspace)
    assert {row["path"] for row in stored_vectors(db, account)} == {"meeting.md", "travel.md"}
    assert hybrid.search(account, workspace, "逐字符切分", 5)[0]["path"] == TARGET
    vector = next(row for row in stored_vectors(db, account) if row["path"] == TARGET)
    assert "逐字符切分" in vector["excerpt"] and "二元组分词" not in vector["excerpt"]


def test_long_single_line_keeps_tail_content_and_one_vector_key(library):
    db, account, workspace = library
    body = "背景资料 " * 280 + "最终主题是气象卫星轨道校验。"
    workspace.write_file("long.md", body)
    index = KnowledgeIndex(db, False, Settings(retrieval_mode="hybrid"))
    hit = index.search(account, workspace, "气象卫星轨道校验", 5)[0]
    assert hit["path"] == "long.md" and hit["start_line"] == 1
    assert "气象卫星轨道校验" in hit["excerpt"]
    rows = [row for row in stored_vectors(db, account) if row["path"] == "long.md"]
    assert len(rows) == 1 and rows[0]["excerpt"] == body


def test_context_injects_old_relevant_memory_using_pending_or_last_user_question(
    tmp_path, monkeypatch
):
    db = Database(tmp_path)
    account = db.local_account()
    settings = Settings(retrieval_mode="hybrid")
    memory = MemoryStore(db, account, settings)
    ticks = iter(range(100, 112))
    monkeypatch.setattr("personal_agent.memory.store.now", lambda: next(ticks))
    memory.remember("周报模板", "周报分为本周产出、关键指标和下周计划。")
    for i in range(11):
        memory.remember(f"出差安排 {i}", f"交通行程第 {i} 项")
    query = "帮我按平时习惯写一份本周周报"
    assert "周报模板" not in {entry["key"] for entry in memory.recall(limit=8)}
    assert memory.recall(query)[0]["key"] == "周报模板"
    assert not memory.recall("苔藓岩层显微成像")

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: pytest.fail("LLM called"))
        ) as client:
            agent = Agent(settings, db, LLM(settings, client))
            fts = Agent(
                settings.model_copy(update={"retrieval_mode": "fts"}), db, LLM(settings, client)
            )
            conversation = db.new_conversation(account, "记忆测试")["id"]
            pending = {"role": "user", "content": query}
            db.append(conversation, {"role": "user", "content": "出差怎么安排？"})
            try:
                messages, _ = await agent.context(
                    account, conversation, [], memory, pending=pending
                )
                fts_messages, _ = await fts.context(
                    account, conversation, [], memory, pending=pending
                )
                assert "周报模板" in messages[0]["content"]
                assert "出差安排 10" in messages[0]["content"]
                assert "周报模板" not in fts_messages[0]["content"]
                db.append(conversation, pending, {"role": "assistant", "content": "正在整理。"})
                messages, _ = await agent.context(account, conversation, [], memory)
                assert "周报模板" in messages[0]["content"]
            finally:
                agent.close()
                fts.close()

    asyncio.run(run())
