import re
from typing import Annotated

from pydantic import Field

from personal_agent.config import Settings
from personal_agent.storage.db import Database, now
from personal_agent.tools.registry import ToolRegistry

from .embeddings import (
    CJK,
    TERMS,
    clean_query,
    cosine_similarity,
    lexical_features,
    normalize,
    project_features,
)


class MemoryStore:
    def __init__(self, db: Database, account: str, settings: Settings | None = None):
        self.db = db
        self.account = account
        self.settings = settings or Settings()

    def remember(
        self,
        key: Annotated[str, Field(min_length=1, max_length=80)],
        value: Annotated[str, Field(min_length=1, max_length=500)],
    ) -> str:
        """保存用户明确表达、适合跨对话使用的偏好或重要事项。同名条目会更新。"""
        key = normalize(key).strip()
        value = value.strip()
        if not (0 < len(key) <= 80 and 0 < len(value) <= 500):
            raise ValueError("记忆键或内容不符合长度限制。")
        with self.db.transaction() as connection:
            connection.execute(
                """INSERT INTO memories(account_id, key, value, updated_at)
            VALUES (?, ?, ?, ?) ON CONFLICT(account_id, key) DO UPDATE
            SET value = excluded.value, updated_at = excluded.updated_at""",
                (self.account, key, value, now()),
            )
        return f"已记住 {key}"

    def recall(
        self, query: str = "", limit: Annotated[int, Field(ge=1, le=100)] = 12
    ) -> list[dict]:
        """按关键词查询自己的长期记忆。省略 query 可查看最近条目。"""
        query = normalize(query).strip()
        exact = self._recall_like(query, limit)
        if self.settings.retrieval_mode == "fts" or not query or len(exact) >= limit:
            return exact
        return self._merge(exact, self.recall_relevant(query, limit), limit)

    def _recall_like(self, query: str, limit: int) -> list[dict]:
        pattern = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        with self.db.transaction() as connection:
            return [
                dict(row)
                for row in connection.execute(
                    """SELECT key, value, updated_at FROM memories WHERE account_id = ?
                AND (key LIKE ? ESCAPE '\\' OR value LIKE ? ESCAPE '\\')
                ORDER BY updated_at DESC, id DESC LIMIT ?""",
                    (self.account, pattern, pattern, limit),
                )
            ]

    def recall_relevant(self, query: str, limit: int = 8) -> list[dict]:
        query = normalize(query).strip()
        if not query:
            return self._recall_like("", limit)
        if self.settings.retrieval_mode == "fts":
            return self._recall_like(query, limit)
        if self.settings.retrieval_mode == "fts_relaxed":
            return self._recall_relaxed(query, limit)
        features = lexical_features(query)
        if not features:
            return []
        entries = self._recall_like("", -1)
        dims = self.settings.embedding_dimensions
        query_vector = project_features(features, dims)
        core = {term: weight for term, weight in features.items() if len(term) > 1}
        query_weight = sum(core.values()) or 1.0
        ranked = []
        for position, entry in enumerate(entries):
            key = entry["key"]
            text = normalize(f"{key}: {entry['value']}")
            exact = key in query or query in text
            if not exact and not any(term in text for term in core):
                continue
            document = lexical_features(text)
            shared = core.keys() & document.keys()
            if not (shared or exact):
                continue
            overlap = sum(core[term] for term in shared) / query_weight
            similarity = cosine_similarity(query_vector, project_features(document, dims))
            key_match = max((len(term) / len(key) for term in shared if term in key), default=0.0)
            score = 0.65 * overlap + 0.35 * max(0.0, similarity) + 0.4 * exact + 0.1 * key_match
            if score >= 0.08:
                ranked.append((score + 1e-4 / (position + 1), position, entry))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [entry for _, _, entry in ranked[:limit]]

    def _recall_relaxed(self, query: str, limit: int) -> list[dict]:
        terms = set()
        for word in TERMS.findall(clean_query(query)):
            if len(word) > 1 and re.fullmatch(rf"[{CJK}]+", word):
                terms.update(word[i : i + 2] for i in range(len(word) - 1))
            else:
                terms.add(word)
        ranked = []
        for entry in self._recall_like("", -1):
            key = entry["key"]
            value = normalize(entry["value"])
            score = sum(
                len(word) * (2 if word in key else 1)
                for word in terms
                if word in key or word in value
            )
            if score:
                ranked.append((score, entry))
        ranked.sort(key=lambda item: -item[0])
        return [entry for _, entry in ranked[:limit]]

    def recall_for_context(self, query: str) -> list[dict]:
        if self.settings.retrieval_mode == "fts" or not query.strip():
            return self.recall(limit=8)
        return self._merge(self.recall_relevant(query, limit=6), self.recall(limit=4), 8)

    @staticmethod
    def _merge(first: list[dict], second: list[dict], limit: int) -> list[dict]:
        unique = {}
        for entry in first + second:
            unique.setdefault(entry["key"], entry)
        return list(unique.values())[:limit]

    def forget(self, key: str) -> bool:
        """按完整的键删除一条长期记忆。"""
        key = normalize(key).strip()
        with self.db.transaction() as connection:
            return (
                connection.execute(
                    "DELETE FROM memories WHERE account_id = ? AND key = ?", (self.account, key)
                ).rowcount
                == 1
            )

    def register(self, registry: ToolRegistry) -> None:
        registry.tool(self.remember)
        registry.tool(self.recall, parallel=True)
        registry.tool(self.forget, safety="confirm")
