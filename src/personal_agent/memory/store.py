import unicodedata
from typing import Annotated

from pydantic import Field

from personal_agent.storage.db import Database, now
from personal_agent.tools.registry import ToolRegistry


class MemoryStore:
    def __init__(self, db: Database, account: str):
        self.db = db
        self.account = account

    def remember(
        self,
        key: Annotated[str, Field(min_length=1, max_length=80)],
        value: Annotated[str, Field(min_length=1, max_length=500)],
    ) -> str:
        """保存用户明确表达、适合跨对话使用的偏好或重要事项。同名条目会更新。"""
        key = unicodedata.normalize("NFKC", key).strip().casefold()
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
        key = unicodedata.normalize("NFKC", query).strip().casefold()
        pattern = "%" + key.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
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

    def forget(self, key: str) -> bool:
        """按完整的键删除一条长期记忆。"""
        key = unicodedata.normalize("NFKC", key).strip().casefold()
        with self.db.transaction() as connection:
            return (
                connection.execute(
                    "DELETE FROM memories WHERE account_id = ? AND key = ?", (self.account, key)
                ).rowcount
                == 1
            )

    def register(self, registry: ToolRegistry) -> None:
        registry.tool(self.remember)
        registry.tool(self.recall)
        registry.tool(self.forget, safety="confirm")
