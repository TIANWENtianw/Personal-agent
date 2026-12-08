import re
from io import BytesIO
from pathlib import Path
from typing import Annotated

from pydantic import Field

from personal_agent.storage.db import Database
from personal_agent.tools.filesystem import MAX_TEXT, Workspace

CJK = "\u3400-\u9fff\uf900-\ufaff"
TERMS = re.compile(rf"[{CJK}]+|[^\W_{CJK}]+", re.UNICODE)
CHUNK_SIZE = 900
CHUNK_STEP = 750


def tokenize(text: str, *, query: bool = False) -> list[str]:
    tokens = []
    for match in TERMS.findall(text.casefold()):
        if not ("\u3400" <= match[0] <= "\u9fff" or "\uf900" <= match[0] <= "\ufaff"):
            tokens.append(match)
            continue
        if not query or len(match) == 1:
            tokens.extend(f"cjk{ord(char):x}" for char in match)
        tokens.extend(f"cjk{ord(a):x}x{ord(b):x}" for a, b in zip(match, match[1:]))
    return tokens


class KnowledgeIndex:
    def __init__(self, db: Database, index_pdf: bool):
        self.db = db
        self.index_pdf = index_pdf
        if index_pdf:
            try:
                import pypdf  # noqa: F401
            except ImportError as exc:
                raise ValueError("启用 INDEX_PDF 前请安装 pdf 扩展。") from exc
        with db.transaction() as connection:
            try:
                connection.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks
                    USING fts5(account UNINDEXED, path UNINDEXED, start_line UNINDEXED,
                    excerpt UNINDEXED, terms, tokenize='unicode61')""")
            except Exception as exc:
                if "no such module: fts5" in str(exc).lower():
                    raise RuntimeError("当前 Python 的 SQLite 未启用 FTS5。") from exc
                raise
            connection.execute("""CREATE TABLE IF NOT EXISTS knowledge_files (
                account TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
                path TEXT NOT NULL, fingerprint TEXT NOT NULL, PRIMARY KEY(account, path)
            )""")

    def _extract(self, workspace: Workspace, path: str) -> str:
        if Path(path).suffix.lower() != ".pdf":
            return workspace.read_bytes(path, MAX_TEXT).decode("utf-8-sig")
        from pypdf import PdfReader

        pdf = PdfReader(BytesIO(workspace.read_bytes(path)))
        if pdf.is_encrypted:
            return ""
        pages, size = [], 0
        for page in pdf.pages[:100]:
            text = page.extract_text()
            pages.append(text)
            size += len(text)
            if size >= MAX_TEXT:
                break
        return "\n".join(pages)[:MAX_TEXT]

    def refresh(self, account: str, workspace: Workspace) -> None:
        extensions = {".md", ".txt", ".pdf"} if self.index_pdf else {".md", ".txt"}
        with workspace.lock, self.db.transaction() as connection:
            previous = dict(
                connection.execute(
                    "SELECT path, fingerprint FROM knowledge_files WHERE account = ?", (account,)
                )
            )
            seen = set()
            for item in workspace.walk():
                path = item["path"]
                if Path(path).suffix.lower() not in extensions:
                    continue
                try:
                    stat = workspace.path(path).stat()
                except (ValueError, OSError):
                    continue
                seen.add(path)
                fingerprint = f"{stat.st_mtime_ns}:{stat.st_ctime_ns}:{stat.st_size}:{stat.st_ino}"
                if previous.get(path) == fingerprint:
                    continue
                try:
                    content = self._extract(workspace, path)
                except (ValueError, OSError, UnicodeError):
                    content = ""
                except Exception:
                    # Malformed PDFs can raise parser-specific exceptions.
                    if Path(path).suffix.lower() != ".pdf":
                        raise
                    content = ""
                connection.execute(
                    "DELETE FROM knowledge_chunks WHERE account = ? AND path = ?", (account, path)
                )
                line, last = 1, 0
                for start in range(0, len(content), CHUNK_STEP):
                    line += content.count("\n", last, start)
                    last = start
                    chunk = content[start : start + CHUNK_SIZE]
                    terms = " ".join(tokenize(chunk))
                    if terms:
                        connection.execute(
                            "INSERT INTO knowledge_chunks VALUES (?, ?, ?, ?, ?)",
                            (account, path, line, chunk, terms),
                        )
                    if start + CHUNK_SIZE >= len(content):
                        break
                connection.execute(
                    "INSERT OR REPLACE INTO knowledge_files VALUES (?, ?, ?)",
                    (account, path, fingerprint),
                )
            for removed in previous.keys() - seen:
                connection.execute(
                    "DELETE FROM knowledge_chunks WHERE account = ? AND path = ?",
                    (account, removed),
                )
                connection.execute(
                    "DELETE FROM knowledge_files WHERE account = ? AND path = ?", (account, removed)
                )

    def search(self, account: str, workspace: Workspace, query: str, limit: int) -> list[dict]:
        words = list(dict.fromkeys(tokenize(query, query=True)))[:24]
        if not words:
            return []
        self.refresh(account, workspace)
        match = " AND ".join(f'"{word}"' for word in words)
        with self.db.transaction() as connection:
            return [
                dict(row)
                for row in connection.execute(
                    """SELECT path, start_line, excerpt FROM knowledge_chunks
                WHERE knowledge_chunks MATCH ? AND account = ? ORDER BY rank, path LIMIT ?""",
                    (match, account, limit),
                )
            ]


def knowledge_tool(index: KnowledgeIndex, account: str, workspace: Workspace):
    def search_knowledge(
        query: Annotated[str, Field(min_length=1, max_length=240)],
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> list[dict]:
        """搜索工作区 Markdown、文本和已启用的 PDF。使用关键词，返回出处和匹配段落。"""
        return index.search(account, workspace, query, limit)

    return search_knowledge
