import math
import sqlite3
from array import array
from io import BytesIO
from pathlib import Path
from typing import Annotated

import httpx
from pydantic import Field

from personal_agent.config import Settings
from personal_agent.storage.db import Database
from personal_agent.tools.filesystem import MAX_TEXT, Workspace

from .embeddings import (
    TERMS,
    Embedder,
    clean_query,
    cosine_similarity,
    local_embed,
    normalize,
    pack_vector,
    unit_vector,
    unpack_vector,
)

CHUNK_SIZE = 900
CHUNK_STEP = 750
RRF_K = 60
Chunk = tuple[int, str, str]
ChunkKey = tuple[str, int]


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


def chunks_for(content: str) -> list[Chunk]:
    chunks = []
    line, last = 1, 0
    for start in range(0, len(content), CHUNK_STEP):
        line += content.count("\n", last, start)
        last = start
        excerpt = content[start : start + CHUNK_SIZE]
        terms = " ".join(tokenize(excerpt))
        if terms:
            chunks.append((line, excerpt, terms))
        if start + CHUNK_SIZE >= len(content):
            break
    return chunks


def vector_excerpts(chunks: list[Chunk]) -> dict[int, str]:
    sections: dict[int, list[str]] = {}
    for line, excerpt, _ in chunks:
        if line in sections:
            # Fixed-length windows can share a line number in a long paragraph.
            sections[line].append(excerpt[CHUNK_SIZE - CHUNK_STEP :])
        else:
            sections[line] = [excerpt]
    return {line: "".join(parts) for line, parts in sections.items()}


def weight_query(query: array, documents: list[array]) -> array:
    # Apply corpus IDF at query time so new files never invalidate cached document vectors.
    weights = []
    for index, value in enumerate(query):
        if value:
            frequency = sum(document[index] != 0 for document in documents)
            value *= 1 + math.log((1 + len(documents)) / (1 + frequency))
        weights.append(value)
    return unit_vector(weights)


class KnowledgeIndex:
    def __init__(
        self,
        db: Database,
        index_pdf: bool,
        settings: Settings | None = None,
        embed_transport: httpx.BaseTransport | None = None,
    ):
        self.db = db
        self.index_pdf = index_pdf
        self.settings = settings or Settings()
        self.embedder = Embedder(self.settings, transport=embed_transport)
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
            if self.settings.retrieval_mode == "fts_relaxed":
                return
            connection.execute("""CREATE TABLE IF NOT EXISTS knowledge_vectors (
                account TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
                path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                excerpt TEXT NOT NULL,
                backend TEXT NOT NULL,
                vector BLOB NOT NULL,
                fingerprint TEXT,
                PRIMARY KEY (account, path, start_line)
            )""")
            if "fingerprint" not in {
                row["name"] for row in connection.execute("PRAGMA table_info(knowledge_vectors)")
            }:
                connection.execute("ALTER TABLE knowledge_vectors ADD COLUMN fingerprint TEXT")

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

    def _scan(self, account: str, workspace: Workspace, connection: sqlite3.Connection):
        extensions = {".md", ".txt", ".pdf"} if self.index_pdf else {".md", ".txt"}
        hybrid = self.settings.retrieval_mode == "hybrid"
        previous = dict(
            connection.execute(
                "SELECT path, fingerprint FROM knowledge_files WHERE account = ?", (account,)
            )
        )
        ready = {}
        vector_paths = set()
        if hybrid:
            for row in connection.execute(
                "SELECT DISTINCT path, backend, fingerprint FROM knowledge_vectors WHERE account = ?",
                (account,),
            ):
                vector_paths.add(row["path"])
                if row["backend"] == self.embedder.backend_id:
                    ready[row["path"]] = row["fingerprint"]
        seen = set()
        changed: dict[str, tuple[str, list[Chunk]]] = {}
        pending: dict[str, tuple[str, list[Chunk]]] = {}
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
                if hybrid and ready.get(path) != fingerprint:
                    chunks = [
                        tuple(row)
                        for row in connection.execute(
                            """SELECT start_line, excerpt, terms FROM knowledge_chunks
                            WHERE account = ? AND path = ? ORDER BY rowid""",
                            (account, path),
                        )
                    ]
                    if chunks or path in vector_paths:
                        pending[path] = fingerprint, chunks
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
            chunks = chunks_for(content)
            changed[path] = fingerprint, chunks
            if hybrid:
                pending[path] = fingerprint, chunks
        return changed, pending, (previous.keys() | vector_paths) - seen

    def refresh(self, account: str, workspace: Workspace) -> bool:
        """Refresh changed files and report whether a configured remote batch fell back."""
        with workspace.lock:
            with self.db.transaction() as connection:
                changed, pending, removed = self._scan(account, workspace, connection)
            if not (changed or removed or pending):
                return False

            # The remote request runs outside the database transaction.
            excerpts = [
                (path, line, excerpt, fingerprint)
                for path, (fingerprint, chunks) in pending.items()
                for line, excerpt in vector_excerpts(chunks).items()
            ]
            backend, vectors = (
                self.embedder.embed_texts([item[2] for item in excerpts])
                if excerpts
                else (self.embedder.backend_id, [])
            )
            with self.db.transaction() as connection:
                self._save_refresh(connection, account, changed, removed, pending)
                if excerpts:
                    connection.executemany(
                        """INSERT INTO knowledge_vectors
                    (account, path, start_line, excerpt, backend, vector, fingerprint)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            (
                                account,
                                path,
                                line,
                                excerpt,
                                backend,
                                pack_vector(vector),
                                fingerprint,
                            )
                            for (path, line, excerpt, fingerprint), vector in zip(
                                excerpts, vectors, strict=True
                            )
                        ),
                    )
        return backend != self.embedder.backend_id

    def _save_refresh(self, connection, account, changed, removed, pending):
        connection.execute("BEGIN IMMEDIATE")
        if self.settings.retrieval_mode != "fts_relaxed":
            for path in removed | changed.keys() | pending.keys():
                connection.execute(
                    "DELETE FROM knowledge_vectors WHERE account = ? AND path = ?", (account, path)
                )
        for path in removed | changed.keys():
            connection.execute(
                "DELETE FROM knowledge_chunks WHERE account = ? AND path = ?", (account, path)
            )
        for path, (fingerprint, chunks) in changed.items():
            connection.executemany(
                "INSERT INTO knowledge_chunks VALUES (?, ?, ?, ?, ?)",
                ((account, path, line, excerpt, terms) for line, excerpt, terms in chunks),
            )
            connection.execute(
                """INSERT INTO knowledge_files VALUES (?, ?, ?)
                ON CONFLICT(account, path) DO UPDATE SET fingerprint = excluded.fingerprint""",
                (account, path, fingerprint),
            )
        for path in removed:
            connection.execute(
                "DELETE FROM knowledge_files WHERE account = ? AND path = ?", (account, path)
            )

    @staticmethod
    def _fts(connection, account, words, operator, limit) -> list[dict]:
        match = operator.join(f'"{word}"' for word in words)
        return [
            dict(row)
            for row in connection.execute(
                """SELECT path, start_line, excerpt FROM knowledge_chunks
                WHERE knowledge_chunks MATCH ? AND account = ? ORDER BY rank, path LIMIT ?""",
                (match, account, limit),
            )
        ]

    def search(self, account: str, workspace: Workspace, query: str, limit: int) -> list[dict]:
        words = list(dict.fromkeys(tokenize(query, query=True)))[:24]
        if not words or limit <= 0:
            return []
        local_fallback = self.refresh(account, workspace)
        with self.db.transaction() as connection:
            if self.settings.retrieval_mode == "fts":
                return self._fts(connection, account, words, " AND ", limit)
            connection.execute("BEGIN")
            core = list(dict.fromkeys(tokenize(clean_query(query), query=True)))[:24] or words
            pool = max(limit * 4, 20)
            lexical = self._fts(connection, account, core, " AND ", pool)
            if len(lexical) < limit * 3:
                relaxed = list(dict.fromkeys(core + words))
                lexical.extend(self._fts(connection, account, relaxed, " OR ", pool))
            if self.settings.retrieval_mode == "fts_relaxed":
                unique = {}
                for item in lexical:
                    unique.setdefault((item["path"], item["start_line"]), item)
                return list(unique.values())[:limit]
            rows = list(
                connection.execute(
                    """SELECT path, start_line, excerpt, backend, vector
                    FROM knowledge_vectors WHERE account = ?""",
                    (account,),
                )
            )
        vector_ranked = self._rank_vectors(query, rows, local_fallback, pool)
        return self._fuse(query, lexical, vector_ranked, limit, pool)

    def _rank_vectors(self, query, rows, local_fallback, pool) -> list[dict]:
        if not rows:
            return []
        local_backend = self.embedder.local_backend_id
        dims = self.embedder.dims
        if local_fallback:
            backend, query_vector = local_backend, local_embed(query, dims)
        else:
            backend, (query_vector,) = self.embedder.embed_texts([query])
        decoded = [unpack_vector(row["vector"]) for row in rows]
        if any(
            row["backend"] != backend or len(vector) != len(query_vector)
            for row, vector in zip(rows, decoded, strict=True)
        ):
            backend, query_vector = local_backend, local_embed(query, dims)
        if backend == local_backend:
            decoded = [
                vector
                if row["backend"] == backend and len(vector) == dims
                else local_embed(row["excerpt"], dims)
                for row, vector in zip(rows, decoded, strict=True)
            ]
            query_vector = weight_query(query_vector, decoded)
        scores = [cosine_similarity(query_vector, vector) for vector in decoded]
        ranked = sorted(
            (i for i, score in enumerate(scores) if score > 0.05),
            key=lambda i: (-scores[i], rows[i]["path"], rows[i]["start_line"]),
        )
        return [
            {field: rows[i][field] for field in ("path", "start_line", "excerpt")}
            for i in ranked[:pool]
        ]

    @staticmethod
    def _fuse(query, lexical, vector_ranked, limit, pool) -> list[dict]:
        scores: dict[ChunkKey, float] = {}
        results: dict[ChunkKey, dict] = {}
        for channel in (lexical, vector_ranked):
            unique = {}
            for item in channel:
                key = item["path"], item["start_line"]
                unique.setdefault(key, item)
                if len(unique) == pool:
                    break
            for rank, (key, item) in enumerate(unique.items(), start=1):
                scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
                results.setdefault(key, item)
        phrase = normalize(query).strip()
        for key, item in results.items():
            if phrase and phrase in normalize(item["excerpt"]):
                scores[key] += 0.005
        ranked = sorted(scores, key=lambda key: (-scores[key], key))
        return [results[key] for key in ranked[:limit]]


def knowledge_tool(index: KnowledgeIndex, account: str, workspace: Workspace):
    def search_knowledge(
        query: Annotated[str, Field(min_length=1, max_length=240)],
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> list[dict]:
        """搜索工作区 Markdown、文本和已启用的 PDF，返回文件出处和匹配段落。"""
        return index.search(account, workspace, query, limit)

    return search_knowledge
