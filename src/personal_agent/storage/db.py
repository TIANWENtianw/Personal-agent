import hmac
import json
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from hashlib import pbkdf2_hmac, sha256
from pathlib import Path
from uuid import uuid4

LOCAL_ACCOUNT = "local"
USERNAME = re.compile(r"[\w.-]{1,64}")
EMPTY_USAGE = {"prompt": 0, "completion": 0, "total": 0, "calls": 0, "estimated_calls": 0}

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS accounts (
        id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
        salt BLOB NOT NULL, password_hash BLOB NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS auth_sessions (
        token_hash TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id)
            ON DELETE CASCADE, expires_at INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
        title TEXT NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
        summary TEXT NOT NULL DEFAULT '', summarized_through INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        payload TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
        key TEXT NOT NULL, value TEXT NOT NULL, updated_at INTEGER NOT NULL,
        UNIQUE (account_id, key)
    )""",
    """CREATE TABLE IF NOT EXISTS usage_logs (
        id INTEGER PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
        conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
        prompt INTEGER NOT NULL, completion INTEGER NOT NULL, total INTEGER NOT NULL,
        calls INTEGER NOT NULL, estimated_calls INTEGER NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, id)",
    "CREATE INDEX IF NOT EXISTS conversations_owner ON conversations(account_id, updated_at)",
    "CREATE INDEX IF NOT EXISTS usage_owner ON usage_logs(account_id, conversation_id)",
)


def now() -> int:
    return time.time_ns() // 1_000_000


def password_hash(password: str, salt: bytes) -> bytes:
    return pbkdf2_hmac("sha256", password.encode(), salt, 600_000)


def dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Database:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "accounts.sqlite3"
        with self.transaction() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("BEGIN IMMEDIATE")
            old_schema = {row["name"] for row in db.execute("PRAGMA table_info(accounts)")}
            if "history" in old_schema:
                db.execute("ALTER TABLE accounts RENAME TO legacy_accounts")
            for statement in SCHEMA:
                db.execute(statement)
            if "history" in old_schema:
                self._import_legacy(db)

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def _import_legacy(self, db):
        for row in db.execute("SELECT * FROM legacy_accounts"):
            account = row["id"]
            db.execute(
                "INSERT INTO accounts VALUES (?, ?, ?, ?)",
                (account, row["username"], row["salt"], row["password_hash"]),
            )
            history = [item for item in json.loads(row["history"]) if item.get("role") != "system"]
            if not history and not row["turns"]:
                continue
            conversation = self._new_conversation(db, account, "旧版对话")
            self._insert_messages(db, conversation, history)
            usage = json.loads(row["usage"])
            self._insert_usage(db, account, conversation, {**EMPTY_USAGE, **usage})
        db.execute("DROP TABLE legacy_accounts")

    def local_account(self) -> str:
        with self.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO accounts VALUES (?, ?, ?, ?)",
                (LOCAL_ACCOUNT, "@local", b"", b""),
            )
        return LOCAL_ACCOUNT

    def add_user(self, username: str, password: str) -> None:
        if not USERNAME.fullmatch(username):
            raise ValueError("用户名须为 1–64 个字符，可用文字、数字、下划线、点和连字符。")
        if not 8 <= len(password) <= 256:
            raise ValueError("密码须为 8–256 个字符。")
        salt = secrets.token_bytes(16)
        try:
            with self.transaction() as db:
                db.execute(
                    "INSERT INTO accounts VALUES (?, ?, ?, ?)",
                    (uuid4().hex, username, salt, password_hash(password, salt)),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("该用户名已存在。") from exc

    def users(self) -> list[str]:
        with self.transaction() as db:
            return [
                row[0]
                for row in db.execute(
                    "SELECT username FROM accounts WHERE id != ? ORDER BY username",
                    (LOCAL_ACCOUNT,),
                )
            ]

    def authenticate(self, username: str, password: str) -> str | None:
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM accounts WHERE username = ? AND id != ?", (username, LOCAL_ACCOUNT)
            ).fetchone()
        salt, expected = (row["salt"], row["password_hash"]) if row else (bytes(16), bytes(32))
        matches = hmac.compare_digest(password_hash(password, salt), expected)
        return row["id"] if matches and row else None

    def new_session(self, account: str, hours: int) -> str:
        token = secrets.token_urlsafe(32)
        current = int(time.time())
        with self.transaction() as db:
            db.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (current,))
            db.execute(
                "INSERT INTO auth_sessions VALUES (?, ?, ?)",
                (sha256(token.encode()).hexdigest(), account, current + hours * 3600),
            )
        return token

    def session_account(self, token: str) -> str | None:
        with self.transaction() as db:
            row = db.execute(
                """SELECT account_id FROM auth_sessions
                WHERE token_hash = ? AND expires_at > ?""",
                (sha256(token.encode()).hexdigest(), int(time.time())),
            ).fetchone()
        return row[0] if row else None

    def revoke_session(self, token: str) -> None:
        with self.transaction() as db:
            db.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (sha256(token.encode()).hexdigest(),),
            )

    def workspace(self, account: str) -> Path:
        if account != LOCAL_ACCOUNT and not re.fullmatch(r"[a-f0-9]{32}", account):
            raise ValueError("无效的账号 ID。")
        folder = self.data_dir / "workspaces" / account
        if folder.resolve() != folder:
            raise ValueError("工作区路径包含链接。")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @staticmethod
    def _new_conversation(db, account, title):
        conversation, timestamp = uuid4().hex, now()
        db.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, '', 0)",
            (conversation, account, title, timestamp, timestamp),
        )
        return conversation

    def new_conversation(self, account: str, title: str) -> dict:
        with self.transaction() as db:
            conversation = self._new_conversation(db, account, title)
        return self.conversation(account, conversation)

    def conversations(self, account: str) -> list[dict]:
        with self.transaction() as db:
            return [
                dict(row)
                for row in db.execute(
                    """SELECT id, title, created_at, updated_at FROM conversations
                WHERE account_id = ? ORDER BY updated_at DESC, id""",
                    (account,),
                )
            ]

    def conversation(self, account: str, conversation: str) -> dict | None:
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM conversations WHERE account_id = ? AND id = ?",
                (account, conversation),
            ).fetchone()
        return dict(row) if row else None

    def rename(self, account: str, conversation: str, title: str) -> bool:
        with self.transaction() as db:
            return (
                db.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE account_id = ? AND id = ?",
                    (title, now(), account, conversation),
                ).rowcount
                == 1
            )

    def delete(self, account: str, conversation: str) -> bool:
        with self.transaction() as db:
            return (
                db.execute(
                    "DELETE FROM conversations WHERE account_id = ? AND id = ?",
                    (account, conversation),
                ).rowcount
                == 1
            )

    def messages(self, conversation: str, *, after: int = 0) -> list[tuple[int, dict]]:
        with self.transaction() as db:
            return [
                (row["id"], json.loads(row["payload"]))
                for row in db.execute(
                    """SELECT id, payload FROM messages WHERE conversation_id = ? AND id > ?
                ORDER BY id""",
                    (conversation, after),
                )
            ]

    @staticmethod
    def _insert_messages(db, conversation: str, messages: list[dict]) -> None:
        db.executemany(
            "INSERT INTO messages(conversation_id, payload) VALUES (?, ?)",
            [(conversation, dump(message)) for message in messages],
        )
        db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now(), conversation))

    def append(self, conversation: str, *messages: dict) -> None:
        with self.transaction() as db:
            self._insert_messages(db, conversation, list(messages))

    def summarize(self, conversation: str, summary: str, through: int) -> None:
        with self.transaction() as db:
            db.execute(
                """UPDATE conversations SET summary = ?, summarized_through = ?
                       WHERE id = ? AND summarized_through < ?""",
                (summary, through, conversation, through),
            )

    @staticmethod
    def _insert_usage(db, account, conversation, usage):
        db.execute(
            """INSERT INTO usage_logs
            (account_id, conversation_id, prompt, completion, total, calls, estimated_calls)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (account, conversation, *(usage[key] for key in EMPTY_USAGE)),
        )

    def log_usage(self, account: str, conversation: str, usage: dict) -> None:
        with self.transaction() as db:
            self._insert_usage(db, account, conversation, usage)

    def usage(self, account: str, conversation: str | None = None) -> dict:
        criteria = {"account_id": account}
        if conversation is not None:
            criteria["conversation_id"] = conversation
        where = " AND ".join(f"{key} = ?" for key in criteria)
        totals = ", ".join(f"COALESCE(SUM({key}), 0) AS {key}" for key in EMPTY_USAGE)
        with self.transaction() as db:
            return dict(
                db.execute(
                    f"SELECT {totals} FROM usage_logs WHERE {where}", tuple(criteria.values())
                ).fetchone()
            )
