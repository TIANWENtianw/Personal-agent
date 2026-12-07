"""第 4 课服务端：账号认证、会话存储和流式 Agent API。"""

import argparse
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from functools import partial
from getpass import getpass
from hashlib import pbkdf2_hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI

from agent_runtime import SYSTEM_MESSAGE, run_agent


BASE_DIR = Path(__file__).resolve().parent
EMPTY_USAGE = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
SESSION_TTL = 24 * 60 * 60
MAX_REQUEST_BYTES = 256 * 1024


def password_hash(password: str, salt: bytes) -> bytes:
    return pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600_000)


def json_bytes(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


class AccountStore:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "accounts.sqlite3"
        with closing(self.connect()) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    history TEXT NOT NULL,
                    usage TEXT NOT NULL,
                    turns INTEGER NOT NULL DEFAULT 0
                )"""
            )

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def add_user(self, username: str, password: str) -> None:
        if not re.fullmatch(r"[\w.-]{1,64}", username):
            raise ValueError("用户名须为 1–64 个字符，可用文字、数字、下划线、点和连字符。")
        if not 8 <= len(password) <= 256:
            raise ValueError("密码须为 8–256 个字符。")
        account_id = uuid4().hex
        salt = secrets.token_bytes(16)
        try:
            with closing(self.connect()) as db, db:
                db.execute(
                    "INSERT INTO accounts (id, username, salt, password_hash, history, usage) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        account_id, username, salt, password_hash(password, salt),
                        "[]", json.dumps(EMPTY_USAGE),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("该用户名已存在。") from exc

    def authenticate(self, username: str, password: str) -> str | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT id, salt, password_hash FROM accounts WHERE username = ?", (username,)
            ).fetchone()
        # 不存在的账号也执行同样的密码计算。
        account_id, salt, expected_hash = row or (None, bytes(16), bytes(32))
        return account_id if hmac.compare_digest(password_hash(password, salt), expected_hash) else None

    def conversation(self, account_id: str) -> tuple[list, dict, int]:
        with closing(self.connect()) as db:
            history, usage, turns = db.execute(
                "SELECT history, usage, turns FROM accounts WHERE id = ?", (account_id,)
            ).fetchone()
        return json.loads(history), json.loads(usage), turns

    def save_turn(self, account_id: str, messages: list, usage: dict, previous_turns: int) -> None:
        with closing(self.connect()) as db, db:
            updated = db.execute(
                "UPDATE accounts SET history = ?, usage = ?, turns = turns + 1 "
                "WHERE id = ? AND turns = ?",
                (json.dumps(messages, ensure_ascii=False), json.dumps(usage), account_id, previous_turns),
            )
            if updated.rowcount != 1:
                raise RuntimeError("账号历史已发生变化，无法保存此轮对话。")


class AgentServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], store: AccountStore, agent):
        super().__init__(address, AgentRequest)
        self.store = store
        self.agent = agent
        self.sessions: dict[str, tuple[str, float]] = {}
        self.account_locks: dict[str, Lock] = {}
        self.lock = Lock()

    def new_session(self, account_id: str) -> str:
        token = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self.lock:
            self.sessions = {
                key: session for key, session in self.sessions.items() if session[1] > now
            }
            self.sessions[token] = (account_id, now + SESSION_TTL)
        return token

    def session_account(self, token: str) -> str | None:
        with self.lock:
            session = self.sessions.get(token)
            if session and session[1] > time.monotonic():
                return session[0]
            self.sessions.pop(token, None)
        return None

    def revoke_session(self, token: str) -> None:
        with self.lock:
            self.sessions.pop(token, None)

    def account_lock(self, account_id: str) -> Lock:
        with self.lock:
            return self.account_locks.setdefault(account_id, Lock())


class RequestError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class TraceHandler(logging.Handler):
    def __init__(self, emit_event):
        super().__init__(logging.INFO)
        self.emit_event = emit_event
        self.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        self.emit_event("trace", text=self.format(record))


class AgentRequest(BaseHTTPRequestHandler):
    server: AgentServer

    def setup(self) -> None:
        super().setup()
        self.request.settimeout(30)

    def reply(self, status: int, payload: dict) -> None:
        data = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise RequestError(415, "请求须使用 JSON。")
        try:
            size = int(self.headers.get("Content-Length", ""))
            if size < 0:
                raise ValueError()
        except ValueError as exc:
            raise RequestError(400, "无效的请求长度。") from exc
        if size > MAX_REQUEST_BYTES:
            raise RequestError(413, "请求过大。")
        try:
            body = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise RequestError(400, "请求须为有效的 UTF-8 JSON。") from exc
        if not isinstance(body, dict):
            raise RequestError(400, "请求须为 JSON 对象。")
        return body

    def login(self) -> None:
        body = self.read_json()
        username, password = body.get("username"), body.get("password")
        if (
            not isinstance(username, str) or not 1 <= len(username) <= 64
            or not isinstance(password, str) or not 1 <= len(password) <= 256
        ):
            raise RequestError(400, "请输入有效的用户名和密码。")
        account_id = self.server.store.authenticate(username, password)
        if account_id is None:
            raise RequestError(401, "用户名或密码错误。")
        self.reply(200, {"token": self.server.new_session(account_id)})

    def chat(self, account_id: str) -> None:
        body = self.read_json()
        message = body.get("message")
        if body.keys() != {"message"} or not isinstance(message, str) or not 1 <= len(message.strip()) <= 20_000:
            raise RequestError(400, "请提供 1–20000 个字符的消息。")

        server = self.server
        store = server.store
        # 同一账号的并发请求依次读取上下文、运行并保存。
        with server.account_lock(account_id):
            messages, usage, turns = store.conversation(account_id)
            if not messages:
                messages.append(SYSTEM_MESSAGE.copy())
            messages.append({"role": "user", "content": message.strip()})

            workspace = store.data_dir / "workspaces" / account_id
            workspace.mkdir(parents=True, exist_ok=True)
            if workspace.resolve() != workspace:
                raise RuntimeError("账号工作区不能指向其他位置。")
            log_dir = store.data_dir / "logs"
            log_dir.mkdir(exist_ok=True)
            log = logging.Logger(f"agent.{account_id}", logging.DEBUG)
            trace = logging.FileHandler(log_dir / f"{account_id}.log", encoding="utf-8")
            trace.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            log.addHandler(trace)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                connected = True

                def emit(event_type: str, **data) -> None:
                    nonlocal connected
                    if connected:
                        try:
                            self.wfile.write(json_bytes({"type": event_type, **data}) + b"\n")
                            self.wfile.flush()
                        except (ConnectionError, TimeoutError):
                            # 客户端断线后仍完成并保存已接受的对话。
                            connected = False

                log.addHandler(TraceHandler(emit))
                try:
                    _, turn_usage, tools = server.agent(
                        messages, turns + 1, usage, workspace=workspace, log=log,
                        on_delta=lambda text: emit("delta", text=text),
                    )
                    store.save_turn(account_id, messages, usage, turns)
                except Exception:
                    log.exception("本轮对话失败")
                    emit("error", message="本轮对话未保存，请查看服务端日志。")
                else:
                    emit("done", turn_usage=turn_usage, session_usage=usage, tools=tools)
            finally:
                trace.close()

    def dispatch(self) -> None:
        try:
            route = self.command, self.path
            if route == ("POST", "/login"):
                self.login()
                return

            scheme, _, token = self.headers.get("Authorization", "").partition(" ")
            account_id = self.server.session_account(token) if scheme.lower() == "bearer" else None
            if account_id is None:
                raise RequestError(401, "请登录，或重新登录后再试。")

            if route == ("POST", "/logout"):
                self.server.revoke_session(token)
                self.reply(200, {})
            elif route == ("POST", "/chat"):
                self.chat(account_id)
            elif route in {("GET", "/history"), ("GET", "/usage")}:
                messages, usage, _ = self.server.store.conversation(account_id)
                if self.path == "/history":
                    self.reply(200, {"messages": messages})
                else:
                    self.reply(200, {"usage": usage})
            else:
                raise RequestError(404, "接口不存在。")
        except RequestError as exc:
            self.reply(exc.status, {"error": str(exc)})
        except (ConnectionError, TimeoutError):
            return
        except Exception:
            logging.exception("服务端请求失败")
            self.reply(500, {"error": "服务端处理请求失败。"})

    do_GET = dispatch
    do_POST = dispatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "agent_server_data")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="启动服务")
    serve.add_argument("--port", type=int, default=8765)
    add_user = commands.add_parser("add-user", help="创建登录账号")
    add_user.add_argument("username")
    args = parser.parse_args()

    if args.command == "add-user":
        password = getpass("新密码：")
        if password != getpass("确认密码："):
            parser.error("两次输入的密码不一致。")
        try:
            AccountStore(args.data_dir).add_user(args.username, password)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"账号 {args.username} 已创建。")
        return

    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL")
    if not api_key or "在这里填你的" in api_key or not model:
        parser.error("请在服务端的 .env 中配置 LLM_API_KEY 和 LLM_MODEL。")
    store = AccountStore(args.data_dir)
    with OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL"), timeout=60) as client:
        agent = partial(run_agent, client=client, model=model)
        with AgentServer(("127.0.0.1", args.port), store, agent) as server:
            print(f"Agent 服务已启动：http://127.0.0.1:{server.server_port}（模型：{model}）", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nAgent 服务已停止。")


if __name__ == "__main__":
    main()
