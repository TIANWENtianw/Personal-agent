import asyncio
import ipaddress
import logging
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlsplit

import httpx
from anyio import to_thread
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool

from personal_agent.config import LOOPBACK, Settings
from personal_agent.core.llm import LLM
from personal_agent.core.runtime import Agent
from personal_agent.memory.store import MemoryStore
from personal_agent.storage.db import Database, dump
from personal_agent.tools.mcp_client import MCPManager

STATIC = Path(__file__).with_name("static")
COOKIE = "personal_agent_session"
LOG = logging.getLogger(__name__)


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class Title(BaseModel):
    title: str = Field(default="新对话", min_length=1, max_length=120)


class Prompt(BaseModel):
    message: str = Field(min_length=1, max_length=12000)


class Decision(BaseModel):
    approved: StrictBool


class Memory(BaseModel):
    key: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=500)


def is_loopback(value: str) -> bool:
    if value in LOOPBACK:
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def origin_tuple(value: str):
    try:
        url = urlsplit(value)
        if url.scheme in {"http", "https"} and url.hostname and url.username is None:
            return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)
    except ValueError:
        pass
    return None


def filesystem_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(404, "找不到工作区文件或目录。")
    if isinstance(exc, FileExistsError):
        return HTTPException(409, "该路径已存在。")
    if isinstance(exc, (ValueError, NotADirectoryError, IsADirectoryError)):
        return HTTPException(400, str(exc) if isinstance(exc, ValueError) else "文件路径类型有误。")
    return HTTPException(400, "无法访问指定的工作区路径。")


def create_app(
    settings: Settings | None = None,
    *,
    llm_transport=None,
    mcp_http_transport=None,
    demo_examples: tuple[dict[str, str], ...] = (),
) -> FastAPI:
    settings = settings or Settings.load()
    db = Database(settings.data_dir)
    local_id = db.local_account() if settings.auth_mode == "local" else None
    active: dict[str, asyncio.Task] = {}
    failures: dict[str, tuple[float, int]] = {}

    @asynccontextmanager
    async def lifespan(app):
        mcp = MCPManager(settings, http_transport=mcp_http_transport)
        app.state.mcp = mcp
        try:
            await mcp.start()
            async with httpx.AsyncClient(
                transport=llm_transport, timeout=settings.llm_timeout, follow_redirects=False
            ) as client:
                agent = Agent(settings, db, LLM(settings, client), mcp=mcp)
                app.state.agent = agent
                try:
                    yield
                finally:
                    tasks = list(active.values())
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    agent.close()
        finally:
            await mcp.close()

    app = FastAPI(
        title="Personal Agent", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.db = db
    app.state.settings = settings

    @app.middleware("http")
    async def guards(request: Request, call_next):
        if local_id:
            host = origin_tuple(str(request.url))
            peer = request.client.host if request.client else ""
            if (
                not host
                or host[1] not in LOOPBACK
                or (not settings.local_container and not is_loopback(peer))
            ):
                return JSONResponse({"detail": "本地模式仅接受环回访问。"}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            expected = origin_tuple(settings.public_origin or str(request.url))
            if request.headers.get("sec-fetch-site") == "cross-site" or (
                origin is not None and (expected is None or origin_tuple(origin) != expected)
            ):
                return JSONResponse({"detail": "请求来源与站点地址不一致。"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    def token_from(request: Request) -> str:
        authorization = request.headers.get("Authorization", "")
        if authorization.lower().startswith("bearer "):
            return authorization[7:]
        return request.cookies.get(COOKIE, "")

    def owner(request: Request) -> str:
        token = token_from(request)
        account = local_id or (db.session_account(token) if 0 < len(token) <= 256 else None)
        if not account:
            raise HTTPException(401, "请先登录。")
        return account

    Owner = Annotated[str, Depends(owner)]

    def find(account: str, conversation: str) -> dict:
        record = db.conversation(account, conversation)
        if not record:
            raise HTTPException(404, "对话不存在。")
        return {key: record[key] for key in ("id", "title", "created_at", "updated_at")}

    def cleaned(value: str) -> str:
        result = value.strip()
        if not result:
            raise HTTPException(422, "内容不能为空。")
        return result

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/api/status")
    def status(request: Request):
        signed_in = bool(local_id or db.session_account(token_from(request)))
        result = {
            "auth_mode": settings.auth_mode,
            "authenticated": signed_in,
            "model": settings.llm_model,
            "workspace_max_bytes": settings.workspace_max_bytes,
        }
        if demo_examples:
            result["demo_examples"] = demo_examples
        return result

    @app.get("/api/mcp/servers")
    def mcp_servers(request: Request, account: Owner):
        return {"servers": request.app.state.mcp.status()}

    @app.post("/api/auth/login")
    async def login(body: Login, response: Response, request: Request):
        if local_id:
            return {"authenticated": True}
        current = time.monotonic()
        peer = request.client.host if request.client else "unknown"
        if len(failures) >= 1024:
            for key in list(failures):
                if failures[key][0] <= current:
                    failures.pop(key, None)
            if len(failures) >= 1024 and peer not in failures:
                raise HTTPException(429, "登录请求过多，请稍后重试。")
        until, count = failures.get(peer, (0, 0))
        if until <= current:
            until, count = current + 60, 0
        if count >= 12:
            raise HTTPException(429, "登录尝试过多，请稍后重试。")
        failures[peer] = (until, count + 1)
        account = await to_thread.run_sync(db.authenticate, body.username, body.password)
        if not account:
            raise HTTPException(401, "用户名或密码错误。")
        failures.pop(peer, None)
        token = db.new_session(account, settings.session_hours)
        response.set_cookie(
            COOKIE,
            token,
            max_age=settings.session_hours * 3600,
            httponly=True,
            secure=settings.cookie_secure,
            samesite="strict",
        )
        return {"authenticated": True}

    @app.post("/api/auth/logout", status_code=204)
    def logout(request: Request):
        token = token_from(request)
        if 0 < len(token) <= 256:
            db.revoke_session(token)
        response = Response(status_code=204)
        response.delete_cookie(
            COOKIE, httponly=True, secure=settings.cookie_secure, samesite="strict"
        )
        return response

    @app.get("/api/conversations")
    def list_conversations(account: Owner):
        return db.conversations(account)

    @app.post("/api/conversations", status_code=201)
    def create_conversation(body: Title, account: Owner):
        record = db.new_conversation(account, cleaned(body.title))
        return find(account, record["id"])

    @app.patch("/api/conversations/{conversation}")
    def rename_conversation(conversation: str, body: Title, account: Owner):
        if not db.rename(account, conversation, cleaned(body.title)):
            raise HTTPException(404, "对话不存在。")
        return find(account, conversation)

    @app.delete("/api/conversations/{conversation}", status_code=204)
    async def delete_conversation(conversation: str, account: Owner):
        find(account, conversation)
        if conversation in active:
            raise HTTPException(409, "请等对话运行结束再删除。")
        db.delete(account, conversation)
        return Response(status_code=204)

    @app.get("/api/conversations/{conversation}/messages")
    def messages(conversation: str, account: Owner):
        find(account, conversation)
        return [{"id": key, **message} for key, message in db.messages(conversation)]

    @app.post("/api/conversations/{conversation}/stream")
    async def stream(conversation: str, body: Prompt, account: Owner, request: Request):
        find(account, conversation)
        prompt = cleaned(body.message)
        if conversation in active:
            raise HTTPException(409, "当前对话已有运行中的请求。")

        agent: Agent = request.app.state.agent
        queue: asyncio.Queue = asyncio.Queue(maxsize=128)

        async def emit(event: str, **data):
            await queue.put((event, data))

        async def produce():
            try:
                await agent.run(account, conversation, prompt, emit)
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception("Agent run failed in conversation %s", conversation)
                await emit("error", message="对话处理失败，请查看服务端日志。")
            await queue.put(None)

        task = asyncio.create_task(produce())
        active[conversation] = task
        task.add_done_callback(lambda unused: active.pop(conversation, None))

        async def frames():
            try:
                yield "event: start\ndata: {}\n\n"
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), 12)
                    except TimeoutError:
                        yield ": heartbeat\n\n"
                        continue
                    if item is None:
                        break
                    event, data = item
                    yield f"event: {event}\ndata: {dump(data)}\n\n"
            finally:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store, no-transform"},
        )

    @app.post("/api/conversations/{conversation}/approvals/{approval}", status_code=204)
    async def approval_decision(
        conversation: str, approval: str, body: Decision, account: Owner, request: Request
    ):
        find(account, conversation)
        if not request.app.state.agent.approvals.resolve(
            account, conversation, approval, body.approved
        ):
            raise HTTPException(404, "审批已结束或不存在。")
        return Response(status_code=204)

    @app.get("/api/files")
    def files(request: Request, account: Owner, directory: str = ""):
        try:
            return request.app.state.agent.workspace(account).entries(directory)
        except (OSError, ValueError) as exc:
            raise filesystem_error(exc) from exc

    @app.post("/api/files", status_code=201)
    async def upload(path: str, request: Request, account: Owner):
        workspace = request.app.state.agent.workspace(account)
        try:
            filename = workspace.path(path).relative_to(workspace.root).as_posix()
            content = bytearray()
            async for chunk in request.stream():
                if len(content) + len(chunk) > settings.workspace_max_bytes:
                    raise HTTPException(413, "上传文件超过工作区大小限制。")
                content.extend(chunk)
            await to_thread.run_sync(
                lambda: workspace.write_bytes(filename, content, overwrite=False)
            )
            return {"path": filename, "size": len(content)}
        except (OSError, ValueError) as exc:
            raise filesystem_error(exc) from exc

    @app.get("/api/files/download")
    def download(path: str, request: Request, account: Owner):
        workspace = request.app.state.agent.workspace(account)
        try:
            filename = workspace.path(path).name
            content = workspace.read_bytes(path)
        except (OSError, ValueError) as exc:
            raise filesystem_error(exc) from exc
        return Response(
            content,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
        )

    @app.get("/api/memories")
    def memories(account: Owner, query: str = ""):
        return MemoryStore(db, account, settings=settings).recall(query, limit=100)

    @app.put("/api/memories")
    def save_memory(body: Memory, account: Owner):
        try:
            return {"message": MemoryStore(db, account).remember(body.key, body.value)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/api/memories", status_code=204)
    def delete_memory(key: str, account: Owner):
        if not MemoryStore(db, account).forget(key):
            raise HTTPException(404, "记忆不存在。")
        return Response(status_code=204)

    @app.get("/api/usage")
    def usage(account: Owner, conversation: str | None = None):
        if conversation:
            find(account, conversation)
        return {
            "total": db.usage(account),
            "conversation": db.usage(account, conversation) if conversation else None,
        }

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
