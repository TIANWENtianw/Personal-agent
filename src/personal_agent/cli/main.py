import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import closing, contextmanager, suppress
from getpass import getpass
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import uvicorn
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from pydantic import ValidationError
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table
from rich.text import Text

from personal_agent.config import LOOPBACK, Settings
from personal_agent.demo import create_demo_app
from personal_agent.server.app import create_app
from personal_agent.storage.db import Database

CONSOLE = Console()
ERROR = Console(stderr=True)
HELP = (
    "/list 查看对话  /new [标题] 新建  /use ID 切换  /rename 标题 重命名\n"
    "/delete 删除  /history 历史  /usage 用量  /memories 记忆  /exit 退出"
)


def request(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    check(response)
    return response.json() if response.content else None


def check(response):
    if response.is_success:
        return
    response.read()
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    raise ValueError(
        detail if isinstance(detail, str) else f"请求失败 (HTTP {response.status_code})。"
    )


def frame_events(response):
    event, data = "message", []
    for line in response.iter_lines():
        if line.startswith("event:"):
            event = line[6:].lstrip(" ")
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line and data:
            yield event, json.loads("\n".join(data))
            event, data = "message", []


def show_usage(usage, label="累计"):
    estimated = "，含估算" if usage["estimated_calls"] else ""
    return f"{label} {usage['total']:,} Token（输入 {usage['prompt']:,} / 输出 {usage['completion']:,}{estimated}）"


def show_tool(name, detail, *, style="cyan"):
    CONSOLE.print(Panel(Text(detail[:1500]), title=Text(name), border_style=style, expand=False))


def stream_chat(client, conversation, message, interactive=True):
    base = f"/api/conversations/{conversation}"
    live = Live(console=CONSOLE, refresh_per_second=12)
    content = ""
    failed = False
    done = False

    def flush():
        nonlocal content
        if live.is_started:
            live.stop()
        elif content:
            CONSOLE.print(Markdown(content))
        content = ""

    try:
        with client.stream("POST", base + "/stream", json={"message": message}) as response:
            check(response)
            for event, data in frame_events(response):
                if event == "delta":
                    content += data["text"]
                    if CONSOLE.is_terminal:
                        if not live.is_started:
                            live.start()
                        live.update(Markdown(content), refresh=True)
                elif event == "reset":
                    content = ""
                    if live.is_started:
                        live.update(Text("模型正在重试…"), refresh=True)
                elif event == "step_end":
                    flush()
                elif event == "tool_call":
                    flush()
                    show_tool(
                        data["name"], json.dumps(data["arguments"], ensure_ascii=False, indent=2)
                    )
                elif event == "tool_result":
                    show_tool(
                        data["name"],
                        data["result"],
                        style="green" if data["status"] == "ok" else "yellow",
                    )
                elif event == "approval_required":
                    approved = interactive and Confirm.ask("确认执行此操作", default=False)
                    request(
                        client,
                        "POST",
                        base + f"/approvals/{data['approval_id']}",
                        json={"approved": approved},
                    )
                elif event == "error":
                    flush()
                    ERROR.print(Text(data["message"], style="red"))
                    failed = True
                elif event == "done":
                    flush()
                    line = show_usage(data["usage"], "本轮") + " · " + show_usage(data["total"])
                    if telemetry := data.get("telemetry"):
                        line += (
                            f" · 耗时 {telemetry['wall_ms']} ms · 工具 {telemetry['tool_ms']} ms"
                        )
                        if telemetry["cached_prompt_tokens"] > 0:
                            line += f" · 缓存命中 {telemetry['cached_prompt_tokens']:,} Token"
                    CONSOLE.print(Text(line, style="dim"))
                    done = True
    finally:
        flush()
    if not done and not failed:
        raise ValueError("对话连接中断。已完成的步骤可在历史中查看。")
    return not failed and done


def select_conversation(client, identifier):
    rows = request(client, "GET", "/api/conversations")
    matches = [row for row in rows if row["id"].startswith(identifier)]
    if len(matches) != 1:
        raise ValueError("请提供可唯一识别对话的 ID，可用 /list 查看。")
    return matches[0]["id"]


def conversation_command(client, current, line):
    command, _, argument = line.partition(" ")
    argument = argument.strip()
    base = f"/api/conversations/{current}"
    if command == "/new":
        return request(client, "POST", "/api/conversations", json={"title": argument or "新对话"})[
            "id"
        ]
    if command == "/use":
        return select_conversation(client, argument)
    if command == "/rename":
        request(client, "PATCH", base, json={"title": argument})
    elif command == "/delete" and Confirm.ask("删除当前对话", default=False):
        request(client, "DELETE", base)
        return None
    elif command == "/list":
        table = Table("ID", "对话")
        for row in request(client, "GET", "/api/conversations"):
            table.add_row(
                row["id"][:10],
                Text(row["title"], style="bold cyan" if row["id"] == current else ""),
            )
        CONSOLE.print(table)
    elif command == "/history":
        for row in request(client, "GET", base + "/messages"):
            if row["role"] in {"user", "assistant"} and row.get("content"):
                CONSOLE.print(Text("你" if row["role"] == "user" else "助手", style="cyan"))
                CONSOLE.print(
                    Markdown(row["content"]) if row["role"] == "assistant" else Text(row["content"])
                )
    elif command == "/usage":
        usage = request(
            client, "GET", "/api/usage", params={"conversation": current} if current else {}
        )
        CONSOLE.print(show_usage(usage["total"]))
    elif command == "/memories":
        table = Table("键", "记忆")
        for row in request(client, "GET", "/api/memories"):
            table.add_row(Text(row["key"]), Text(row["value"]))
        CONSOLE.print(table)
    elif command == "/help":
        CONSOLE.print(HELP)
    elif command not in {"/delete", "/rename"}:
        ERROR.print("未知命令。输入 /help 查看命令。")
    return current


@contextmanager
def connection(args, settings):
    host = settings.host if settings.host in LOOPBACK else "127.0.0.1"
    host = f"[{host}]" if ":" in host else host
    url = args.server or f"http://{host}:{settings.port}"
    with httpx.Client(
        base_url=url, timeout=httpx.Timeout(35, connect=3), trust_env=False
    ) as client:
        process = None
        try:
            try:
                status = request(client, "GET", "/api/status")
            except httpx.ConnectError:
                if args.server or settings.auth_mode != "local":
                    raise ValueError(f"无法连接 {url}，请检查服务地址和运行状态。") from None
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "personal_agent.cli.main",
                        "serve",
                        "--host",
                        settings.host,
                        "--port",
                        str(settings.port),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                with closing(httpx.Client(base_url=url, timeout=0.6, trust_env=False)) as probe:
                    for _ in range(40):
                        if process.poll() is not None:
                            break
                        try:
                            status = request(probe, "GET", "/api/status")
                            break
                        except httpx.TransportError:
                            time.sleep(0.15)
                    else:
                        raise ValueError("本地服务启动超时。")
                if process.poll() is not None:
                    raise ValueError("本地服务启动失败，可运行 personal-agent serve 查看详细信息。")
            if not status["authenticated"]:
                username = args.username or input("用户名：")
                password = getpass("密码：")
                request(
                    client,
                    "POST",
                    "/api/auth/login",
                    json={"username": username, "password": password},
                )
            yield client, status
        finally:
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def chat(args, settings):
    with connection(args, settings) as (client, status):
        current = select_conversation(client, args.conversation) if args.conversation else None
        if args.message is not None:
            if current is None:
                current = request(
                    client,
                    "POST",
                    "/api/conversations",
                    json={
                        "title": args.message.splitlines()[0][:72]
                        if args.message.strip()
                        else "新对话"
                    },
                )["id"]
            return 0 if stream_chat(client, current, args.message, interactive=False) else 1

        CONSOLE.print(Text(f"Personal Agent  ·  {status['model']}", style="bold cyan"))
        CONSOLE.print("Enter 换行，Esc 后按 Enter 发送。/help 查看命令。")
        session = (
            PromptSession(multiline=True, history=InMemoryHistory()) if sys.stdin.isatty() else None
        )
        while True:
            try:
                line = (session.prompt("› ") if session else input("> ")).strip()
                if line in {"/exit", "/quit"}:
                    return 0
                if not line:
                    continue
                if line.startswith("/"):
                    current = conversation_command(client, current, line)
                    continue
                if not current:
                    current = request(
                        client,
                        "POST",
                        "/api/conversations",
                        json={"title": line.splitlines()[0][:72]},
                    )["id"]
                stream_chat(client, current, line, interactive=sys.stdin.isatty())
            except EOFError:
                return 0
            except KeyboardInterrupt:
                CONSOLE.print("\n已取消。")
            except (ValueError, httpx.HTTPError) as exc:
                ERROR.print(Text(str(exc), style="red"))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="personal-agent")
    groups = parser.add_subparsers(dest="command", required=True)
    serve = groups.add_parser("serve", help="启动 Web UI 和 API")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    demo = groups.add_parser("demo", help="运行无需模型密钥的本地演示")
    demo.add_argument("--port", type=int, default=8766)
    terminal = groups.add_parser("chat", help="使用终端对话")
    terminal.add_argument("--server", help="服务端 URL")
    terminal.add_argument("--conversation", help="继续已有对话（可用 ID 前缀）")
    terminal.add_argument("--username")
    terminal.add_argument("--message", "-m", help="单次提问")
    user = groups.add_parser("user", help="管理多账号模式的用户")
    actions = user.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="创建用户")
    add.add_argument("username")
    actions.add_parser("list", help="列出用户")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            with TemporaryDirectory(prefix="personal-agent-demo-") as data_dir:
                app = create_demo_app(Path(data_dir), args.port)
                uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1, proxy_headers=False)
            return 0
        settings = Settings.load(
            **{
                name: value
                for name in ("host", "port")
                if (value := getattr(args, name, None)) is not None
            }
        )
        if args.command == "serve":
            if (
                settings.auth_mode == "local"
                and settings.host not in LOOPBACK
                and not settings.local_container
            ):
                raise ValueError("本地模式仅能绑定环回地址；自托管请使用 AUTH_MODE=multi。")
            uvicorn.run(
                create_app(settings),
                host=settings.host,
                port=settings.port,
                workers=1,
                proxy_headers=settings.auth_mode == "multi",
            )
        elif args.command == "user":
            db = Database(settings.data_dir)
            if args.action == "list":
                for username in db.users():
                    CONSOLE.print(Text(username))
            else:
                password = getpass("密码：")
                if password != getpass("确认密码："):
                    raise ValueError("两次输入的密码不同。")
                db.add_user(args.username, password)
                CONSOLE.print(Text(f"已创建用户 {args.username}。"))
        else:
            return chat(args, settings)
    except (ValidationError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        if isinstance(exc, ValidationError):
            for error in exc.errors(include_input=False):
                field = ".".join(str(part).upper() for part in error["loc"])
                ERROR.print(Text(f"{field or '配置'} {error['msg']}", style="red"))
        else:
            ERROR.print(Text(str(exc), style="red"))
        return 1
    return 0


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        sys.exit(main())
