"""第 4 课终端客户端：登录、实时对话与账号历史。"""

import argparse
import json
from contextlib import contextmanager
from getpass import getpass
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit


class ClientError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class AgentClient:
    def __init__(self, server_url: str):
        address = urlsplit(server_url)
        if (
            address.scheme not in {"http", "https"}
            or not address.hostname or address.username is not None
            or address.path not in {"", "/"} or address.query or address.fragment
        ):
            raise ValueError("请输入服务端地址，例如 http://127.0.0.1:8765。")
        if address.scheme == "http" and address.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("连接远程服务时请使用 HTTPS。")
        self.connection_type = HTTPSConnection if address.scheme == "https" else HTTPConnection
        self.host, self.port = address.hostname, address.port

    @contextmanager
    def request(self, method: str, path: str, *, token: str = "", payload: dict | None = None):
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        connection = self.connection_type(self.host, self.port, timeout=180)
        try:
            connection.request(method, path, body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    message = f"服务端返回 HTTP {response.status}。"
                    if response.headers.get_content_type() == "application/json":
                        message = json.load(response).get("error", message)
                    raise ClientError(message, response.status)
                yield response
        except (OSError, HTTPException) as exc:
            raise ClientError(f"与 Agent 服务的连接中断：{exc}") from exc
        except (ValueError, KeyError) as exc:
            raise ClientError("服务端响应格式有误。") from exc
        finally:
            connection.close()

    def json_request(self, method: str, path: str, **kwargs) -> dict:
        with self.request(method, path, **kwargs) as response:
            return json.load(response)

    def chat(self, token: str, message: str) -> None:
        printing = False
        try:
            with self.request("POST", "/chat", token=token, payload={"message": message}) as stream:
                for line in stream:
                    event = json.loads(line)
                    event_type = event["type"]
                    if event_type == "delta":
                        if not printing:
                            print("\nAgent：", end="", flush=True)
                            printing = True
                        print(event["text"], end="", flush=True)
                        continue

                    if printing:
                        print()
                        printing = False
                    if event_type == "trace":
                        print(event["text"], flush=True)
                    elif event_type == "done":
                        print_turn_summary(event["turn_usage"], event["session_usage"], event["tools"])
                        return
                    elif event_type == "error":
                        raise ClientError(event["message"])
            raise ClientError("回复连接提前结束，可用 /history 查看已保存的对话。")
        finally:
            if printing:
                print()


def print_turn_summary(turn_usage: dict, session_usage: dict, called_tools: list[str]) -> None:
    print("\n" + "-" * 68)
    if called_tools:
        print(f"🔧 本轮调用工具（共 {len(called_tools)} 次）：")
        for i, item in enumerate(called_tools, start=1):
            print(f"   {i}. {item}")
    else:
        print("🔧 本轮调用工具：无")
    print(
        f"📊 本轮 Token：输入 {turn_usage['prompt']} | "
        f"输出 {turn_usage['completion']} | 合计 {turn_usage['total']}"
    )
    print(
        f"📈 累计 Token：输入 {session_usage['prompt']} | "
        f"输出 {session_usage['completion']} | 合计 {session_usage['total']}"
    )
    print("-" * 68)


def chat_session(client: AgentClient, token: str) -> bool:
    """返回 True 时回到登录界面。"""
    try:
        while True:
            message = input("\n你：").strip()
            command = message.lower()
            if not message:
                continue
            if command in {"exit", "quit", "q"}:
                return False
            if command == "/logout":
                return True

            try:
                if command == "/history":
                    messages = client.json_request("GET", "/history", token=token)["messages"]
                    print(f"\n--- 当前账号的历史（共 {len(messages)} 条） ---")
                    for index, item in enumerate(messages):
                        content = item.get("content") or item.get("tool_calls") or ""
                        print(f"  [{index}] {item['role']}: {content}")
                elif command == "/usage":
                    usage = client.json_request("GET", "/usage", token=token)["usage"]
                    print(
                        f"\n📊 当前账号累计统计：调用大模型 {usage['calls']} 次 | "
                        f"输入 Token={usage['prompt']} | 输出 Token={usage['completion']} | "
                        f"合计={usage['total']}"
                    )
                else:
                    client.chat(token, message)
            except ClientError as exc:
                print(f"⚠️ {exc}")
                if exc.status == 401:
                    return True
    finally:
        try:
            client.json_request("POST", "/logout", token=token)
        except ClientError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8765", help="Agent 服务端地址")
    args = parser.parse_args()
    try:
        client = AgentClient(args.server)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        while True:
            username = input("用户名（留空退出）：").strip()
            if not username:
                break
            try:
                result = client.json_request(
                    "POST", "/login", payload={"username": username, "password": getpass("密码：")}
                )
            except ClientError as exc:
                print(f"⚠️ {exc}")
                continue
            print(f"已登录 {username}。命令：/history | /usage | /logout | exit")
            if not chat_session(client, result["token"]):
                break
    except (EOFError, KeyboardInterrupt):
        print()
    print("再见！")


if __name__ == "__main__":
    main()
