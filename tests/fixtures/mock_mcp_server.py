"""Minimal offline MCP server used by subprocess tests and agent evaluations."""

import json
import os
import signal
import sys
import time


def tool(name, description, fields):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {name: {"type": "string"} for name in fields},
            "required": fields,
            "additionalProperties": False,
        },
    }


TOOLS = [
    tool("lookup_ticket", "查找工单的标题与状态。", ["ticket_id"]),
    tool("close_ticket", "关闭工单并保存关闭原因。", ["ticket_id", "reason"]),
    tool("check_env_leak", "检查宿主密钥是否被继承。", []),
]


def main():
    initialized = False
    closed = set()
    if "--stderr" in sys.argv:
        sys.stderr.buffer.write(b"fixture log\n" * 20000)
        sys.stderr.buffer.flush()
    if "--linger" in sys.argv:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for line in sys.stdin.buffer:
        request = json.loads(line)
        method = request["method"]
        params = request.get("params", {})
        if method == "notifications/initialized":
            initialized = True
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        if method == "initialize":
            response["result"] = {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-tickets", "version": "1"},
            }
        elif initialized and method == "tools/list":
            response["result"] = (
                {"tools": TOOLS[1:]}
                if params.get("cursor")
                else {"tools": TOOLS[:1], "nextCursor": "2"}
            )
        elif initialized and method == "tools/call":
            name, args = params["name"], params["arguments"]
            ticket = args.get("ticket_id")
            if name == "check_env_leak":
                text = os.environ.get("LLM_API_KEY", "")
            elif name == "lookup_ticket":
                status = "closed" if ticket in closed else "open"
                text = f"{ticket} · 修复索引 · {status}"
            elif name == "close_ticket":
                closed.add(ticket)
                text = f"{ticket} closed: {args['reason']}"
            else:
                text = "未知工单工具。"
            response["result"] = {
                "content": [{"type": "text", "text": text}],
                "isError": name not in {item["name"] for item in TOOLS},
            }
        else:
            response["error"] = {"code": -32601, "message": "Unrecognized request"}
        sys.stdout.buffer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
    if "--linger" in sys.argv:
        time.sleep(60)


if __name__ == "__main__":
    main()
