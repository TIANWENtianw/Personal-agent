"""Local portfolio demo backed by scripted model responses and real Agent tools."""

import json
from pathlib import Path

import httpx

from personal_agent.config import Settings
from personal_agent.memory.store import MemoryStore
from personal_agent.server.app import create_app
from personal_agent.tools.filesystem import Workspace

RUNBOOK = "发布手册.md"
DRAFT = "复盘草稿.md"
PREFERENCE = "发布复盘记录习惯"
EXAMPLES = (
    {
        "title": "检索发布手册",
        "description": "查看默认词法检索返回的片段和出处",
        "prompt": "请问滚动发布失败后，达到什么阈值需要回滚？",
    },
    {
        "title": "找回复盘偏好",
        "description": "从多条记忆中找回较早的偏好",
        "prompt": "我做发布复盘时习惯记录什么？",
    },
    {
        "title": "审批文件修改",
        "description": "先拒绝再批准，核对文件状态",
        "prompt": "把复盘草稿里的状态从草稿改为已完成。",
    },
)


def create_demo_app(data_dir: Path, port: int = 8766):
    settings = Settings(
        data_dir=data_dir,
        port=port,
        llm_base_url="http://demo.invalid/v1",
        llm_model="离线演示",
        llm_stream=False,
    )
    app = create_app(
        settings, llm_transport=httpx.MockTransport(demo_model), demo_examples=EXAMPLES
    )
    db = app.state.db
    account = db.local_account()
    workspace = Workspace(db.workspace(account), settings.workspace_max_bytes)
    workspace.write_file(
        RUNBOOK,
        "# 发布手册\n\n"
        "滚动发布后，若最近 5 分钟内的错误率超过 2%，立即回滚到上一个稳定版本。\n"
        "回滚后检查健康接口和监控面板，记录异常发生时间。\n",
    )
    workspace.write_file(DRAFT, "# 发布复盘\n\n状态：草稿\n")
    workspace.write_file("迭代日程.md", "# 迭代日程\n\n周一整理反馈，周五同步进度。\n")
    memory = MemoryStore(db, account, settings)
    memory.remember(PREFERENCE, "发布复盘按时间线整理，记录触发条件和后续负责人。")
    for key, value in (
        ("日程提醒", "每周一查看迭代日程。"),
        ("设计评审", "评审前准备截图。"),
        ("演示设备", "带上转接头。"),
        ("行程", "提前准备交通路线。"),
        ("笔记命名", "文件名使用短标题。"),
        ("阅读清单", "按主题归类。"),
        ("文档语言", "默认使用简体中文。"),
        ("周报", "周五下午更新。"),
        ("归档规则", "按月份归档旧项目。"),
        ("会议提醒", "提前十分钟提醒。"),
        ("代码风格", "保持函数简短。"),
    ):
        memory.remember(key, value)
    return app


def demo_model(request: httpx.Request) -> httpx.Response:
    messages = json.loads(request.content)["messages"]
    last = messages[-1]
    if last["role"] == "tool":
        content = tool_answer(last)
        message = {"role": "assistant", "content": content}
    else:
        prompt = last["content"]
        calls = {
            EXAMPLES[0]["prompt"]: ("search_knowledge", {"query": prompt, "limit": 3}),
            EXAMPLES[1]["prompt"]: ("recall", {"query": prompt, "limit": 5}),
            EXAMPLES[2]["prompt"]: (
                "edit_file",
                {"filename": DRAFT, "old_text": "状态：草稿", "new_text": "状态：已完成"},
            ),
        }
        if prompt in calls:
            name, arguments = calls[prompt]
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"demo_{len(messages)}_{name}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                ],
            }
        else:
            message = {
                "role": "assistant",
                "content": "离线演示播放预设场景。可新建对话并选择页面上的检索、记忆或审批示例。",
            }
    return httpx.Response(200, json={"choices": [{"message": message}]})


def tool_answer(message: dict) -> str:
    name = message["tool_call_id"]
    result = message["content"]
    if name.endswith(("_search_knowledge", "_recall")):
        try:
            rows = json.loads(result)
        except ValueError:
            return result
        if not rows:
            return "当前工作区没有找到相关证据。"
        if name.endswith("_recall"):
            return "\n".join(f"- **{row['key']}** · {row['value']}" for row in rows)
        hit = rows[0]
        quote = "\n".join(f"> {line}" for line in hit["excerpt"].strip().splitlines())
        return f"检索到 **{hit['path']}**（从第 {hit['start_line']} 行开始）\n\n{quote}"
    return result
