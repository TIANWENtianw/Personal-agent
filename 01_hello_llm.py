"""
第 1 课：用 Python 连上大模型（最简单的对话）

学习目标：
1. 从 .env 文件安全地读取 API Key，不把密码写死在代码里。
2. 理解发给大模型的 messages 列表：system（人设）、user（你的话）。
3. 跑通第一次 API 调用，看到模型的回复。
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 读取当前目录下的 .env 文件
load_dotenv()

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL")

# 做一个新手友好检查：如果还没配置 .env，给出清晰提示
if not api_key or "在这里填你的" in api_key:
    print("❌ 请先复制 .env.example 为 .env，并在 .env 中填好你的 LLM_API_KEY！")
    raise SystemExit(1)

# 2. 创建大模型客户端（兼容 DeepSeek / OpenAI / Gemini / 通义千问等）
client = OpenAI(api_key=api_key, base_url=base_url)

# 3. 准备要发送的对话历史（messages）
messages = [
    {"role": "system", "content": "你是一个耐心的编程老师，擅长用通俗易懂的比喻讲技术。"},
    {"role": "user", "content": "请用三句话向零基础新手解释：什么是 AI Agent？"},
]

print(f"正在调用模型：{model} ...\n")

# 4. 发送请求给大模型
response = client.chat.completions.create(
    model=model,
    messages=messages,
)

# 5. 取出并打印大模型的回复
reply = response.choices[0].message.content
print("大模型回复：")
print(reply)
