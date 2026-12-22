import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]


def request_completion(messages, max_tokens, **options):
    load_dotenv(ROOT / ".env")
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError("请在项目根目录的 .env 或环境变量中设置 DEEPSEEK_API_KEY。")
    # 单次请求，关闭思考模式与 SDK 自动重试。
    with OpenAI(api_key=key, base_url="https://api.deepseek.com",
                timeout=60.0, max_retries=0) as client:
        return client.chat.completions.create(
            model="deepseek-flash", messages=messages, max_tokens=max_tokens,
            extra_body={"thinking": {"type": "disabled"}}, **options,
        )
