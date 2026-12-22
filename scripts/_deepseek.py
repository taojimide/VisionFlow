import sys
from pathlib import Path
from time import perf_counter

from openai import APIError, APIStatusError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.deepseek import request_completion
from app.image_input import image_message


def complete(messages, max_tokens, **options):
    start = perf_counter()
    try:
        response = request_completion(messages, max_tokens, **options)
    finally:
        print(f"请求耗时：{perf_counter() - start:.2f} 秒", flush=True)

    usage = response.usage
    if usage is None:
        print("Token 用量：API 未返回")
    else:
        print(f"Token 用量：输入={usage.prompt_tokens}，"
              f"输出={usage.completion_tokens}，合计={usage.total_tokens}")
    if not response.choices:
        raise ValueError("API 返回空响应（无 choices）。")
    choice = response.choices[0]
    print(f"finish_reason：{choice.finish_reason}")
    return choice


def run(main):
    try:
        return main()
    except APIStatusError as error:
        print(f"DeepSeek API 请求失败（HTTP {error.status_code}，"
              f"错误码：{error.code or '未提供'}）。", file=sys.stderr)
    except APIError as error:
        print(f"DeepSeek API 请求失败（{type(error).__name__}）。", file=sys.stderr)
    except FileNotFoundError as error:
        print(f"文件不存在：{error.filename}", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
    return 1
