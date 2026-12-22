import argparse
import json

from _deepseek import run
from app.task_router import TaskRouter


def main():
    parser = argparse.ArgumentParser(description="验证 DeepSeek 原生工具选择")
    parser.add_argument("instruction", help="用引号包住完整测试指令")
    args = parser.parse_args()
    decision = TaskRouter().route_auto(args.instruction)
    print(f"请求及路由耗时：{decision.elapsed_ms / 1000:.2f} 秒")
    usage = decision.token_usage
    if usage is None:
        print("Token 用量：API 未返回")
    else:
        print(f"Token 用量：输入={usage.prompt_tokens}，"
              f"输出={usage.completion_tokens}，合计={usage.total_tokens}")
    print(f"finish_reason：{decision.finish_reason}")
    print(f"工具名称：{decision.tool_name}")
    print(f"工具参数：{json.dumps(decision.arguments, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
