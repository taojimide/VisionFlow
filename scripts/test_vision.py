import argparse
from pathlib import Path

from _deepseek import complete, image_message, run


def main():
    parser = argparse.ArgumentParser(description="验证 DeepSeek 图像理解")
    parser.add_argument("image", type=Path, help="本地 JPEG 或 PNG 图片")
    parser.add_argument("instruction", help="图像分析指令")
    args = parser.parse_args()

    choice = complete([image_message(args.image, args.instruction)], 1024)
    answer = choice.message.content
    if not answer or not answer.strip():
        raise ValueError("模型没有返回可显示的回答。")
    print(f"模型回答：\n{answer}")
    if choice.finish_reason == "length":
        raise ValueError("回答已截断。")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
