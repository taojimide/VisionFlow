import argparse
import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from _deepseek import complete, image_message, run


class SceneReport(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    scene_description: str
    object_counts: dict[str, Annotated[int, Field(ge=0)]]
    limitations: list[str]


PROMPT = """分析道路图片，只输出一个 JSON 对象，包含以下三个字段。
scene_description 是场景描述字符串。
object_counts 是清晰可见的物体类别到非负整数数量的映射。
limitations 是遮挡或无法确认之处的字符串列表，无局限时返回空列表。
以下仅为 JSON 格式示例，实际内容请根据图片填写：
{"scene_description":"一辆车停在道路旁","object_counts":{"汽车":1},"limitations":["车牌不可辨"]}"""


def main():
    parser = argparse.ArgumentParser(description="验证道路图片的 JSON 结构化输出")
    parser.add_argument("image", type=Path, help="本地道路 JPEG 或 PNG 图片")
    args = parser.parse_args()

    choice = complete([image_message(args.image, PROMPT)], 2048,
                      response_format={"type": "json_object"})
    raw = choice.message.content
    print(f"原始模型响应：\n{raw if raw and raw.strip() else repr(raw)}")
    if choice.finish_reason == "length":
        raise ValueError("JSON 输出已截断。")
    if not raw or not raw.strip():
        raise ValueError("模型返回空 JSON 响应。")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"模型输出不是合法 JSON：{error}") from error

    # 严格模式拒绝把字符串、布尔值和浮点数转换为计数。
    report = SceneReport.model_validate(payload)
    print(f"校验后的结构化数据：\n{report.model_dump_json(indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
