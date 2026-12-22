import json
from time import perf_counter

from app.deepseek import request_completion
from app.schemas.routing import AnalyzeImage, DetectObjects, InspectScene, RouteDecision, TokenUsage

TOOLS = {
    "detect_objects": ("仅进行目标检测和数量统计，不涉及语义分析", DetectObjects),
    "analyze_image": ("仅进行图像语义理解，不要求目标检测或计数", AnalyzeImage),
    "inspect_scene": ("同时涉及目标检测、计数与语义分析时使用。负责完整的联合巡检任务", InspectScene),
}

SYSTEM_PROMPT = (
    "根据用户需求选择最合适的一个工具。"
    "每次最多调用一个工具。"
    "如果同时涉及目标检测或计数与语义分析，"
    "必须选择 inspect_scene，不得拆分为多个工具。"
    "无需视觉分析时直接回答。"
    "检测阈值未指定时用 0.25。"
)


def validate_arguments(tool_name, arguments):
    if tool_name not in TOOLS:
        raise ValueError(f"非法工具名称：{tool_name!r}")
    return TOOLS[tool_name][1].model_validate(arguments).model_dump()


class TaskRouter:
    def route_explicit(self, instruction: str, tool_name: str, arguments: dict) -> RouteDecision:
        start = perf_counter()
        validated = validate_arguments(tool_name, arguments)
        return RouteDecision(
            tool_name=tool_name, arguments=validated, instruction=instruction,
            source="explicit", elapsed_ms=(perf_counter() - start) * 1000,
        )

    def route_auto(self, instruction: str) -> RouteDecision:
        start = perf_counter()
        # API 工具定义和本地验证共用参数模型。
        tools = [
            {"type": "function", "function": {
                "name": name, "description": description, "parameters": schema.model_json_schema(),
            }}
            for name, (description, schema) in TOOLS.items()
        ]
        response = request_completion([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ], 512, tools=tools, tool_choice="auto")
        if not response.choices:
            raise ValueError("API 返回空响应（无 choices）。")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ValueError("工具调用响应已截断。")
        calls = choice.message.tool_calls or []
        if not calls:
            raise ValueError(f"模型未调用工具。模型回答：{choice.message.content or '（空）'}")
        if len(calls) != 1:
            raise ValueError(f"预期单个工具调用，实际收到 {len(calls)} 个。")
        call = calls[0]
        if call.type != "function" or call.function.name not in TOOLS:
            raise ValueError("非法工具名称或工具类型。")
        try:
            arguments = json.loads(call.function.arguments)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"工具参数 JSON 非法：{error}") from error
        validated = validate_arguments(call.function.name, arguments)
        usage = response.usage
        return RouteDecision(
            tool_name=call.function.name, arguments=validated, instruction=instruction,
            source="function_calling", elapsed_ms=(perf_counter() - start) * 1000,
            token_usage=TokenUsage.model_validate(usage, from_attributes=True) if usage else None,
            finish_reason=choice.finish_reason,
        )
