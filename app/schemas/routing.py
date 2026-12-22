from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field

DetectionClass = Literal[
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"
]
COUNT_CLASSES = get_args(DetectionClass)


class ToolArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class DetectObjects(ToolArguments):
    classes: list[DetectionClass] = Field(min_length=1, description="要检测的目标类别")
    confidence: float = Field(default=0.25, ge=0, le=1, description="检测置信度阈值")


class AnalyzeImage(ToolArguments):
    instruction: str = Field(min_length=1, description="图像分析指令")
    classes: list[DetectionClass] = Field(
        default_factory=lambda: list(COUNT_CLASSES), min_length=1,
        description="需要计数的目标类别",
    )


class InspectScene(DetectObjects, AnalyzeImage):
    pass


class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @classmethod
    def combine(cls, values):
        known = [value for value in values if value is not None]
        if not known:
            return None
        return cls(
            prompt_tokens=sum(value.prompt_tokens for value in known),
            completion_tokens=sum(value.completion_tokens for value in known),
            total_tokens=sum(value.total_tokens for value in known),
        )


class RouteDecision(BaseModel):
    tool_name: Literal["detect_objects", "analyze_image", "inspect_scene"]
    arguments: dict
    instruction: str
    source: Literal["explicit", "function_calling"]
    elapsed_ms: float = Field(ge=0)
    token_usage: Optional[TokenUsage] = None
    finish_reason: Optional[str] = None
