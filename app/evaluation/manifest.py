from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.routing import DetectionClass

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Count = Annotated[int, Field(ge=0)]
Tool = Literal["detect_objects", "analyze_image", "inspect_scene"]
Mode = Literal["cv-only", "vlm-only", "hybrid"]


class ManifestModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Sample(ManifestModel):
    id: NonEmpty
    image: NonEmpty
    instruction: NonEmpty
    classes: list[DetectionClass] = Field(min_length=1)
    ground_truth: dict[DetectionClass, Count]

    @model_validator(mode="after")
    def check_truth(self):
        if len(set(self.classes)) != len(self.classes) or set(self.classes) != set(self.ground_truth):
            raise ValueError("classes 必须唯一，ground_truth 必须为每个指定类别提供计数（包括零）。")
        return self


class RouteCase(ManifestModel):
    id: NonEmpty
    instruction: NonEmpty
    expected_tool: Tool
    expected_classes: list[DetectionClass] = Field(min_length=1)
    expected_confidence: Optional[float] = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def check_expected(self):
        if len(set(self.expected_classes)) != len(self.expected_classes):
            raise ValueError("expected_classes 不允许重复。")
        if (self.expected_tool == "analyze_image") != (self.expected_confidence is None):
            raise ValueError("检测或巡检需提供 expected_confidence，纯语义分析应省略该字段。")
        return self


class Manifest(ManifestModel):
    samples: list[Sample] = Field(default_factory=list)
    route_cases: list[RouteCase] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_ids(self):
        for cases in (self.samples, self.route_cases):
            if len({case.id for case in cases}) != len(cases):
                raise ValueError("同一评测类型中的样本 ID 必须唯一。")
        return self


def load_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_text(encoding="utf-8-sig"))
