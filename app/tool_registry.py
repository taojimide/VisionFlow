from typing import Callable, Optional

from app.consistency import compare_detection
from app.engines.vlm_engine import VLMEngine
from app.evidence import EvidenceBuilder
from app.schemas.analysis import HybridResult
from app.schemas.detection import DetectionResult
from app.task_router import TOOLS
from app.vlm_failure import VLMFailure


class ToolRegistry:
    def __init__(self, detect_objects: Callable[..., DetectionResult],
                 vlm: Optional[VLMEngine] = None):
        self._handlers = {"detect_objects": detect_objects}
        if vlm is not None:
            self._handlers["analyze_image"] = vlm.analyze

            def inspect_scene(image_path, classes, confidence, instruction):
                detection = detect_objects(image_path, classes=classes, confidence=confidence)
                evidence = EvidenceBuilder.build(detection)
                try:
                    analysis = vlm.analyze(image_path, instruction, classes, evidence=evidence)
                except VLMFailure as error:
                    error.detection = detection
                    raise
                except Exception as error:
                    failure = VLMFailure("vlm_analysis", type(error).__name__)
                    failure.detection = detection
                    raise failure from None
                return HybridResult(
                    detection=detection, analysis=analysis,
                    consistency=compare_detection(detection, analysis.report, classes),
                )

            self._handlers["inspect_scene"] = inspect_scene

    def resolve(self, tool_name: str) -> Callable:
        if tool_name not in TOOLS:
            raise ValueError(f"非法工具名称：{tool_name!r}")
        if tool_name not in self._handlers:
            raise NotImplementedError(f"工具 {tool_name} 尚未接通执行。")
        return self._handlers[tool_name]
