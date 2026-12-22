from app.schemas.analysis import VLMAttempt
from app.schemas.routing import COUNT_CLASSES


REPORT_FIELDS = {
    "scene_description", "object_counts", "findings", "potential_risks",
    "limitations", "summary", "description", "evidence_ids", *COUNT_CLASSES,
    "prompt_tokens", "completion_tokens", "total_tokens",
}
FINISH_REASONS = {"stop", "length", "content_filter", "tool_calls", "function_call", "insufficient_system_resource"}


class VLMFailure(ValueError):
    """诊断数据与异常消息分离，只有本地诊断明确启用时才保存正文。"""

    def __init__(self, stage, error_type, *, finish_reason=None, token_usage=None,
                 raw=None, errors=(), request_ms=0.0):
        super().__init__(f"VLM 执行失败（{stage} / {error_type}）。")
        self.stage = stage
        self.error_type = error_type
        self.finish_reason = (finish_reason if finish_reason is None or finish_reason in FINISH_REASONS
                              else "<unknown>")
        self.token_usage = token_usage
        self.raw = raw
        self.request_ms = request_ms
        self.detection = None
        self.partial_result = None
        self.attempts: list[VLMAttempt] = []
        self.errors = [
            {
                "loc": [part if isinstance(part, int) or part in REPORT_FIELDS else "<redacted>"
                        for part in item["loc"]],
                "type": item["type"],
            }
            for item in errors
        ]

    def metadata(self):
        return {
            "stage": self.stage, "error_type": self.error_type, "errors": self.errors,
            "finish_reason": self.finish_reason,
            "token_usage": self.token_usage.model_dump() if self.token_usage is not None else None,
            "partial_execution": "yolo_success" if self.detection is not None else None,
            "attempts": [attempt.model_dump() for attempt in self.attempts],
        }
