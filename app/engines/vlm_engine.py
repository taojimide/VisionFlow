import json
from time import perf_counter
from typing import Optional

from pydantic import ValidationError

from app.deepseek import request_completion
from app.image_input import image_message
from app.schemas.analysis import AnalysisResult, VLMAttempt, VLMResult
from app.schemas.routing import TokenUsage
from app.vlm_failure import FINISH_REASONS, VLMFailure

MAX_CORRECTION_RETRIES = 1
RETRY_STAGES = {"json_parse", "report_validation"}


class VLMEngine:
    def analyze(self, image_path, instruction: str, classes: list[str],
                evidence: Optional[dict] = None) -> VLMResult:
        example = {
            "scene_description": "道路场景",
            "object_counts": {classes[0]: 0} if classes else {},
            "findings": [{"description": "可见道路标线", "evidence_ids": []}],
            "potential_risks": [{"description": "局部视野被遮挡，存在观察盲区", "evidence_ids": []}],
            "limitations": ["部分区域有遮挡"],
            "summary": "图中可见道路标线",
        }
        prompt = (
            "分析道路静态图片，只输出一个 JSON 对象。示例仅示意格式："
            f"\n{json.dumps(example, ensure_ascii=False)}"
            "\n六个顶层字段 scene_description、object_counts、findings、potential_risks、"
            "limitations、summary 均不可省略。potential_risks 的每个条目必须是包含 description "
            "和 evidence_ids 的对象，没有风险时填 []。summary 必须是字符串。"
            f"\n计数只使用以下英文类别：{json.dumps(classes)}。"
            "应报告各指定类别的计数，确认未见时填 0，无法判断时省略该类别并说明局限。"
            "不要根据静态图片无依据地推断运动状态、车速或现实物理距离。"
            "场景发现和潜在风险应依据可见线索，区分观察和推测。"
        )
        if evidence is None:
            prompt += "本次没有检测证据，所有 evidence_ids 填空列表。"
        else:
            prompt += (
                "检测证据是模型预测，并非真值。请独立观察图片，可以报告不同的类别判断或计数。"
                "引用检测目标时，evidence_ids 只能填写证据中已经存在的目标编号；无需引用时填空列表。"
                'evidence_ids 的元素必须是 JSON 正整数，例如 [1, 2]，禁止使用字符串 ["1", "2"]。'
                f"\n检测证据（bbox 为原图 xyxy 像素坐标）：{json.dumps(evidence, ensure_ascii=False)}"
            )
        messages = [
            {"role": "system", "content": prompt},
            image_message(image_path, instruction),
        ]
        attempts = []
        for index in range(1 + MAX_CORRECTION_RETRIES):
            try:
                report, usage, finish_reason, request_ms = self._request_report(messages, evidence is not None)
            except VLMFailure as failure:
                attempts.append(VLMAttempt(
                    status="failed", request_ms=failure.request_ms,
                    finish_reason=failure.finish_reason, token_usage=failure.token_usage,
                    stage=failure.stage, error_type=failure.error_type, errors=failure.errors,
                ))
                if index == MAX_CORRECTION_RETRIES or failure.stage not in RETRY_STAGES:
                    failure.attempts = attempts
                    failure.token_usage = TokenUsage.combine(attempt.token_usage for attempt in attempts)
                    raise
                # 仅反馈经过筛选的字段位置与错误码，保留原始多模态输入。
                errors = json.dumps(failure.errors, ensure_ascii=False)
                messages = [*messages, {"role": "user", "content": (
                    "上一次输出未通过 JSON 格式或字段校验。以下是字段位置 loc 和错误类型 type："
                    f"{errors}。请依据同一原图、原始指令和已提供的证据，"
                    "修正这些错误并重新输出完整的六字段 JSON 对象。"
                )}]
            else:
                attempts.append(VLMAttempt(
                    status="success", request_ms=request_ms,
                    token_usage=usage, finish_reason=finish_reason,
                ))
                return VLMResult(
                    report=report, request_ms=sum(attempt.request_ms for attempt in attempts),
                    token_usage=TokenUsage.combine(attempt.token_usage for attempt in attempts),
                    attempts=attempts,
                )

    @staticmethod
    def _request_report(messages, has_evidence):
        start = perf_counter()
        try:
            response = request_completion(messages, 2048, response_format={"type": "json_object"})
        except Exception as error:
            raise VLMFailure("vlm_request", type(error).__name__,
                             request_ms=(perf_counter() - start) * 1000) from None
        request_ms = (perf_counter() - start) * 1000
        usage = getattr(response, "usage", None)
        choice = response.choices[0] if response.choices else None
        raw = choice.message.content if choice else None
        context = {"finish_reason": choice.finish_reason if choice else None,
                   "raw": raw, "request_ms": request_ms}
        try:
            context["token_usage"] = TokenUsage.model_validate(usage, from_attributes=True) if usage else None
        except ValidationError as error:
            raise VLMFailure("token_usage_validation", "ValidationError", **context,
                             errors=error.errors(include_input=False)) from None
        if not response.choices:
            raise VLMFailure("vlm_response", "empty_choices", **context)
        if choice.finish_reason == "length":
            raise VLMFailure("vlm_response", "truncated_output", **context)
        if not raw or not raw.strip():
            raise VLMFailure("vlm_response", "empty_content", **context)
        try:
            report = AnalysisResult.model_validate_json(raw)
        except ValidationError as error:
            errors = error.errors(include_input=False)
            stage = "json_parse" if any(item["type"] == "json_invalid" for item in errors) else "report_validation"
            raise VLMFailure(stage, "ValidationError", **context, errors=errors) from None
        if not has_evidence and any(item.evidence_ids for item in report.findings + report.potential_risks):
            raise VLMFailure("evidence_validation", "evidence_unavailable", **context)
        reason = choice.finish_reason
        reason = reason if reason is None or reason in FINISH_REASONS else "<unknown>"
        return report, context["token_usage"], reason, request_ms
