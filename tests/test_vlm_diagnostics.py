import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from app.engines.vlm_engine import VLMEngine
from app.evaluation.diagnostics import MAX_RESPONSE_BYTES, ResponseCapture
from app.evaluation.manifest import load_manifest
from app.evaluation.runner import evaluate_vision
from app.schemas.detection import DetectionResult
from app.task_router import TaskRouter
from app.tool_registry import ToolRegistry
from app.workflow_executor import WorkflowExecutor

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_MANIFEST = ROOT / "evaluation_examples/bus.json"


@pytest.mark.parametrize(("raw", "finish", "stage", "kind", "loc"), [
    ("{", "stop", "json_parse", "json_invalid", []),
    ('{"scene_description": "street"}', "stop", "report_validation", "missing", ["object_counts"]),
    ('{"scene_description":"street","object_counts":{"bus":"1"},"findings":[],'
     '"potential_risks":[],"limitations":[],"summary":"street"}',
     "stop", "report_validation", "int_type", ["object_counts", "bus"]),
    ("{", "length", "vlm_response", "truncated_output", None),
])
def test_hybrid_keeps_detection_on_report_failure(raw, finish, stage, kind, loc):
    sample = load_manifest(SAMPLE_MANIFEST).samples[0]
    detection = DetectionResult(model="yolo11n", image_width=810, image_height=1080,
                                objects=[], counts={}, inference_ms=1)
    usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10)
    reply = SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=raw))],
    )
    detector = Mock(return_value=detection)
    executor = WorkflowExecutor(ToolRegistry(detector, VLMEngine()))
    with patch("app.engines.vlm_engine.request_completion", return_value=reply) as completion:
        rows, metrics = evaluate_vision([sample], ["hybrid"], SAMPLE_MANIFEST.parent,
                                        .25, TaskRouter(), executor)
    assert completion.call_count == (1 if finish == "length" else 2)
    detector.assert_called_once()
    row = rows[0]
    info = row["diagnostics"]
    assert row["status"] == "failed" and info["partial_execution"] == "yolo_success"
    assert info["stage"] == stage and info["finish_reason"] == finish
    assert info["token_usage"] == row["token_usage"]
    assert row["token_usage"]["total_tokens"] == completion.call_count * 10
    assert "raw" not in info and "response_capture" not in info
    assert row["result"]["detection"] == detection.model_dump(mode="json")
    assert row["result"]["analysis"] is None
    assert all(cell["status"] == "failed" for cell in row["counts"])
    assert metrics["hybrid"]["task_success_rate"] == 0
    if loc is None:
        assert info["error_type"] == kind and not info["errors"]
    else:
        assert {"loc": loc, "type": kind} in info["errors"]


@pytest.mark.parametrize(("mode", "edit", "loc", "kind"), [
    ("vlm-only", {"potential_risks": ["盲区"]}, ["potential_risks", 0], "model_type"),
    ("hybrid", {"potential_risks": ["盲区"]}, ["potential_risks", 0], "model_type"),
    ("hybrid", None, ["summary"], "missing"),
])
def test_corrects_observed_schema_failures(mode, edit, loc, kind):
    sample = load_manifest(SAMPLE_MANIFEST).samples[0]
    report = {
        "scene_description": "道路场景", "object_counts": {"bus": 1, "person": 4},
        "findings": [], "potential_risks": [{"description": "盲区", "evidence_ids": []}],
        "limitations": [], "summary": "可见公交车和行人",
    }
    invalid = report.copy()
    if edit is None:
        del invalid["summary"]
    else:
        invalid.update(edit)

    def reply(payload, tokens):
        return SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=tokens - 1, completion_tokens=1, total_tokens=tokens,
        ), choices=[SimpleNamespace(finish_reason="stop",
                                    message=SimpleNamespace(content=json.dumps(payload)))])

    detector = Mock(return_value=DetectionResult(
        model="yolo11n", image_width=810, image_height=1080, objects=[], counts={}, inference_ms=1,
    ))
    executor = WorkflowExecutor(ToolRegistry(detector, VLMEngine()))
    with patch("app.engines.vlm_engine.request_completion",
               side_effect=[reply(invalid, 10), reply(report, 12)]) as completion:
        rows, metrics = evaluate_vision([sample], [mode], SAMPLE_MANIFEST.parent,
                                        .25, TaskRouter(), executor)
    assert completion.call_count == 2
    assert detector.call_count == (1 if mode == "hybrid" else 0)
    first, second = (call.args[0] for call in completion.call_args_list)
    assert second[:2] == first
    assert ("检测证据（bbox" in first[0]["content"]) == (mode == "hybrid")
    assert "六个顶层字段" in first[0]["content"]
    assert '"potential_risks": [{"description":' in first[0]["content"]
    feedback = second[2]["content"]
    assert json.dumps(loc) in feedback and kind in feedback
    assert "盲区" not in feedback
    row = rows[0]
    assert row["status"] == "success" and row["retry_recovered"] is True
    assert row["token_usage"]["total_tokens"] == 22
    assert [a["status"] for a in row["vlm_attempts"]] == ["failed", "success"]
    assert row["elapsed_ms"] >= sum(a["request_ms"] for a in row["vlm_attempts"])
    reliability = metrics[mode]["reliability"]
    assert reliability["first_attempt_success_rate"] == 0 and reliability["retry_recovery_rate"] == 1
    assert reliability["vlm_attempts_with_token_usage"] == 2
    assert metrics[mode]["task_success_rate"] == 1


def test_retry_transport_failure_preserves_first_usage():
    sample = load_manifest(SAMPLE_MANIFEST).samples[0]
    reply = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10),
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="{"))],
    )
    executor = WorkflowExecutor(ToolRegistry(Mock(), VLMEngine()))
    with patch("app.engines.vlm_engine.request_completion",
               side_effect=[reply, RuntimeError("sensitive message")]) as completion:
        rows, metrics = evaluate_vision([sample], ["vlm-only"], SAMPLE_MANIFEST.parent,
                                        .25, TaskRouter(), executor)
    row = rows[0]
    assert completion.call_count == 2 and row["status"] == "failed"
    assert row["diagnostics"]["stage"] == "vlm_request"
    assert row["token_usage"]["total_tokens"] == 10
    assert metrics["vlm-only"]["reliability"]["vlm_attempts_with_token_usage"] == 1
    assert "sensitive message" not in str(row)


def test_capture_redacts_and_bounds_local_response(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-fixture-value")
    capture = ResponseCapture(tmp_path / "private")
    path = tmp_path / "private" / capture.save(
        "secret-fixture-value Bearer example-token sk-1234567890 person@example.org "
        "data:image/jpeg;base64,AAAA " + "中" * MAX_RESPONSE_BYTES
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["truncated"]
    assert len(data["text"].encode("utf-8")) <= MAX_RESPONSE_BYTES
    assert data["text"].startswith("[REDACTED] " * 5)
