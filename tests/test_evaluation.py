from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from app.engines.vlm_engine import VLMEngine
from app.evaluation.cli import main, mock_completion
from app.evaluation.manifest import Manifest
from app.evaluation.metrics import percentile
from app.evaluation.runner import evaluate_routing, evaluate_vision
from app.evaluation.storage import EvaluationStorage
from app.schemas.detection import DetectionResult
from app.task_router import TaskRouter
from app.tool_registry import ToolRegistry
from app.workflow_executor import WorkflowExecutor

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = "Count bus and person"


def sample(sample_id, image="data/samples/bus.jpg"):
    return {"id": sample_id, "image": image, "instruction": INSTRUCTION,
            "classes": ["bus", "person"], "ground_truth": {"bus": 1, "person": 0}}


def test_manifest_demands_annotated_zeros_and_unique_samples():
    with pytest.raises(ValidationError):
        Manifest.model_validate({"samples": [sample("a") | {"ground_truth": {"bus": 1}}]})
    with pytest.raises(ValidationError):
        Manifest.model_validate({"samples": [sample("a"), sample("a")]})
    assert percentile([], .95) is None
    assert percentile([10, 20, 30], .50) == 20
    assert percentile([10, 20, 30], .95) == 29


def test_vision_valid_zero_missing_and_failure():
    cases = Manifest.model_validate({"samples": [sample("ok"), sample("bad", "missing.jpg")]}).samples
    detection = DetectionResult(
        model="mock-cv", image_width=100, image_height=100, inference_ms=1,
        counts={"bus": 1},
        objects=[{"id": 1, "class_name": "bus", "confidence": 0.9, "bbox": [1, 2, 3, 4]}],
    )
    detect = Mock(return_value=detection)
    report = dict(scene_description="Road", object_counts={"bus": 1},
                  findings=[], potential_risks=[], limitations=[], summary="Road")
    completion, take_usage = mock_completion({
        "vlm-only": {INSTRUCTION: {"content": report}}, "hybrid": {
            INSTRUCTION: {"content": report | {"findings": [
                {"description": "Refs", "evidence_ids": [1, 99]},
            ]}},
        },
    }, "vision")
    with patch("app.task_router.request_completion") as route, patch(
        "app.engines.vlm_engine.request_completion", completion,
    ):
        executor = WorkflowExecutor(ToolRegistry(detect, VLMEngine()))
        rows, metrics = evaluate_vision(cases, ["cv-only", "vlm-only", "hybrid"],
                                        ROOT, .25, TaskRouter(), executor, take_usage)
        route.assert_not_called()
    cv, vlm, hybrid = metrics["cv-only"], metrics["vlm-only"], metrics["hybrid"]
    assert rows[0]["counts"][1] == {"class": "person", "truth": 0, "prediction": 0, "status": "valid"}
    assert rows[1]["counts"][1]["status"] == "missing"
    assert rows[3]["counts"][1]["status"] == "failed"
    assert cv["counts"]["exact_accuracy"] == .5 and cv["counts"]["valid_accuracy"] == 1
    assert cv["counts"]["mae"] == 0 and cv["report"]["pass_rate"] is None
    assert cv["nonzero_counts"] == {
        "expected": 2, "valid": 1, "exact": 1, "missing": 0, "failed": 1,
        "exact_accuracy": .5, "valid_accuracy": 1, "mae": 0,
    }
    assert vlm["counts"]["valid"] == 1 and vlm["counts"]["missing"] == 1
    assert vlm["report"]["pass_rate"] == .5 and vlm["evidence"]["valid_rate"] is None
    assert hybrid["evidence"] == {"total": 2, "valid": 1, "valid_rate": .5}
    assert hybrid["latency_ms"]["samples"] == 2 and hybrid["failed"] == 1
    assert detect.call_count == 2
    assert all(call.kwargs == {"classes": ["bus", "person"], "confidence": .25}
               for call in detect.call_args_list)


def test_bad_report_counts_as_failure_with_reported_usage():
    manifest = Manifest.model_validate({"samples": [sample("invalid-report")]})
    completion, take_usage = mock_completion({"vlm-only": {INSTRUCTION: {
        "content": "{", "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }}}, "vision")
    with patch("app.engines.vlm_engine.request_completion", completion):
        executor = WorkflowExecutor(ToolRegistry(Mock(), VLMEngine()))
        rows, metrics = evaluate_vision(manifest.samples, ["vlm-only"], ROOT, .25,
                                        TaskRouter(), executor, take_usage)
    assert rows[0]["error"] == "ValidationError"
    assert metrics["vlm-only"]["counts"]["mae"] is None
    assert metrics["vlm-only"]["report"]["pass_rate"] == 0
    assert metrics["vlm-only"]["tokens"]["total_tokens"] == 24
    assert metrics["vlm-only"]["reliability"]["retry_recovery_rate"] == 0


def test_route_accuracy_parameter_comparison_and_failures():
    cases = Manifest.model_validate({"route_cases": [
        {"id": f"r{i}", "instruction": f"case {i}", "expected_tool": "detect_objects",
         "expected_classes": ["person", "bus"], "expected_confidence": .25}
        for i in range(3)
    ]}).route_cases
    completion, take_usage = mock_completion({"routing": {
        "case 0": {"tool_calls": [{"name": "detect_objects", "arguments": {"classes": ["bus", "person"]}}]},
        "case 1": {"tool_calls": [{"name": "detect_objects", "arguments": {"classes": ["bus"], "confidence": .5}}]},
        "case 2": {"tool_calls": [{"name": "bad_tool", "arguments": {}}]},
    }}, "routing")
    with patch("app.task_router.request_completion", completion):
        rows, metrics = evaluate_routing(cases, TaskRouter(), take_usage)
    assert rows[0]["matches"]["all"]
    assert rows[1]["matches"] == {"tool": True, "classes": False, "confidence": False, "all": False}
    assert rows[2]["status"] == "failed"
    assert metrics["routing"]["matches"]["all"]["accuracy"] == pytest.approx(1 / 3)


def test_storage_exports_json_and_pages(tmp_path):
    storage = EvaluationStorage(tmp_path)
    assert storage.list(0, 10)["items"] == []
    config = {"sources": {"cv-only": "local"}}
    storage.save("vision", config, [], {})
    path = storage.save("vision", config, [{"id": "sample"}], {"cv-only": {}})
    assert storage.list(0, 1)["total"] == 2
    assert len(storage.list(1, 1)["items"]) == 1
    assert storage.read(path)["rows"] == [{"id": "sample"}]


def test_live_requires_explicit_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["cli", "missing.json", "--modes", "vlm-only"])
    with patch("app.deepseek.request_completion") as completion, pytest.raises(SystemExit):
        main()
    completion.assert_not_called()


def test_live_mode_with_mocked_transport(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", [
        "cli", str(ROOT / "evaluation_examples/bus.json"), "--modes", "vlm-only",
        "--allow-paid-api", "--output-dir", str(tmp_path),
    ])
    reported = Mock(prompt_tokens=10, completion_tokens=3, total_tokens=13)
    with patch("app.deepseek.request_completion") as completion:
        completion.return_value.usage = reported
        completion.return_value.choices = []
        main()
    completion.assert_called_once()
    record = EvaluationStorage.read(next(tmp_path.glob("*.json")))
    assert record["config"]["sources"] == {"vlm-only": "live"}
    assert record["rows"][0]["status"] == "failed"
    assert record["metrics"]["vlm-only"]["tokens"]["total_tokens"] == 13
