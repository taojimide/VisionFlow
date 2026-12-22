import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

from app.engines.vlm_engine import VLMEngine
from app.schemas.detection import DetectionResult
from app.task_router import TOOLS, TaskRouter
from app.tool_registry import ToolRegistry
from app.workflow_executor import WorkflowExecutor


def tool_call(name="detect_objects", arguments='{"classes":["bus"]}'):
    return SimpleNamespace(type="function", function=SimpleNamespace(name=name, arguments=arguments))


def response(calls, finish_reason="tool_calls"):
    message = SimpleNamespace(tool_calls=calls, content=None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
                           usage=usage)


IMAGE = Path(__file__).resolve().parents[1] / "data/samples/bus.jpg"


def report_response(counts, ids=()):
    reply = response([], "stop")
    reply.choices[0].message.content = json.dumps({
        "scene_description": "Road", "object_counts": counts,
        "findings": [{"description": "A bus", "evidence_ids": list(ids)}],
        "potential_risks": [], "limitations": [], "summary": "Road",
    })
    return reply


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.router = TaskRouter()
        self.detect = Mock(return_value=DetectionResult(
            model="yolo11n", image_width=810, image_height=1080, inference_ms=4,
            objects=[{"id": 1, "class_name": "bus", "confidence": 0.9, "bbox": [1, 2, 3, 4]}],
            counts={"bus": 1},
        ))
        self.executor = WorkflowExecutor(ToolRegistry(self.detect))

    @patch("app.task_router.request_completion")
    def test_explicit_does_not_call_llm(self, request):
        decision = self.router.route_explicit("数公交车", "detect_objects", {"classes": ["bus"]})
        self.assertEqual(decision.source, "explicit")
        self.assertIsNone(decision.token_usage)
        self.assertEqual(self.executor.execute(decision, "bus.jpg").detection,
                         self.detect.return_value)
        self.detect.assert_called_once_with("bus.jpg", classes=["bus"], confidence=0.25)
        request.assert_not_called()

    @patch("app.task_router.request_completion")
    def test_auto_calls_llm_once_and_dispatches(self, request):
        request.return_value = response([tool_call()])
        decision = self.router.route_auto("数公交车")
        self.assertEqual(decision.source, "function_calling")
        self.assertEqual(decision.instruction, "数公交车")
        self.assertEqual(decision.token_usage.total_tokens, 15)
        request.assert_called_once()
        self.assertEqual(len(request.call_args.kwargs["tools"]), 3)
        self.executor.execute(decision, "bus.jpg")
        self.detect.assert_called_once_with("bus.jpg", classes=["bus"], confidence=0.25)

    @patch("app.task_router.request_completion")
    def test_invalid_responses_do_not_execute(self, request):
        cases = [
            response([]),
            response([tool_call(), tool_call()]),
            response([tool_call("unregistered")]),
            response([tool_call(arguments="{")]),
            response([tool_call(arguments='{"classes":["unknown"]}')]),
            response([tool_call(arguments='{"classes":["bus"],"confidence":"0.25"}')]),
            response([tool_call()], finish_reason="length"),
        ]
        for reply in cases:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                request.return_value = reply
                self.executor.execute(self.router.route_auto("数公交车"), "bus.jpg")
        self.detect.assert_not_called()

    @patch("app.engines.vlm_engine.request_completion")
    def test_hybrid_evidence_and_consistency(self, request):
        executor = WorkflowExecutor(ToolRegistry(self.detect, VLMEngine()))
        decision = self.router.route_explicit(
            "巡检", "inspect_scene", {"classes": ["bus"], "instruction": "观察公交车"},
        )
        self.assertIn("classes", TOOLS["inspect_scene"][1].model_json_schema()["required"])
        for counts, ids, expected in [
            ({"bus": 1}, [1], "consistent"),
            ({"bus": 2}, [1], "conflict"),
            ({"bus": 1, "plane": 1}, [], "conflict"),
            ({"bus": 1}, [2], "conflict"),
            ({}, [], "not_comparable"),
        ]:
            with self.subTest(counts=counts, ids=ids):
                request.return_value = report_response(counts, ids)
                result = executor.execute(decision, IMAGE)
                self.assertEqual(result.consistency.status, expected)
                self.assertEqual(result.detection.counts, {"bus": 1})
                self.assertEqual(result.analysis.report.object_counts, counts)
                self.assertEqual(result.analysis.token_usage.total_tokens, 15)
        request.return_value = report_response({"bus": 1}, [1])
        payload = json.loads(request.return_value.choices[0].message.content)
        payload["potential_risks"] = [{"description": "部分路面被遮挡"}]
        request.return_value.choices[0].message.content = json.dumps(payload)
        result = executor.execute(decision, IMAGE)
        self.assertEqual(result.analysis.report.potential_risks[0].evidence_ids, [])
        self.assertEqual(result.consistency.status, "consistent")
        messages = request.call_args.args[0]
        self.assertIn('"id": 1', messages[0]["content"])
        self.assertIn('"bbox": [1.0, 2.0, 3.0, 4.0]', messages[0]["content"])
        self.assertIn('"counts": {"bus": 1}', messages[0]["content"])
        self.assertTrue(messages[1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(request.call_args.kwargs["response_format"], {"type": "json_object"})

    @patch("app.engines.vlm_engine.request_completion")
    def test_vlm_only_validation(self, request):
        executor = WorkflowExecutor(ToolRegistry(self.detect, VLMEngine()))
        decision = self.router.route_explicit(
            "分析", "analyze_image", {"classes": ["bus"], "instruction": "观察公交车"},
        )
        request.return_value = report_response({"bus": 1})
        result = executor.execute(decision, IMAGE)
        self.assertIsNone(result.detection)
        self.assertEqual(result.analysis.report.object_counts, {"bus": 1})
        self.assertIn('["bus"]', request.call_args.args[0][0]["content"])
        for reply in [
            SimpleNamespace(choices=[]), response([], "length"), response([]),
            report_response({"bus": True}), report_response({"bus": -1}),
            report_response({"bus": 1}, [1]),
        ]:
            request.return_value = reply
            with self.assertRaises(ValueError):
                executor.execute(decision, IMAGE)
        for raw in ["{", "{}"]:
            request.return_value = response([], "stop")
            request.return_value.choices[0].message.content = raw
            with self.assertRaises(ValueError):
                executor.execute(decision, IMAGE)
        self.detect.assert_not_called()

    def test_reserved_tools_and_mutated_arguments_do_not_execute(self):
        for tool_name, arguments in [
            ("analyze_image", {"instruction": "描述道路"}),
            ("inspect_scene", {"classes": ["bus"], "instruction": "描述道路"}),
        ]:
            decision = self.router.route_explicit("巡检", tool_name, arguments)
            with self.assertRaises(NotImplementedError):
                self.executor.execute(decision, "bus.jpg")
        decision = self.router.route_explicit("数公交车", "detect_objects", {"classes": ["bus"]})
        decision.arguments["confidence"] = "0.25"
        with self.assertRaises(ValueError):
            self.executor.execute(decision, "bus.jpg")
        self.detect.assert_not_called()
