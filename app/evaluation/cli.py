import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.evaluation.diagnostics import ResponseCapture
from app.evaluation.manifest import load_manifest
from app.evaluation.runner import evaluate_routing, evaluate_vision
from app.evaluation.storage import EvaluationStorage
from app.schemas.routing import TokenUsage

ROOT = Path(__file__).resolve().parents[2]


def mock_completion(fixtures, kind):
    observed_usage = None

    def take_usage():
        nonlocal observed_usage
        usage, observed_usage = observed_usage, None
        return usage

    def complete(messages, max_tokens, **options):
        nonlocal observed_usage
        user_message = messages[1]["content"]
        if kind == "routing":
            entry = fixtures["routing"][user_message]
        else:
            mode = "hybrid" if "检测证据（bbox" in messages[0]["content"] else "vlm-only"
            entry = fixtures[mode][user_message[0]["text"]]
        if entry.get("error"):
            raise RuntimeError("Mock 请求失败。")
        content = entry.get("content")
        if content is not None and not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        usage = entry.get("usage")
        observed_usage = TokenUsage.model_validate(usage) if usage is not None else None
        calls = [
            SimpleNamespace(type=call.get("type", "function"), function=SimpleNamespace(
                name=call["name"], arguments=(
                    call["arguments"] if isinstance(call["arguments"], str)
                    else json.dumps(call["arguments"], ensure_ascii=False)
                ),
            ))
            for call in entry.get("tool_calls", [])
        ]
        choice = SimpleNamespace(
            finish_reason=entry.get("finish_reason", "tool_calls" if calls else "stop"),
            message=SimpleNamespace(content=content, tool_calls=calls),
        )
        return SimpleNamespace(choices=[] if entry.get("empty") else [choice], usage=observed_usage)

    return complete, take_usage


def validate_fixtures(fixtures, kind, cases, modes):
    groups = ["routing"] if kind == "routing" else [mode for mode in modes if mode != "cv-only"]
    for group in groups:
        entries = fixtures.get(group) if isinstance(fixtures, dict) else None
        if not isinstance(entries, dict):
            raise ValueError(f"Mock 文件缺少对象 {group!r}。")
        missing = [case.id for case in cases if not isinstance(entries.get(case.instruction), dict)]
        if missing:
            raise ValueError(f"Mock 组 {group!r} 缺少样本：{', '.join(missing)}")


def main():
    parser = argparse.ArgumentParser(description="VisionFlow 视觉与路由评测，默认离线")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--kind", choices=["vision", "routing"], default="vision")
    parser.add_argument("--modes", nargs="+", choices=["cv-only", "vlm-only", "hybrid"])
    cloud = parser.add_mutually_exclusive_group()
    cloud.add_argument("--mock-responses", type=Path)
    cloud.add_argument("--allow-paid-api", action="store_true",
                       help="明确授权视觉 VLM 请求，可能产生费用")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11n.pt")
    parser.add_argument("--device", help="cpu 或 CUDA 设备编号")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runtime" / "evaluations")
    parser.add_argument("--failed-from", type=Path, help="只运行指定历史记录中该模式的失败样本")
    parser.add_argument("--capture-failed-responses", action="store_true",
                        help="另存经脱敏和限长的失败响应，默认关闭")
    args = parser.parse_args()
    modes = list(dict.fromkeys(args.modes or ["cv-only"])) if args.kind == "vision" else []
    cloud_modes = [mode for mode in modes if mode != "cv-only"]
    needs_cloud = args.kind == "routing" or bool(cloud_modes)
    if args.allow_paid_api and not cloud_modes:
        parser.error("--allow-paid-api 仅适用于包含 VLM-only 或 Hybrid 的视觉评测。")
    needs_mock = needs_cloud and not args.allow_paid_api
    if args.kind == "routing" and args.modes is not None:
        parser.error("路由评测单独运行，请省略 --modes。")
    if args.capture_failed_responses and (args.kind != "vision" or not cloud_modes):
        parser.error("失败正文采集仅适用于 VLM-only 和 Hybrid。")
    if args.failed_from and (args.kind != "vision" or len(modes) != 1):
        parser.error("--failed-from 要求单一视觉模式。")
    if needs_mock and args.mock_responses is None:
        parser.error("默认离线，请提供 --mock-responses；真实视觉评测须显式使用 --allow-paid-api。")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence 必须在 0 到 1 之间。")
    try:
        manifest = load_manifest(args.manifest)
        cases = manifest.samples if args.kind == "vision" else manifest.route_cases
        if args.failed_from:
            previous = EvaluationStorage.read(args.failed_from)
            if previous["kind"] != "vision" or previous["config"]["manifest"] != manifest.model_dump(mode="json"):
                raise ValueError("历史记录与当前视觉 Manifest 不匹配。")
            if modes[0] not in previous["config"]["sources"]:
                raise ValueError("历史记录不包含所选模式。")
            if args.confidence != previous["config"]["confidence"]:
                raise ValueError("诊断阈值必须与历史记录一致。")
            if modes[0] == "hybrid" and (
                args.weights.resolve() != Path(previous["config"]["weights"]).resolve()
                or (args.device or "auto") != previous["config"]["device"]
            ):
                raise ValueError("Hybrid 诊断的权重路径和设备配置必须与历史记录一致。")
            failed_ids = {
                row["id"] for row in previous["rows"]
                if row["mode"] == modes[0] and row["status"] == "failed"
            }
            cases = [case for case in cases if case.id in failed_ids]
            if len(cases) != len(failed_ids):
                raise ValueError("历史记录含有不在 Manifest 中的失败样本。")
        if not cases:
            raise ValueError("当前评测类型没有样本。")
        if needs_mock:
            fixtures = json.loads(args.mock_responses.read_text(encoding="utf-8-sig"))
            validate_fixtures(fixtures, args.kind, cases, modes)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    from app.task_router import TaskRouter

    router = TaskRouter()
    vlm_source = "live" if args.allow_paid_api else "mock"
    sources = {"routing": "mock"} if args.kind == "routing" else {
        mode: {"cv-only": "local", "vlm-only": vlm_source, "hybrid": f"local+{vlm_source}"}[mode]
        for mode in modes
    }
    config = {
        "sources": sources, "modes": modes, "manifest_path": str(args.manifest.resolve()),
        "manifest": manifest.model_dump(mode="json"),
        "mock_responses": str(args.mock_responses.resolve()) if needs_mock else None,
        "confidence": args.confidence if modes else None,
        "weights": str(args.weights.resolve()) if {"cv-only", "hybrid"} & set(modes) else None,
        "device": args.device or "auto",
        "cloud_model": "deepseek-flash" if needs_cloud else None,
        "diagnostic_source": args.failed_from.name if args.failed_from else None,
        "sample_ids": [case.id for case in cases],
        "capture_failed_responses": args.capture_failed_responses,
    }
    with ExitStack() as stack:
        take_usage = None
        if needs_mock:
            complete, take_usage = mock_completion(fixtures, args.kind)
        if args.kind == "routing":
            stack.enter_context(patch("app.task_router.request_completion", complete))
            rows, metrics = evaluate_routing(cases, router, take_usage)
        else:
            from app.engines.vlm_engine import MAX_CORRECTION_RETRIES, VLMEngine
            from app.tool_registry import ToolRegistry
            from app.workflow_executor import WorkflowExecutor

            def unavailable(*args, **kwargs):
                raise RuntimeError("此模式未配置 CV。")

            detect = unavailable
            if config["weights"]:
                from app.engines.cv_engine import CVEngine
                detect = CVEngine(args.weights, device=args.device).detect
            if needs_mock:
                stack.enter_context(patch("app.engines.vlm_engine.request_completion", complete))
            if args.allow_paid_api:
                from app.deepseek import request_completion

                latest_usage = None

                def observe_completion(*args, **kwargs):
                    nonlocal latest_usage
                    response = request_completion(*args, **kwargs)
                    latest_usage = response.usage
                    return response

                def take_usage():
                    nonlocal latest_usage
                    usage, latest_usage = latest_usage, None
                    return TokenUsage.model_validate(usage, from_attributes=True) if usage is not None else None

                stack.enter_context(patch("app.engines.vlm_engine.request_completion", observe_completion))
                maximum_requests = len(cases) * len(cloud_modes) * (1 + MAX_CORRECTION_RETRIES)
                print(f"真实 VLM 评测，预计最多 {maximum_requests} 次可能计费的请求（含纠错重试）。",
                      file=sys.stderr)
            config["max_correction_retries"] = MAX_CORRECTION_RETRIES if needs_cloud else 0
            executor = WorkflowExecutor(ToolRegistry(detect, VLMEngine() if needs_cloud else None))
            capture = ResponseCapture(ROOT / "runtime" / "diagnostic_responses") if args.capture_failed_responses else None
            rows, metrics = evaluate_vision(cases, modes, args.manifest.resolve().parent,
                                            args.confidence, router, executor, take_usage,
                                            capture_response=capture.save if capture else None)
    path = EvaluationStorage(args.output_dir).save(args.kind, config, rows, metrics)
    print(json.dumps({"path": str(path), "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
