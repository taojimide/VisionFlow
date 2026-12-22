import argparse
import json
from pathlib import Path

from _deepseek import run
from app.engines.cv_engine import CVEngine
from app.engines.vlm_engine import VLMEngine
from app.task_router import TOOLS, TaskRouter
from app.tool_registry import ToolRegistry
from app.workflow_executor import WorkflowExecutor


def main():
    parser = argparse.ArgumentParser(description="验证 VisionFlow CV、VLM 和 Hybrid 工作流")
    parser.add_argument("image", type=Path)
    parser.add_argument("instruction")
    parser.add_argument("--mode", choices=["explicit", "auto"], default="explicit")
    parser.add_argument("--tool", choices=TOOLS)
    parser.add_argument("--arguments", type=json.loads, help="显式路由的 JSON 参数对象")
    parser.add_argument("--classes", nargs="+", help="显式路由的英文目标类别")
    parser.add_argument("--confidence", type=float, help="显式检测的置信度阈值")
    parser.add_argument("--device", help="cpu 或 CUDA 设备编号，默认自动选择")
    args = parser.parse_args()
    has_flags = args.classes is not None or args.confidence is not None
    if args.mode == "explicit" and args.tool is None:
        parser.error("显式模式需要 --tool。")
    if args.mode == "auto" and (args.tool is not None or args.arguments is not None or has_flags):
        parser.error("自动模式只需图片与指令，请省略显式工具参数。")
    if args.arguments is not None and has_flags:
        parser.error("--arguments 不能和 --classes 或 --confidence 同时使用。")
    if not args.image.is_file():
        raise ValueError(f"图片路径不存在或不是文件：{args.image}")

    router = TaskRouter()
    if args.mode == "explicit":
        arguments = args.arguments
        if arguments is None:
            arguments = {}
            if args.classes is not None:
                arguments["classes"] = args.classes
            if args.confidence is not None:
                arguments["confidence"] = args.confidence
            if args.tool in ("analyze_image", "inspect_scene"):
                arguments["instruction"] = args.instruction
        decision = router.route_explicit(args.instruction, args.tool, arguments)
    else:
        decision = router.route_auto(args.instruction)

    def detect_objects(image_path, **arguments):
        # 只有执行目标检测时才加载本地权重。
        return CVEngine(device=args.device).detect(image_path, **arguments)

    executor = WorkflowExecutor(ToolRegistry(detect_objects, VLMEngine()))
    result = executor.execute(decision, args.image)
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(main))
