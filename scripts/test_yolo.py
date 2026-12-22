import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 支持从项目根目录直接运行此脚本。
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from app.engines.cv_engine import CVEngine


def main():
    parser = argparse.ArgumentParser(description="验证本地 YOLO 目标检测")
    parser.add_argument("image", nargs="?", type=Path, default=ROOT / "data/samples/bus.jpg")
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11n.pt")
    parser.add_argument("--device", help="cpu 或 CUDA 设备编号（例如 0），默认自动选择")
    parser.add_argument("--classes", nargs="+", default=["bus", "person"])
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    try:
        engine = CVEngine(args.weights, device=args.device)
        result = engine.detect(args.image, classes=args.classes, confidence=args.confidence)
    except (OSError, ValueError) as error:
        parser.exit(1, f"检测失败：{error}\n")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
