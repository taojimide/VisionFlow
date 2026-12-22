from collections import Counter
from pathlib import Path
from typing import Optional, Sequence, Union

import torch
from ultralytics import YOLO

from app.schemas.detection import DetectionObject, DetectionResult


class CVEngine:
    def __init__(
        self,
        weights: Union[str, Path] = "yolo11n.pt",
        device: Optional[Union[str, int]] = None,
    ):
        path = Path(weights).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"权重路径不是文件：{path}")
        self._model = YOLO(str(path))
        if self._model.task != "detect":
            raise ValueError(f"权重不属于目标检测模型：{path.name}")
        self._name = path.stem
        self._device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self._class_ids = {name: class_id for class_id, name in self._model.names.items()}

    def detect(
        self,
        image_path: Union[str, Path],
        classes: Optional[Sequence[str]] = None,
        confidence: float = 0.25,
    ) -> DetectionResult:
        path = Path(image_path).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"图片路径不是文件：{path}")
        if not 0 <= confidence <= 1:
            raise ValueError("置信度阈值必须在 0 到 1 之间。")
        if isinstance(classes, str):
            raise ValueError("classes 应为类别名称列表，例如 ['bus', 'person']。")
        # 使用权重自带的类别映射，避免硬编码类别编号。
        if classes is not None:
            unknown = sorted(set(classes).difference(self._class_ids))
            if unknown:
                raise ValueError(f"{self._name} 不支持的类别：{', '.join(unknown)}")
        class_ids = None if classes is None else [self._class_ids[name] for name in classes]

        result = self._model.predict(
            source=str(path), classes=class_ids, conf=confidence,
            device=self._device, save=False, verbose=False,
        )[0]
        height, width = result.orig_shape
        objects = []
        if result.boxes is not None and len(result.boxes):
            # 一次传回 CPU，再提取类别、置信度和原图像素坐标。
            boxes = result.boxes.cpu()
            rows = zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
            for index, (class_id, score, xyxy) in enumerate(rows, start=1):
                objects.append(DetectionObject(
                    id=index, class_name=result.names[int(class_id)],
                    confidence=score, bbox=tuple(xyxy),
                ))

        return DetectionResult(
            model=self._name, image_width=width, image_height=height,
            objects=objects, counts=dict(Counter(obj.class_name for obj in objects)),
            inference_ms=result.speed["inference"],
        )
