from app.schemas.detection import DetectionResult


class EvidenceBuilder:
    @staticmethod
    def build(detection: DetectionResult) -> dict:
        # 保留原图 xyxy 坐标和检测编号；数量表仅使用检测结果。
        return {
            "objects": [
                {**obj.model_dump(mode="json"), "confidence": round(obj.confidence, 4)}
                for obj in detection.objects
            ],
            "counts": detection.counts.copy(),
        }
