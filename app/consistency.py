from app.schemas.analysis import AnalysisResult, Comparison, ConsistencyResult
from app.schemas.detection import DetectionResult


def compare_detection(detection: DetectionResult, report: AnalysisResult,
                      classes: list[str]) -> ConsistencyResult:
    checks = []
    for name in dict.fromkeys(classes):
        cv_count = detection.counts.get(name, 0)
        vlm_count = report.object_counts.get(name)
        if vlm_count is None:
            checks.append(Comparison(subject=name, status="not_comparable", detail="VLM 未报告计数"))
        else:
            status = "consistent" if cv_count == vlm_count else "conflict"
            checks.append(Comparison(subject=name, status=status,
                                     detail=f"YOLO={cv_count}，VLM={vlm_count}"))
    for name in sorted(report.object_counts.keys() - set(classes)):
        checks.append(Comparison(subject=name, status="conflict", detail="类别超出指定计数范围"))

    known_ids = {obj.id for obj in detection.objects}
    for field in ("findings", "potential_risks"):
        for index, item in enumerate(getattr(report, field)):
            if not item.evidence_ids:
                continue
            missing = sorted(set(item.evidence_ids) - known_ids)
            checks.append(Comparison(
                subject=f"{field}[{index}].evidence_ids",
                status="conflict" if missing else "consistent",
                detail=f"不存在的检测编号：{missing}" if missing else "编号存在",
            ))

    statuses = {check.status for check in checks}
    if "conflict" in statuses:
        overall = "conflict"
    elif not checks or "not_comparable" in statuses:
        overall = "not_comparable"
    else:
        overall = "consistent"
    return ConsistencyResult(status=overall, checks=checks)
