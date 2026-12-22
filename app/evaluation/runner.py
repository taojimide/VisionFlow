from math import isclose
from time import perf_counter

from app.evaluation.metrics import routing_metrics, vision_metrics
from app.vlm_failure import VLMFailure

TOOLS = {"cv-only": "detect_objects", "vlm-only": "analyze_image", "hybrid": "inspect_scene"}


def evaluate_vision(samples, modes, base_dir, confidence, router, executor, take_usage=None,
                    capture_response=None):
    rows = []
    for sample in samples:
        for mode in modes:
            start = perf_counter()
            result = None
            prediction = {}
            evidence = {"total": 0, "valid": 0}
            error = None
            diagnostics = None
            failure_usage = None
            try:
                arguments = {"classes": sample.classes}
                if mode != "cv-only":
                    arguments["instruction"] = sample.instruction
                if mode != "vlm-only":
                    arguments["confidence"] = confidence
                route = router.route_explicit(sample.instruction, TOOLS[mode], arguments)
                image = (base_dir / sample.image).resolve(strict=True)
                if not image.is_file():
                    raise ValueError("图片路径不是文件。")
                result = executor.execute(route, image)
                if mode == "cv-only":
                    # CV 的稀疏计数表中，未检出的指定类别为零。
                    detection = result.detection
                    prediction = {name: detection.counts.get(name, 0) for name in sample.classes}
                if mode != "cv-only":
                    report = result.analysis.report
                    prediction = report.object_counts
                    ids = {obj.id for obj in result.detection.objects} if result.detection else set()
                    references = [ref for item in report.findings + report.potential_risks
                                  for ref in item.evidence_ids]
                    evidence = {"total": len(references), "valid": sum(ref in ids for ref in references)}
            except VLMFailure as exc:
                error = exc.error_type
                diagnostics = exc.metadata()
                failure_usage = exc.token_usage
                result = exc.partial_result
                if capture_response and exc.raw is not None:
                    try:
                        diagnostics["response_capture"] = capture_response(exc.raw)
                    except OSError:
                        diagnostics["response_capture_error"] = "write_failed"
            except Exception as exc:
                error = type(exc).__name__
            elapsed = (perf_counter() - start) * 1000
            usage = result.analysis.token_usage if result and result.analysis else failure_usage
            attempts = diagnostics["attempts"] if diagnostics else []
            if result and result.analysis:
                attempts = [attempt.model_dump() for attempt in result.analysis.attempts]
            retried = len(attempts) > 1
            observed = take_usage() if take_usage else None
            usage = observed if usage is None else usage
            rows.append({
                "id": sample.id, "mode": mode, "image": sample.image,
                "status": "failed" if error else "success", "error": error,
                "diagnostics": diagnostics,
                "vlm_attempts": attempts,
                "first_attempt_success": error is None and not retried,
                "retried": retried, "retry_recovered": retried and error is None,
                "elapsed_ms": elapsed, "token_usage": usage.model_dump() if usage else None,
                "report_valid": None if mode == "cv-only" else error is None,
                "evidence": evidence,
                "counts": [
                    {"class": name, "truth": sample.ground_truth[name],
                     "prediction": None if error else prediction.get(name),
                     "status": "failed" if error else ("valid" if name in prediction else "missing")}
                    for name in sample.classes
                ],
                "result": result.model_dump(mode="json") if result is not None else None,
            })
    return rows, {mode: vision_metrics([row for row in rows if row["mode"] == mode], mode)
                  for mode in modes}


def evaluate_routing(cases, router, take_usage=None):
    rows = []
    for case in cases:
        start = perf_counter()
        route = None
        error = None
        try:
            route = router.route_auto(case.instruction)
        except Exception as exc:
            error = type(exc).__name__
        elapsed = (perf_counter() - start) * 1000
        arguments = route.arguments if route else {}
        actual_confidence = arguments.get("confidence")
        matches = {
            "tool": route is not None and route.tool_name == case.expected_tool,
            "classes": set(arguments.get("classes", [])) == set(case.expected_classes),
            "confidence": None if case.expected_confidence is None else (
                actual_confidence is not None and isclose(actual_confidence, case.expected_confidence,
                                                           rel_tol=0, abs_tol=1e-6)
            ),
        }
        matches["all"] = all(value for value in matches.values() if value is not None)
        observed = take_usage() if take_usage else None
        usage = route.token_usage if route and route.token_usage is not None else observed
        rows.append({
            "id": case.id, "status": "failed" if error else "success", "error": error,
            "elapsed_ms": elapsed, "matches": matches, "expected": case.model_dump(mode="json"),
            "result": route.model_dump(mode="json") if route else None,
            "token_usage": usage.model_dump() if usage is not None else None,
        })
    return rows, {"routing": routing_metrics(rows)}
