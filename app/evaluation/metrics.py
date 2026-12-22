import math


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def common_metrics(rows):
    elapsed = [row["elapsed_ms"] for row in rows]
    usages = [row["token_usage"] for row in rows if row["token_usage"] is not None]
    successful = sum(row["status"] == "success" for row in rows)
    return {
        "samples": len(rows),
        "successful": successful,
        "failed": len(rows) - successful,
        "task_success_rate": ratio(successful, len(rows)),
        "latency_ms": {"samples": len(elapsed), "p50": percentile(elapsed, .50),
                       "p95": percentile(elapsed, .95)},
        "tokens": {
            "samples": len(usages),
            **{key: sum(usage[key] for usage in usages) if usages else None
               for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "mean_total_tokens": ratio(sum(usage["total_tokens"] for usage in usages), len(usages)),
        },
    }


def count_metrics(counts):
    valid = [cell for cell in counts if cell["status"] == "valid"]
    exact = sum(cell["prediction"] == cell["truth"] for cell in valid)
    error = sum(abs(cell["prediction"] - cell["truth"]) for cell in valid)
    return {
        "expected": len(counts), "valid": len(valid), "exact": exact,
        "missing": sum(cell["status"] == "missing" for cell in counts),
        "failed": sum(cell["status"] == "failed" for cell in counts),
        "exact_accuracy": ratio(exact, len(counts)),
        "valid_accuracy": ratio(exact, len(valid)),
        "mae": ratio(error, len(valid)),
    }


def vision_metrics(rows, mode):
    counts = [cell for row in rows for cell in row["counts"]]
    all_refs = sum(row["evidence"]["total"] for row in rows)
    valid_refs = sum(row["evidence"]["valid"] for row in rows)
    reports = sum(row["report_valid"] is True for row in rows)
    first_successes = sum(row["first_attempt_success"] for row in rows)
    retries = sum(row["retried"] for row in rows)
    recoveries = sum(row["retry_recovered"] for row in rows)
    attempts = [attempt for row in rows for attempt in row["vlm_attempts"]]
    return {
        **common_metrics(rows),
        "reliability": {
            "first_successes": first_successes,
            "first_attempt_success_rate": ratio(first_successes, len(rows)),
            "retried": retries, "retry_recovered": recoveries,
            "retry_recovery_rate": ratio(recoveries, retries),
            "vlm_attempts": len(attempts),
            "vlm_attempts_with_token_usage": sum(attempt["token_usage"] is not None for attempt in attempts),
        },
        "counts": count_metrics(counts),
        "nonzero_counts": count_metrics([cell for cell in counts if cell["truth"] > 0]),
        "report": {
            "expected": 0 if mode == "cv-only" else len(rows), "valid": reports,
            "pass_rate": None if mode == "cv-only" else ratio(reports, len(rows)),
        },
        "evidence": {"total": all_refs, "valid": valid_refs, "valid_rate": ratio(valid_refs, all_refs)},
    }


def routing_metrics(rows):
    metrics = {}
    for key in ("tool", "classes", "confidence", "all"):
        applicable = [row for row in rows if row["matches"][key] is not None]
        matched = sum(row["matches"][key] for row in applicable)
        metrics[key] = {"expected": len(applicable), "matched": matched,
                        "accuracy": ratio(matched, len(applicable))}
    return {**common_metrics(rows), "matches": metrics}
