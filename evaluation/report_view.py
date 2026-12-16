"""Read-only dashboard report boundary: no arbitrary file paths or execution."""
import json
import math
from pathlib import Path


def read_report(path: Path) -> dict:
    if not path.is_file():
        return {"status": "not_run"}
    try:
        if path.stat().st_size > 8_000_000:
            raise ValueError("Report exceeds size limit")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["schema_version"] != 1 or data["status"] != "complete":
            raise ValueError("Invalid report schema")
        metrics = {}
        for key, metric in data["metrics"].items():
            score, target, count = metric["score"], metric["target"], metric["cases"]
            if (not isinstance(score, (float, int)) or not isinstance(target, (float, int))
                    or not math.isfinite(score) or not math.isfinite(target)
                    or not 0 <= score <= 1 or not 0 <= target <= 1
                    or type(count) is not int or count <= 0):
                raise ValueError("Invalid metric")
            metrics[key] = {"score": score, "target": target, "cases": count, "passed": score >= target}
        if not metrics:
            raise ValueError("No metrics")
        rows = []
        for row in data["cases"]:
            scores = row["scores"]
            if any(k not in metrics or not isinstance(v, (int, float)) or not 0 <= v <= 1
                   for k, v in scores.items()):
                raise ValueError("Invalid case scores")
            rows.append({k: row[k] for k in ("case_id", "expected", "predicted", "status", "safety_decision",
                                           "duration_ms", "scores", "error") if k in row})
        if not rows or len({row["case_id"] for row in rows}) != len(rows):
            raise ValueError("Missing or duplicate cases")
        for key, metric in metrics.items():
            values = [r["scores"][key] for r in rows if key in r["scores"]]
            if len(values) != metric["cases"] or not math.isclose(sum(values) / len(values), metric["score"]):
                raise ValueError("Aggregate differs from case scores")
        diagnostics = None
        if all("contexts" in r and "expected" in r for r in data["cases"]):
            from evaluation.redshift_rag import retrieval_diagnostics
            diagnostics = retrieval_diagnostics(data["cases"])
        return {"status": "complete", "scope": data["scope"], "generated_at": data["generated_at"],
                "metrics": metrics, "passed": all(m["passed"] for m in metrics.values()),
                "cases": rows, "latency_ms": data.get("latency_ms"),
                "langsmith_experiment": data.get("langsmith_experiment"),
                "not_evaluated": data.get("not_evaluated", []),
                "retrieval_diagnostics": diagnostics}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
        return {"status": "invalid"}
