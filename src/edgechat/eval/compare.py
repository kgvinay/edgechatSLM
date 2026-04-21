from __future__ import annotations

from edgechat.observability.logging import get_logger

logger = get_logger("edgechat.eval.compare")


def compare_versions(
    model_v1: str,
    model_v2: str,
    benchmarks: list[str] | None = None,
    mlflow_tracking_uri: str | None = None,
) -> dict:
    from edgechat.eval.harness import run_all_benchmarks

    logger.info("comparison_started", model_v1=model_v1, model_v2=model_v2)

    results_v1 = run_all_benchmarks(model_v1, benchmarks, mlflow_tracking_uri)
    results_v2 = run_all_benchmarks(model_v2, benchmarks, mlflow_tracking_uri)

    report = {"model_v1": model_v1, "model_v2": model_v2, "deltas": {}}

    all_benchmarks = set(results_v1.keys()) | set(results_v2.keys())
    for bench in all_benchmarks:
        v1_metrics = results_v1.get(bench, {})
        v2_metrics = results_v2.get(bench, {})
        deltas = {}
        for metric in set(v1_metrics.keys()) | set(v2_metrics.keys()):
            val_v1 = v1_metrics.get(metric, 0.0)
            val_v2 = v2_metrics.get(metric, 0.0)
            deltas[metric] = {"v1": val_v1, "v2": val_v2, "delta": val_v2 - val_v1}
        report["deltas"][bench] = deltas

    logger.info("comparison_completed", benchmarks=list(all_benchmarks))
    return report
