from __future__ import annotations

from edgechat.observability.logging import get_logger

logger = get_logger("edgechat.eval.harness")


BENCHMARKS = {
    "mmlu": {"task": "mmlu", "metric": "acc"},
    "humaneval": {"task": "humaneval", "metric": "pass@1"},
    "gsm8k": {"task": "gsm8k", "metric": "acc"},
}


def run_benchmark(
    model_path: str,
    benchmark: str,
    num_fewshot: int = 0,
    limit: int | None = None,
    mlflow_tracking_uri: str | None = None,
) -> dict[str, float]:
    logger.info("benchmark_started", model=model_path, benchmark=benchmark)

    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark}. Available: {list(BENCHMARKS.keys())}")

    bench_cfg = BENCHMARKS[benchmark]

    try:
        from lm_eval import evaluator  # noqa: F401

        results = evaluator.simple_evaluate(
            model="hf",
            model_args=f"pretrained={model_path}",
            tasks=[bench_cfg["task"]],
            num_fewshot=num_fewshot,
            limit=limit,
        )

        metrics = {}
        if "results" in results:
            task_results = results["results"].get(bench_cfg["task"], {})
            for key, value in task_results.items():
                if isinstance(value, (int, float)):
                    metrics[key] = value

        logger.info("benchmark_completed", benchmark=benchmark, metrics=metrics)

        if mlflow_tracking_uri:
            _log_to_mlflow(benchmark, metrics, model_path, mlflow_tracking_uri)

        return metrics

    except ImportError:
        logger.warning("lm_eval_not_installed")
        return {}


def run_all_benchmarks(
    model_path: str,
    benchmarks: list[str] | None = None,
    mlflow_tracking_uri: str | None = None,
) -> dict[str, dict[str, float]]:
    if benchmarks is None:
        benchmarks = list(BENCHMARKS.keys())

    results = {}
    for bench in benchmarks:
        results[bench] = run_benchmark(model_path, bench, mlflow_tracking_uri=mlflow_tracking_uri)

    return results


def _log_to_mlflow(benchmark: str, metrics: dict, model_path: str, tracking_uri: str) -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run(run_name=f"eval-{benchmark}"):
        mlflow.log_params({"benchmark": benchmark, "model_path": model_path})
        for key, value in metrics.items():
            mlflow.log_metric(key, value)
