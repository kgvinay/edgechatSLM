from __future__ import annotations

import threading

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from edgechat.observability.logging import get_logger

logger = get_logger("edgechat.observability.metrics")

chat_completions_request_duration_seconds = Histogram(
    "chat_completions_request_duration_seconds",
    "Duration of chat completion requests in seconds",
    ["method", "endpoint", "model"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)

chat_completions_ttft_seconds = Histogram(
    "chat_completions_ttft_seconds",
    "Time to first token in seconds",
    ["model"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

chat_completions_tokens_total = Counter(
    "chat_completions_tokens_total",
    "Total number of tokens processed",
    ["token_type", "model"],
)

vllm_gpu_cache_utilization = Gauge(
    "vllm_gpu_cache_utilization",
    "GPU cache utilization ratio",
)

vllm_prefix_cache_hit_rate = Gauge(
    "vllm_prefix_cache_hit_rate",
    "Prefix cache hit rate",
)


def track_request_duration(duration: float, method: str = "POST", endpoint: str = "/v1/chat/completions", model: str = "edgechat-1.5b-instruct") -> None:
    chat_completions_request_duration_seconds.labels(method=method, endpoint=endpoint, model=model).observe(duration)


def record_ttft(duration: float, model: str = "edgechat-1.5b-instruct") -> None:
    chat_completions_ttft_seconds.labels(model=model).observe(duration)


def track_tokens(prompt_tokens: int, completion_tokens: int, model: str = "edgechat-1.5b-instruct") -> None:
    chat_completions_tokens_total.labels(token_type="prompt", model=model).inc(prompt_tokens)
    chat_completions_tokens_total.labels(token_type="completion", model=model).inc(completion_tokens)


def set_gpu_cache_utilization(value: float) -> None:
    vllm_gpu_cache_utilization.set(value)


def set_prefix_cache_hit_rate(value: float) -> None:
    vllm_prefix_cache_hit_rate.set(value)


_metrics_server_started = False
_metrics_lock = threading.Lock()


def start_metrics_server(port: int = 9090) -> None:
    global _metrics_server_started
    with _metrics_lock:
        if not _metrics_server_started:
            start_http_server(port)
            _metrics_server_started = True
            logger.info("metrics_server_started", port=port)
