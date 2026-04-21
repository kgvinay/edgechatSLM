import os
from unittest.mock import patch


class TestStructuredLogging:
    def test_setup_logging_configures_structlog(self):
        from edgechat.observability.logging import get_logger, setup_logging

        with patch.dict(os.environ, {"LOG_LEVEL": "DEBUG"}):
            setup_logging()
            logger = get_logger("test")
            assert logger is not None

    def test_get_logger_returns_bound_logger(self):
        from edgechat.observability.logging import get_logger

        logger = get_logger("test")
        assert logger is not None


class TestTracing:
    def test_setup_tracing_disabled(self):
        import importlib
        with patch.dict(os.environ, {"EDGECHAT_TRACING_ENABLED": "false", "OTEL_EXPORTER_OTLP_ENDPOINT": ""}):
            from edgechat.observability import tracing
            importlib.reload(tracing)
            tracing.setup_tracing(service_name="test")


class TestCorrelation:
    def test_set_get_request_id(self):
        from edgechat.observability.correlation import (
            clear_request_id,
            get_request_id,
            set_request_id,
        )

        rid = set_request_id("test-123")
        assert rid == "test-123"
        assert get_request_id() == "test-123"
        clear_request_id()
        assert get_request_id() == ""

    def test_set_request_id_auto_generates(self):
        from edgechat.observability.correlation import set_request_id

        rid = set_request_id()
        assert len(rid) > 0
        assert rid != ""


class TestMetrics:
    def test_metrics_defined(self):
        from edgechat.observability.metrics import (
            chat_completions_request_duration_seconds,
            chat_completions_tokens_total,
            chat_completions_ttft_seconds,
            vllm_gpu_cache_utilization,
            vllm_prefix_cache_hit_rate,
        )

        assert chat_completions_request_duration_seconds is not None
        assert chat_completions_ttft_seconds is not None
        assert chat_completions_tokens_total is not None
        assert vllm_gpu_cache_utilization is not None
        assert vllm_prefix_cache_hit_rate is not None

    def test_track_tokens(self):
        from edgechat.observability.metrics import track_tokens
        track_tokens(prompt_tokens=10, completion_tokens=20)
