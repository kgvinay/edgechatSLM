## 1. Project Scaffolding

- [x] 1.1 Create project directory structure (`configs/`, `src/edgechat/`, `tests/`, `docker/`, `scripts/`, `docs/`)
- [x] 1.2 Create `pyproject.toml` with project metadata, dependencies (torch, transformers, vllm, fastapi, hydra-core, mlflow, opentelemetry-api), and tool configs (ruff, isort, pytest)
- [x] 1.3 Create Hydra config group directories and default configs (`model/1.5b_instruct.yaml`, `training/default.yaml`, `serving/default.yaml`, `data/openhermes.yaml`, `observability/default.yaml`)
- [x] 1.4 Create root `configs/config.yaml` that composes default group configs
- [x] 1.5 Create multi-stage `Dockerfile` (build stage with deps, production stage with runtime)
- [x] 1.6 Create `docker-compose.yml` orchestrating model server, Prometheus, Grafana, and OTel Collector
- [x] 1.7 Create `README.md` with quickstart instructions (install, train, serve, monitor)

## 2. Model Architecture

- [x] 2.1 Implement `src/edgechat/model/config.py` with Pydantic-validated `ModelConfig` dataclass (hidden_size=2048, num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=8, intermediate_size=5632, max_position_embeddings, vocab_size configurable [32768/65536/131072], rope_theta=10000, activation=swiglu, attention_backend=flash_attention_2, norm_type=rms_norm)
- [x] 2.2 Implement `src/edgechat/model/modeling.py` with decoder-only transformer supporting GQA-8 (8 KV heads, 16 query heads), SwiGLU FFN (gate_proj + up_proj + down_proj), RoPE (θ=10000), RMSNorm, and FlashAttention-2 with SDPA fallback
- [x] 2.3 Implement `src/edgechat/model/chat_template.py` with `apply_chat_template` function supporting system/user/assistant roles and ChatML special tokens (`<|im_start|>`, `<|im_end|>`)
- [x] 2.4 Implement `src/edgechat/model/tokenizer.py` with BPE tokenizer loading, configurable vocab size (32k/64k/128k variants), special token registration, and encode/decode roundtrip
- [x] 2.5 Implement `src/edgechat/model/init.py` with random weight initialization (truncated normal σ=0.02) and checkpoint loading with shape validation
- [x] 2.6 Create model Hydra config `configs/model/1.5b_instruct.yaml` with GQA-8, SwiGLU, RoPE, FlashAttention-2, and configurable vocab_size

## 3. Inference Serving

- [x] 3.1 Implement `src/edgechat/server/app.py` with FastAPI application and startup/shutdown lifecycle hooks
- [x] 3.2 Implement `POST /v1/chat/completions` endpoint with streaming (SSE) and non-streaming response modes
- [x] 3.3 Implement `GET /v1/models` endpoint returning model metadata
- [x] 3.4 Implement `GET /health` and `GET /readiness` probes (health always 200, readiness checks model load state)
- [x] 3.5 Implement `GET /metrics` Prometheus metrics endpoint with TTFT/TTLT histograms, token counters, GPU/KV-cache utilization gauges
- [x] 3.6 Integrate vLLM as the inference backend with PagedAttention, continuous batching, and configurable `gpu_memory_utilization`/`max_model_len`
- [x] 3.7 Create serving Hydra config `configs/serving/default.yaml` with host, port, model_path, and vLLM parameters

## 4. MLOps Pipeline

- [x] 4.1 Implement `src/edgechat/data/pipeline.py` with dataset download, schema validation (role/content fields), tokenization, and sharded output writing
- [x] 4.2 Implement `src/edgechat/data/versioning.py` with DVC integration for dataset versioning and metadata tracking
- [x] 4.3 Implement `src/edgechat/training/trainer.py` with Hydra-configurable training supporting full fine-tuning and LoRA (PEFT)
- [x] 4.4 Implement `src/edgechat/training/callbacks.py` with MLflow callback for logging hyperparameters, metrics, and checkpoints
- [x] 4.5 Implement `src/edgechat/training/checkpoint.py` with checkpoint saving, loading, and resume-from-checkpoint support (optimizer state, scheduler, random seed)
- [x] 4.6 Implement `src/edgechat/eval/harness.py` with benchmark evaluation runner (MMLU, HumanEval, GSM8K) and result logging to MLflow
- [x] 4.7 Implement `src/edgechat/eval/compare.py` with model version comparison report generation
- [x] 4.8 Implement `src/edgechat/registry/model.py` with MLflow Model Registry integration (register, transition stage: none → staging → production)
- [x] 4.9 Create training Hydra config `configs/training/default.yaml` and `configs/training/lora.yaml`
- [x] 4.10 Create data Hydra config `configs/data/openhermes.yaml`

## 5. Observability

- [x] 5.1 Implement `src/edgechat/observability/logging.py` with structured JSON logger (timestamp, level, message, request_id, model, duration_ms) and configurable `LOG_LEVEL` env var
- [x] 5.2 Implement `src/edgechat/observability/tracing.py` with OpenTelemetry tracer creating spans for tokenize → queue → prefill → decode, and configurable `OTEL_EXPORTER_OTLP_ENDPOINT`
- [x] 5.3 Implement `src/edgechat/observability/metrics.py` with Prometheus metric definitions (request latency histograms, token counters, GPU/KV-cache gauges)
- [x] 5.4 Implement `src/edgechat/observability/correlation.py` with `request_id` propagation across metrics labels, log fields, and trace attributes
- [x] 5.5 Create observability Hydra config `configs/observability/default.yaml`
- [x] 5.6 Create `docker/prometheus.yml` and `docker/grafana/` provisioning configs for dashboard auto-setup

## 6. CI/CD and Testing

- [x] 6.1 Create `tests/test_model_config.py` with unit tests for model config validation (valid config, missing fields, shape validation)
- [x] 6.2 Create `tests/test_chat_template.py` with unit tests for chat template formatting (multi-turn, empty system message)
- [x] 6.3 Create `tests/test_tokenizer.py` with unit tests for tokenizer roundtrip and special token presence
- [x] 6.4 Create `tests/test_server.py` with integration tests for `/v1/chat/completions`, `/v1/models`, `/health`, `/readiness` endpoints
- [x] 6.5 Create `tests/test_data_pipeline.py` with integration tests for dataset download, validation, and tokenization
- [x] 6.6 Create `tests/test_observability.py` with unit tests for structured logging, tracing, and metrics emission
- [x] 6.7 Create `.github/workflows/ci.yml` for lint + unit tests on push
- [x] 6.8 Create `.github/workflows/deploy.yml` for manual model deployment trigger