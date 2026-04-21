## Context

EdgeChat-SLM is a greenfield project to build a production-grade 1.5B parameter decoder-only transformer model optimized for instruction-following chat at the edge. No existing codebase, APIs, or infrastructure exist. The project must deliver the full lifecycle: model architecture definition, training/fine-tuning pipeline, inference serving, and operational observability — all automated through MLOps practices.

Key constraints:
- Model must run efficiently on consumer-grade GPUs (T4, L4, RTX 3090+) and edge accelerators
- Target latency: <500ms time-to-first-token, >50 tokens/sec decode throughput at batch=1
- OpenAI-compatible API surface for drop-in integration
- All components must be containerizable and deployable via Kubernetes or Docker Compose

## Goals / Non-Goals

**Goals:**
- Define a 1.5B decoder-only transformer config suitable for instruct fine-tuning with chat templates
- Build an inference server exposing OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints with streaming, continuous batching, and KV-cache management
- Implement a full MLOps pipeline: data ingestion → tokenization → training → evaluation → model registry → staged deployment
- Ship production observability: Prometheus metrics, structured JSON logging, OpenTelemetry tracing, health/readiness probes
- Establish project scaffolding with config management (hydra/omegaconf), Dockerfiles, CI/CD pipelines, and developer tooling

**Non-Goals:**
- Multi-modal capabilities (vision, audio) — text-only at launch
- Distributed multi-node training — single-node multi-GPU only
- Custom tokenizer training — use a derived BPE tokenizer from Llama-style vocab
- Model distillation or quantization-aware training in v1 (post-training quantization only)
- Web UI or chat interface — API-first; UI is a separate concern

## Decisions

### D1: PyTorch + HuggingFace Transformers as model framework
**Rationale**: Industry-standard stack with the largest ecosystem of pre-trained checkpoints, tokenizers, and training utilities. Minimizes custom code while maximizing transferability.
**Alternatives considered**: JAX/Flax (steeper learning curve, smaller community), Megatron-LM (overkill for 1.5B, heavy infra requirements).

### D2: vLLM as inference serving backend
**Rationale**: vLLM provides PagedAttention for efficient KV-cache management, continuous batching, and streaming out of the box. It exposes an OpenAI-compatible API natively, eliminating a custom serving layer.
**Alternatives considered**: Text Generation Inference (TGI — more complex deployment, Docker-centric), ctranslate2 (no streaming API), FastAPI + raw Transformers (no batching, poor throughput).

### D3: Hydra + OmegaConf for configuration
**Rationale**: Hierarchical config composition is critical for MLOps (overrides per stage: train, eval, serve). Hydra provides sweeps, multi-run, and structured configs with type validation.
**Alternatives considered**: plain YAML + argparse (no composition, no validation), Pydantic settings (good but no hierarchy/sweeps).

### D4: MLflow for experiment tracking and model registry
**Rationale**: MLflow provides a unified platform for experiment tracking (metrics, params, artifacts), model versioning, and stage transitions (staging → production). Open-source and self-hostable.
**Alternatives considered**: Weights & Biases (vendor lock-in, cost at scale), Neptune (licensing), DVC (model registry is bolt-on).

### D5: Prometheus + Grafana + OpenTelemetry for observability
**Rationale**: CNCF-standard observability stack. Prometheus exporters integrate natively with vLLM, Kubernetes, and most infrastructure. OpenTelemetry provides vendor-neutral tracing.
**Alternatives considered**: Datadog (vendor lock-in, cost), ELK stack (heavy, no native tracing), custom metrics endpoint (no ecosystem).

### D6: Docker + Kubernetes deployment model
**Rationale**: Immutable containers ensure reproducibility across dev/staging/prod. Kubernetes provides autoscaling, rolling updates, and GPU scheduling. Docker Compose supports local development parity.
**Alternatives considered**: bare-metal deployment (no orchestration, manual scaling), serverless (cold starts, GPU limits).

## Risks / Trade-offs

- **[GPU memory at 1.5B]** → The model + KV-cache may exceed GPU memory under high batch loads. Mitigation: vLLM's PagedAttention + configurable max_model_len; fallback to quantized weights (GPTQ/AWQ) if needed.
- **[Inference latency target]** → <500ms TTFT depends on prefill batch size and hardware. Mitigation: benchmark early; tuning knobs for max_num_seqs and gpu_memory_utilization in vLLM.
- **[Training data availability]** → Quality instruct datasets are a dependency. Mitigation: use proven open datasets (OpenHermes, Alpaca) and plan for data versioning with DVC.
- **[vLLM version coupling]** → Rapid release cadence may break APIs. Mitigation: pin versions in requirements, integration tests against server endpoints.
- **[Single-node training limitation]** → Excludes multi-node scaling in v1. Mitigation: 1.5B fits on a single 8×A100 node; multi-node support is a v2 design goal.

## Migration Plan

This is a greenfield project — no migration required. Deployment follows:
1. **Phase 1 (Local)**: Docker Compose for dev — model server + metrics stack
2. **Phase 2 (Staging)**: Kubernetes namespace with GPU node pool — canary deployments via MLflow model stages
3. **Phase 3 (Production)**: Rolling updates with readiness probes, HPA autoscaling, and rollback on health-check failure

## Open Questions

- Which specific instruct dataset mix to target for fine-tuning (OpenHermes-2.5, SlimOrca, custom)?
- Should the serving layer support LoRA adapter hot-swapping at runtime, or static model loading only?
- What SLA targets for uptime and availability in production (99.9%? 99.5%)?

## Resolved Decisions

### R1: GQA-8 (8 KV heads) over MHA
**Decision**: Use Grouped Query Attention with 8 KV heads (2:1 ratio with 16 query heads).
**Rationale**: GQA-8 reduces KV-cache memory by 2x compared to MHA (16 KV heads), improving throughput for concurrent requests. Empirical results (Llama-2, Mistral) show negligible quality loss at this ratio for 1.5B-scale models.

### R2: FlashAttention-2 mandatory for GPU
**Decision**: FlashAttention-2 is the default attention backend on GPU, with PyTorch SDPA fallback for CPU.
**Rationale**: FlashAttention-2 provides 2-4x speedup and 5-20x memory reduction over standard attention. Mandatory for meeting <500ms TTFT latency target.

### R3: Rotary Positional Embeddings (RoPE)
**Decision**: Use RoPE with theta=10000 as the positional encoding scheme.
**Rationale**: RoPE is the de facto standard for modern decoder-only LMs (Llama, Mistral, Gemma). It provides relative position encoding, supports length extrapolation, and pairs with FlashAttention-2 natively.

### R4: SwiGLU activation
**Decision**: Use SwiGLU (gate_proj + up_proj + down_proj with SiLU gating) in all FFN layers.
**Rationale**: SwiGLU outperforms standard ReLU and GeLU activations in both perplexity and downstream tasks (PaLM, Llama). The 3-projection pattern requires `intermediate_size` to be sized for the gating factor (2.75x hidden = 5632).

### R5: Configurable vocabulary size (32k / 64k / 128k)
**Decision**: The model config supports vocab_size as a configurable parameter with valid values {32768, 65536, 131072}. Each variant produces a model in the ~1.15B-1.35B range.
**Rationale**: Smaller vocab (32k) is optimal for English-only edge deployment. Larger vocab (128k) supports multilingual use cases. Configurable vocab allows experimentation without architecture changes.