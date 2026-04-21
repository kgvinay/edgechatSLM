# EdgeChat-SLM

1.5B decoder-only instruct model for production chat serving with full MLOps.

## Architecture

- **24 layers**, **16 query heads**, **8 KV heads** (GQA-8)
- **SwiGLU** activation, **RoPE** positional encoding, **RMSNorm**
- **FlashAttention-2** with SDPA fallback
- Configurable vocab: **32k / 64k / 128k**

## Quickstart

### Install

```bash
pip install -e ".[dev]"
```

### Train

```bash
edgechat-train model=1.5b_instruct training=default data=openhermes
```

### Serve

```bash
edgechat-serve serving.model_path=runs/full/checkpoint-1000
```

### Monitor

```bash
docker compose up
# Grafana at http://localhost:3000
# Prometheus at http://localhost:9091
```

## Configuration

All configs use Hydra + OmegaConf. Override any parameter via CLI:

```bash
edgechat-train model.architecture.vocab_size=131072 training.hyperparameters.learning_rate=1e-4
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run unit tests
pytest -m unit

# Run linting
ruff check src/ tests/
isort --check-only src/ tests/
```

## Project Structure

```
edgechatSLM/
├── configs/           # Hydra configs (model, training, serving, data, observability)
├── src/edgechat/      # Source code
│   ├── model/         # Model config, architecture, chat template, tokenizer
│   ├── server/        # FastAPI inference server
│   ├── data/          # Data pipeline and versioning
│   ├── training/      # Training and fine-tuning
│   ├── eval/          # Evaluation harness
│   ├── registry/      # MLflow model registry
│   └── observability/ # Metrics, logging, tracing
├── tests/             # Test suite
├── docker/            # Docker and Grafana configs
├── scripts/           # Utility scripts
└── .github/workflows/ # CI/CD pipelines
```

## License

Apache-2.0