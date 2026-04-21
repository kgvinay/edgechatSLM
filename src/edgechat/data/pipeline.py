from __future__ import annotations

import json
from pathlib import Path

try:
    from datasets import load_dataset as _load_dataset
except ImportError:
    _load_dataset = None

from typing import TYPE_CHECKING

from edgechat.observability.logging import get_logger

if TYPE_CHECKING:
    from omegaconf import DictConfig

logger = get_logger("edgechat.data.pipeline")


def validate_message(message: dict) -> bool:
    if "role" not in message or "content" not in message:
        return False
    if message["role"] not in ("system", "user", "assistant"):
        return False
    return not (not isinstance(message["content"], str) or len(message["content"].strip()) == 0)


def download_dataset(cfg: DictConfig) -> list[dict]:
    source = cfg.dataset.source
    split = cfg.dataset.split
    logger.info("downloading_dataset", source=source, split=split)

    if _load_dataset is None:
        raise RuntimeError("datasets library not installed. Install with: pip install edgechat[train]")
    ds = _load_dataset(source, split=split)

    samples = []
    skipped = 0
    for item in ds:
        conversations = _extract_conversations(item, cfg.dataset.format)
        if conversations is None:
            skipped += 1
            continue

        valid = True
        for msg in conversations:
            if not validate_message(msg):
                skipped += 1
                valid = False
                break

        if valid:
            samples.append({"messages": conversations})

    logger.info("dataset_processed", total=len(ds), kept=len(samples), skipped=skipped)
    return samples


def _extract_conversations(item: dict, fmt: str) -> list[dict] | None:
    if fmt == "chatml":
        if "conversations" in item:
            return [{"role": t["from"], "content": t["value"]} for t in item["conversations"]]
        return None
    elif fmt == "alpaca":
        messages = []
        if item.get("instruction"):
            messages.append({"role": "user", "content": item["instruction"]})
        if item.get("output"):
            messages.append({"role": "assistant", "content": item["output"]})
        return messages if messages else None
    elif fmt == "sharegpt":
        if "conversations" in item:
            return [{"role": t["from"], "content": t["value"]} for t in item["conversations"]]
        return None
    else:
        raise ValueError(f"Unknown dataset format: {fmt}")


def tokenize_dataset(samples: list[dict], tokenizer, cfg: DictConfig) -> list[dict]:
    from edgechat.model.chat_template import apply_chat_template
    from edgechat.model.config import ChatTemplateConfig

    chat_config = ChatTemplateConfig()
    tokenized = []

    for sample in samples:
        text = apply_chat_template(sample["messages"], chat_config)
        encodings = tokenizer(text, truncation=True, max_length=4096)
        tokenized.append({
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
        })

    logger.info("tokenization_complete", samples=len(tokenized))
    return tokenized


def write_shards(tokenized: list[dict], output_dir: str, num_shards: int) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    shard_size = len(tokenized) // num_shards + (1 if len(tokenized) % num_shards else 0)
    paths = []

    for i in range(num_shards):
        start = i * shard_size
        end = min(start + shard_size, len(tokenized))
        shard_data = tokenized[start:end]
        shard_path = output_path / f"shard-{i:05d}-of-{num_shards:05d}.json"
        with open(shard_path, "w") as f:
            json.dump(shard_data, f)
        paths.append(shard_path)

    logger.info("shards_written", num_shards=len(paths), output_dir=output_dir)
    return paths


def run_pipeline(cfg: DictConfig, tokenizer=None) -> list[Path]:
    samples = download_dataset(cfg)
    if tokenizer is not None:
        tokenized = tokenize_dataset(samples, tokenizer, cfg)
    else:
        tokenized = [
            {"input_ids": [], "attention_mask": [], "raw": s}
            for s in samples
        ]

    num_shards = cfg.processing.get("num_shards", 8)
    output_dir = cfg.output.get("output_dir", "data/processed")
    return write_shards(tokenized, output_dir, num_shards)
