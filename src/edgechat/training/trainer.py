from __future__ import annotations

from typing import TYPE_CHECKING

import hydra
from torch.utils.data import Dataset

from edgechat.observability.logging import get_logger

if TYPE_CHECKING:
    from omegaconf import DictConfig

logger = get_logger("edgechat.training.trainer")


class ChatDataset(Dataset):
    def __init__(self, data: list[dict], tokenizer, max_length: int = 4096):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]
        text = item.get("text", "")
        encodings = self.tokenizer(
            text, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt"
        )
        return {
            "input_ids": encodings["input_ids"].squeeze(0),
            "attention_mask": encodings["attention_mask"].squeeze(0),
            "labels": encodings["input_ids"].squeeze(0).clone(),
        }


def train_full(cfg: DictConfig) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    model_path = cfg.get("model_path", cfg.get("model", {}).get("model_path"))
    AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)

    training_args = TrainingArguments(
        output_dir=cfg.get("checkpointing", {}).get("output_dir", "runs/full"),
        num_train_epochs=1,
        per_device_train_batch_size=cfg.get("hyperparameters", {}).get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=cfg.get("hyperparameters", {}).get("per_device_eval_batch_size", 4),
        learning_rate=cfg.get("hyperparameters", {}).get("learning_rate", 5e-5),
        weight_decay=cfg.get("hyperparameters", {}).get("weight_decay", 0.01),
        warmup_steps=cfg.get("hyperparameters", {}).get("warmup_steps", 100),
        max_steps=cfg.get("hyperparameters", {}).get("max_steps", 1000),
        lr_scheduler_type=cfg.get("hyperparameters", {}).get("lr_scheduler_type", "cosine"),
        bf16=cfg.get("precision", {}).get("bf16", True),
        save_steps=cfg.get("checkpointing", {}).get("save_steps", 200),
        save_total_limit=cfg.get("checkpointing", {}).get("save_total_limit", 3),
        logging_steps=cfg.get("logging", {}).get("log_steps", 10),
        report_to=cfg.get("logging", {}).get("report_to", "mlflow"),
        gradient_accumulation_steps=cfg.get("hyperparameters", {}).get("gradient_accumulation_steps", 4),
    )

    from edgechat.training.callbacks import MLflowCallback

    trainer = Trainer(
        model=model,
        args=training_args,
        callbacks=[MLflowCallback(cfg)],
    )

    logger.info("full_finetuning_started", output_dir=training_args.output_dir)
    trainer.train()
    logger.info("full_finetuning_completed")


def train_lora(cfg: DictConfig) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    model_path = cfg.get("model_path", cfg.get("model", {}).get("model_path"))
    AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)

    lora_cfg = cfg.get("lora", {})
    lora_config = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("lora_alpha", 32),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=cfg.get("checkpointing", {}).get("output_dir", "runs/lora"),
        num_train_epochs=1,
        per_device_train_batch_size=cfg.get("hyperparameters", {}).get("per_device_train_batch_size", 4),
        learning_rate=cfg.get("hyperparameters", {}).get("learning_rate", 5e-5),
        bf16=cfg.get("precision", {}).get("bf16", True),
        save_steps=cfg.get("checkpointing", {}).get("save_steps", 200),
        report_to=cfg.get("logging", {}).get("report_to", "mlflow"),
    )

    from edgechat.training.callbacks import MLflowCallback

    trainer = Trainer(
        model=model,
        args=training_args,
        callbacks=[MLflowCallback(cfg)],
    )

    logger.info("lora_finetuning_started")
    trainer.train()
    logger.info("lora_finetuning_completed")


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    method = cfg.get("training", {}).get("method", "full")
    if method == "full":
        train_full(cfg.get("training", {}))
    elif method == "lora":
        train_lora(cfg.get("training", {}))
    else:
        raise ValueError(f"Unknown training method: {method}")


if __name__ == "__main__":
    main()
