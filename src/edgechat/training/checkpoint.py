from __future__ import annotations

import random
from pathlib import Path

import torch

from edgechat.observability.logging import get_logger

logger = get_logger("edgechat.training.checkpoint")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    output_dir: str,
    step: int,
    rng_state: dict | None = None,
) -> Path:
    output_path = Path(output_dir) / f"checkpoint-{step}"
    output_path.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), output_path / "model.pt")

    checkpoint_data = {
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else {},
        "step": step,
    }

    if rng_state is None:
        rng_state = {
            "python": random.getstate(),
            "torch": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
    checkpoint_data["rng_state"] = rng_state

    torch.save(checkpoint_data, output_path / "training_state.pt")

    logger.info("checkpoint_saved", path=str(output_path), step=step)
    return output_path


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    checkpoint_path: str,
    scheduler=None,
    load_training_state: bool = True,
) -> dict:
    path = Path(checkpoint_path)

    model_state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(model_state)

    result = {"step": 0}

    if load_training_state and (path / "training_state.pt").exists():
        training_state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)

        if optimizer is not None and "optimizer_state_dict" in training_state:
            optimizer.load_state_dict(training_state["optimizer_state_dict"])

        if scheduler is not None and "scheduler_state_dict" in training_state:
            scheduler.load_state_dict(training_state["scheduler_state_dict"])

        if "rng_state" in training_state:
            rng = training_state["rng_state"]
            random.setstate(rng["python"])
            torch.random.set_rng_state(rng["torch"])
            if torch.cuda.is_available() and rng.get("cuda"):
                torch.cuda.set_rng_state_all(rng["cuda"])

        result["step"] = training_state.get("step", 0)

    logger.info("checkpoint_loaded", path=str(path), step=result["step"])
    return result
