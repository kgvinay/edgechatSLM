from __future__ import annotations

from typing import TYPE_CHECKING

import hydra

from edgechat.training.trainer import train_full, train_lora

if TYPE_CHECKING:
    from omegaconf import DictConfig


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    training_cfg = cfg.get("training", {})
    method = training_cfg.get("method", "full")

    if method == "full":
        train_full(training_cfg)
    elif method == "lora":
        train_lora(training_cfg)
    else:
        raise ValueError(f"Unknown training method: {method}")


if __name__ == "__main__":
    main()
