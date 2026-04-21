from __future__ import annotations

from typing import TYPE_CHECKING

import hydra

from edgechat.eval.harness import run_all_benchmarks

if TYPE_CHECKING:
    from omegaconf import DictConfig


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    model_path = cfg.get("model_path", cfg.get("model", {}).get("model_path"))
    if not model_path:
        raise ValueError("model_path must be specified")

    results = run_all_benchmarks(model_path)
    for bench, metrics in results.items():
        print(f"\n=== {bench} ===")
        for key, value in metrics.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
