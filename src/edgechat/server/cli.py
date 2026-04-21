from __future__ import annotations

from typing import TYPE_CHECKING

import hydra

from edgechat.server.app import app
from edgechat.server.engine import init_engine

if TYPE_CHECKING:
    from omegaconf import DictConfig


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    import uvicorn

    serving_cfg = cfg.get("serving", {})
    model_path = serving_cfg.get("model", {}).get("model_path")
    if not model_path:
        raise ValueError("serving.model_path must be specified")

    gpu_mem = serving_cfg.get("vllm", {}).get("gpu_memory_utilization", 0.90)
    max_model_len = serving_cfg.get("vllm", {}).get("max_model_len", 4096)
    max_num_seqs = serving_cfg.get("vllm", {}).get("max_num_seqs", 256)
    prefix_caching = serving_cfg.get("vllm", {}).get("enable_prefix_caching", True)

    app.state.llm_engine = init_engine(
        model_path=model_path,
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=prefix_caching,
    )

    host = serving_cfg.get("host", "0.0.0.0")
    port = serving_cfg.get("port", 8000)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
