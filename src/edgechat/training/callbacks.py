from __future__ import annotations

from typing import TYPE_CHECKING

from edgechat.observability.logging import get_logger

if TYPE_CHECKING:
    from omegaconf import DictConfig

logger = get_logger("edgechat.training.callbacks")


class MLflowCallback:
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self._mlflow = None

    def _ensure_mlflow(self):
        if self._mlflow is None:
            import mlflow
            self._mlflow = mlflow

    def on_train_begin(self, **kwargs) -> None:
        self._ensure_mlflow()
        self._mlflow.set_experiment("edgechat-training")
        self._mlflow.start_run()

        hp = self.cfg.get("hyperparameters", {})
        for key, value in hp.items():
            self._mlflow.log_param(key, value)

        method = self.cfg.get("method", "full")
        self._mlflow.log_param("method", method)

        lora_cfg = self.cfg.get("lora", {})
        if lora_cfg:
            for key, value in lora_cfg.items():
                self._mlflow.log_param(f"lora_{key}", value)

        logger.info("mlflow_run_started", method=method)

    def on_log(self, logs: dict, **kwargs) -> None:
        self._ensure_mlflow()
        step = logs.get("step", 0)
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                self._mlflow.log_metric(key, value, step=step)

    def on_train_end(self, **kwargs) -> None:
        self._ensure_mlflow()
        self._mlflow.end_run()
        logger.info("mlflow_run_ended")
