from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from edgechat.model.modeling import EdgeChatModel

if TYPE_CHECKING:
    from edgechat.model.config import InitializationConfig, ModelConfig


def initialize_weights(model: EdgeChatModel, config: InitializationConfig) -> None:
    if config.method == "truncated_normal":
        _init_truncated_normal(model, config.std)
    else:
        raise ValueError(f"Unknown initialization method: {config.method}")


def _init_truncated_normal(model: nn.Module, std: float) -> None:
    for name, param in model.named_parameters():
        if param.dim() >= 2:
            nn.init.trunc_normal_(param, std=std)
        elif "norm" in name or "layernorm" in name:
            nn.init.ones_(param)
        elif "bias" in name:
            nn.init.zeros_(param)
        else:
            nn.init.trunc_normal_(param, std=std)


def create_model(config: ModelConfig) -> EdgeChatModel:
    model = EdgeChatModel(config.architecture)
    initialize_weights(model, config.initialization)
    return model


def load_checkpoint(
    model: EdgeChatModel,
    checkpoint_path: str,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    missing_shapes: dict[str, torch.Size] = {}
    for name, param in model.named_parameters():
        if name not in state_dict:
            missing_shapes[name] = param.shape

    mismatched: list[str] = []
    for name, tensor in state_dict.items():
        if name in dict(model.named_parameters()):
            model_shape = dict(model.named_parameters())[name].shape
            if tensor.shape != model_shape:
                mismatched.append(
                    f"{name}: checkpoint shape {tensor.shape} != model shape {model_shape}"
                )

    if mismatched:
        raise RuntimeError(
            "Checkpoint shape mismatches:\n" + "\n".join(mismatched)
        )

    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    return missing, unexpected


def count_parameters(model: EdgeChatModel) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
