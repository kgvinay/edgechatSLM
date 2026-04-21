from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class AttentionBackend(str, Enum):
    FLASH_ATTENTION_2 = "flash_attention_2"
    SDPA = "sdpa"


class ActivationType(str, Enum):
    SWIGLU = "swiglu"
    GELU = "gelu"


class NormType(str, Enum):
    RMS_NORM = "rms_norm"
    LAYER_NORM = "layer_norm"


VALID_VOCAB_SIZES = {32768, 65536, 131072}


class ArchitectureConfig(BaseModel):
    hidden_size: int = Field(default=2048, ge=1)
    num_hidden_layers: int = Field(default=24, ge=1)
    num_attention_heads: int = Field(default=16, ge=1)
    num_key_value_heads: int = Field(default=8, ge=1)
    intermediate_size: int = Field(default=5632, ge=1)
    max_position_embeddings: int = Field(default=4096, ge=1)
    vocab_size: Literal[32768, 65536, 131072] = Field(default=32768)
    attention_backend: AttentionBackend = Field(default=AttentionBackend.FLASH_ATTENTION_2)
    activation: ActivationType = Field(default=ActivationType.SWIGLU)
    norm_type: NormType = Field(default=NormType.RMS_NORM)
    rope_theta: float = Field(default=10000.0, gt=0)
    rms_norm_eps: float = Field(default=1e-6, gt=0)

    @model_validator(mode="after")
    def validate_heads(self) -> ArchitectureConfig:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        self.hidden_size // self.num_attention_heads
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        return self

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_attention_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


class TokenizerConfig(BaseModel):
    model_type: str = Field(default="bpe")
    vocab_size: Literal[32768, 65536, 131072] = Field(default=32768)
    special_tokens: dict[str, str] = Field(
        default_factory=lambda: {
            "bos_token": "<|bos|>",
            "eos_token": "<|eos|>",
            "pad_token": "<|pad|>",
            "im_start": "<|im_start|>",
            "im_end": "<|im_end|>",
        }
    )


class ChatTemplateConfig(BaseModel):
    system_start: str = Field(default="<|im_start|>system\n")
    system_end: str = Field(default="<|im_end|>\n")
    user_start: str = Field(default="<|im_start|>user\n")
    user_end: str = Field(default="<|im_end|>\n")
    assistant_start: str = Field(default="<|im_start|>assistant\n")
    assistant_end: str = Field(default="<|im_end|>\n")


class InitializationConfig(BaseModel):
    method: str = Field(default="truncated_normal")
    std: float = Field(default=0.02, gt=0)


class ModelConfig(BaseModel):
    name: str = Field(default="edgechat-1.5b-instruct")
    architecture: ArchitectureConfig = Field(default_factory=ArchitectureConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    chat_template: ChatTemplateConfig = Field(default_factory=ChatTemplateConfig)
    initialization: InitializationConfig = Field(default_factory=InitializationConfig)

    @model_validator(mode="after")
    def validate_vocab_consistency(self) -> ModelConfig:
        if self.architecture.vocab_size != self.tokenizer.vocab_size:
            raise ValueError(
                f"Architecture vocab_size ({self.architecture.vocab_size}) must match "
                f"tokenizer vocab_size ({self.tokenizer.vocab_size})"
            )
        return self

    def count_parameters(self) -> int:
        arch = self.architecture
        h = arch.hidden_size
        n_layers = arch.num_hidden_layers
        n_heads = arch.num_attention_heads
        n_kv_heads = arch.num_key_value_heads
        d_head = arch.head_dim
        ffn_dim = arch.intermediate_size
        vocab = arch.vocab_size

        embed_tokens = vocab * h
        embed_norm = h

        q_proj = h * (n_heads * d_head)
        k_proj = h * (n_kv_heads * d_head)
        v_proj = h * (n_kv_heads * d_head)
        o_proj = (n_heads * d_head) * h
        attn_per_layer = q_proj + k_proj + v_proj + o_proj
        attention_params = attn_per_layer * n_layers

        gate_proj = h * ffn_dim
        up_proj = h * ffn_dim
        down_proj = ffn_dim * h
        ffn_per_layer = gate_proj + up_proj + down_proj
        ffn_params = ffn_per_layer * n_layers

        input_ln = h
        post_attn_ln = h
        final_ln = h
        norm_params = (input_ln + post_attn_ln) * n_layers + final_ln

        total = embed_tokens + embed_norm + attention_params + ffn_params + norm_params
        return total
